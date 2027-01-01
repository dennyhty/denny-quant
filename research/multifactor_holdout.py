"""多因子 F1 原封不動，換成沒看過的「幣 x 月」驗證一次（prereg_multifactor_20270101.md 補充登記，只做研究）。

    python -m research.multifactor_holdout data    # 下載日線成交筆數／主動買額（進共用快取），組資料
    python -m research.multifactor_holdout         # 跑一次
"""

from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import research.multifactor as mf
import research.papers_xsec as px
from research import papers_xsec_data as pd_

INPUTS = pd_.WORK / "holdout.pkl"
ADV_MIN, RANK_LO, RANK_HI = 1e7, 101, 1000
FIVE = tuple(g for g in mf.GROUPS if g != "擁擠度")


def snapshot_before(dates: list[pd.Timestamp], month: str) -> pd.Timestamp | None:
    """月初 00:00 以前最後一個快照。"""
    start = pd.Timestamp(f"{month}-01", tz="UTC")
    return max((d for d in dates if d < start), default=None)


def holdout_pool(data: dict, supply: pd.DataFrame, used: set, months: list[str]) -> set:
    """(symbol, month)：不在 used、CMC 名次 101～1000、前一月底 30 天日均成交額 >= 1,000 萬 U。"""
    from research.candidates_common import adv30
    from research.universe_buckets import base_coin

    dates = sorted(supply["date"].unique())
    by = {d: dict(zip(g["symbol"], g["rank"])) for d, g in supply.groupby("date")}
    adv = {s: pd.Series(adv30(d["qv"].to_numpy()), index=pd.DatetimeIndex(d["time"])) for s, d in data.items()}
    out = set()
    for mth in months:
        snap = snapshot_before(dates, mth)
        prev = pd.Timestamp(f"{mth}-01", tz="UTC") - pd.Timedelta(days=1)
        for s in data:
            if (s, mth) in used or snap is None:
                continue
            r = next((by[snap][c] for c in base_coin(s) if c in by[snap]), np.nan)
            a = adv[s].get(prev, np.nan)
            if RANK_LO <= r <= RANK_HI and a >= ADV_MIN:
                out.add((s, mth))
    return out


def build() -> None:
    main = pd_.load_inputs()
    os.environ["GRID_DATA_CACHE"] = str(pd_.LOCAL)
    from denny_quant.costs import fetch_funding
    from denny_quant.pit_universe import fetch_symbol, keep_symbol
    from research.candidates_common import to_daily
    from research.tradfi_swing_data import SYMBOLS, perp_symbol

    # denny_quant.pit_universe.TRADFI 是舊清單，再扣掉 2026-12-30 盤點過的全部美股與商品
    stocks = {perp_symbol(t) for t in SYMBOLS} | {f"{p.name.split('_')[0].split('.')[0]}USDT" for d in ("yahoo_us", "yahoo_tradfi")
                                                  for p in (pd_.SHARED / d).glob("*.csv.gz")}
    syms = sorted(p.name[:-len("_4h.csv.gz")] for p in (pd_.SHARED / "binance_sym").glob("*_4h.csv.gz"))
    syms = [s for s in syms if keep_symbol(s)]
    pd_._copy_many([f"binance_sym/{s}_4h.csv.gz" for s in syms])

    def daily(s):
        return s, pd_._ms_index(to_daily(fetch_symbol(s, "4h")))
    with ThreadPoolExecutor(4) as ex:
        data = {s: d for s, d in ex.map(daily, syms) if len(d) > 30}
    months = [str(x) for x in pd.period_range("2020-02", "2026-11", freq="M")]
    clash = {s for s in data if s in stocks}
    pool = holdout_pool(data, main.supply, main.pool, months)
    print("代號和美股／商品相同（排除）：", sorted({s for s, _ in pool} & clash))
    pool = {(s, m) for s, m in pool if s not in clash}
    psyms = sorted({s for s, _ in pool} | {"BTCUSDT"})
    print("幣", len(psyms), "幣月", len(pool), flush=True)
    failed = pd_.fetch_flow(psyms)
    pd_._copy_many([f"{d}/{s}.csv.gz" for s in psyms for d in ("binance_daily_flow", "binance_funding")])
    print("成交筆數抓不到", failed)
    flow = {s: pd_._ms_index(pd.read_csv(f)) for s in psyms if (f := pd_.LOCAL / "binance_daily_flow" / f"{s}.csv.gz").exists()}
    funding = {s: fetch_funding(s) for s in psyms}
    print("沒有資金費率：", [s for s in psyms if not len(funding[s])])
    inp = pd_.Inputs({s: data[s] for s in psyms}, funding, flow, {}, {}, main.supply, main.ranks, pool)
    with INPUTS.open("wb") as f:
        pickle.dump(inp, f)


def f1_score(m: px.Mat, supply: pd.DataFrame) -> np.ndarray:
    raw = mf.raw_factors(m, supply, np.full((len(m.p.days), len(m.p.syms)), np.nan))
    return mf.composite(mf.group_scores({g: raw[g] for g in FIVE}, m.elig), m.elig)


def weekly_p(rows: pd.DataFrame) -> tuple[float, float, int]:
    from scipy.stats import t as tdist

    w = rows.groupby("week")["r_net"].sum()
    t = w.mean() / w.std() * np.sqrt(len(w))
    return float(t), float(tdist.sf(t, len(w) - 1)), len(w)


def main() -> None:
    with INPUTS.open("rb") as f:
        inp = pickle.load(f)
    m = px.prepare(inp)
    assert not (inp.pool & pd_.load_inputs().pool)
    s = f1_score(m, inp.supply)

    def run(score, stale=0):
        return px.simulate(m.p, m.reb, mf.make_picker(m, score, "tail", 0.2, stale))
    rows, day = run(s)
    ctrl = [run(mf.shuffled(s, m.elig, np.random.default_rng(mf.SEED + d)))[0] for d in range(5)] + [run(s, px.STALE_WEEKS)[0]]
    t, p, n = weekly_p(rows)
    means = [px._mean(c) for c in ctrl]
    net = px._mean(rows)
    out = {"config": "F1_holdout", "weeks": n, "rows": len(rows), "coins": rows["symbol"].nunique(),
           "gross_r": rows["r"].mean(), "funding_r": rows["funding_r"].mean(), "cost_r": (rows["fee_r"] + rows["slip_r"]).mean(),
           "net_r": net, "long_r": px._mean(rows[rows["side"] > 0]), "short_r": px._mean(rows[rows["side"] < 0]),
           **{f"r_{y}": v for y, v in rows.groupby(rows["time"].dt.year)["r_net"].mean().items()},
           "ctrl": "、".join(f"{x:+.4f}" for x in means), "weekly_t": t, "weekly_p": p, **px.portfolio_stats(day["net"]),
           "verdict": "支持" if net > 0 and net > max(means) and p <= 0.05 else "不支持"}
    pd.DataFrame([out]).to_csv(mf.REPORTS / "multifactor_holdout_20270101.csv", index=False, float_format="%.6g")
    rows.to_csv(mf.OUT / "F1_holdout_trades.csv.gz", index=False)
    print(pd.Series(out).to_string())


if __name__ == "__main__":
    build() if "data" in sys.argv[1:] else main()
