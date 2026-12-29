"""維加斯多單改良：5 組事先登記設定的回測（2026-12-29，只做研究，不改實盤）。

事先登記：reports/signals/prereg_vegas_long_20261229.md（跑數字前已 commit，規則和 7 條通過標準都不改）。
基準＝research/vegas_live_rules.py 的實盤規則帳本。先照該檔開頭三行指令產生 output/ 的中間檔，再：

python -m research.vegas_long_backtest sim      # X1 要用的多單 1/2/3R 模擬 → output/x1_long.csv.gz
python -m research.vegas_long_backtest run [--log]
報告：reports/signals/report_vegas_long_20261229.md

設定：M1/M2 多單只在當月 CMC 市值排名（月初前一天的快照，事前已知）<= 10/20 時做；
N1/N2 多單要有 >= 6/12 個「24 小時內（含同一根收盤、不含自己）幣池內多單訊號」；X1 多單 1/2/3R 各 1/4。
空單完全照現行。過濾掉的單不佔位子（和前面各研究一樣，過濾後再排帳本）。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from research.pit_backtest import book
from research.vegas_divergence_report import RISK, diff, perf
from research.vegas_extras import boot_z, sharpe

OUT = Path("output")
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
Z_NEED = 2.58  # 5 組 Bonferroni（雙尾 5%）
N_NEW = 5
REPORT = "signals/report_vegas_long_20261229.md"
PLAN_X1 = ((1.0, 2.0, 3.0), (0.25, 0.25, 0.25), 3.0)


# ---------------------------------------------------------------- X1：多單 1/2/3R 的模擬

def _sim(args):
    import research.entry_research as er
    from denny_quant.pit_universe import fetch_symbol
    from denny_quant.signals.strategy import LONG
    from denny_quant.signals.vegas_trend import VegasTrend
    from research.pit_backtest import KLINE
    sym, interval, fee = args
    er.MAX_BARS = 10 ** 9  # 同基準：實盤沒有持倉時間上限
    df = fetch_symbol(sym, KLINE[interval])
    strat = VegasTrend()
    if len(df) < strat.min_bars + 50:
        return None
    p = strat.prepare(df).reset_index(drop=True)
    idx = []
    for i in np.flatnonzero(strat.candidates(p)):
        if i < strat.min_bars or i + 1 >= len(p):
            continue
        hit = strat.check(p, int(i))
        if hit is None or not strat.accept(p, int(i), interval) or hit[0] != LONG:
            continue
        idx.append(int(i))
    if not idx:
        return None
    idx = np.array(idx)
    ds = np.ones(len(idx), int)
    arr = {k: p[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr")}
    t = pd.to_datetime(p["time"], utc=True)
    er.PLANS = {interval: PLAN_X1}
    s = er.simulate(arr, idx, ds, interval, fee, 0.0)
    return pd.DataFrame({"symbol": sym, "interval": interval, "i": idx, "r_x1": s["r"], "hit_x1": s["hit"],
                         "kind_x1": s["kind"], "j_x1": s["j"], "risk_x1": s["risk_pct"],
                         "exit_t_x1": t.iloc[np.minimum(s["j"], len(t) - 1)].to_numpy()})


def sim() -> None:
    from research.vegas_live_rules import load
    tr = load()
    syms = sorted(tr.loc[tr["side"] > 0, "symbol"].unique())
    jobs = [(s, iv, 0.0005) for iv in ("4H", "2H") for s in syms]
    parts = []
    with ProcessPoolExecutor(4) as ex:
        for k, got in enumerate(ex.map(_sim, jobs, chunksize=2)):
            if got is not None:
                parts.append(got)
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)}", file=sys.stderr, flush=True)
    pd.concat(parts, ignore_index=True).to_csv(OUT / "x1_long.csv.gz", index=False)


def with_x1(tr: pd.DataFrame) -> pd.DataFrame:
    """多單換成 1/2/3R 的結果（同一批訊號），重算成本；空單不動。"""
    from denny_quant.costs import apply_costs
    from research.vegas_params import _funding
    x = pd.read_csv(OUT / "x1_long.csv.gz", parse_dates=["exit_t_x1"])
    m = tr.merge(x, on=["symbol", "interval", "i"], how="left")
    lg = (m["side"] > 0).to_numpy()
    assert m.loc[lg, "r_x1"].notna().all(), "有多單沒對到 X1 模擬"
    assert np.allclose(m.loc[lg, "risk_x1"], m.loc[lg, "risk_pct"]), "止損距離不一致"
    out = m.drop(columns=["r_net", "funding_r", "slip_r"], errors="ignore").copy()
    for a, b in (("r", "r_x1"), ("hit", "hit_x1"), ("kind", "kind_x1"), ("j", "j_x1"), ("exit_t", "exit_t_x1")):
        out.loc[lg, a] = m.loc[lg, b].to_numpy()
    out["exit_t"] = pd.to_datetime(out["exit_t"], utc=True)
    return apply_costs(out, funding=_funding(sorted(out["symbol"].unique())))


# ---------------------------------------------------------------- 設定

def peers(tr: pd.DataFrame, ok: np.ndarray) -> np.ndarray:
    """每筆訊號：24 小時內（含同一時間點、不含自己）幣池內的多單訊號數。time＝訊號收盤時間（下一根開盤）。"""
    t = tr.loc[ok & (tr["side"] > 0).to_numpy(), "time"].sort_values().to_numpy("datetime64[ns]")
    now = tr["time"].to_numpy("datetime64[ns]")
    n = np.searchsorted(t, now, side="right") - np.searchsorted(t, now - np.timedelta64(24, "h"), side="left")
    return n - ((tr["side"] > 0).to_numpy() & ok)  # 自己在 ok 內就扣掉


def flags(tr: pd.DataFrame) -> dict[str, np.ndarray]:
    """每組：True＝這張單被擋。只動多單。"""
    from research.filter_compare import flags as f0
    base_ok = ~f0(tr)["adv"]  # 通過成交額門檻的訊號（幣池內）
    lg = (tr["side"] > 0).to_numpy()
    n = peers(tr, base_ok)
    rk = tr["mcap_rank"].to_numpy()
    return {"M1": lg & ~(rk <= 10), "M2": lg & ~(rk <= 20), "N1": lg & ~(n >= 6), "N2": lg & ~(n >= 12)}


def daily_col(b: pd.DataFrame, days: pd.DatetimeIndex, col: str) -> pd.Series:
    d = pd.Series(b[col].to_numpy() * RISK, index=b["exit_t"].dt.floor("D")).groupby(level=0).sum()
    return d.reindex(days, fill_value=0.0)


def judge(tag: str, b0: pd.DataFrame, b1: pd.DataFrame, days, blocked: np.ndarray | None) -> dict:
    from research.vegas_combos import time_cv
    d0, d1 = daily_col(b0, days, "r_net"), daily_col(b1, days, "r_net")
    g0, g1 = daily_col(b0, days, "r_orig"), daily_col(b1, days, "r_orig")
    p0, p1 = perf(d0), perf(d1)
    z = boot_z(d0, d1)
    dd_ = (d1 - d0)
    tday = dd_.mean() / dd_.std() * np.sqrt(len(dd_))
    cv = time_cv(d0, d1)
    yrs = sorted(set(d0.index.year))
    ydiff = {y: float(dd_[dd_.index.year == y].sum()) for y in yrs}
    isd = d0.index < SPLIT
    half = (float(dd_[isd].sum()), float(dd_[~isd].sum()))
    gd = (g1 - g0)
    c = {"1_z": min(z, tday) >= Z_NEED,
         "2_sharpe_dd": p1["sharpe"] > p0["sharpe"] and p1["dd_pct"] >= p0["dd_pct"] - 2.0,
         "3_years": sum(v >= 0 for v in ydiff.values()) >= 5,
         "4_halves": half[0] > 0 and half[1] > 0,
         "5_cpcv": cv["cpcv_frac"] >= 0.8,
         "7_gross": gd.sum() > 0 and sharpe(g1) > sharpe(g0)}
    row = {"cfg": tag, "trades": len(b1), "exp_r": b1["r_net"].mean(), "yr_pct_base": p0["yr_pct"], "yr_pct": p1["yr_pct"],
           "sharpe_base": p0["sharpe"], "sharpe": p1["sharpe"], "dd_base": p0["dd_pct"], "dd": p1["dd_pct"],
           "z_boot": z, "t_daily": tday, "years_ok": sum(v >= 0 for v in ydiff.values()), "year_diff": ydiff,
           "half_is": half[0], "half_oos": half[1], "cpcv": cv["cpcv_frac"], "gross_diff": float(gd.sum())}
    if blocked is not None:
        bl = blocked
        lg0 = (b0["side"] > 0).to_numpy()  # 只在多單內比：被擋的多單 vs 留下的多單
        df_, t_ = diff(b0[lg0], bl[lg0])  # 被擋 − 留下（淨 R，日群聚）
        gl = b0[lg0].assign(r_net=b0.loc[lg0, "r_orig"])
        dg, tg = diff(gl, bl[lg0])
        row.update({"blocked_n": int(bl.sum()), "blocked_r": b0.loc[bl, "r_net"].mean(), "kept_long_r": b0.loc[(b0["side"] > 0) & ~bl, "r_net"].mean(),
                    "blk_diff": df_, "blk_t": t_, "blk_gross_diff": dg})
        c["6_blocked"] = bool(df_ < 0 and t_ <= -2.0)
        c["7_gross"] = bool(c["7_gross"] and dg < 0)
    row["fails"] = ",".join(k for k, v in c.items() if not v)
    row["verdict"] = "pass" if all(c.values()) else "fail"
    return row


def run(log: bool = False):
    from research.experiments import required_t, trials
    from research.vegas_live_rules import live_book, load
    tr = load()
    base = live_book(tr, "r_net")
    days = pd.date_range(base["time"].min().floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    fl = flags(tr)
    from research.filter_compare import flags as f0
    f_live = f0(tr)
    live_keep = ~(f_live["adv"] | f_live["fund"] | f_live["breadth"])
    rows = []
    for tag, blk in fl.items():
        b = book(tr.assign(_m=live_keep & ~blk), "_m").assign(r_orig=lambda x: x["r"])
        b["r"] = b["r_net"]
        b = b.sort_values(["exit_t", "time"]).reset_index(drop=True)
        # 基準帳本裡被擋的多單（以 (symbol,interval,i) 對）
        key = lambda d: list(zip(d["symbol"], d["interval"], d["i"]))
        blk_keys = set(zip(tr.loc[blk, "symbol"], tr.loc[blk, "interval"], tr.loc[blk, "i"]))
        bl = np.array([k in blk_keys for k in key(base)])
        rows.append(judge(tag, base, b, days, bl))
    tx = with_x1(tr)
    bx = live_book(tx, "r_net")
    rows.append(judge("X1", base, bx, days, None))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "vegas_long_summary.csv", index=False)
    n_before = trials(count_configs=True)
    with pd.option_context("display.width", 400, "display.max_columns", 60, "display.max_colwidth", 200):
        print(s.drop(columns=["year_diff"]).round(3).T.to_string())
    for _, r in s.iterrows():
        print(r["cfg"], {k: round(v, 3) for k, v in r["year_diff"].items()}, "→", r["fails"] or "全過")
    print(f"基準 {len(base):,} 筆；trials {n_before}+{N_NEW} → required t {required_t(n_before + N_NEW):.2f}")
    if log:
        from research.experiments import log_experiment
        hyp = {"M1": "多單只做市值前 10", "M2": "多單只做市值前 20", "N1": "多單要 24h 內 >=6 個多單訊號",
               "N2": "多單要 24h 內 >=12 個多單訊號", "X1": "多單止盈 1/2/3R"}
        for _, r in s.iterrows():
            log_experiment(family="vegas_long", hypothesis=hyp[r["cfg"]], params={"cfg": r["cfg"]}, data_source="binance",
                           period="2020-2026", trades=int(r["trades"]), exp_r=round(float(r["exp_r"]), 4),
                           t_stat=round(float(r["z_boot"]), 2), sharpe=round(float(r["sharpe"]), 2), verdict=r["verdict"],
                           report=REPORT, notes=f"configs=1; whole-book vs live; fails={r['fails']}")
    return s, base, tr


if __name__ == "__main__":
    if sys.argv[1] == "sim":
        sim()
    else:
        run("--log" in sys.argv)
