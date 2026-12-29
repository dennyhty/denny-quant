"""跨交易所溢價與 BTC 鏈上指標回測（13 組）：Coinbase 溢價、泡菜溢價、韓國成交占比、MVRV／交易所淨流入／活躍地址。2026-12-29，只做研究。

事先登記：reports/signals/prereg_premium_onchain_20261229.md（規則與過關條件不能看結果再改）。
基準＝現行實盤維加斯 2H+4H（`research.onchain_derivs.load_base`）；判斷函式沿用第一份（`onchain_derivs.eval_filter`），
這份 9 組過濾的 Bonferroni t 門檻是 2.77，全市場訊號另外要求被擋時段 ≥ 8 段。

python -m research.premium_data coinbase|upbit|coinmetrics|fx
python -m research.premium filters      # 9 組過濾 → output/pr_filters.csv
python -m research.premium strategies   # K1×2、K2×2 → output/pr_strategies.csv
python -m research.premium describe     # 純描述
python -m research.premium log          # 寫進實驗帳本
報告：reports/signals/report_premium_onchain_20261229.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import fetch_symbol
from research import onchain_derivs as od
from research import onchain_signals as sg
from research import premium_data as pdt
from research import premium_signals as ps
from research.pit_backtest import book

OUT = Path("output")
FLOW = data_dir("binance_flow")
T_NEED = 2.77
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
MIN_SEG = 8
CM_SRC = {"mv_pct", "mn7", "mn30", "ma"}
N_NEW = 13


# ---------------------------------------------------------------- 資料載入

def bn_spot(coin: str) -> pd.DataFrame | None:
    p = FLOW / f"{coin}USDT_spot_1h.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(p, usecols=["time", "close", "q"])
    d["time"] = pd.to_datetime(d["time"], unit="ms", utc=True)
    return d.drop_duplicates("time").sort_values("time")


def load_cb(coin: str) -> pd.Series | None:
    p = pdt.CB_DIR / f"{coin}.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return ps.hourly(d, listing_days=ps.MIN_LIST_DAYS) if len(d) else None


def load_up(coin: str) -> pd.DataFrame | None:
    p = pdt.UP_DIR / f"{coin}.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    if not len(d):
        return None
    d["time"] = pd.to_datetime(d["time"], utc=True)
    return d


def fx_daily() -> pd.Series:
    d = pd.read_csv(pdt.FX_DIR / "KRWX_1d.csv.gz")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date")["close"]


def coinmetrics(asset: str = "btc") -> pd.DataFrame:
    d = pd.read_csv(pdt.CM_DIR / f"{asset}_1d.csv.gz")
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date").sort_index()


def market_series() -> dict[str, pd.Series]:
    bn = bn_spot("BTC")
    bn_btc = ps.hourly(bn)
    cb_btc, cb_usdt = load_cb("BTC"), load_cb("USDT")
    up = load_up("BTC")
    ms = {}
    cp = ps.cb_premium(cb_btc.reindex(bn_btc.index), bn_btc, cb_usdt.reindex(bn_btc.index))
    ms["pf_m24"], ms["pf_m72"] = ps.avg_n(cp, 24), ps.avg_n(cp, 72)
    fx = ps.daily_fx_hourly(fx_daily(), bn_btc.index)
    kp = ps.kimchi_btc(ps.hourly(up).reindex(bn_btc.index), bn_btc, fx)
    a168 = ps.avg_n(kp, 168)
    ms["kf_m"] = a168 - sg.rolling_quantile_past(a168, 0.90, 8760, 4320)
    ms["kp_btc"], ms["cp_btc"] = kp, cp
    cm = coinmetrics("btc")
    ms["mv_pct"] = ps.rolling_pct_rank(cm["CapMVRVCur"], 1461, 730)
    ms["mn7"], ms["mn30"] = ps.nfb(cm, 7), ps.nfb(cm, 30)
    ms["ma"] = ps.addr_ratio(cm)
    ms["mvrv"] = cm["CapMVRVCur"]
    return ms


def lookup(ms: dict, name: str, times) -> np.ndarray:
    s = ms[name]
    return ps.lookup_cm(s, times) if name in CM_SRC else sg.at_hour(s, times)


def attach(tr: pd.DataFrame, ms: dict) -> pd.DataFrame:
    tr = tr.copy()
    for n in ("pf_m24", "pf_m72", "kf_m", "mv_pct", "mn7", "mn30", "ma", "kp_btc", "cp_btc", "mvrv"):
        tr[n] = lookup(ms, n, tr["time"])
    bn_btc = ps.hourly(bn_spot("BTC"))
    cb_btc = load_cb("BTC").reindex(bn_btc.index)
    tr["pfc"] = np.nan
    from research.universe_buckets import base_coin
    for sym, g in tr.groupby("symbol"):
        coin = base_coin(sym)[-1]
        b, c = bn_spot(coin), load_cb(coin)
        if b is None or c is None or coin in ("BTC",):
            continue
        bx = ps.hourly(b)
        rel = ps.rel_premium(c.reindex(bx.index), bx, cb_btc.reindex(bx.index), bn_btc.reindex(bx.index))
        tr.loc[g.index, "pfc"] = sg.at_hour(ps.avg_n(rel, 24), g["time"])
    return tr


# ---------------------------------------------------------------- 9 組過濾

def _ls(pos_ok, neg_ok):
    return lambda side, v: np.where(side > 0, pos_ok(v), neg_ok(v))


CFGS = {
    "PF_M24": dict(col="pf_m24", kind="market", pop="all", split=SPLIT, seg=True, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "PF_M72": dict(col="pf_m72", kind="market", pop="all", split=SPLIT, seg=True, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "PF_C": dict(col="pfc", kind="coin", pop="all", split=SPLIT, seg=False, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "KF_M": dict(col="kf_m", kind="market", pop="long", split=SPLIT, seg=True, rule=lambda s, v: ~((s > 0) & (v > 0))),
    "MV90": dict(col="mv_pct", kind="market", pop="all", split=SPLIT, seg=True,
                 rule=lambda s, v: ~(((s > 0) & (v >= 0.9)) | ((s < 0) & (v <= 0.1)))),
    "MV80": dict(col="mv_pct", kind="market", pop="all", split=SPLIT, seg=True,
                 rule=lambda s, v: ~(((s > 0) & (v >= 0.8)) | ((s < 0) & (v <= 0.2)))),
    "MN7": dict(col="mn7", kind="market", pop="all", split=SPLIT, seg=True, rule=_ls(lambda v: v < 0, lambda v: v > 0)),
    "MN30": dict(col="mn30", kind="market", pop="all", split=SPLIT, seg=True, rule=_ls(lambda v: v < 0, lambda v: v > 0)),
    "MA": dict(col="ma", kind="market", pop="all", split=SPLIT, seg=True, rule=_ls(lambda v: v > 1, lambda v: v < 1)),
}


def run_filters() -> None:
    OUT.mkdir(exist_ok=True)
    ms = market_series()
    tr = attach(od.load_base(), ms)
    tr["all"] = True
    base = book(tr, "all")
    rng = np.random.default_rng(od.SEED + 1)
    lk = lambda n, t: lookup(ms, n, t)  # noqa: E731
    rows = [od.eval_filter(n, c, tr, base, ms, rng, t_need=T_NEED, lookup=lk, min_segments=MIN_SEG if c["seg"] else 0)
            for n, c in CFGS.items()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pr_filters.csv", index=False)
    tr.drop(columns=["all"]).to_csv(OUT / "pr_signals.csv.gz", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 60):
        print(df.round(3).T.to_string())


def log() -> None:
    """13 組寫進實驗帳本（n_trials 累加）。"""
    from research.experiments import log_experiment
    rep = "signals/report_premium_onchain_20261229.md"
    hyp = {"PF_M24": "維加斯 × Coinbase BTC 溢價 24h 平均", "PF_M72": "維加斯 × Coinbase BTC 溢價 72h 平均",
           "PF_C": "維加斯 × 單幣相對 Coinbase 溢價", "KF_M": "BTC 泡菜溢價高於 365 天 90 百分位不做多",
           "MV90": "BTC MVRV 百分位 ≥90 不做多、≤10 不做空", "MV80": "BTC MVRV 80/20 百分位", "MN7": "BTC 交易所淨流入 7 日",
           "MN30": "BTC 交易所淨流入 30 日", "MA": "BTC 活躍地址 30/365 日比"}
    f = pd.read_csv(OUT / "pr_filters.csv")
    for _, r in f.iterrows():
        log_experiment(family="premium_onchain", hypothesis=hyp[r["cfg"]], params={"cfg": r["cfg"]}, data_source="coinbase/upbit/coinmetrics",
                       period=f"{r['from']}~2026-10", trades=int(r["filt_trades"]), exp_r=round(float(r["filt_exp_r"]), 3),
                       t_stat=round(float(r["t"]), 2), sharpe=round(float(r["filt_sharpe"]), 2), verdict="pass" if r["pass"] else "fail",
                       report=rep, notes="configs=1; t_stat = kept minus blocked R (day-side clusters)")
    s = pd.read_csv(OUT / "pr_strategies.csv", index_col=0)
    hs = {"K1": "相對泡菜溢價（24h 平均）上穿 +3% 放空", "K1_0.02": "相對泡菜溢價上穿 +2% 放空", "K2": "韓國成交占比 z 上穿 3 且幣安 24h 上漲放空",
          "K2_2": "韓國成交占比 z 上穿 2 放空"}
    for k, r in s.iterrows():
        log_experiment(family="premium_onchain", hypothesis=hs[k], params={"cfg": k}, data_source="upbit/binance",
                       period="2020-2026", trades=int(r["trades"]), exp_r=round(float(r["exp_r"]), 3),
                       t_stat=round(float(r["t"]), 2), sharpe=round(float(r["sharpe"]), 2),
                       verdict="pass" if str(r.get("pass")) == "True" else "fail", report=rep,
                       notes="configs=1; " + ("main config decides" if k in ("K1", "K2") else "neighbour (plateau check)"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "filters"
    if cmd == "filters":
        run_filters()
    elif cmd == "log":
        log()
    else:
        from research.premium_strategies import main as m
        m(cmd)
