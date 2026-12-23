"""把單獨沒過關、但和實盤低相關的策略當「配角」加進同一本帳（2026-12-23，只做研究）。

事先登記：reports/signals/prereg_one_book_20261223.md。
需要先跑 python -m research.vegas_extras run（產生 output/vx_trades.csv.gz）。
python -m research.one_book
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from research.vegas_combos import compare, engulf_daily, load
from research.vegas_divergence_report import daily, perf

CACHE = Path("output/one_book")
Z_NEED = 2.50  # 4 組 Bonferroni（雙尾 5%）
WIN, MINP, CAP = 180, 60, 3.0


def cached(name: str, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.pkl"
    if not p.exists():
        p.write_bytes(pickle.dumps(fn()))
    return pickle.loads(p.read_bytes())


def sleeve_b() -> pd.Series:
    import research.candidates_xsec_ext as fx
    from research.candidates_xsec_ext_run import build
    env = build()
    return fx.daily_ret(fx.run_ext(env["panel"], env["pool"], {"signal": "combo", "q": 0.3, "hedge": "index"}))


def sleeve_w5a() -> pd.Series:
    import research.web_strategies as ws
    from research.candidates_common import daily_series, pool_table
    from research.web_strategies_run import finalize2
    return daily_series(finalize2(ws.w5_trades(False)[0], pool_table()))


def sleeve_hold() -> pd.Series:
    from research.web_strategies import daily as bars
    out = [pd.Series(d["c"], index=pd.DatetimeIndex(d["t"])).pct_change() for d in (bars("BTCUSDT"), bars("ETHUSDT"))]
    return pd.concat(out, axis=1).mean(axis=1)


def utc(s: pd.Series) -> pd.Series:
    ix = pd.DatetimeIndex(s.index)
    s = s.copy()
    s.index = (ix.tz_localize("UTC") if ix.tz is None else ix.tz_convert("UTC")).floor("D")
    return s.groupby(level=0).sum()


def weight(ref: pd.Series, x: pd.Series, share: float, fill: float) -> pd.Series:
    """配角倍率：過去 180 天波動 = ref 的 share 倍，延後一天。"""
    v = lambda s: s.rolling(WIN, min_periods=MINP).std()
    return (share * v(ref) / v(x)).replace([np.inf, -np.inf], np.nan).clip(upper=CAP).shift(1).fillna(fill)


def main() -> None:
    from research.pit_backtest import book
    base_tr = book(load(), "all")
    days = pd.date_range(base_tr["time"].min().floor("D"), base_tr["exit_t"].max().floor("D"), freq="D", tz="UTC")
    v0, eg = daily(base_tr, days), engulf_daily()
    raw = {"B": utc(cached("b", sleeve_b)), "W5a": utc(cached("w5a", sleeve_w5a)), "HOLD": utc(cached("hold", sleeve_hold))}
    end = min(eg.index[-1], days[-1], *(s.index[-1] for s in raw.values()))
    dp = days[(days >= eg.index[0]) & (days <= end)]
    v, e = v0.reindex(dp).fillna(0.0), eg.reindex(dp).fillna(0.0)
    base = v + e
    s = {k: x.reindex(dp).fillna(0.0) for k, x in raw.items()}
    w = {k: weight(base, x, 0.5, 0.0) for k, x in s.items()}
    c = {k: w[k] * s[k] for k in s}
    books = {"S1": base + c["B"], "S2": base + c["W5a"], "S3": base + c["B"] + c["W5a"],
             "S4": v + weight(v, e, 1.0, 1.0) * e,
             "參考 持有BTC+ETH": base + c["HOLD"], "參考 B+持有": base + c["B"] + c["HOLD"]}
    rows = []
    for k, d in books.items():
        d = d * base.std() / d.std()  # 同波動比較，夏普不受影響
        r = compare(k, base, d)
        ok = (r["sharpe_is"] > r["sharpe_is_base"] and r["sharpe_oos"] > r["sharpe_oos_base"] and r["dd"] >= r["dd_base"]
              and r["z"] >= Z_NEED and eval(r["years_better"]) >= 0.6 and r["cpcv_better"] >= 0.8)
        rows.append({**r, "verdict": "pass" if ok else "fail"})
    out = pd.DataFrame(rows).drop(columns=["fails"])
    out.to_csv("reports/signals/one_book_20261223.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 120):
        print(out.round(2).to_string())
        print(pd.DataFrame({"base": base, "vegas": v, "engulf": e, **s}).corr().round(2))
        print({k: round(float(x.mean()), 2) for k, x in w.items()}, dp[0], dp[-1])
    print(json.dumps({k: perf(x) for k, x in {"base": base, **s}.items()}, default=float))


if __name__ == "__main__":
    main()
