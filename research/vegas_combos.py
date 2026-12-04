"""最近四個想法和舊策略的組合（2026-12-04，只做研究）。

事先登記：reports/signals/prereg_combos_20261204.md（跑數字前 commit）。
需要 output/vx_trades.csv.gz（python -m research.vegas_extras run）和 web/perf/engulf_backtest.json。

python -m research.vegas_combos [--log]
報告：reports/signals/report_combos_20261204.md
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.vegas_divergence_report import RISK, daily, perf
from research.vegas_extras import (M_START, OUT, SPLIT, _btc_w, add_metrics, attach_daily, boot_z, filter_flags,
                                   sharpe)

Z_NEED = 2.58  # 5 組 Bonferroni（雙尾 5%）
N_NEW = 5
REPORT = "signals/report_combos_20261204.md"
ENGULF = Path("web/perf/engulf_backtest.json")


def load() -> pd.DataFrame:
    tr = pd.read_csv(OUT / "vx_trades.csv.gz", parse_dates=["time", "exit_t", "exit_t246", "t_back6", "t_back12"])
    live = ~((tr["side"] < 0) & ((tr["fund_last"] < 0) | (tr["B"] >= 0.30)))
    tr = add_metrics(tr[live].reset_index(drop=True))
    tr["w_btc"] = attach_daily(tr["time"], _btc_w(), "w")
    tr["all"] = True
    return tr


def engulf_daily() -> pd.Series:
    """網站日線吞沒回測（每筆 0.25%）的累積單利 → 每日報酬，換算成每筆 RISK。"""
    d = json.loads(ENGULF.read_text())
    s = pd.Series(d["books"]["1D"]["curve"]["simple_pct"], index=pd.to_datetime(d["dates"], utc=True), dtype=float)
    return (s.diff().fillna(s.iloc[0]) / 100 * RISK / d["risk"]).astype(float)


def dd(d: pd.Series) -> float:
    eq = (1 + d).cumprod()
    return float((eq / eq.cummax() - 1).min() * 100)


def time_cv(d0: pd.Series, d1: pd.Series, n_blocks: int = 10) -> dict:
    """逐年夏普贏基準的比例；10 段任取 2 段當測試（45 種）夏普贏基準的比例。"""
    yrs = sorted(set(d0.index.year))
    wins = [sharpe(d1[d1.index.year == y]) > sharpe(d0[d0.index.year == y]) for y in yrs]
    blk = np.array_split(np.arange(len(d0)), n_blocks)
    better = []
    for a, b in itertools.combinations(range(n_blocks), 2):
        ix = np.concatenate([blk[a], blk[b]])
        better.append(sharpe(d1.iloc[ix]) > sharpe(d0.iloc[ix]))
    return {"years_better": f"{sum(wins)}/{len(yrs)}", "years_frac": float(np.mean(wins)), "cpcv_frac": float(np.mean(better)),
            "year_detail": {y: round(sharpe(d1[d1.index.year == y]) - sharpe(d0[d0.index.year == y]), 2) for y in yrs}}


def compare(tag: str, d0: pd.Series, d1: pd.Series) -> dict:
    isd = d0.index < SPLIT
    s_is0, s_is1, s_o0, s_o1 = sharpe(d0[isd]), sharpe(d1[isd]), sharpe(d0[~isd]), sharpe(d1[~isd])
    z = boot_z(d0, d1)
    cv = time_cv(d0, d1)
    p0, p1 = perf(d0), perf(d1)
    checks = {"sharpe_is": s_is1 > s_is0, "sharpe_oos": s_o1 > s_o0, "dd": p1["dd_pct"] >= p0["dd_pct"], "boot_z": z >= Z_NEED,
              "cv_years": cv["years_frac"] >= 0.6, "cv_cpcv": cv["cpcv_frac"] >= 0.8}
    return {"cfg": tag, "start": d0.index[0].date(), "yr_pct_base": p0["yr_pct"], "yr_pct": p1["yr_pct"],
            "sharpe_base": p0["sharpe"], "sharpe": p1["sharpe"], "dd_base": p0["dd_pct"], "dd": p1["dd_pct"],
            "sharpe_is_base": s_is0, "sharpe_is": s_is1, "sharpe_oos_base": s_o0, "sharpe_oos": s_o1, "z": z,
            "years_better": cv["years_better"], "cpcv_better": cv["cpcv_frac"], "year_diff": cv["year_detail"],
            "fails": ",".join(k for k, v in checks.items() if not v), "verdict": "pass" if all(checks.values()) else "fail"}


def run():
    from research.experiments import required_t, trials
    from research.pit_backtest import book
    from research.validation_gate import GateConfig, evaluate
    tr = load()
    tr246 = tr.assign(r_net=tr["r_net246"], exit_t=tr["exit_t246"], r=tr["r246"], kind=tr["kind246"], j=tr["j246"])
    keep_ls = (~filter_flags(tr)["LS_R50"][0]).to_numpy()
    base = book(tr, "all")
    b246 = book(tr246, "all")
    bls = book(tr.assign(_m=keep_ls), "_m")
    b246ls = book(tr246.assign(_m=keep_ls), "_m")
    days = pd.date_range(base["time"].min().floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    dm = days[days >= M_START]
    d0, d246 = daily(base, days), daily(b246, days)
    eg = engulf_daily()
    dp = days[(days >= eg.index[0]) & (days <= eg.index[-1])]
    dpm = dp[dp >= M_START]
    e = eg.reindex(dp, fill_value=0.0)
    rows = [
        compare("K1", d0, daily(b246, days, b246["w_btc"].fillna(1.0).to_numpy())),
        compare("K2", d0, daily(b246, days, b246["w_coin"].fillna(1.0).to_numpy())),
        compare("K3", daily(base, dm), daily(b246ls, dm)),
        compare("P2", d0.reindex(dp) + e, d246.reindex(dp) + e),
        compare("P3", daily(base, dpm) + e.reindex(dpm), daily(bls, dpm) + e.reindex(dpm)),
    ]
    # 參考：單獨的四個想法（PR #91）和「維加斯＋吞沒」的分散效果
    ref = [compare("TP246 單獨", d0, d246), compare("LS_R50 單獨（2022 起）", daily(base, dm), daily(bls, dm)),
           compare("實盤維加斯 → ＋吞沒", d0.reindex(dp), d0.reindex(dp) + e)]
    corr = float(np.corrcoef(d0.reindex(dp), e)[0, 1])
    scale = perf(d0)["dd_pct"] / perf(d246)["dd_pct"]
    d246s = d246 * scale
    info = {"corr_vegas_engulf": corr, "tp246_dd_matched": {"risk_pct": RISK * scale * 100, **perf(d246s)},
            "base_trades": len(base), "tp246_trades": len(b246), "ls_trades": len(bls), "tp246ls_trades": len(b246ls)}
    n_before = trials(count_configs=True)
    gcfg = GateConfig(n_trials=n_before + N_NEW)
    gates = []
    for tag, b, w in (("K1", b246, b246["w_btc"]), ("K2", b246, b246["w_coin"]), ("K3", b246ls, None)):
        led = b.assign(r_net=b["r_net"] * (1.0 if w is None else w.fillna(1.0)))
        res = evaluate(led, baseline=base, cfg=gcfg, rcol="r_net")
        gates.append({"cfg": tag, "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})
    s, r, g = pd.DataFrame(rows), pd.DataFrame(ref), pd.DataFrame(gates)
    s.to_csv(OUT / "combo_summary.csv", index=False)
    with pd.option_context("display.width", 400, "display.max_columns", 40, "display.max_colwidth", 200):
        print(s.round(3).to_string())
        print(r.round(3).to_string())
        print(g.to_string())
    print(json.dumps(info, default=float, indent=1))
    print(f"trials {n_before}+{N_NEW} → required t {required_t(n_before + N_NEW):.2f}")
    return s


HYP = {"K1": "TP 2/4/6R + BTC 30 日波動縮倉", "K2": "TP 2/4/6R + 該幣 30 日波動縮倉", "K3": "TP 2/4/6R + 多空比反向過濾 LS_R50",
       "P2": "TP246 維加斯 + 日線吞沒 組合", "P3": "LS_R50 維加斯 + 日線吞沒 組合"}


def log(s: pd.DataFrame) -> None:
    from research.experiments import log_experiment
    for _, r in s.iterrows():
        log_experiment(family="vegas_combos", hypothesis=HYP[r["cfg"]], params={"cfg": r["cfg"]}, data_source="binance",
                       period=f"{r['start']}-2026", trades=0, exp_r=float("nan"), t_stat=round(float(r["z"]), 2),
                       sharpe=round(float(r["sharpe"]), 2), verdict=r["verdict"], report=REPORT,
                       notes=f"configs=1; daily-return combo vs live; fails={r['fails']}")


def main() -> None:
    s = run()
    if "--log" in sys.argv:
        log(s)


if __name__ == "__main__":
    main()
