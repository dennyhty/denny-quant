"""日線吞沒分段止盈 3 組（事先登記 reports/signals/prereg_engulf_1d_tp_20261206.md）。

python -m research.engulf_1d_tp   → output/cv_ledgers/engulf_1d_tp.pkl、/mnt/project-files/signals/engulf_tp_*_20261206.csv

需要 output/pit_trades.csv.gz（python -m research.pit_backtest，實盤維加斯時點帳本）。
帳本做法照 research/engulf_1d_stops.py（實盤規則、時點前 100、不設成交額門檻、同幣同時一張）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import research.cv_export_old_patterns as cx
import research.threads_strategies as ts
from research.engulf_1d_eval import OUT, RISK, _cfg, _port
from research.experiments import log_experiment, trials
from research.time_cv import CVConfig, FlipRule, evaluate_family
from research.validation_gate import GateConfig, daily_returns, evaluate

TAG = "20261206"
LED = cx.OUT / "engulf_1d_tp.pkl"
REPORT = "signals/report_engulf_1d_tp_20261206.md"
# 名稱: (TP 的 R 倍數, 平倉比例, 追蹤幾倍 ATR)；保護止損 protect=0：TP1 後保本、TP2 後移到 TP1；追蹤在全部 TP 碰到後才開始
EXITS = {
    "LIVE": ((1.0,), (1.0,), 0.0),
    "L4": ((1.0, 2.0), (0.5, 0.5), 0.0),
    "M1": ((1.0, 2.0, 3.0), (1 / 3, 1 / 3, 1 / 3), 0.0),
    "M2": ((1.0, 3.0, 5.0), (0.25, 0.25, 0.25), 3.0),
    "M3": ((1.0,), (0.5,), 3.0),
}
NEW = ["M1", "M2", "M3"]


def export() -> pd.DataFrame:
    ts.EXITS = EXITS
    ts.MAX_BARS["1D"] = 60
    mem, pit = cx.pit_index()
    parts = []
    for n, sym in enumerate(cx.universe_symbols(mem)):
        df = cx._frame(sym, "1D")
        if df is None:
            continue
        r = ts.run(df, ts.build_orders(df, ts.engulf_signals(df, True), "half", "atr", 3), "1D")
        if r.empty:
            continue
        r = r.copy()
        r["entry_bar"], r["busy_i"] = r["start"], r["start"] - 1
        parts.append(cx._ledger_from_orders(r, sym, "1D", list(EXITS), lambda tt, ex: ex, True))
        if n % 50 == 0:
            cx.log(f"tp {n}")
    tr = pd.concat(parts, ignore_index=True)
    tr = tr[(tr["time"] >= cx.START) & cx.in_pit(pit, tr["symbol"], tr["time"])]
    tr = cx.one_at_a_time(tr, ["config", "symbol"])
    led = cx.finish(tr)
    led.to_pickle(LED)
    return led


def combo(led, vegas) -> pd.DataFrame:
    rows = []
    hi = max(led["exit_t"].max(), vegas["exit_t"].max()).floor("D")
    for start in ("2020-01-01", "2024-01-01"):
        lo = pd.Timestamp(start, tz="UTC")
        vd = daily_returns(vegas[vegas["time"] >= lo], "r_net", RISK, lo, hi)
        for c in EXITS:
            g = _cfg(led, c)
            ed = daily_returns(g[g["time"] >= lo], "r_net", RISK, lo, hi)
            rows.append({"start": start, "book": c, **_port(ed)})
            rows.append({"start": start, "book": f"vegas+{c}", **_port(vd + ed)})
    return pd.DataFrame(rows)


def evaluate_all(led: pd.DataFrame) -> None:
    from research.cv_all import external_live
    for c in ("time", "exit_t"):
        led[c] = pd.to_datetime(led[c], utc=True)
    vegas = external_live().copy()
    for c in ("time", "exit_t"):
        vegas[c] = pd.to_datetime(vegas[c], utc=True)
    if trials(count_configs=True) < 1985:
        log_experiment(family="engulf_1d_tp", hypothesis="日線吞沒分段止盈 M1 1/2/3R、M2 1/3/5R+追蹤、M3 半 1R+追蹤",
                       params={"configs": NEW}, data_source="binance um 1h->1D, PIT top100", period="2020-2026",
                       verdict="info", report=REPORT, notes=f"prereg reports/signals/prereg_engulf_1d_tp_{TAG}.md; configs=3")
    n_trials = trials(count_configs=True)
    rows, yrows = [], []
    for c in EXITS:
        g = _cfg(led, c)
        y = g["time"].dt.year
        res = evaluate(g, baseline=vegas, cfg=GateConfig(n_trials=n_trials, risk=RISK))
        ch = res["checks"]
        row = {"config": c, "trades": len(g), "mean_r": g["r_net"].mean(), "win": (g["r_net"] > 0).mean(),
               "long_r": g[g["side"] > 0]["r_net"].mean(), "short_r": g[g["side"] < 0]["r_net"].mean(),
               "r_2020_23": g[y < 2024]["r_net"].mean(), "r_2024p": g[y >= 2024]["r_net"].mean(),
               "t_strict": ch["cluster_t"]["value"], "t_required": ch["cluster_t"]["threshold"],
               "dsr": ch["deflated_sharpe"]["value"], "passed": res["passed"]}
        if c != "LIVE":
            fam = evaluate_family(led[led["config"].isin(["LIVE", c])], CVConfig(), FlipRule(), baseline="LIVE")
            vb = fam["vs_baseline"] or {}
            row.update({"wf_years_better": vb.get("wf_years_better_frac"), "cpcv_better": vb.get("cpcv_frac_better"),
                        "flip": fam["flip"]})
        if c in NEW:
            log_experiment(family="engulf_1d_tp", hypothesis=f"validation_gate {c}", params={"config": c, "n_trials": n_trials},
                           data_source="binance um 1h->1D, PIT top100", period="2020-2026", trades=len(g),
                           exp_r=round(row["mean_r"], 4), t_stat=round(row["t_strict"], 3),
                           verdict="pass" if res["passed"] else "fail", report=REPORT, notes=f"{res['verdict']}; configs=0")
        rows.append(row)
        for yr, gg in g.groupby(y):
            yrows.append({"config": c, "year": int(yr), "trades": len(gg), "mean_r": gg["r_net"].mean(),
                          "win": (gg["r_net"] > 0).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"engulf_tp_gate_{TAG}.csv", index=False)
    yr = pd.DataFrame(yrows).pivot(index="config", columns="year", values="mean_r")
    yr.to_csv(OUT / f"engulf_tp_yearly_{TAG}.csv")
    cb = combo(led, vegas)
    cb.to_csv(OUT / f"engulf_tp_combo_{TAG}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.round(3).to_string())
        print(yr.round(3).to_string())
        print(cb.round(3).to_string())


if __name__ == "__main__":
    import sys
    evaluate_all(pd.read_pickle(LED) if "eval" in sys.argv[1:] else export())
