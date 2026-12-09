"""日線吞沒持倉中遇到反向訊號：F 平倉翻向、H 多空並存、C 只平倉（事先登記 reports/signals/prereg_engulf_1d_opposite_20261209.md）。

python -m research.engulf_1d_opposite        → output/cv_ledgers/engulf_1d_opposite.pkl、/mnt/project-files/signals/engulf_opp_*_20261209.csv
python -m research.engulf_1d_opposite eval   → 只重算門檻（用存好的帳本）

需要 output/pit_trades.csv.gz（python -m research.pit_backtest，實盤維加斯時點帳本，門檻的基準）。

和 research/engulf_1d_tp.py 的 W2（現在實盤出場）同一套成交規則，但改成逐根依序模擬，持倉從「訊號那根收盤」算起
（掛單中也算持倉，和 bot.blocked 一樣），這樣反向訊號那一刻才能平掉舊單或取消舊掛單。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import research.cv_export_old_patterns as cx
import research.threads_strategies as ts
from research.engulf_1d_eval import OUT, RISK, _cfg, _port
from research.experiments import log_experiment, trials
from research.time_cv import CVConfig, FlipRule, evaluate_family
from research.validation_gate import GateConfig, daily_returns, evaluate

TAG = "20261209"
LED = cx.OUT / "engulf_1d_opposite.pkl"
EVENTS = cx.OUT / "engulf_1d_opposite_events.pkl"
REPORT = "signals/report_engulf_1d_opposite_20261209.md"
CONFIGS = ["LIVE", "F", "H", "C"]
NEW = ["F", "H", "C"]
WAIT = 3          # 掛單等 3 根
MAX_BARS = 60
FEE = ts.FEE


def sim_w2(hi, lo, cl, e20, fill: int, d: int, entry: float, stop: float, same: bool, force: int | None = None):
    """W2 出場（1R 平一半＋保本、剩下收盤跌回 EMA20 出、60 根到期）。force = 在那根收盤市價全平（反向訊號）。
    回傳 (r, kind, j)；kind 1 停損 2 保本/TP 後停損 4 EMA 出 5 到期 6 反向訊號平倉 -1 資料尾端未平。"""
    n = len(cl)
    risk = abs(entry - stop)
    if same:                                   # 成交那根就碰到停損
        return (-risk - FEE * entry - FEE * stop) / risk, 1, fill
    if force is not None and force == fill:    # 成交那根收盤就被反向訊號平掉
        c = cl[fill]
        return (d * (c - entry) - FEE * entry - FEE * c) / risk, 6, fill
    tp = entry + d * risk
    be = entry * (1 + d * 2 * FEE)
    rem, res, hit, bars, j = 1.0, 0.0, False, 0, fill + 1
    while j < n:
        a = lo[j] if d > 0 else hi[j]
        if d * (a - stop) <= 0:
            res += rem * (d * (stop - entry) - FEE * entry - FEE * stop) / risk
            return res, (2 if hit else 1), j
        f = hi[j] if d > 0 else lo[j]
        if not hit and d * (f - tp) >= 0:
            res += 0.5 * (d * (tp - entry) - FEE * entry - FEE * tp) / risk
            rem, hit = 0.5, True
            stop = max(stop, be) if d > 0 else min(stop, be)
        bars += 1
        c = cl[j]
        if force is not None and j == force:
            res += rem * (d * (c - entry) - FEE * entry - FEE * c) / risk
            return res, 6, j
        ema_out = hit and d * (c - e20[j]) < 0
        if ema_out or bars >= MAX_BARS:
            res += rem * (d * (c - entry) - FEE * entry - FEE * c) / risk
            return res, (4 if ema_out else 5), j
        j += 1
    return res, -1, n - 1


def _orders(df: pd.DataFrame) -> list[dict]:
    """全部訊號（含沒成交的掛單），照 ts.build_orders 的 half/atr/3 天規則。"""
    o, c, h, l, atr = (df[k].to_numpy() for k in ("open", "close", "high", "low", "atr"))
    out = []
    for i, d in sorted(ts.engulf_signals(df, True)):
        if np.isnan(atr[i]) or i + 1 >= len(df):
            continue
        px = (o[i] + c[i]) / 2
        sp = px - d * 1.5 * atr[i]
        j0 = ts.fill_limit(df, i + 1, i + 1 + WAIT, d, px)
        same = bool(j0 >= 0 and ((h[j0] >= sp) if d < 0 else (l[j0] <= sp)))
        out.append({"i": i, "d": d, "px": px, "stop": sp, "fill": j0, "same": same})
    return out


def _symbol(sym: str, pit) -> tuple[list[dict], list[dict]]:
    df = cx._frame(sym, "1D")
    if df is None:
        return [], []
    times, adv = cx.FRAMES["time"], cx.FRAMES["adv"]
    n = len(df)
    hi, lo, cl, e20 = (df[k].to_numpy(float) for k in ("high", "low", "close", "e20"))
    orders = _orders(df)
    if not orders:
        return [], []
    sig_t = pd.to_datetime(times[np.minimum([x["i"] + 1 for x in orders], n - 1)], utc=True)
    ok = (sig_t >= cx.START) & cx.in_pit(pit, [sym] * len(orders), sig_t)
    natural = {}
    for k, x in enumerate(orders):
        if x["fill"] >= 0:
            natural[k] = sim_w2(hi, lo, cl, e20, x["fill"], x["d"], x["px"], x["stop"], x["same"])
    trades, events = [], []
    for cfg in CONFIGS:
        pos = []      # 每張：k（訂單序號）、end（持倉到哪根之前都算）、r/kind/j 或 None（掛單沒成交）
        done = []
        for k, x in enumerate(orders):
            if not ok[k]:
                continue
            i, d = x["i"], x["d"]
            act = [p for p in pos if orders[p["k"]]["i"] < i < p["end"]]
            same_side = [p for p in act if orders[p["k"]]["d"] == d]
            opp = [p for p in act if orders[p["k"]]["d"] != d]
            if cfg == "LIVE" and opp:
                p = opp[0]
                q = orders[p["k"]]
                filled = q["fill"] >= 0 and q["fill"] <= i
                forced = sim_w2(hi, lo, cl, e20, q["fill"], q["d"], q["px"], q["stop"], q["same"], force=i) if filled else None
                events.append({"symbol": sym, "time": sig_t[k], "old_side": q["d"], "old_filled": filled,
                               "old_r_natural": p["res"][0] if p["res"] else np.nan,
                               "old_r_forced": forced[0] if forced else np.nan,
                               "new_filled": x["fill"] >= 0, "new_r_natural": natural[k][0] if k in natural else np.nan})
            if cfg == "LIVE" and act:
                continue
            if same_side:
                continue
            if opp and cfg in ("F", "C"):
                for p in opp:
                    q = orders[p["k"]]
                    if q["fill"] < 0 or q["fill"] > i:     # 還在掛單：取消
                        p["res"] = None
                    else:
                        p["res"] = sim_w2(hi, lo, cl, e20, q["fill"], q["d"], q["px"], q["stop"], q["same"], force=i)
                    p["end"] = i
                if cfg == "C":
                    continue
            if x["fill"] < 0:
                p = {"k": k, "end": i + WAIT + 1, "res": None}
            else:
                res = natural[k]
                p = {"k": k, "end": res[2] if res[1] != -1 else n, "res": res}
            pos.append(p)
            done.append(p)
        for p in done:
            if p["res"] is None or p["res"][1] == -1:
                continue
            q = orders[p["k"]]
            r, kind, j = p["res"]
            e = min(q["fill"] + 1, n - 1)
            trades.append({"config": cfg, "symbol": sym, "side": q["d"], "time": pd.Timestamp(times[e]),
                           "exit_t": pd.Timestamp(times[min(j, n - 1)]), "r": r, "kind": kind,
                           "risk_pct": abs(q["px"] - q["stop"]) / q["px"], "adv_usdt": adv[e], "interval": "1D"})
    return trades, events


def _job(sym):
    _, pit = cx.pit_index()
    return _symbol(sym, pit)


def export() -> pd.DataFrame:
    mem, _ = cx.pit_index()
    syms = cx.universe_symbols(mem)
    tr, ev = [], []
    with ProcessPoolExecutor(4) as ex:
        for n, (t, e) in enumerate(ex.map(_job, syms, chunksize=8)):
            tr += t
            ev += e
            if n % 50 == 0:
                cx.log(f"opp {n}/{len(syms)}")
    cx.OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ev).to_pickle(EVENTS)
    led = cx.finish(pd.DataFrame(tr))
    led.to_pickle(LED)
    return led


def combo(led, vegas) -> pd.DataFrame:
    rows = []
    hi = max(led["exit_t"].max(), vegas["exit_t"].max()).floor("D")
    for start in ("2020-01-01", "2024-01-01"):
        lo = pd.Timestamp(start, tz="UTC")
        vd = daily_returns(vegas[vegas["time"] >= lo], "r_net", RISK, lo, hi)
        for c in CONFIGS:
            g = _cfg(led, c)
            ed = daily_returns(g[g["time"] >= lo], "r_net", RISK, lo, hi)
            rows.append({"start": start, "book": c, **_port(ed)})
            rows.append({"start": start, "book": f"vegas+{c}", **_port(vd + ed)})
    return pd.DataFrame(rows)


def events_summary() -> None:
    ev = pd.read_pickle(EVENTS)
    ev["year"] = pd.to_datetime(ev["time"], utc=True).dt.year
    print(f"反向訊號遇到持倉：{len(ev)} 次（舊單已成交 {ev['old_filled'].sum()}，新訊號會成交 {ev['new_filled'].sum()}）")
    print(ev.groupby("year").size().to_string())
    f = ev[ev["old_filled"]]
    print(f"舊單（已成交）照原規則平均 R {f['old_r_natural'].mean():+.3f}，在反向訊號收盤平掉平均 R {f['old_r_forced'].mean():+.3f}")
    print(f"被跳過的反向訊號（會成交的）自己平均 R {ev['new_r_natural'].mean():+.3f}（n={ev['new_r_natural'].notna().sum()}）"
          "；以上只扣手續費，沒扣滑價和資金費率")
    ev.drop(columns="year").to_csv(OUT / f"engulf_opp_events_{TAG}.csv", index=False)


def evaluate_all(led: pd.DataFrame) -> None:
    from research.cv_all import external_live
    for c in ("time", "exit_t"):
        led[c] = pd.to_datetime(led[c], utc=True)
    vegas = external_live().copy()
    for c in ("time", "exit_t"):
        vegas[c] = pd.to_datetime(vegas[c], utc=True)
    if trials(count_configs=True) < 1990:
        log_experiment(family="engulf_1d_opposite", hypothesis="日線吞沒持倉中遇反向訊號：F 平倉翻向、H 多空並存、C 只平倉",
                       params={"configs": NEW}, data_source="binance um 1h->1D, PIT top100", period="2020-2026",
                       verdict="info", report=REPORT, notes=f"prereg reports/signals/prereg_engulf_1d_opposite_{TAG}.md; configs=3")
    n_trials = trials(count_configs=True)
    rows, yrows = [], []
    for c in CONFIGS:
        g = _cfg(led, c)
        y = g["time"].dt.year
        res = evaluate(g, baseline=vegas, cfg=GateConfig(n_trials=n_trials, risk=RISK))
        ch = res["checks"]
        row = {"config": c, "trades": len(g), "mean_r": g["r_net"].mean(), "sum_r": g["r_net"].sum(),
               "win": (g["r_net"] > 0).mean(),
               "long_r": g[g["side"] > 0]["r_net"].mean(), "short_r": g[g["side"] < 0]["r_net"].mean(),
               "r_2020_23": g[y < 2024]["r_net"].mean(), "r_2024p": g[y >= 2024]["r_net"].mean(),
               "t_strict": ch["cluster_t"]["value"], "t_required": ch["cluster_t"]["threshold"],
               "dsr": ch["deflated_sharpe"]["value"], "passed": res["passed"]}
        if c != "LIVE":
            fam = evaluate_family(led[led["config"].isin(["LIVE", c])], CVConfig(), FlipRule(), baseline="LIVE")
            vb = fam["vs_baseline"] or {}
            row.update({"wf_years_better": vb.get("wf_years_better_frac"), "cpcv_better": vb.get("cpcv_frac_better"),
                        "flip": fam["flip"]})
            if not any(e.get("hypothesis") == f"validation_gate opp {c}" for e in _logged()):
                log_experiment(family="engulf_1d_opposite", hypothesis=f"validation_gate opp {c}",
                               params={"config": c, "n_trials": n_trials},
                               data_source="binance um 1h->1D, PIT top100", period="2020-2026", trades=len(g),
                               exp_r=round(row["mean_r"], 4), t_stat=round(row["t_strict"], 3),
                               verdict="pass" if res["passed"] else "fail", report=REPORT, notes=f"{res['verdict']}; configs=0")
        rows.append(row)
        for yr, gg in g.groupby(y):
            yrows.append({"config": c, "year": int(yr), "trades": len(gg), "mean_r": gg["r_net"].mean(), "sum_r": gg["r_net"].sum()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"engulf_opp_gate_{TAG}.csv", index=False)
    yd = pd.DataFrame(yrows)
    yd.to_csv(OUT / f"engulf_opp_yearly_{TAG}.csv", index=False)
    cb = combo(led, vegas)
    cb.to_csv(OUT / f"engulf_opp_combo_{TAG}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.round(3).to_string())
        print(yd.pivot(index="config", columns="year", values="mean_r").round(3).to_string())
        print(yd.pivot(index="config", columns="year", values="sum_r").round(1).to_string())
        print(cb.round(3).to_string())
    events_summary()


def _logged() -> list[dict]:
    from pathlib import Path
    p = Path("research/experiments.csv")
    return pd.read_csv(p).to_dict("records") if p.exists() else []


if __name__ == "__main__":
    evaluate_all(pd.read_pickle(LED) if "eval" in sys.argv[1:] else export())
