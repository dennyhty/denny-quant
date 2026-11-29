"""網路新策略 5 個家族共 10 組（事先登記 reports/signals/prereg_web_strategies_20261129.md）：跑全部、關卡、時間序列 CV。

python -m research.web_strategies_run [--log] [--draws 20] [--workers 4] [--refresh]

W1a/W1b 配對（4H，L=180/360）、W2a/W2b BTC 領先山寨落後（1H，H=2/6）、W3a/W3b 週一區間（突破／假突破收回）、
W4a/W4b 日曆（週一、月初，BTC+ETH 多單）、W5a/W5b 趨勢集成（BTC+ETH，只做多／多空）。10 組全部登記、不調參，
每一組都跑關卡（research/validation_gate.py，基準 = 實盤維加斯時點帳本 output/pit_trades.csv.gz，試驗數 = 帳本既有 + 10）
和時間序列 CV（research/time_cv.py，每個家族 2 組、PR #81 翻案規則）。規格模糊處的選擇見 research/web_strategies.py 開頭。
CV 的最少筆數：家族每組平均筆數 < 600 時用 min_train_trades=30、min_test_trades=8（和週組合家族同，否則 W4/W5 不會被選到）。
輸出：reports/signals/web_strats_{grid,yearly,gate,cv}_20261129.csv（並複製到 /mnt/project-files/signals/）、
output/web_strats_summary.json。
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import research.web_strategies as ws
from grid_trading.costs import apply_costs
from grid_trading.pit_universe import membership
from research.candidates_common import (START, compare_with, daily_series, in_pool, one_at_a_time, pool_table, split,
                                        stats, vegas_book)
from research.experiments import log_experiment, read_ledger
from research.time_cv import CVConfig, FlipRule, evaluate_family, summary_row
from research.validation_gate import GateConfig, cluster_t_values, evaluate

TAG = "20261129"
FAMILY = "web_strats_20261129"
REPORT = f"signals/report_web_strategies_{TAG}.md"
DATA_SOURCE = "binance um 1h/4h, PIT top100 by prior-month volume (W1: top20), ADV30 >= 30M"
OUT_REPO = Path("reports/signals")
OUT_SHARED = Path("/mnt/project-files/signals")
CACHE = Path("output/web_cache")
FAMS = {"W1": ("W1a", "W1b"), "W2": ("W2a", "W2b"), "W3": ("W3a", "W3b"), "W4": ("W4a", "W4b"), "W5": ("W5a", "W5b")}
ALL = [c for v in FAMS.values() for c in v]
COMBO_RISK = 0.003


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def cached(name: str, fn, refresh: bool):
    p = CACHE / f"{name}.pkl"
    if p.exists() and not refresh:
        with p.open("rb") as f:
            return pickle.load(f)
    t0 = time.time()
    out = fn()
    CACHE.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(out, f)
    _log(f"{name}: {time.time() - t0:.0f}s")
    return out


def finalize2(tr: pd.DataFrame, mem: pd.DataFrame, one: bool = False) -> pd.DataFrame:
    """2020 起、時點幣池（進場月）、30 日均成交額 >= 3,000 萬 → 可選每幣一張 → 滑價與資金費率。"""
    if tr is None or tr.empty:
        return pd.DataFrame()
    tr = tr.copy()
    tr["time"] = pd.to_datetime(tr["time"], utc=True)
    tr["exit_t"] = pd.to_datetime(tr["exit_t"], utc=True)
    tr = tr[(tr["time"] >= START) & in_pool(tr, mem) & (tr["adv_usdt"] >= ws.ADV_MIN)]
    if one:
        key = [c for c in ("symbol_draw",) if c in tr.columns]
        if key:
            tr = pd.concat([one_at_a_time(g) for _, g in tr.groupby(key[0])], ignore_index=True)
        else:
            tr = one_at_a_time(tr)
    return apply_costs(tr).sort_values("time").reset_index(drop=True)


# ---------------------------------------------------------------- 各家族

def run_w1(mem: pd.DataFrame, workers: int, draws: int) -> dict:
    m20 = membership(n=20)
    m20["month"] = m20["month"].astype(str)
    months: dict[tuple, set] = {}
    for m, g in m20.groupby("month"):
        for a, b in itertools.combinations(sorted(g["symbol"]), 2):
            months.setdefault((a, b), set()).add(m)
    jobs = [(a, b, ms, (180, 360), draws, k) for k, ((a, b), ms) in enumerate(sorted(months.items()))]
    _log(f"W1：{len(jobs)} 個不同的配對")
    parts = {180: ([], []), 360: ([], [])}
    with ProcessPoolExecutor(workers) as ex:
        for k, res in enumerate(ex.map(ws.w1_pair, jobs, chunksize=4)):
            if res:
                for L, tr, rn in res:
                    if tr is not None:
                        parts[L][0].append(tr)
                    if rn is not None:
                        parts[L][1].append(rn)
            if k % 100 == 0:
                _log(f"  W1 {k}/{len(jobs)}")
    out = {}
    for name, L in (("W1a", 180), ("W1b", 360)):
        tr = pd.concat(parts[L][0], ignore_index=True)
        rn = pd.concat(parts[L][1], ignore_index=True)
        out[name] = (tr[tr["time"] >= START].sort_values("time").reset_index(drop=True),
                     rn[rn["time"] >= START].reset_index(drop=True))
    return out


def run_w2(mem: pd.DataFrame, workers: int, draws: int) -> dict:
    pool = set(zip(mem["symbol"], mem["month"]))
    ev = ws.w2_events()
    _log(f"W2：BTC 大動小時 {len(ev['pos'])} 個")
    jobs = [(s, ev["index"], ev["ret"], ev["pos"], ev["dir"], pool) for s in sorted(set(mem["symbol"]))]
    parts = []
    with ProcessPoolExecutor(workers) as ex:
        for k, res in enumerate(ex.map(ws.w2_symbol, jobs, chunksize=4)):
            if res is not None:
                parts.append(res)
            if k % 100 == 0:
                _log(f"  W2 {k}/{len(jobs)}")
    raw = pd.concat(parts, ignore_index=True)
    out = {}
    for name in ("W2a", "W2b"):
        real = finalize2(ws.w2_select(raw, name), mem, one=True)
        rn = []
        for k in range(draws):
            rn.append(finalize2(ws.w2_select(raw, name, np.random.default_rng(200 + k)), mem, one=True).assign(symbol_draw=k))
        out[name] = (real, pd.concat(rn, ignore_index=True))
    return out


def run_w3(mem: pd.DataFrame, workers: int, draws: int) -> dict:
    pool = set(zip(mem["symbol"], mem["month"]))
    jobs = [(s, pool, 31, draws) for s in sorted(set(mem["symbol"]))]
    parts = {k: [] for k in ("W3a", "W3b", "W3a_rnd", "W3b_rnd")}
    with ProcessPoolExecutor(workers) as ex:
        for k, res in enumerate(ex.map(ws.w3_symbol, jobs, chunksize=4)):
            if res:
                for key, df in res.items():
                    if df is not None:
                        parts[key].append(df)
            if k % 100 == 0:
                _log(f"  W3 {k}/{len(jobs)}")
    out = {}
    rnd_a = finalize2(pd.concat(parts["W3a_rnd"], ignore_index=True), mem)
    for name in ("W3a", "W3b"):
        # 兩組的隨機基準構造相同（週一區間一半的距離、1R 對稱出場），用各自那一份
        rn = rnd_a if name == "W3a" else finalize2(pd.concat(parts["W3b_rnd"], ignore_index=True), mem)
        out[name] = (finalize2(pd.concat(parts[name], ignore_index=True), mem), rn)
    return out


def run_w4(mem: pd.DataFrame, draws: int) -> dict:
    out = {}
    for name in ("W4a", "W4b"):
        real = finalize2(ws.w4_trades(name), mem)
        rn = finalize2(ws.w4_trades(name, np.random.default_rng(400), draws), mem)
        out[name] = (real, rn)
    return out


def run_w5(mem: pd.DataFrame, draws: int) -> tuple[dict, dict]:
    out, vt = {}, {}
    for name, cfg in ws.W5_CFG.items():
        real_raw, legs = ws.w5_trades(cfg["short"])
        rn = ws.w5_trades(cfg["short"], np.random.default_rng(500), draws, real=real_raw)
        out[name] = (finalize2(real_raw, mem), finalize2(rn, mem))
        vt[name] = ws.w5_voltarget(legs)
    return out, vt


# ---------------------------------------------------------------- 統計

def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else float("nan")


def base_trials(exclude: str) -> int:
    import re
    total = 0
    for r in read_ledger():
        if r["family"] == exclude:
            continue
        m = re.search(r"configs=(\d+)", r.get("notes") or "")
        total += int(m.group(1)) if m else 1
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="store_true", help="寫進 research/experiments.csv（只跑一次）")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refresh", action="store_true", help="忽略 output/web_cache 的中間結果")
    ap.add_argument("--only", default="", help="只跑某些家族（W1..W5，逗號分隔），除錯用")
    a = ap.parse_args()
    T0 = time.time()
    only = set(a.only.split(",")) if a.only else set(FAMS)
    if a.log and any(r["family"] == FAMILY for r in read_ledger()):
        raise SystemExit(f"帳本已經有 {FAMILY}，不重複寫入")
    n_trials = base_trials(FAMILY) + len(ALL)
    _log(f"試驗數 = {n_trials}（帳本既有 {n_trials - len(ALL)} + 這次 {len(ALL)}）")
    mem = pool_table()
    base = vegas_book()
    base_day = daily_series(base)

    books: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    vt: dict = {}
    if "W1" in only:
        books.update(cached("w1", lambda: run_w1(mem, a.workers, min(a.draws, 10)), a.refresh))
    if "W2" in only:
        books.update(cached("w2", lambda: run_w2(mem, a.workers, a.draws), a.refresh))
    if "W3" in only:
        books.update(cached("w3", lambda: run_w3(mem, a.workers, min(a.draws, 10)), a.refresh))
    if "W4" in only:
        books.update(cached("w4", lambda: run_w4(mem, a.draws), a.refresh))
    if "W5" in only:
        b5, vt = cached("w5", lambda: run_w5(mem, a.draws), a.refresh)
        books.update(b5)
    for k, (tr, rn) in books.items():
        _log(f"{k}: {len(tr)} 筆，隨機基準 {len(rn)} 筆")

    # W1 不經 finalize2：成本已在配對裡算好，但仍套 2020 起、一對一張已在 w1_pair；排除缺資金費率資料的交易不處理，只記錄
    grid, yearly, gate_rows, cv_rows, combo_rows, summary = [], [], [], [], [], {"n_trials": n_trials, "configs": {}}
    gates = {}
    for name in [c for c in ALL if c in books]:
        tr, rn = books[name]
        nbr = [books[o][0] for o in FAMS[name[:2]] if o != name and o in books]
        res = evaluate(tr, baseline=base, random_baseline=rn, cfg=GateConfig(n_trials=n_trials), rcol="r_net",
                       neighbors=nbr)
        gates[name] = res
        ins, oos = split(tr)
        st = stats(tr)
        cand_day = daily_series(tr)
        cmp_ = compare_with(base_day, cand_day)
        cmp_oos = compare_with(base_day[base_day.index >= ws.pd.Timestamp("2024-01-01", tz="UTC")],
                               cand_day[cand_day.index >= ws.pd.Timestamp("2024-01-01", tz="UTC")])
        tvals = cluster_t_values(tr, "r_net")
        t_strict = min(v for v in tvals.values() if np.isfinite(v)) if any(np.isfinite(v) for v in tvals.values()) else float("nan")
        row = {"config": name, "family": name[:2], "trades": len(tr), "win_rate": st["win_rate"], "mean_r": st["exp_r"],
               "median_r": float(tr["r_net"].median()),
               "winsor_mean_r": float(tr["r_net"].clip(tr["r_net"].quantile(0.01), tr["r_net"].quantile(0.99)).mean()),
               "mean_net_ret_pct": float((tr["r_net"] * tr["D"]).mean() * 100) if "D" in tr.columns else float("nan"),
               "is_trades": len(ins), "is_mean_r": float(ins["r_net"].mean()), "oos_trades": len(oos),
               "oos_mean_r": float(oos["r_net"].mean()) if len(oos) else float("nan"),
               "oos_win_rate": float((oos["r_net"] > 0).mean()) if len(oos) else float("nan"),
               "t_strict": t_strict, **{f"t_{k}": v for k, v in tvals.items()},
               "dsr": res["checks"]["deflated_sharpe"]["value"], "sharpe_annual": res["info"].get("sharpe_annual"),
               "long_n": st["long_n"], "long_r": st["long_r"], "short_n": st["short_n"], "short_r": st["short_r"],
               "rnd_trades": len(rn), "rnd_mean_r": float(rn["r_net"].mean()) if len(rn) else float("nan"),
               "beats_random_z": res["checks"]["beats_random"]["value"],
               "corr_vegas_daily": cmp_["corr_daily"], "corr_vegas_weekly": cmp_["corr_weekly"],
               "corr_vegas_oos": cmp_oos["corr_daily"], "hold_days": st["hold_days"],
               "gate_verdict": res["verdict"].split(" ")[0], "gate_passed": res["passed"],
               "gate_failed": ",".join(res["failed"]), "gate_skipped": ",".join(res["skipped"]),
               "mean_slip_r": float(tr["slip_r"].mean()), "mean_funding_r": float(tr["funding_r"].mean()),
               "funding_missing_frac": float(tr["funding_missing"].mean()) if "funding_missing" in tr else float("nan")}
        if name in vt or name[:2] == "W5":
            v = vt.get(name, {})
            row.update({"vt_ann_ret": v.get("vol_target", {}).get("ann_ret"), "vt_sharpe": v.get("vol_target", {}).get("sharpe"),
                        "vt_max_dd": v.get("vol_target", {}).get("max_dd"), "vt_mean_leverage": v.get("mean_lev"),
                        "unscaled_ann_ret": v.get("unscaled", {}).get("ann_ret"),
                        "unscaled_sharpe": v.get("unscaled", {}).get("sharpe"),
                        "unscaled_max_dd": v.get("unscaled", {}).get("max_dd")})
            summary.setdefault("w5_voltarget", {})[name] = v
        grid.append(row)
        for y in range(2020, 2027):
            g = tr[tr["time"].dt.year == y]
            yearly.append({"config": name, "year": y, "trades": len(g), "mean_r": float(g["r_net"].mean()) if len(g) else float("nan"),
                           "win_rate": float((g["r_net"] > 0).mean()) if len(g) else float("nan"),
                           "sum_r": float(g["r_net"].sum())})
        for c, v in res["checks"].items():
            gate_rows.append({"config": name, "check": c, "label": v["label"], "status": v["status"],
                              "value": json.dumps(v["value"], default=float, ensure_ascii=False),
                              "threshold": v["threshold"], "detail": v["detail"]})
        # 組合：OOS > 0 且相關 < 0.5 才做（各 0.3% 風險）
        if row["oos_mean_r"] > 0 and cmp_["corr_daily"] < 0.5:
            vb, cb = daily_series(base, risk=COMBO_RISK), daily_series(tr, risk=COMBO_RISK)
            cb = cb.reindex(vb.index, fill_value=0.0)
            for lab, lo in (("2020+", "2020-01-01"), ("2024+", "2024-01-01")):
                m = vb.index >= pd.Timestamp(lo, tz="UTC")
                combo_rows.append({"config": name, "period": lab, "sharpe_vegas": sharpe(vb[m]), "sharpe_cand": sharpe(cb[m]),
                                   "sharpe_combined": sharpe((vb + cb)[m]),
                                   "sharpe_change": sharpe((vb + cb)[m]) - sharpe(vb[m])})
        _log(f"{name}: {len(tr)} 筆 平均 {row['mean_r']:+.3f}R IS {row['is_mean_r']:+.3f} OOS {row['oos_mean_r']:+.3f} "
             f"t* {t_strict:.2f} 隨機 {row['rnd_mean_r']:+.3f} 相關 {cmp_['corr_daily']:+.2f} 關卡 {row['gate_verdict']} "
             f"失敗 {row['gate_failed']}")

    # ---------------- 時間序列 CV（每個家族 2 組）
    for fam, names in FAMS.items():
        if not all(n in books for n in names):
            continue
        led = pd.concat([books[n][0][["symbol", "side", "time", "exit_t", "r_net"]].assign(config=n) for n in names],
                        ignore_index=True)
        cfg = CVConfig()
        if len(led) / len(names) < 600:
            cfg.min_train_trades, cfg.min_test_trades = 30, 8
        r = evaluate_family(led, cfg, FlipRule(), baseline=None)
        row = {"label": fam, "min_train_trades": cfg.min_train_trades, **summary_row(fam, r)}
        cv_rows.append(row)
        for nm in names:
            for g in grid:
                if g["config"] == nm:
                    g.update({"cv_flip": row["flip"], "cv_cpcv_frac_pos": row["cpcv_frac_pos"], "cv_pbo": row["pbo"]})
        _log(f"[CV {fam}] WF {row['wf_mean_r']:+.3f}R t* {row['wf_t_strict']:.2f} 年 {row['wf_years_pos']}；CPCV 正 "
             f"{row['cpcv_frac_pos']:.0%} 路徑 {row['cpcv_paths_pos']}；PBO {row['pbo']}；翻案 {row['flip']}")

    grid_df, year_df, gate_df, cv_df = (pd.DataFrame(x) for x in (grid, yearly, gate_rows, cv_rows))
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    OUT_SHARED.mkdir(parents=True, exist_ok=True)
    for nm, df in (("grid", grid_df), ("yearly", year_df), ("gate", gate_df), ("cv", cv_df)):
        p = OUT_REPO / f"web_strats_{nm}_{TAG}.csv"
        df.to_csv(p, index=False)
        shutil.copy(p, OUT_SHARED / p.name)
    if combo_rows:
        pc = OUT_REPO / f"web_strats_combo_{TAG}.csv"
        pd.DataFrame(combo_rows).to_csv(pc, index=False)
        shutil.copy(pc, OUT_SHARED / pc.name)
    summary["combo"] = combo_rows
    Path("output/web_strats_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                                      encoding="utf-8")

    # ---------------- 帳本
    if a.log:
        for g in grid:
            tr = books[g["config"]][0]
            st = stats(tr)
            log_experiment(family=FAMILY, hypothesis=f"{g['config']} (pre-registered web strategies)",
                           params={"config": g["config"], **{**ws.W1_CFG, **ws.W2_CFG, **ws.W3_CFG, **ws.W4_CFG,
                                                              **ws.W5_CFG}[g["config"]]},
                           data_source=DATA_SOURCE, period="2020-2026 full", trades=int(g["trades"]),
                           exp_r=round(g["mean_r"], 4), se_cluster=round(st["se_cluster"], 4),
                           t_stat=round(st["t"], 3), sharpe=round(g["sharpe_annual"], 3) if g["sharpe_annual"] is not None else "",
                           verdict="info", report=REPORT,
                           notes=f"full-period net of costs; IS {g['is_mean_r']:+.3f}R OOS {g['oos_mean_r']:+.3f}R; configs=1")
            res = gates[g["config"]]
            log_experiment(family=FAMILY, hypothesis=f"validation_gate {g['config']} (baseline=vegas PIT book)",
                           params={"config": g["config"], "n_trials": n_trials}, data_source=DATA_SOURCE, period="2020-2026",
                           trades=res["info"]["trades"], exp_r=round(res["info"]["mean_r"], 4),
                           t_stat=round(res["checks"]["cluster_t"]["value"], 3),
                           verdict="pass" if res["passed"] and not res["incomplete"] else "fail", report=REPORT,
                           notes=f"{res['verdict']}; corr_daily={g['corr_vegas_daily']:.3f}; configs=0")
        _log("已寫入帳本")
    _log(f"完成，總耗時 {(time.time() - T0) / 60:.1f} 分鐘")


if __name__ == "__main__":
    main()
