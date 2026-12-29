"""鏈上數據的獨立策略（X1 每週多空、X2 大額流入放空、X3 大額流出做多）與純描述的事件研究。2026-12-29，只做研究。

規則見 reports/signals/prereg_onchain_derivs_20261229.md。主設定決定過不過，鄰居只當高原檢查。
幣池＝實盤現況：時點 CMC 前 100（扣穩定幣）且進場前 30 天日均成交額 ≥ 3,000 萬 U。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

import research.candidates_xsec as fx
from denny_quant.pit_universe import fetch_symbol
from research import onchain_signals as sg
from research.candidates_common import (DAY, ExitPlan, adv30, finalize, load_daily, simulate, stats, trade_frame,
                                         wilder_atr)
from research.experiments import trials
from research.pit_backtest import book
from research.universe_buckets import base_coin, cmc_ranks
from research.validation_gate import GateConfig, evaluate
from research.vegas_divergence import ADV_FLOOR, symbols

OUT = Path("output")
OOS = "2025-01-01"
N_NEW = 19
X1_MAIN = ("nf7", 0.2)
X1_NEIGH = [("nf14", 0.2), ("nf7", 0.3)]
X2_MAIN, X2_NEIGH = (3.0, 0.02), [(2.0, 0.02)]
PLAN_X = ExitPlan(stop_atr=2.0, max_bars=7)


# ---------------------------------------------------------------- 幣池與日線

def build_pool(data: dict) -> pd.DataFrame:
    """(symbol, month)：該月 CMC 前 100 且上月最後一天的 30 天日均成交額 ≥ 3,000 萬 U。"""
    rk = cmc_ranks()
    look = {(m, s): r for m, s, r in zip(rk["month"], rk["symbol"], rk["rank"])}
    rows = []
    for sym, d in data.items():
        t = pd.DatetimeIndex(pd.to_datetime(d["time"], utc=True))
        adv = pd.Series(adv30(d["qv"].to_numpy()), index=t)
        for m in pd.period_range("2020-01", "2026-12", freq="M"):
            ms = str(m)
            r = next((look[(ms, c)] for c in base_coin(sym) if (ms, c) in look), np.nan)
            if not (r <= 100):
                continue
            prev = (m.start_time.tz_localize("UTC") - DAY)
            a = adv.reindex([prev]).iloc[0]
            if np.isfinite(a) and a >= ADV_FLOOR:
                rows.append((sym, ms))
    return pd.DataFrame(rows, columns=["symbol", "month"])


# ---------------------------------------------------------------- X1 每週多空

def nf_panel(panel, nf: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    toks = set(nf["nf7"].columns)
    out = {}
    for k, df in nf.items():
        arr = np.full((len(panel.days), len(panel.syms)), np.nan)
        for j, s in enumerate(panel.syms):
            tok = sg.symbol_tokens(s, toks)
            if tok is not None:
                arr[:, j] = df[tok].reindex(panel.days).to_numpy()
        out[k] = arr
    return out


def run_x1(panel, pool, nfp: dict, signal: str, q: float, rng=None) -> pd.DataFrame:
    """每週一 00:00（週日日 K 收盤）依 NF 排序：多單＝流出最多、空單＝流入最多，BTC 貝塔中性（沿用 candidates_xsec）。
    分數用週日那天的 NF（D＝週日，D+1＝週一 00:00 起可用）。"""
    orig = fx.scores

    def scores(p, a, sig):
        if sig in nfp:
            return -nfp[sig][a]                  # 分數越大越想做多＝流出（NF 小）
        return orig(p, a, sig)
    fx.scores = scores
    try:
        rows = fx.run(panel, pool, {"signal": signal, "q": q}, rng=rng, start="2023-06-01")
    finally:
        fx.scores = orig
    return rows


# ---------------------------------------------------------------- X2 / X3 事件

def event_trades(fl: dict, data: dict, mem: pd.DataFrame, direction: int, z: float, share: float,
                 shift: int = 0) -> pd.DataFrame:
    """X2（direction＝−1 放空，大額流入）、X3（+1 做多，大額流出）。D 日紀錄 → D+1 00:00 市價進場。
    shift=1 是 D+2 進場（資料時間對準檢查）。止損 2×ATR(14, 日線)，不設止盈，滿 7 天平倉。"""
    ev = sg.flow_events(fl, z, share)
    toks = set(ev.columns)
    sign = 1 if direction < 0 else -1          # 流入事件（+1）→ 放空
    parts = []
    for sym, d in data.items():
        tok = sg.symbol_tokens(sym, toks)
        if tok is None:
            continue
        e = ev[tok]
        hit = e.index[e == sign]
        t = pd.DatetimeIndex(pd.to_datetime(d["time"], utc=True))
        pos = t.get_indexer(hit)
        pos = pos[pos >= 0] + shift
        arr = _arrays(d)
        pos = pos[(pos >= 60) & (pos + 1 < len(d))]
        pos = pos[np.isfinite(arr["atr"][pos])]
        if not len(pos):
            continue
        ds = np.full(len(pos), direction)
        parts.append(trade_frame(sym, d, pos, ds, simulate(arr, pos, ds, PLAN_X), adv30(d["qv"].to_numpy())))
    if not parts:
        return pd.DataFrame()
    return finalize(pd.concat(parts, ignore_index=True), mem)


def _arrays(d: pd.DataFrame) -> dict:
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    return {"open": o, "high": h, "low": l, "close": c, "atr": wilder_atr(h, l, c, 14)}


def random_same_month(tr: pd.DataFrame, data: dict, mem: pd.DataFrame, draws: int = 5, seed: int = 11) -> pd.DataFrame:
    """隨機基準：每筆交易換成「同一個幣、同一個月、同方向」的隨機一天收盤進場，出場規則相同；重複 draws 次。"""
    rng = np.random.default_rng(seed)
    pit = set(zip(mem["symbol"], mem["month"]))
    parts = []
    for k in range(draws):
        rows = []
        for sym, g in tr.groupby("symbol"):
            d = data[sym]
            arr = _arrays(d)
            t = pd.DatetimeIndex(pd.to_datetime(d["time"], utc=True))
            ent = t + DAY
            mon = ent.strftime("%Y-%m").to_numpy()
            ok = (np.arange(len(d)) >= 60) & (np.arange(len(d)) + 1 < len(d)) & np.isfinite(arr["atr"])
            idx, ds = [], []
            for m, side in zip(pd.to_datetime(g["time"], utc=True).dt.strftime("%Y-%m"), g["side"]):
                cand = np.flatnonzero(ok & (mon == m))
                if len(cand) and (sym, m) in pit:
                    idx.append(int(rng.choice(cand)))
                    ds.append(int(side))
            if not idx:
                continue
            idx, ds = np.array(idx), np.array(ds)
            o = np.argsort(idx, kind="stable")
            idx, ds = idx[o], ds[o]
            rows.append(trade_frame(sym, d, idx, ds, simulate(arr, idx, ds, PLAN_X), adv30(d["qv"].to_numpy())))
        if rows:
            parts.append(finalize(pd.concat(rows, ignore_index=True), mem))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ---------------------------------------------------------------- 主流程

def run_all() -> None:
    from research.onchain_derivs import cex_flows, load_base
    OUT.mkdir(exist_ok=True)
    base = book(load_base().assign(all=True), "all")
    syms = sorted(set(symbols()) | {"BTCUSDT"})
    data = load_daily(syms)
    mem = build_pool(data)
    pool = set(zip(mem["symbol"], mem["month"]))
    fl = cex_flows()
    nf = {"nf7": sg.net_flow(fl, 7), "nf14": sg.net_flow(fl, 14)}
    n_before = trials(count_configs=True)
    gcfg = GateConfig(oos_start=OOS, n_trials=n_before + N_NEW)
    print(f"池 {len(mem)} 個（幣,月）；試驗數 {n_before} + {N_NEW} = {n_before + N_NEW}", flush=True)
    res: dict[str, dict] = {}

    # X1
    panel = fx.build_panel(data)
    nfp = nf_panel(panel, nf)
    wk = {}
    for (sig, q) in [X1_MAIN] + X1_NEIGH:
        rows = run_x1(panel, pool, nfp, sig, q)
        wk[(sig, q)] = (rows, fx.position_weeks(rows))
        print("X1", sig, q, len(wk[(sig, q)][1]), flush=True)
    rows_main, pw_main = wk[X1_MAIN]
    rnd = pd.concat([fx.position_weeks(run_x1(panel, pool, nfp, *X1_MAIN, rng=np.random.default_rng(100 + k)))
                     for k in range(5)], ignore_index=True)
    res["X1"] = gate_row("X1", pw_main, base, rnd, [wk[k][1] for k in X1_NEIGH], gcfg,
                         daily=fx.daily(rows_main))
    for k in X1_NEIGH:
        res[f"X1_{k[0]}_q{k[1]:g}"] = neighbor_row(wk[k][1])

    # X2 / X3
    for name, direction, flip in (("X2", -1, 1), ("X3", +1, -1)):
        main = event_trades(fl, data, mem, direction, *X2_MAIN)
        neigh = [event_trades(fl, data, mem, direction, *p) for p in X2_NEIGH]
        late = event_trades(fl, data, mem, direction, *X2_MAIN, shift=1)
        rnd = random_same_month(main, data, mem) if len(main) else None
        row = gate_row(name, main, base, rnd, neigh, gcfg)
        row["late_exp_r"] = float(late["r_net"].mean()) if len(late) else np.nan
        row["late_trades"] = len(late)
        row["late_positive"] = bool(row["late_exp_r"] > 0)
        row["pass"] = bool(row["pass"] and row["late_positive"])
        res[name] = row
        for p, n in zip(X2_NEIGH, neigh):
            res[f"{name}_z{p[0]:g}"] = neighbor_row(n)
        main.to_csv(OUT / f"od_{name}_trades.csv.gz", index=False)
    pd.DataFrame(res).T.to_csv(OUT / "od_strategies.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(pd.DataFrame(res).T.drop(columns=["checks"], errors="ignore").to_string())


def neighbor_row(tr: pd.DataFrame) -> dict:
    if tr is None or len(tr) == 0:
        return {"trades": 0}
    s = stats(tr)
    return {"trades": s["trades"], "exp_r": s["exp_r"], "t": s["t"], "sharpe": s["sharpe"]}


def gate_row(name: str, tr: pd.DataFrame, base: pd.DataFrame, rnd, neigh: list, gcfg: GateConfig,
             daily: pd.Series | None = None) -> dict:
    if tr is None or len(tr) == 0:
        return {"trades": 0, "pass": False, "verdict": "沒有交易"}
    tr = tr.copy()
    res = evaluate(tr, baseline=base, random_baseline=rnd, cfg=gcfg, rcol="r_net", neighbors=neigh)
    (OUT / f"od_gate_{name}.txt").write_text(res["verdict"] + "\n" + "\n".join(
        f"{k}: {v['status']} {v.get('detail', '')}" for k, v in res["checks"].items()), encoding="utf-8")
    s = stats(tr)
    is_ = tr[pd.to_datetime(tr["time"], utc=True) < pd.Timestamp(OOS, tz="UTC")]
    oos = tr[pd.to_datetime(tr["time"], utc=True) >= pd.Timestamp(OOS, tz="UTC")]
    return {"trades": s["trades"], "win": s["win_rate"], "exp_r": s["exp_r"], "t": s["t"], "sharpe": s["sharpe"],
            "is_r": float(is_["r_net"].mean()) if len(is_) else np.nan, "oos_r": float(oos["r_net"].mean()) if len(oos) else np.nan,
            "oos_trades": len(oos), "long_r": s["long_r"], "short_r": s["short_r"], "max_dd_pct": s["max_dd_pct"],
            "verdict": res["verdict"], "failed": ",".join(res.get("failed", [])), "pass": bool(res["passed"]),
            "checks": {k: v["status"] for k, v in res["checks"].items()}}


# ---------------------------------------------------------------- 純描述（不計入試驗數）

def describe() -> None:
    from research.onchain_derivs import market_series
    ms, fl = market_series()
    g = ms["g7"].dropna()
    z = (g - g.rolling(180, min_periods=90).mean()) / g.rolling(180, min_periods=90).std()
    z = z.dropna()
    q = pd.qcut(z, 5, labels=False)
    rets = {}
    for sym in ("BTCUSDT", "ETHUSDT"):
        d = fetch_symbol(sym, "4h")
        c = d.set_index(pd.to_datetime(d["time"], utc=True))["close"].resample("1D").last()
        rets[sym] = c
    data = load_daily(sorted(set(symbols()) | {"BTCUSDT"}))
    mem = build_pool(data)
    pit = set(zip(mem["symbol"], mem["month"]))
    closes = pd.DataFrame({s: d.set_index(pd.to_datetime(d["time"], utc=True))["close"] for s, d in data.items()})
    inpool = pd.DataFrame({s: [(s, m) in pit for m in (closes.index + DAY).strftime("%Y-%m")] for s in closes}, index=closes.index)
    rets["EW池"] = (closes.pct_change().where(inpool).mean(axis=1) + 1).cumprod()      # 池內等權每日再平衡的指數
    rows = []
    for k in range(5):
        days = q.index[q == k]
        r = {"quintile": k + 1, "days": len(days), "z_mean": float(z[days].mean())}
        for sym, c in rets.items():
            sym = sym if sym != "EW池" else "EWP"
            for h in (1, 3, 7):
                f = c.shift(-h) / c - 1                          # D 日 K 線收盤（＝D+1 00:00）起算
                r[f"{sym[:3]}_{h}d_pct"] = float(f.reindex(days).mean() * 100)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "od_describe_stable.csv", index=False)
    print(df.round(3).to_string())
    describe_depth()


def describe_depth(snapshot: str = "2023-01", n_days: int = 180) -> None:
    """D 組描述：2023-01 CMC 前 10 大非穩定幣，每小時 Imb_1 的 168 小時 z 值分五組，之後 1/4/24 小時報酬（扣成本前後）。
    只下載 snapshot 起 n_days 天的深度檔（原登記沒限制範圍，這裡為了下載量取 180 天；描述性，不影響任何判斷）。"""
    from denny_quant.costs import slippage_bps
    from research import onchain_derivs_data as dd
    rk = cmc_ranks()
    top = rk[(rk["month"] == snapshot) & (rk["rank"] <= 10)]["symbol"].tolist()
    avail = {s for s in symbols()}
    syms = [f"{c}USDT" for c in top if f"{c}USDT" in avail]
    days = {d.strftime("%Y-%m-%d") for d in pd.date_range(f"{snapshot}-01", periods=n_days, freq="D")}
    dd.fetch_depth({s: days for s in syms})
    rows = []
    for s in syms:
        d = dd.load_depth(s)
        if d is None:
            continue
        imb = sg.depth_imbalance(d, 1)
        imb = imb.reindex(pd.date_range(imb.index.min(), imb.index.max(), freq="h", tz="UTC"))
        z = (imb - imb.rolling(168, min_periods=100).mean()) / imb.rolling(168, min_periods=100).std()
        px = fetch_symbol(s, "1h")
        c = pd.Series(px["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(px["time"], utc=True)))
        r = {h: c.shift(-h) / c - 1 for h in (1, 4, 24)}      # 標籤 h 的小時收盤（h+1h）起算
        t = pd.DataFrame({"z": z, **{f"r{h}": r[h].reindex(z.index) for h in r}}).dropna()
        t["sym"] = s
        rows.append(t)
    if not rows:
        print("D 描述：沒有資料")
        return
    t = pd.concat(rows)
    t["q"] = pd.qcut(t["z"], 5, labels=False)
    cost = 2 * (0.0005 + slippage_bps(1e9) / 1e4)
    out = t.groupby("q").agg(n=("z", "size"), z=("z", "mean"), r1=("r1", "mean"), r4=("r4", "mean"), r24=("r24", "mean"))
    for h in ("r1", "r4", "r24"):
        out[f"{h}_bp"] = out[h] * 1e4
    out["cost_bp"] = cost * 1e4
    out.to_csv(OUT / "od_describe_depth.csv")
    print(syms)
    print(out.round(4).to_string())
