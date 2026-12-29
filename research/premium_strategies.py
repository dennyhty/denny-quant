"""第二份登記的獨立策略：K1 相對泡菜溢價放空、K2 韓國成交占比暴增放空。2026-12-29，只做研究。

規則：reports/signals/prereg_premium_onchain_20261229.md。
訊號在標籤 h 的小時（h+1h 收盤）成立 → 進場時間 t＝h+1h，用幣安合約 1H K 線在該根收盤價市價放空（＝下一個 1H 開盤）；
止損＝進場價＋2×ATR(14, 4H)，不設止盈，滿 72 小時平倉；同幣同時一張。
K1 平倉後要等 avg_24(KPrel) 回到 +1% 以下才能再觸發；K2 沒有登記額外規則，只要求同幣一次一張、每次都要「由下往上穿過」。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from denny_quant.costs import apply_costs
from denny_quant.pit_universe import coin_of, fetch_symbol
from research import onchain_signals as sg
from research import premium as pr
from research import premium_signals as ps
from research.candidates_common import ExitPlan, finalize, one_at_a_time, simulate, stats, wilder_atr
from research.experiments import trials
from research.onchain_strategies import build_pool, gate_row, neighbor_row
from research.pit_backtest import book
from research.universe_buckets import base_coin
from research.validation_gate import GateConfig
from research.vegas_divergence import symbols

OUT = Path("output")
H = pd.Timedelta(hours=1)
PLAN_K = ExitPlan(stop_atr=2.0, max_bars=72)
K1_MAIN, K1_NEIGH = 0.03, [0.02]
K2_MAIN, K2_NEIGH = 3.0, [2.0]
REARM = 0.01


def contract_arrays(sym: str) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """合約 1H K 線與 ATR(14, 4H)：每根 1H 用「該根收盤時已收盤的最後一根 4H」的 ATR。"""
    d1 = fetch_symbol(sym, "1h").reset_index(drop=True)
    d4 = fetch_symbol(sym, "4h").reset_index(drop=True)
    t4 = pd.DatetimeIndex(pd.to_datetime(d4["time"], utc=True)) + 4 * H           # 4H 收盤時間
    a4 = pd.Series(wilder_atr(d4["high"], d4["low"], d4["close"], 14), index=t4)
    t1 = pd.DatetimeIndex(pd.to_datetime(d1["time"], utc=True))
    atr = a4.reindex(t1 + H, method="ffill").to_numpy()
    arr = {k: d1[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    arr["atr"] = atr
    adv = (d1["volume"] * d1["close"]).rolling(720, min_periods=24).sum().to_numpy() / 30
    return d1, arr, adv


def trade_frame_h(sym: str, d1: pd.DataFrame, idx, ds, sim: dict, adv: np.ndarray) -> pd.DataFrame:
    t = pd.DatetimeIndex(pd.to_datetime(d1["time"], utc=True))
    n = len(t)
    j = np.minimum(sim["j"], n - 1)
    close_exit = np.isin(sim["kind"], (4, 5))
    off = pd.to_timedelta(np.where(close_exit, 3600, 1800), unit="s")
    return pd.DataFrame({"symbol": sym, "coin": coin_of(sym), "i": np.asarray(idx), "side": np.asarray(ds),
                         "time": t[idx] + H, "exit_t": t[j] + off, "r": sim["r"], "hit": sim["hit"], "kind": sim["kind"],
                         "j": sim["j"], "risk_pct": sim["risk_pct"], "adv_usdt": adv[idx]})


def kp_rel_series(coin: str, up_btc, bn_btc, fx) -> pd.Series | None:
    u, b = pr.load_up(coin), pr.bn_spot(coin)
    if u is None or b is None:
        return None
    bx = ps.hourly(b)
    ux = ps.hourly(u).reindex(bx.index)
    return ps.rel_premium(ux, bx, up_btc.reindex(bx.index), bn_btc.reindex(bx.index))


def kv_series(coin: str, fx: pd.Series) -> tuple[pd.Series, pd.Series] | None:
    u, b = pr.load_up(coin), pr.bn_spot(coin)
    if u is None or b is None:
        return None
    bq = pd.Series(b["q"].to_numpy(float), index=pd.DatetimeIndex(b["time"])).sort_index()
    bq = bq[~bq.index.duplicated()]
    up_t = pd.Series(u["krw_turnover"].to_numpy(float), index=pd.DatetimeIndex(u["time"])).sort_index()
    kv = ps.korea_share(up_t, fx.reindex(bq.index, method="ffill"), bq)
    return kv, ps.hourly(b)


def triggers(kind: str, thr: float, coin: str, ctx: dict) -> tuple[pd.Series, pd.Series] | None:
    """回傳觸發的小時標籤（ndarray of Timestamp）。K1：avg_24(KPrel) 上穿 thr；K2：KV 的 z 值上穿 thr 且近 24h 幣安價格上漲。
    K1 另外處理「平倉後要回到 +1% 以下才能再觸發」（在 pick() 裡）。"""
    if kind == "K1":
        s = kp_rel_series(coin, ctx["up_btc"], ctx["bn_btc"], ctx["fx"])
        if s is None:
            return None
        a = ps.avg_n(s, 24)
        ev = ps.cross_up(a, thr) & a.notna()
        return a, ev
    kv = kv_series(coin, ctx["fx"])
    if kv is None:
        return None
    k, px = kv
    z = ps.z_prev(k, 720)
    up24 = (px / px.shift(24) - 1) > 0
    ev = ps.cross_up(z, thr) & z.notna() & up24.reindex(z.index).fillna(False)
    return z, ev


def event_trades(kind: str, thr: float, coins: list[str], contract_of: dict, mem: pd.DataFrame, ctx: dict,
                 shift: int = 0) -> pd.DataFrame:
    parts = []
    for coin in coins:
        sym = contract_of.get(coin)
        if sym is None:
            continue
        got = triggers(kind, thr, coin, ctx)
        if got is None:
            continue
        series, ev = got
        d1, arr, adv = contract_arrays(sym)
        t1 = pd.DatetimeIndex(pd.to_datetime(d1["time"], utc=True))
        labels = ev.index[ev.to_numpy()]
        idx = t1.get_indexer(labels)
        ok = idx >= 0
        idx, labels = idx[ok], labels[ok]
        idx = idx + shift
        good = (idx >= 100) & (idx + 1 < len(d1)) & np.isfinite(arr["atr"][np.minimum(idx, len(d1) - 1)])
        idx, labels = idx[good], labels[good]
        if not len(idx):
            continue
        ds = np.full(len(idx), -1)
        sim = simulate(arr, idx, ds, PLAN_K)
        keep = []
        busy_until = -1
        last_exit_t = None
        for k in range(len(idx)):
            if idx[k] <= busy_until:
                continue
            if kind == "K1" and last_exit_t is not None:
                seg = series.loc[last_exit_t:labels[k]]
                if not (seg < REARM).any():
                    continue
            keep.append(k)
            busy_until = int(sim["j"][k])
            last_exit_t = t1[min(int(sim["j"][k]), len(t1) - 1)]
        if not keep:
            continue
        sel = {kk: (v[keep] if isinstance(v, np.ndarray) else v) for kk, v in sim.items()}
        parts.append(trade_frame_h(sym, d1, idx[keep], ds[keep], sel, adv))
    if not parts:
        return pd.DataFrame()
    return finalize(pd.concat(parts, ignore_index=True), mem)


def random_same_month_h(tr: pd.DataFrame, mem: pd.DataFrame, contract_arrays_cache: dict, draws: int = 5, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pit = set(zip(mem["symbol"], mem["month"]))
    parts = []
    for k in range(draws):
        rows = []
        for sym, g in tr.groupby("symbol"):
            d1, arr, adv = contract_arrays_cache[sym]
            t = pd.DatetimeIndex(pd.to_datetime(d1["time"], utc=True))
            mon = (t + H).strftime("%Y-%m").to_numpy()
            okb = (np.arange(len(d1)) >= 100) & (np.arange(len(d1)) + 1 < len(d1)) & np.isfinite(arr["atr"])
            idx, ds = [], []
            for m, side in zip(pd.to_datetime(g["time"], utc=True).dt.strftime("%Y-%m"), g["side"]):
                cand = np.flatnonzero(okb & (mon == m))
                if len(cand) and (sym, m) in pit:
                    idx.append(int(rng.choice(cand)))
                    ds.append(int(side))
            if not idx:
                continue
            idx, ds = np.array(idx), np.array(ds)
            o = np.argsort(idx, kind="stable")
            idx, ds = idx[o], ds[o]
            rows.append(trade_frame_h(sym, d1, idx, ds, simulate(arr, idx, ds, PLAN_K), adv))
        if rows:
            parts.append(finalize(pd.concat(rows, ignore_index=True), mem))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main(cmd: str) -> None:
    from research.onchain_derivs import load_base
    from research.candidates_common import load_daily
    OUT.mkdir(exist_ok=True)
    if cmd == "describe":
        return describe()
    syms = sorted(set(symbols()) | {"BTCUSDT"})
    data = load_daily(syms)
    mem = build_pool(data)
    contract_of = {}
    for s in syms:
        contract_of.setdefault(base_coin(s)[-1], s)
    bn_btc = ps.hourly(pr.bn_spot("BTC"))
    up_btc = ps.hourly(pr.load_up("BTC"))
    fx = ps.daily_fx_hourly(pr.fx_daily(), bn_btc.index)
    ctx = {"bn_btc": bn_btc, "up_btc": up_btc, "fx": fx}
    coins = sorted(c for c in contract_of if pr.load_up(c) is not None and pr.bn_spot(c) is not None and c != "BTC")
    base = book(load_base().assign(all=True), "all")
    n_before = trials(count_configs=True)
    gcfg = GateConfig(oos_start="2024-01-01", n_trials=n_before + pr.N_NEW)
    print(f"池 {len(mem)}；K 組可測的幣 {len(coins)}；試驗數 {n_before} + {pr.N_NEW}", flush=True)
    res = {}
    cache = {}
    for name, kind, main_thr, neigh in (("K1", "K1", 0.03, [0.02]), ("K2", "K2", 3.0, [2.0])):
        main = event_trades(kind, main_thr, coins, contract_of, mem, ctx)
        nb = [event_trades(kind, t, coins, contract_of, mem, ctx) for t in neigh]
        late = event_trades(kind, main_thr, coins, contract_of, mem, ctx, shift=1)
        for sym in set(main["symbol"]) if len(main) else []:
            cache[sym] = contract_arrays(sym)
        rnd = random_same_month_h(main, mem, cache) if len(main) else None
        row = gate_row(name, main, base, rnd, nb, gcfg)
        row["late_exp_r"] = float(late["r_net"].mean()) if len(late) else np.nan
        row["late_trades"] = len(late)
        row["late_positive"] = bool(row["late_exp_r"] > 0)
        row["upbit_halt_check"] = "沒做（查不到 Upbit 歷史公告）"
        row["pass"] = bool(row["pass"] and row["late_positive"])
        res[name] = row
        for t, n in zip(neigh, nb):
            res[f"{name}_{t:g}"] = neighbor_row(n)
        if len(main):
            main.to_csv(OUT / f"pr_{name}_trades.csv.gz", index=False)
    pd.DataFrame(res).T.to_csv(OUT / "pr_strategies.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(pd.DataFrame(res).T.drop(columns=["checks"], errors="ignore").to_string())


def describe() -> None:
    from research.candidates_common import load_daily
    ms = pr.market_series()
    syms = sorted(set(symbols()) | {"BTCUSDT"})
    data = load_daily(syms)
    mem = build_pool(data)
    pit = set(zip(mem["symbol"], mem["month"]))
    closes = pd.DataFrame({s: d.set_index(pd.to_datetime(d["time"], utc=True))["close"] for s, d in data.items()})
    inpool = pd.DataFrame({s: [(s, m) in pit for m in (closes.index + pd.Timedelta(days=1)).strftime("%Y-%m")] for s in closes},
                          index=closes.index)
    btc = closes["BTCUSDT"]
    ew = (closes.pct_change().where(inpool).mean(axis=1) + 1).cumprod()
    cm = pr.coinmetrics("btc")
    sig = {"MVRV 百分位": ms["mv_pct"], "NFB(7)": ms["mn7"],
           "CP_BTC（24h 平均）": ms["pf_m24"].resample("1D").last(), "KP_BTC（24h 平均）": ps.avg_n(ms["kp_btc"], 24).resample("1D").last()}
    out = []
    for name, s in sig.items():
        s = s.copy()
        s.index = pd.DatetimeIndex(s.index)
        s = s.dropna()
        q = pd.qcut(s.rank(method="first"), 5, labels=False)
        for k in range(5):
            days = q.index[q == k]
            r = {"signal": name, "quintile": k + 1, "days": len(days)}
            # 價格溢價：D 日最後一小時的值，D+1 00:00（＝D 日 K 收盤）可用；Coin Metrics：D+2 00:00 才可用，從 D+1 日 K 收盤起算
            lag = 1 if name in ("MVRV 百分位", "NFB(7)") else 0
            for lab, c in (("BTC", btc), ("EW", ew)):
                for h in (1, 7, 30):
                    f = (c.shift(-h) / c - 1).reindex(days + pd.Timedelta(days=lag))
                    r[f"{lab}_{h}d_pct"] = float(f.mean() * 100)
            out.append(r)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "pr_describe.csv", index=False)
    print(df.round(3).to_string())
