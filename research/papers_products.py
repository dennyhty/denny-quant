"""事先登記的 E1、E2、O1～O3、S1、S2、D1 與季度期現套利描述（只做研究）。

規格：reports/signals/prereg_papers_20261230.md（凍結，不調參）。
python -m research.papers_products_data && python -m research.papers_products

R 的定義與成本照規格；規格沒寫清楚的地方取保守讀法，寫在各函式的註解裡。
時間慣例：K 線 time = 開盤時間，該根收盤在 time+1h 才知道。
"""

from __future__ import annotations

import json
from datetime import time as dtime
from pathlib import Path
from statistics import NormalDist
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from denny_quant.costs import funding_r_many, slippage_bps
from research import papers_products_data as D
from research.candidates_common import wilder_atr
from research.validation_gate import GateConfig, cluster_t_values, evaluate

OUT = Path("output/papers")
CSV = Path("reports/signals/papers_products_20261230.csv")
START = pd.Timestamp("2020-01-01", tz="UTC")
END = pd.Timestamp("2026-12-01", tz="UTC")   # 進場要早於這個時間
NY = ZoneInfo("America/New_York")
H = pd.Timedelta(hours=1)
DRAWS = 5
SEED = 20261230
PERP_FEE, SPOT_FEE = 0.0005, 0.001
FAMILY = {"E1": 12, "E2": 12, "O1": 5, "O2": 5, "O3": 5, "S1": 3, "S2": 3, "D1": 16}

FOMC = """2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28""".split()

CPI = """2020-01-14 2020-02-13 2020-03-11 2020-04-10 2020-05-12 2020-06-10 2020-07-14 2020-08-12 2020-09-11 2020-10-13 2020-11-12 2020-12-10
2021-01-13 2021-02-10 2021-03-10 2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11 2021-09-14 2021-10-13 2021-11-10 2021-12-10
2022-01-12 2022-02-10 2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13 2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13
2023-01-12 2023-02-14 2023-03-14 2023-04-12 2023-05-10 2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12
2024-01-11 2024-02-13 2024-03-12 2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13 2024-12-11
2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 2025-12-18
2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11 2026-10-14 2026-11-10""".split()


# ---------------------------------------------------------------- 共用

class Bars:
    """1h K 線的查詢工具。"""

    def __init__(self, d: pd.DataFrame):
        self.d = d.reset_index(drop=True)
        self.t = self.d["time"].dt.tz_localize(None).to_numpy("datetime64[ns]")
        self.close = self.d["close"].to_numpy(float)
        self.open = self.d["open"].to_numpy(float)

    def idx(self, t: pd.Timestamp) -> int:
        """開盤時間 == t 的位置；沒有回傳 -1。"""
        k = int(np.searchsorted(self.t, np.datetime64(t.tz_localize(None), "ns")))
        return k if k < len(self.t) and self.t[k] == np.datetime64(t.tz_localize(None), "ns") else -1

    def close_at(self, t: pd.Timestamp) -> float:
        """在時間 t 收盤的那根（開盤 = t-1h）的收盤價；沒有回傳 NaN。"""
        k = self.idx(t - H)
        return float(self.close[k]) if k >= 0 else float("nan")


def adv_at(times: np.ndarray, qv_cum: np.ndarray, t: pd.Timestamp) -> float:
    """t 以前（已收完的 K 棒）30 天的日均成交額。times = 開盤時間（datetime64[ns]），qv_cum = 前綴和（開頭補 0）。"""
    hi = int(np.searchsorted(times, np.datetime64((t - H).tz_localize(None), "ns"), side="right"))
    lo = int(np.searchsorted(times, np.datetime64((t - pd.Timedelta(days=30)).tz_localize(None), "ns")))
    if hi <= lo:
        return float("nan")
    span = min(30.0, max(1.0, float((times[hi - 1] - times[lo]) / np.timedelta64(1, "D")) + 1 / 24))
    return float((qv_cum[hi] - qv_cum[lo]) / span)


class Adv:
    def __init__(self, d: pd.DataFrame, usd=1.0):
        self.t = d["time"].dt.tz_localize(None).to_numpy("datetime64[ns]")
        self.cum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(d["quote_volume"].to_numpy(float) * usd))])

    def __call__(self, t):
        return adv_at(self.t, self.cum, t)


def dir_costs(side, entry, exit_, risk_pct, fee, bps, fund_r=0.0) -> dict:
    """單腿方向性交易（E、S）。r = 毛 R。"""
    r = side * (exit_ / entry - 1) / risk_pct
    fee_r = -fee * (1 + exit_ / entry) / risk_pct
    slip = -2 * bps / 1e4 / risk_pct
    return {"r": r, "fee_r": fee_r, "slip_r": slip, "funding_r": fund_r,
            "r_net": r + fee_r + slip + fund_r, "r_slip2": r + fee_r + 2 * slip + fund_r}


# ---------------------------------------------------------------- E

def ny_time(date: str, hh: int, mm: int) -> pd.Timestamp:
    return pd.Timestamp.combine(pd.Timestamp(date).date(), dtime(hh, mm)).tz_localize(NY).tz_convert("UTC")


def e_window(kind: str, date: str, pre_h: int, post_h: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """回傳 (進場時間, 出場時間)，都是某根 1h 收盤的時間。
    E1：事件前 pre_h 小時進場；出場 = 13:59:59 收完的那根 1h 收盤（登記寫 13:55，用它近似；決議 14:00 整才公布）。
    E2：08:30 前 pre_h 小時，取「之前」最後一個整點收盤進場；出場 = 08:30+post_h 之後第一個整點收盤。"""
    if kind == "E1":
        ev = ny_time(date, 14, 0)
        return (ev - pd.Timedelta(hours=pre_h)).floor("h"), ev
    ev = ny_time(date, 8, 30)
    return (ev - pd.Timedelta(hours=pre_h)).floor("h"), (ev + pd.Timedelta(hours=post_h)).ceil("h")


def daily_atr(perp: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    g = perp.set_index("time").resample("1D")
    d = pd.DataFrame({"high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last()}).dropna()
    d["atr"] = wilder_atr(d["high"], d["low"], d["close"], n)
    return d


def atr_at(daily: pd.DataFrame, t: pd.Timestamp) -> float:
    """t 時已經收完的最後一根日線的 ATR（日線 D 在 D+1 00:00 收完）。"""
    k = int(daily.index.searchsorted(t - pd.Timedelta(days=1), side="right")) - 1
    return float(daily["atr"].iloc[k]) if k >= 0 else float("nan")


def e_trade(ctx: dict, sym: str, t0: pd.Timestamp, t1: pd.Timestamp, event: str) -> dict | None:
    b, daily, adv, fund = ctx[sym]
    p0, p1 = b.close_at(t0), b.close_at(t1)
    atr = atr_at(daily, t0)
    if not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(atr)) or t0 < START or t0 >= END:
        return None
    risk = 2 * atr / p0
    fr = float(funding_r_many(fund, [t0], [t1], [1], [risk])[0])
    return {"symbol": sym, "side": 1, "time": t0, "exit_t": t1, "event": event, "entry": p0, "exit": p1, "risk_pct": risk,
            **dir_costs(1, p0, p1, risk, PERP_FEE, slippage_bps(adv(t0)), fr)}


def e_context() -> dict:
    ctx = {}
    for sym in ("BTCUSDT", "ETHUSDT"):
        p = D.perp(sym)
        ctx[sym] = (Bars(p), daily_atr(p), Adv(p), D.funding(sym))
    return ctx


def run_e(ctx, kind: str, pre_h: int, post_h: int) -> pd.DataFrame:
    rows = []
    for date in (FOMC if kind == "E1" else CPI):
        t0, t1 = e_window(kind, date, pre_h, post_h)
        for sym in ctx:
            r = e_trade(ctx, sym, t0, t1, date)
            if r:
                rows.append(r)
    return pd.DataFrame(rows)


def control_e(ctx, kind: str, trades: pd.DataFrame, seed: int) -> pd.DataFrame:
    """同幣、同星期幾、同時刻、前後 60 天內隨機一天；進出場兩天都不能是 FOMC 或 CPI 日。"""
    rng = np.random.default_rng(seed)
    bad = {pd.Timestamp(x).date() for x in FOMC + CPI}
    rows = []
    for tr in trades.itertuples():
        ev = pd.Timestamp(tr.event)
        cands = []
        for k in range(-8, 9):
            day = ev + pd.Timedelta(days=7 * k)
            if k == 0:
                continue
            t0, t1 = e_window(kind, str(day.date()), 24, 4)
            if {t0.tz_convert(NY).date(), t1.tz_convert(NY).date(), day.date()} & bad:
                continue
            r = e_trade(ctx, tr.symbol, t0, t1, str(day.date()))
            if r:
                cands.append(r)
        if cands:
            rows.append(cands[int(rng.integers(len(cands)))])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- O

_N = NormalDist()


def bs_price(S: float, K: float, T: float, sigma: float, call: bool) -> float:
    """Black-Scholes，r=0，歐式。"""
    if K <= 0:
        return S if call else 0.0
    if T <= 0 or sigma <= 0:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * v * v) / v
    d2 = d1 - v
    if call:
        return S * _N.cdf(d1) - K * _N.cdf(d2)
    return K * _N.cdf(-d2) - S * _N.cdf(-d1)


def intrinsic(ST: float, K: float, call: bool) -> float:
    return max(ST - K, 0.0) if call else max(K - ST, 0.0)


def o_legs(S: float, sigma_w: float, kind: str, short_k: float, wing_k: float) -> list[tuple[int, float, bool]]:
    """(數量, 履約價, 是否買權)。履約價 = S*(1±k*週標準差)，週標準差 = 原始 BVOL*sqrt(7/365)；用理論履約價（近似）。"""
    if kind == "O3":
        return [(1, S, True), (1, S, False)]
    return [(-1, S * (1 + short_k * sigma_w), True), (-1, S * (1 - short_k * sigma_w), False),
            (1, S * (1 + wing_k * sigma_w), True), (1, S * (1 - wing_k * sigma_w), False)]


def o_position(S: float, ST: float, bvol: float, kind: str, short_k: float, wing_k: float, haircut: float) -> dict:
    """一組部位的權利金、損益與 R。賣的腳用 BVOL-haircut，買的腳用 BVOL+haircut（百分點）。
    手續費：每腿開倉標的 0.03%、上限權利金 10%；到期每一腿再收結算價 0.015%（保守：不管有沒有價值、不設上限）。"""
    T = 7 / 365
    legs = o_legs(S, bvol / 100 * np.sqrt(T), kind, short_k, wing_k)
    prices = [bs_price(S, K, T, (bvol + (haircut if q > 0 else -haircut)) / 100, c) for q, K, c in legs]
    cost = sum(q * p for (q, _, _), p in zip(legs, prices))       # 正 = 付出，負 = 收到
    payoff = sum(q * intrinsic(ST, K, c) for q, K, c in legs)
    pnl = payoff - cost
    if kind == "O3":
        one_r = cost
    else:
        # 最大虧損 = 到期損益在各履約價與兩端的最小值
        grid = [0.0, 10 * S] + [K for _, K, _ in legs]
        one_r = -min(sum(q * intrinsic(x, K, c) for q, K, c in legs) - cost for x in grid)
    fees = sum(min(0.0003 * S, 0.10 * p) for p in prices) + 0.00015 * ST * len(legs)
    return {"premium": abs(cost), "one_r": one_r, "pnl": pnl, "fees": fees, "r": pnl / one_r,
            "fee_r": -fees / one_r, "r_net": (pnl - fees) / one_r}


def o_data(base: str) -> tuple[Bars, pd.Series]:
    return Bars(D.perp(f"{base}USDT")), D.bvol(base)


def bvol_at(bv: pd.Series, t: pd.Timestamp) -> float:
    """t 時知道的 BVOL：標籤 t-1h 那一小時的最後一筆；缺就不做。"""
    v = bv.get(t - H)
    return float("nan") if v is None else float(v)


def o3_threshold(bv: pd.Series, t: pd.Timestamp, pct: float) -> float:
    """t 之前 180 天、每天同一時刻的 BVOL 百分位（不含 t）。歷史不足 180 天或缺超過 10% 回傳 NaN。"""
    times = pd.date_range(t - pd.Timedelta(days=180), t - pd.Timedelta(days=1), freq="D")
    if bv.index[0] > times[0] - H:
        return float("nan")
    v = bv.reindex(times - H).dropna()
    return float(np.percentile(v, pct)) if len(v) >= 162 else float("nan")


def o_trade(data, base: str, t: pd.Timestamp, kind: str, short_k: float, wing_k: float) -> dict | None:
    """t 進場（08:00 UTC），7 天後到期。結算價 = 含到期前 30 分鐘那根 1h 的收盤（07:00 開、08:00 收）。"""
    bars, bv = data[base]
    exp = t + pd.Timedelta(days=7)
    S, ST, v = bars.close_at(t), bars.close_at(exp), bvol_at(bv, t)
    if not (np.isfinite(S) and np.isfinite(ST) and np.isfinite(v)) or t >= END:
        return None
    a = o_position(S, ST, v, kind, short_k, wing_k, 3.0)
    b = o_position(S, ST, v, kind, short_k, wing_k, 6.0)
    k0, k1 = bars.idx(t - H), bars.idx(exp - H)
    rv = float(np.sqrt(np.sum(np.diff(np.log(bars.close[k0:k1 + 1])) ** 2) / (7 / 365)) * 100)
    return {"symbol": base, "side": 1 if kind == "O3" else -1, "time": t, "exit_t": exp, "entry": S, "exit": ST,
            "bvol": v, "rv": rv, "premium": a["premium"], "one_r": a["one_r"], "fees": a["fees"],
            "r": a["r"], "fee_r": a["fee_r"], "r_net": a["r_net"], "r_slip2": b["r_net"]}


def fridays() -> pd.DatetimeIndex:
    return pd.date_range("2023-06-23 08:00", "2026-11-27 08:00", freq="7D", tz="UTC")


def run_o(data, kind: str, short_k: float = 0.0, wing_k: float = 2.0, pct: float | None = None) -> pd.DataFrame:
    rows = []
    for t in fridays():
        for base in data:
            if pct is not None:
                v, thr = bvol_at(data[base][1], t), o3_threshold(data[base][1], t, pct)
                if not (np.isfinite(v) and np.isfinite(thr) and v < thr):
                    continue
            r = o_trade(data, base, t, kind, short_k, wing_k)
            if r:
                rows.append(r)
    return pd.DataFrame(rows)


def control_o(data, kind: str, short_k: float, wing_k: float, trades: pd.DataFrame, seed: int) -> pd.DataFrame:
    """同幣、同一年、隨機週一到週四 08:00 進場，結構相同、抱 7 天；筆數相同。"""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-06-21 08:00", "2026-11-26 08:00", freq="D", tz="UTC")
    days = days[days.dayofweek < 4]
    rows = []
    for (base, year), g in trades.groupby(["symbol", trades["time"].dt.year]):
        cands = [r for r in (o_trade(data, base, t, kind, short_k, wing_k) for t in days[days.year == year]) if r]
        pick = rng.choice(len(cands), size=len(g), replace=len(g) > len(cands))
        rows += [cands[i] for i in pick]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- S

def s1_signal(d: pd.DataFrame, thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = d["close"].to_numpy(float)
    return c <= thr, c >= 0.999, np.ones(len(c))      # 進場訊號、出場訊號、錨（= 1）


def s2_signal(d: pd.DataFrame, disc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """錨 = 前 720 小時（不含本根）收盤中位數；要滿 30 天歷史且至少 648 根。出場 = 收盤回到當下的中位數。"""
    s = pd.Series(d["close"].to_numpy(float), index=pd.DatetimeIndex(d["time"]))
    med = s.rolling("720h", closed="left", min_periods=648).median()
    med[s.index < s.index[0] + pd.Timedelta(hours=720)] = np.nan
    m, c = med.to_numpy(), s.to_numpy()
    return c <= m * (1 - disc), c >= m, m


def s_trades(sym: str, d: pd.DataFrame, sig, ex, anchor, adv: Adv, max_h: int = 720) -> list[dict]:
    """收盤出訊號、下一根開盤成交（進出場都是）。下一根隔超過 24 小時（停止交易）就不進場。
    資料結束還沒出場：用最後收盤價估值並標記 open。"""
    t = pd.DatetimeIndex(d["time"])
    o, c, n = d["open"].to_numpy(float), d["close"].to_numpy(float), len(d)
    rows, k = [], 0
    for i in np.flatnonzero(sig):
        if i < k or i + 1 >= n:
            continue
        e = i + 1
        if t[e] < START or t[e] >= END or t[e] - t[i] > pd.Timedelta(hours=24):
            continue
        x, px, open_ = None, None, False
        for m in range(e, n):
            if t[m] >= t[e] + pd.Timedelta(hours=max_h):
                x, px = m, o[m]
                break
            if ex[m] and m + 1 < n:
                x, px = m + 1, o[m + 1]
                break
        if x is None:
            x, px, open_ = n - 1, c[n - 1], True
        exit_t = t[x] + (H if open_ else pd.Timedelta(0))
        seg = slice(i, x if not open_ else n)
        rel = c[seg] / anchor[seg] - 1
        rows.append({"symbol": sym, "side": 1, "time": t[e], "exit_t": exit_t, "entry": o[e], "exit": px,
                     "open": open_, "signal_t": t[i] + H, "depth_pct": float(np.nanmin(rel) * 100),
                     "hours": float((exit_t - t[e]) / H), "ret_pct": (px / o[e] - 1) * 100,
                     "gap_hours": float(t[i:x + 1].to_series().diff().max() / H),
                     **dir_costs(1, o[e], px, 0.02, SPOT_FEE, slippage_bps(adv(t[e])))})
        k = x
    return rows


def s_context(kind: str) -> dict:
    usd = {}
    if kind == "S2":   # 成交額以 ETH／SOL／BTC 計價，乘上當小時的 USDT 價
        usd = {"WBETHETH": "ETHUSDT", "BNSOLSOL": "SOLUSDT", "WBTCBTC": "BTCUSDT"}
    ctx = {}
    for sym in (D.STABLES if kind == "S1" else D.WRAPPED):
        d = D.spot(sym)
        px = 1.0
        if sym in usd:
            ref = D.perp(usd[sym]).set_index("time")["close"]
            px = ref.reindex(pd.DatetimeIndex(d["time"]), method="ffill").to_numpy(float)
        ctx[sym] = (d, Adv(d, px))
    return ctx


def run_s(ctx, kind: str, param: float) -> pd.DataFrame:
    fn = s1_signal if kind == "S1" else s2_signal
    rows = []
    for sym, (d, adv) in ctx.items():
        rows += s_trades(sym, d, *fn(d, param), adv)
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def control_s(ctx, trades: pd.DataFrame, seed: int) -> pd.DataFrame:
    """同標的、做多、同持有時間、同一年隨機一根開盤進場。"""
    rng = np.random.default_rng(seed)
    rows = []
    for tr in trades.itertuples():
        d, adv = ctx[tr.symbol]
        t = pd.DatetimeIndex(d["time"])
        o = d["open"].to_numpy(float)
        hold = pd.Timedelta(hours=max(tr.hours, 1.0))
        cand = np.flatnonzero((t.year == tr.time.year) & (t >= START) & (t < END) & (t + hold <= t[-1]))
        if not len(cand):
            cand = np.flatnonzero((t >= START) & (t < END) & (t + hold <= t[-1]))
        e = int(rng.choice(cand))
        x = int(t.searchsorted(t[e] + hold))
        rows.append({"symbol": tr.symbol, "side": 1, "time": t[e], "exit_t": t[x],
                     **dir_costs(1, o[e], o[x], 0.02, SPOT_FEE, slippage_bps(adv(t[e])))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D1

def expiry_of(contract: str) -> pd.Timestamp:
    return pd.to_datetime(contract.split("_")[1], format="%y%m%d").tz_localize("UTC") + 8 * H


def d1_frames(quarterly: pd.DataFrame, perp: pd.DataFrame, qv: pd.DataFrame | None = None) -> list[dict]:
    """每個合約一張表（index = 收盤時間）：q、p、價差 s、該合約自己前 168 小時的平均與標準差（不含本根）。
    異常處理：每個合約上市後前 24 根丟掉（首小時有壞價）。front = 上一個到期日到自己到期日之間。"""
    p = perp.set_index("time")["close"]
    out, prev_exp = [], None
    for c in sorted(quarterly["contract"].unique(), key=expiry_of):
        g = quarterly[quarterly["contract"] == c].sort_values("time").iloc[24:]
        exp = expiry_of(c)
        q = g.set_index("time")["close"]
        f = pd.DataFrame({"q": q, "p": p.reindex(q.index)}).dropna()
        f = f[(f["q"] > 0) & (f["p"] > 0)]
        f.index = f.index + H
        f["s"] = f["q"] / f["p"] - 1
        roll = f["s"].rolling("168h", closed="left", min_periods=151)
        f["mean"], f["sd"] = roll.mean(), roll.std()
        lo = (prev_exp if prev_exp is not None else START) + pd.Timedelta(hours=24)
        hi = exp - pd.Timedelta(hours=24)
        f["ok"] = (f.index >= lo) & (f.index <= hi) & (f.index < END)
        adv = None
        if qv is not None:
            adv = qv[qv["contract"] == c].set_index("time")["quote_volume"].sort_index()
        out.append({"contract": c, "f": f, "lo": lo, "hi": hi, "adv": adv})
        prev_exp = exp
    return out


def d1_signal(f: pd.DataFrame, z: float) -> np.ndarray:
    """+1 = 做多季度做空永續，-1 = 反向，0 = 不做。"""
    dev = f["s"] - f["mean"]
    hit = (dev.abs() >= z * f["sd"]) & (dev.abs() >= 0.0015) & (f["sd"] > 0) & f["ok"]
    return np.where(hit, -np.sign(dev.fillna(0)), 0).astype(int)


def d1_leg_trade(sym, fr, f, adv_q, adv_p: Adv, fund, e: int, x: int, side: int) -> dict:
    t0, t1 = f.index[e], f.index[x]
    q0, q1, p0, p1 = f["q"].iat[e], f["q"].iat[x], f["p"].iat[e], f["p"].iat[x]
    ret = side * (q1 / q0 - 1) - side * (p1 / p0 - 1)
    r = ret / 0.01
    fee_r = -PERP_FEE * ((1 + q1 / q0) + (1 + p1 / p0)) / 0.01
    vq = float("nan")
    if adv_q is not None:
        hist = adv_q[(adv_q.index <= t0 - pd.Timedelta(days=1)) & (adv_q.index > t0 - pd.Timedelta(days=31))]
        vq = float(hist.mean()) if len(hist) else float("nan")
    slip = -2 * (slippage_bps(vq) + slippage_bps(adv_p(t0))) / 1e4 / 0.01
    fund_r = float(funding_r_many(fund, [t0], [t1], [-side], [0.01])[0])
    return {"symbol": sym, "side": side, "time": t0, "exit_t": t1, "contract": fr["contract"],
            "spread_entry_bp": f["s"].iat[e] * 1e4, "spread_exit_bp": f["s"].iat[x] * 1e4,
            "r": r, "fee_r": fee_r, "slip_r": slip, "funding_r": fund_r,
            "r_net": r + fee_r + slip + fund_r, "r_slip2": r + fee_r + 2 * slip + fund_r}


def d1_trades(sym: str, frames: list[dict], z: float, adv_p, fund) -> list[dict]:
    """訊號的下一根收盤成交；回到平均（下一根收盤出）、滿 72 小時或到期前 24 小時出。"""
    rows = []
    for fr in frames:
        f = fr["f"]
        if f.empty:
            continue
        sig = d1_signal(f, z)
        s, mean, ok, t = f["s"].to_numpy(), f["mean"].to_numpy(), f["ok"].to_numpy(), f.index
        n, busy = len(f), 0
        for i in np.flatnonzero(sig):
            e = i + 1
            if i < busy or e >= n or not ok[e] or t[e] - t[i] != H:
                continue
            side = int(sig[i])
            last = min(int(t.searchsorted(fr["hi"], side="right")), int(t.searchsorted(END))) - 1
            x, m = None, e
            while m <= last:
                if t[m] >= t[e] + pd.Timedelta(hours=72):
                    x = m
                    break
                if side * (s[m] - mean[m]) >= 0 and m + 1 <= last:
                    x = m + 1
                    break
                m += 1
            if x is None:
                x = last
            if x <= e:
                continue
            rows.append(d1_leg_trade(sym, fr, f, fr["adv"], adv_p, fund, e, x, side))
            busy = x
    return rows


def d1_context() -> dict:
    ctx = {}
    for base in ("BTC", "ETH"):
        p = D.perp(f"{base}USDT")
        ctx[f"{base}USDT"] = (d1_frames(D.quarterly(base), p, D.quarterly_qv(base)), Adv(p), D.funding(f"{base}USDT"))
    return ctx


def run_d1(ctx, z: float) -> pd.DataFrame:
    rows = []
    for sym, (frames, adv, fund) in ctx.items():
        rows += d1_trades(sym, frames, z, adv, fund)
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def control_d1(ctx, trades: pd.DataFrame, seed: int) -> pd.DataFrame:
    """同幣、同方向、同持有時間、同一年隨機進場（front 合約、避開換約前後 24 小時）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for tr in trades.itertuples():
        frames, adv, fund = ctx[tr.symbol]
        hold = tr.exit_t - tr.time
        cands = []
        for k, fr in enumerate(frames):
            f = fr["f"]
            t = f.index
            if f.empty:
                continue
            good = np.flatnonzero(f["ok"].to_numpy() & (t.year == tr.time.year) & (t + hold <= min(fr["hi"], t[-1])))
            cands += [(k, int(e)) for e in good]
        k, e = cands[int(rng.integers(len(cands)))]
        fr = frames[k]
        x = int(fr["f"].index.searchsorted(fr["f"].index[e] + hold))
        rows.append(d1_leg_trade(tr.symbol, fr, fr["f"], fr["adv"], adv, fund, e, x, tr.side))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 期現套利（描述）

def cash_and_carry() -> pd.DataFrame:
    """每個合約成為 front 後約 7 天：買現貨、賣季度、抱到交割。扣 4 次手續費（現貨 10bp×2、合約 5bp×2）。"""
    rows = []
    for base in ("BTC", "ETH"):
        q, sp = D.quarterly(base), Bars(D.spot(f"{base}USDT"))
        prev = None
        for c in sorted(q["contract"].unique(), key=expiry_of):
            g = q[q["contract"] == c].set_index("time")["close"]
            exp = expiry_of(c)
            t = (prev if prev is not None else g.index[0].ceil("D") + 8 * H) + pd.Timedelta(days=7)
            prev = exp
            F, S = g.get(t - H), sp.close_at(t)
            if F is None or not np.isfinite(S) or t >= END:
                continue
            days = (exp - t) / pd.Timedelta(days=1)
            basis = F / S - 1
            net = basis - 2 * SPOT_FEE - 2 * PERP_FEE
            rows.append({"symbol": base, "contract": c, "entry_t": t, "expiry": exp, "days": days, "basis_pct": basis * 100,
                         "net_pct": net * 100, "annual_net_pct": net * 365 / days * 100,
                         "annual_net_with_slip_pct": (net - 0.0004) * 365 / days * 100,
                         "delivered": bool(exp < END), "usd_on_250": net * 250})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 關卡與彙總

def max_dd_r(tr: pd.DataFrame) -> float:
    eq = np.concatenate([[0.0], np.cumsum(tr.sort_values("exit_t", kind="stable")["r_net"].to_numpy(float))])
    return float((eq - np.maximum.accumulate(eq)).min())


def summarise(name: str, tr: pd.DataFrame, controls: list, neighbors: list, save: bool = True) -> tuple[dict, dict]:
    res = evaluate(tr, random_baseline=controls, neighbors=neighbors, cfg=GateConfig(family_trials=FAMILY[name]))
    c = res["checks"]
    halves = c["halves"]["value"]
    years = {int(y): (round(float(g.mean()), 3), int(len(g))) for y, g in tr.groupby(tr["time"].dt.year)["r_net"]}
    row = {"config": name, "period": f"{tr['time'].min():%Y-%m-%d}~{tr['time'].max():%Y-%m-%d}",
           "events": c["n_clusters"]["value"], "trades": len(tr), "win_rate": float((tr["r_net"] > 0).mean()),
           "gross_r": float(tr["r"].mean()), "net_r": float(tr["r_net"].mean()), "r_slip2": float(tr["r_slip2"].mean()),
           "first_half_r": halves[0], "second_half_r": halves[1],
           "r_by_year": " ".join(f"{y}:{m:+.3f}({n})" for y, (m, n) in years.items()),
           "control_means": " ".join(f"{x['r_net'].mean():+.3f}" for x in controls),
           "neighbour_means": " ".join(f"{x['r_net'].mean():+.3f}({len(x)})" for x in neighbors),
           "worst_t": min(cluster_t_values(tr, "r_net").values()), "single_p": c["family_p"]["p"],
           "family_trials": FAMILY[name], "family_p": c["family_p"]["value"], "worst_trade_r": float(tr["r_net"].min()),
           "max_dd_r": max_dd_r(tr), "failed_checks": " ".join(res["failed"]), "skipped": " ".join(res["skipped"]),
           "verdict": res["verdict"]}
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        tr.to_csv(OUT / f"{name}_trades.csv", index=False)
        for i, x in enumerate(controls):
            x.to_csv(OUT / f"{name}_control{i}.csv", index=False)
        for i, x in enumerate(neighbors):
            x.to_csv(OUT / f"{name}_neighbor{i}.csv", index=False)
        (OUT / f"{name}_gate.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return row, res


def o_report(tr: pd.DataFrame) -> dict:
    wk = tr.groupby("time")["r_net"].sum()
    return {"avg_premium_pct_of_spot": float((tr["premium"] / tr["entry"]).mean() * 100),
            "avg_implied": float(tr["bvol"].mean()), "avg_realised": float(tr["rv"].mean()),
            "worst_week": str(wk.idxmin().date()), "worst_week_sum_r": float(wk.min()),
            "avg_1r_pct_of_spot": float((tr["one_r"] / tr["entry"]).mean() * 100),
            "min_r_gross": float(tr["r"].min())}


def smallest_trade(data) -> dict:
    """最後一個週五的價格與 BVOL：最小口數的名目、權利金、最大虧損、保證金（賣腿各收名目 15%+權利金，保護腿不抵銷）。"""
    out = {}
    t = fridays()[-1]
    for base, qty in (("BTC", 0.01), ("ETH", 0.1)):
        bars, bv = data[base]
        S, v = bars.close_at(t), bvol_at(bv, t)
        for kind, sk, wk in (("O1", 0.0, 2.0), ("O2", 1.0, 2.0), ("O3", 0.0, 0.0)):
            T = 7 / 365
            legs = o_legs(S, v / 100 * np.sqrt(T), kind, sk, wk)
            pr = [bs_price(S, K, T, (v + (3 if q > 0 else -3)) / 100, c) for q, K, c in legs]
            pos = o_position(S, S, v, kind, sk, wk, 3.0)
            paid = sum(p for (q, _, _), p in zip(legs, pr) if q > 0)
            got = sum(p for (q, _, _), p in zip(legs, pr) if q < 0)
            margin = paid if kind == "O3" else sum(0.15 * S + p for (q, _, _), p in zip(legs, pr) if q < 0) + paid - got
            out[f"{kind}_{base}"] = {"qty": qty, "spot": S, "notional": S * qty, "net_premium": abs(paid - got) * qty,
                                     "max_loss": pos["one_r"] * qty, "margin": margin * qty,
                                     "margin_pct_of_500": margin * qty / 5}
    return out


def main() -> None:
    D.stage()
    rows, extra = [], {}

    ec = e_context()
    for name, base, neigh in (("E1", (24, 0), [(12, 0), (48, 0)]), ("E2", (24, 4), [(12, 4), (24, 1)])):
        tr = run_e(ec, name, *base)
        ctr = [control_e(ec, name, tr, SEED + i) for i in range(DRAWS)]
        rows.append(summarise(name, tr, ctr, [run_e(ec, name, *p) for p in neigh])[0])

    oc = {b: o_data(b) for b in ("BTC", "ETH")}
    o_cfg = (("O1", 0.0, 2.0, None, [dict(wing_k=1.5), dict(wing_k=2.5)]),
             ("O2", 1.0, 2.0, None, [dict(short_k=0.75), dict(short_k=1.25)]),
             ("O3", 0.0, 0.0, 20, [dict(pct=10), dict(pct=30)]))
    for name, sk, wk, pct, neigh in o_cfg:
        tr = run_o(oc, name, sk, wk, pct)
        ctr = [control_o(oc, name, sk, wk, tr, SEED + i) for i in range(DRAWS)]
        if name == "O3":   # 第 6 個對照：不看 BVOL、每週都買（和訊號同一段期間，即 180 天歷史滿了之後）
            every = run_o(oc, "O3", 0.0, 0.0)
            start = min(t for t in fridays() if np.isfinite(o3_threshold(oc["BTC"][1], t, 20)))
            ctr.append(every[every["time"] >= start].reset_index(drop=True))
        nb = [run_o(oc, name, **{"short_k": sk, "wing_k": wk, "pct": pct, **p}) for p in neigh]
        rows.append(summarise(name, tr, ctr, nb)[0])
        extra[name] = o_report(tr)
    extra["smallest_trade"] = smallest_trade(oc)

    for name, base, neigh in (("S1", 0.995, [0.993, 0.997]), ("S2", 0.005, [0.004, 0.0075])):
        sc = s_context(name)
        tr = run_s(sc, name, base)
        rows.append(summarise(name, tr, [control_s(sc, tr, SEED + i) for i in range(DRAWS)],
                              [run_s(sc, name, p) for p in neigh])[0])
        tr[["symbol", "signal_t", "time", "exit_t", "hours", "depth_pct", "ret_pct", "r_net", "open", "gap_hours"]].to_csv(
            OUT / f"{name}_events.csv", index=False)

    dc = d1_context()
    tr = run_d1(dc, 2.5)
    rows.append(summarise("D1", tr, [control_d1(dc, tr, SEED + i) for i in range(DRAWS)],
                          [run_d1(dc, 2.0), run_d1(dc, 3.0)])[0])

    cc = cash_and_carry()
    cc.to_csv(OUT / "cash_and_carry.csv", index=False)
    (OUT / "extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=1, default=str))
    CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CSV, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(pd.DataFrame(rows).T.to_string())
    print(json.dumps(extra, indent=1, default=str))
    print(cc.to_string())


if __name__ == "__main__":
    main()
