"""幣安非加密幣合約的波段策略 20 組（只做研究）。規格：docs/prereg/prereg_tradfi_swing_20261230.md。

python -m research.tradfi_swing --baseline 維加斯帳本.csv.gz [--out 逐筆檔資料夾]
摘要寫到 reports/signals/tradfi_swing_*_20261230.csv。不寫實驗帳本。
"""

from __future__ import annotations

import argparse
import functools
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from research import tradfi_swing_data as data
from research.tradfi_swing_data import COUNTRY, FX, STOCKS, next_open

FEE = 5e-4
MAIN_START = pd.Timestamp("2014-01-01")
STOCK_START = pd.Timestamp("2015-01-01")   # 2015 名單：A4、C
PRE_END = pd.Timestamp("2014-01-01")
SEED = 20261230
DRAWS = 20
OUTDIR = Path("reports/signals")

# 每邊滑價 bp；沒列的（大型股、其他 ETF）5
SLIP = {"SPY": 1, "QQQ": 1, "GC=F": 1, "SI=F": 3, "PL=F": 3, "PA=F": 3, "HG=F": 3, "USO": 3, "BNO": 3, "UNG": 3,
        "SOXL": 3, "SOXS": 3, "TQQQ": 3, "SQQQ": 3, "UVXY": 6, **dict.fromkeys(FX, 4)}
# 多單每日資金費率 bp（負 = 空單付）
FUND = {"SPY": -0.7, "QQQ": 0.6, "GC=F": 3.3, "SI=F": 5.1, "PL=F": 4.6, "PA=F": 5.1, "HG=F": 3.1, "USO": -6.9, "BNO": -7.3,
        "UNG": 17.9, "SOXL": 4.2, "SOXS": -1.7, "TQQQ": 1.4, "SQQQ": -0.3, "UVXY": -3.5}
FAMILY = {"A": 13, "B": 4, "C": 3, "E": 2, "F": 2, "G": 8, "H": 19, "I": 22}


def funding_bps(sym: str, side: int) -> float:
    """每個曆日要付的 bp。空單只付不收；指數多單至少 1bp。"""
    if sym in FX:
        return 3.0
    if sym == "UVXY" and side < 0:
        return 11.3
    if sym not in FUND:
        return 3.0 if side > 0 else 2.0
    f = FUND[sym]
    if side > 0:
        return max(f, 1.0) if sym in ("SPY", "QQQ") else f
    return max(-f, 0.0)


def cost_frac(sym: str, side: int, days: float, slip_mult: float = 1.0) -> float:
    """一腿進出的總成本（佔該腿名目）。"""
    return 2 * (FEE + slip_mult * SLIP.get(sym, 5) / 1e4) + days * funding_bps(sym, side) / 1e4


# ---------------------------------------------------------------- 指標

def atr20(d: pd.DataFrame) -> pd.Series:
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1, skipna=False)
    return tr.rolling(20).mean()


def rsi2(c: pd.Series) -> pd.Series:
    d = c.diff()
    up, dn = (s.ewm(alpha=0.5, adjust=False).mean() for s in (d.clip(lower=0), (-d).clip(lower=0)))
    return (100 - 100 / (1 + up / dn)).where(c.notna() & d.notna())


def sma(c: pd.Series, n: int) -> pd.Series:
    return c.rolling(n).mean()


def day_no(ix: pd.DatetimeIndex) -> np.ndarray:
    return ix.values.astype("datetime64[D]").astype(np.int64)


# ---------------------------------------------------------------- 單腿引擎

@dataclass
class Leg:
    """一個商品：sig = 訊號日的方向；end = 最晚出場（決定）日的索引，-1 = 放不下；exl/exs = 提早出場條件。"""

    sym: str
    ix: pd.DatetimeIndex
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    atr: np.ndarray
    sig: np.ndarray
    end: np.ndarray
    exl: np.ndarray | None = None
    exs: np.ndarray | None = None
    prio: np.ndarray | None = None
    mult: float = 3.0              # 止損 = mult x ATR
    pct: float | None = None       # 或固定百分比（UVXY）


def make_leg(sym: str, d: pd.DataFrame, sig, end, **kw) -> Leg:
    a = {k: d[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    return Leg(sym, d.index, a["open"], a["high"], a["low"], a["close"], atr20(d).to_numpy(float),
               np.nan_to_num(np.asarray(sig, float)).astype(np.int8), np.asarray(end, np.int64), **kw)


def hold_end(n: int, hold: int, exit_open: bool) -> np.ndarray:
    """固定最長持有：整段放得下才給（避免資料尾端只留下已停損的單）。"""
    e = np.arange(n) + hold
    return np.where(e + int(exit_open) < n, e, -1)


def one_trade(g: Leg, i: int, s: int, entry_open: bool, exit_open: bool, end: int | None = None, days=None) -> dict | None:
    """i = 訊號日。停損從 i+1 根起看高低，跳空用開盤價。回傳 None = 資料不足。"""
    end = int(g.end[i]) if end is None else end
    n = len(g.c)
    if end <= i or i + 1 >= n:
        return None
    ei = i + 1 if entry_open else i
    e = g.o[i + 1] if entry_open else g.c[i]
    dist = g.pct * e if g.pct is not None else g.mult * g.atr[i]
    if not (np.isfinite(e) and e > 0 and np.isfinite(dist) and dist > 0):
        return None
    plan = end
    ex = g.exl if s > 0 else g.exs
    if ex is not None:
        hit = ex[i + 1:end + 1]
        if hit.any():
            plan = i + 1 + int(hit.argmax())
    xi = plan + int(exit_open)
    if xi >= n:
        return None
    stop = e - s * dist
    bad = (g.l[i + 1:plan + 1] <= stop) if s > 0 else (g.h[i + 1:plan + 1] >= stop)
    days = day_no(g.ix) if days is None else days
    if bad.any():
        k = i + 1 + int(bad.argmax())
        x = min(stop, g.o[k]) if s > 0 else max(stop, g.o[k])
        reason, moment = "stop", days[k] * 3 + 1
    else:
        k = xi
        x = g.o[xi] if exit_open else g.c[xi]
        reason, moment = "plan", days[xi] * 3 + (0 if exit_open else 2)
    if not np.isfinite(x):
        return None
    return {"symbol": g.sym, "side": s, "sig_t": g.ix[i], "time": g.ix[ei], "exit_t": g.ix[k], "plan_t": g.ix[plan],
            "entry_px": e, "exit_px": x, "risk_pct": dist / e, "r": s * (x / e - 1) / (dist / e), "reason": reason,
            "_in": days[ei] * 3 + (0 if entry_open else 2), "_out": moment}


def book(legs: dict[str, Leg], entry_open: bool, exit_open: bool, cap: int | None = None) -> list[dict]:
    """同一商品同時一張；cap = 同一訊號日最多幾筆新單（prio 小的優先）。"""
    cands = []
    for k, (sym, g) in enumerate(legs.items()):
        for i in np.flatnonzero(g.sig):
            cands.append((g.ix[i], 0.0 if g.prio is None else float(g.prio[i]), k, sym, int(i)))
    cands.sort(key=lambda t: t[:3])
    free, count, out = {}, {}, []
    days = {s: day_no(g.ix) for s, g in legs.items()}
    for date, _, _, sym, i in cands:
        if cap is not None and count.get(date, 0) >= cap:
            continue
        g = legs[sym]
        t = one_trade(g, i, int(g.sig[i]), entry_open, exit_open, days=days[sym])
        if t is None or t["_in"] < free.get(sym, -1):
            continue
        free[sym] = t["_out"]
        count[date] = count.get(date, 0) + 1
        out.append(t)
    return out


def add_costs(rows: list[dict]) -> pd.DataFrame:
    cols = ["symbol", "side", "sig_t", "time", "exit_t", "plan_t", "r", "r_net", "r_slip2", "risk_pct", "reason", "entry_px", "exit_px"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    days = (df["exit_t"] - df["time"]).dt.days.to_numpy()
    for col, mult in (("r_net", 1.0), ("r_slip2", 2.0)):
        c = np.array([cost_frac(s, d, n, mult) if "legs" not in df.columns else 0.0 for s, d, n in zip(df["symbol"], df["side"], days)])
        if "legs" in df.columns:  # 兩腿：各腿 (代號, 方向, 佔總名目比例)
            c = np.array([sum(w * cost_frac(s, d, n, mult) for s, d, w in lg) for lg, n in zip(df["legs"], days)])
        df[col] = df["r"] - c / df["risk_pct"]
    return df[cols + (["legs"] if "legs" in df.columns else [])]


# ---------------------------------------------------------------- A 短線超賣買回

def build_a1(px, syms, th=10) -> dict[str, Leg]:
    legs = {}
    for s in syms:
        d = px[s]
        c = d["close"]
        r = rsi2(c)
        legs[s] = make_leg(s, d, (r < th) & (c > sma(c, 200)), hold_end(len(d), 10, False),
                           exl=(c > sma(c, 5)).to_numpy(), prio=r.to_numpy())
    return legs


def build_a2(px, k=1.10) -> dict[str, Leg]:
    legs = {}
    v = px["^VIX"]["close"]
    vm = sma(v, 10)
    for s in ("SPY", "QQQ"):
        d = px[s]
        c = d["close"]
        vv, mm = v.reindex(d.index), vm.reindex(d.index)
        legs[s] = make_leg(s, d, (vv > k * mm) & (c > sma(c, 200)), hold_end(len(d), 10, False), exl=(vv < mm).to_numpy())
    return legs


def stock_panel(px) -> dict[str, pd.DataFrame]:
    """個股對齊 SPY 交易日曆（沒資料 = NaN）。"""
    cal = px["SPY"].index
    return {s: px[s].reindex(cal) for s in STOCKS if s in px}


def build_a4(px, th=10) -> dict[str, Leg]:
    return build_a1(stock_panel(px), [s for s in STOCKS if s in px], th)


def build_a5(px, th=5) -> dict[str, Leg]:
    legs = {}
    for s in FX:
        d = px[s]
        c = d["close"]
        r, m = rsi2(c), sma(c, 5)
        legs[s] = make_leg(s, d, np.where(r < th, 1, np.where(r > 100 - th, -1, 0)), hold_end(len(d), 10, True),
                           exl=(c > m).to_numpy(), exs=(c < m).to_numpy())
    return legs


# ---------------------------------------------------------------- B 日曆、C 個股、H、I、F

def months(ix: pd.DatetimeIndex) -> list[np.ndarray]:
    key = ix.year * 12 + ix.month
    return np.split(np.arange(len(ix)), np.flatnonzero(np.diff(key)) + 1)


def build_b1(px, d_in=0, d_out=0) -> dict[str, Leg]:
    """倒數第 2 個交易日收盤進、次月第 3 個交易日收盤出；d_in/d_out = 往後移幾日。"""
    legs = {}
    for s in ("SPY", "QQQ"):
        d = px[s]
        sig, end = np.zeros(len(d)), np.full(len(d), -1)
        ms = months(d.index)
        for a, b in itertools.pairwise(ms):
            i = a[-1] - 1 + d_in
            k = 2 + d_out
            if k < len(b) and i < len(d):
                sig[i], end[i] = 1, b[k]
        legs[s] = make_leg(s, d, sig, end)
    return legs


def build_b2(px, nth=5) -> dict[str, Leg]:
    d = px["SPY"]
    c, tlt = d["close"].to_numpy(), px["TLT"]["close"].reindex(d.index).to_numpy()
    sig, end = np.zeros(len(d)), np.full(len(d), -1)
    ms = months(d.index)
    for a, b in itertools.pairwise(ms):
        if len(b) < nth:
            continue
        i, p = b[-nth], a[-1]
        diff = c[i] / c[p] - tlt[i] / tlt[p]
        if np.isfinite(diff) and diff != 0:
            sig[i], end[i] = -np.sign(diff), b[-1]
    return {"SPY": make_leg("SPY", d, sig, end)}


def _rank_legs(panel, score: pd.DataFrame, rows, ends, top: int, long_high: bool, mult: float) -> dict[str, Leg]:
    n = len(score)
    sig = {s: np.zeros(n) for s in panel}
    end = np.full(n, -1)
    names = np.array(score.columns)
    for i, e in zip(rows, ends):
        v = score.iloc[i].to_numpy(float)
        ok = np.flatnonzero(np.isfinite(v))
        if len(ok) < 2 * top:
            continue
        order = ok[np.argsort(v[ok], kind="stable")]
        lo, hi = names[order[:top]], names[order[-top:]]
        end[i] = e
        for s in (hi if long_high else lo):
            sig[s][i] = 1
        for s in (lo if long_high else hi):
            sig[s][i] = -1
    return {s: make_leg(s, d, sig[s], end, mult=mult) for s, d in panel.items()}


def build_c(px, kind: str, top: int = 10, look: int = 5) -> dict[str, Leg]:
    panel = stock_panel(px)
    close = pd.DataFrame({s: d["close"] for s, d in panel.items()})
    ix = close.index
    if kind == "rev":   # 每週最後一個交易日
        iso = ix.isocalendar()
        key = (iso["year"] * 100 + iso["week"]).to_numpy()
        last = np.r_[np.flatnonzero(np.diff(key)), len(ix) - 1]
        score = close / close.shift(look) - 1
        return _rank_legs(panel, score, last[:-1], last[1:], top, False, 3.0)
    me = np.array([m[-1] for m in months(ix)])
    if kind == "mom":
        m = close.iloc[me]
        score = pd.DataFrame(np.nan, ix, close.columns)
        score.iloc[me] = (m.shift(1) / m.shift(12) - 1).to_numpy()
    else:
        high = pd.DataFrame({s: d["high"] for s, d in panel.items()})
        score = close / high.rolling(252).max()
    return _rank_legs(panel, score, me[:-1], me[1:], top, True, 3.0 * np.sqrt(5))


H_SYMS = ["SI=F", "PL=F", "PA=F", "HG=F", "USO", "UNG"]


def build_h(px, k=2.5) -> dict[str, Leg]:
    legs = {}
    for s in H_SYMS:
        d = px[s]
        c = d["close"]
        r5 = c / c.shift(5) - 1
        thr = k * c.pct_change().rolling(60).std().shift(5) * np.sqrt(5)   # 前 60 日 = 不含這 5 天
        legs[s] = make_leg(s, d, np.where(r5 > thr, -1, np.where(r5 < -thr, 1, 0)), hold_end(len(d), 5, next_open(s)))
    return legs


def build_i(px, look=252) -> dict[str, Leg]:
    legs = {}
    for s in FX:
        d = px[s]
        c = d["close"]
        me = np.array([m[-1] for m in months(d.index)])
        sig, end = np.zeros(len(d)), np.full(len(d), -1)
        mom = np.sign(c / c.shift(look) - 1).to_numpy()
        for i, e in itertools.pairwise(me):
            if e + 1 < len(d):
                sig[i], end[i] = np.nan_to_num(mom[i]), e
        legs[s] = make_leg(s, d, sig, end, mult=3.0 * np.sqrt(5))
    return legs


def build_f(px, kind: str, th: float) -> dict[str, Leg]:
    d = px["UVXY"]
    ratio = (px["^VIX"]["close"] / px["^VIX3M"]["close"]).reindex(d.index)
    if kind == "F1":
        sig = ratio < th
    else:
        sig = (ratio.shift().rolling(10, min_periods=1).max() > 1.00) & (ratio < th)
    ex = (ratio > 1.00).to_numpy()
    return {"UVXY": make_leg("UVXY", d, -sig.astype(float), hold_end(len(d), 20, False), exs=ex, pct=0.20)}


# ---------------------------------------------------------------- G 配對

PAIRS = {"G1": ("GC=F", "SI=F", "GLD", "SLV"), "G2": ("PL=F", "GC=F", "PPLT", "GLD"),
         "G3": ("BNO", "USO", None, None), "G4": ("QQQ", "SPY", None, None)}


def roll_flags(px, fut: str, etf: str) -> pd.Series:
    """期貨與 ETF 同一段日期的報酬差超過 3% = 換月或壞資料。"""
    x = pd.concat([px[fut]["close"], px[etf]["close"]], axis=1, join="inner").pct_change()
    return (x.iloc[:, 0] - x.iloc[:, 1]).abs() > 0.03


@dataclass
class Pair:
    name: str
    a: str
    b: str
    d: pd.DataFrame          # ao, ac, bo, bc
    z: np.ndarray
    sd: np.ndarray
    sig: np.ndarray
    flagged: int
    entry_open: bool


def build_g(px, name: str, zin: float = 2.0, entry_open: bool | None = None) -> Pair:
    a, b, ea, eb = PAIRS[name]
    d = pd.concat([px[a][["open", "close"]].rename(columns={"open": "ao", "close": "ac"}),
                   px[b][["open", "close"]].rename(columns={"open": "bo", "close": "bc"})], axis=1, join="inner")
    x = np.log(d["ac"] / d["bc"])
    sd = x.rolling(60).std()
    z = ((x - x.rolling(60).mean()) / sd).to_numpy()
    sig = np.where(z >= zin, -1, np.where(z <= -zin, 1, 0))
    flagged = 0
    if ea:
        bad = (roll_flags(px, a, ea).reindex(d.index).eq(True) | roll_flags(px, b, eb).reindex(d.index).eq(True)).to_numpy()
        flagged = int((bad & (sig != 0) & (d.index >= MAIN_START)).sum())
        sig = np.where(bad, 0, sig)
    return Pair(f"{a}/{b}", a, b, d, z, sd.to_numpy(), sig, flagged, next_open(a) if entry_open is None else entry_open)


def pair_trade(p: Pair, i: int, s: int, days=None) -> dict | None:
    """ratio = log(a/b)；s=+1 做多 a 空 b。出場：|z|<=0.5 或 20 日；收盤看逆向 1.5 個進場日標準差停損。"""
    exit_open = next_open(p.a)
    n = len(p.d)
    end = i + 20
    if end + int(exit_open) >= n or not (p.sd[i] > 0):
        return None
    ei = i + 1 if p.entry_open else i
    ao, ac, bo, bc = (p.d[k].to_numpy() for k in ("ao", "ac", "bo", "bc"))
    ea, eb = (ao[ei], bo[ei]) if p.entry_open else (ac[ei], bc[ei])
    dist = 1.5 * p.sd[i]
    move = s * (np.log(ac[i + 1:end + 1] / bc[i + 1:end + 1]) - np.log(ea / eb))
    stop, back = move <= -dist, np.abs(p.z[i + 1:end + 1]) <= 0.5
    hit = stop | back
    off = int(hit.argmax()) if hit.any() else len(hit) - 1
    plan = i + 1 + off
    xi = plan + int(exit_open)
    xa, xb = (ao[xi], bo[xi]) if exit_open else (ac[xi], bc[xi])
    r = s * ((xa / ea - 1) - (xb / eb - 1)) / dist
    days = day_no(p.d.index) if days is None else days
    return {"symbol": p.name, "side": s, "sig_t": p.d.index[i], "time": p.d.index[ei], "exit_t": p.d.index[xi],
            "plan_t": p.d.index[plan], "entry_px": ea / eb, "exit_px": xa / xb, "risk_pct": dist, "r": r,
            "reason": "stop" if stop[off] else ("back" if back[off] else "time"),
            "legs": ((p.a, s, 1.0), (p.b, -s, 1.0)),
            "_in": days[ei] * 3 + (0 if p.entry_open else 2), "_out": days[xi] * 3 + (0 if exit_open else 2)}


def pair_book(p: Pair) -> list[dict]:
    free, out, days = -1, [], day_no(p.d.index)
    for i in np.flatnonzero(p.sig):
        t = pair_trade(p, int(i), int(p.sig[i]), days)
        if t is None or t["_in"] < free:
            continue
        free = t["_out"]
        out.append(t)
    return out


# ---------------------------------------------------------------- E 兩檔槓桿 ETF 一起做空

E_PAIRS = {"E1": ("SOXL", "SOXS"), "E2": ("TQQQ", "SQQQ")}


def short_both(d: pd.DataFrame, i: int, end: int, stop: float, legs: tuple, entry_open: bool = False,
               only_first: bool = False) -> dict | None:
    """等金額放空兩檔（名目各半）；收盤時合計虧損達總名目 stop 就出場。only_first = 對照：只空多頭 ETF 那一半。"""
    ei = i + 1 if entry_open else i
    if end <= i or end >= len(d):
        return None
    e = d[["ao", "bo"] if entry_open else ["ac", "bc"]].to_numpy()[ei]
    path = d[["ac", "bc"]].to_numpy()[i + 1:end + 1] / e - 1
    pnl = -path[:, 0] / 2 if only_first else -path.sum(axis=1) / 2
    hit = pnl <= -stop + 1e-12
    off = int(hit.argmax()) if hit.any() else len(pnl) - 1
    k = i + 1 + off
    w = ((legs[0], -1, 0.5),) if only_first else ((legs[0], -1, 0.5), (legs[1], -1, 0.5))
    return {"symbol": "+".join(legs), "side": -1, "sig_t": d.index[i], "time": d.index[ei], "exit_t": d.index[k],
            "plan_t": d.index[end], "entry_px": np.nan, "exit_px": np.nan, "risk_pct": stop, "r": pnl[off] / stop,
            "reason": "stop" if hit[off] else "plan", "legs": w}


def e_panel(px, name: str) -> pd.DataFrame:
    a, b = E_PAIRS[name]
    return pd.concat([px[a][["open", "close"]].rename(columns={"open": "ao", "close": "ac"}),
                      px[b][["open", "close"]].rename(columns={"open": "bo", "close": "bc"})], axis=1, join="inner")


def e_book(px, name: str, stop: float = 0.15, entry_open: bool = False) -> list[dict]:
    d = e_panel(px, name)
    ms = months(d.index)
    out = [short_both(d, int(a[0]), int(b[0]), stop, E_PAIRS[name], entry_open) for a, b in itertools.pairwise(ms)]
    return [t for t in out if t]


# ---------------------------------------------------------------- 設定

def _single(builder, kw: dict, entry_open: bool | None = None, cap=None):
    def run(px, variant: bool = False):
        legs = builder(px, **kw)
        # 進場：期貨外匯隔日開盤，美股當日收盤；variant = 美股也改隔日開盤
        groups = {}
        for s, g in legs.items():
            groups.setdefault(next_open(s), {})[s] = g
        rows = []
        for nx, sub in groups.items():
            rows += book(sub, nx or variant, nx, cap)
        return rows, legs
    return run


def _pair(name, zin=2.0):
    def run(px, variant: bool = False):
        p = build_g(px, name, zin, True if variant else None)
        return pair_book(p), p
    return run


def _etf(name, stop=0.15):
    def run(px, variant: bool = False):
        return e_book(px, name, stop, variant), e_panel(px, name)
    return run


def configs() -> dict[str, tuple]:
    """代號 -> (主設定, [鄰近…])。"""
    c = {}
    single = lambda b, main, nbs, cap=None: (_single(b, main, cap=cap), [_single(b, {**main, **n}, cap=cap) for n in nbs])
    c["A1"] = single(build_a1, {"syms": ["SPY", "QQQ"]}, [{"th": 5}, {"th": 15}])
    c["A2"] = single(build_a2, {}, [{"k": 1.05}, {"k": 1.15}])
    c["A3"] = single(build_a1, {"syms": COUNTRY}, [{"th": 5}, {"th": 15}])
    c["A4"] = single(build_a4, {}, [{"th": 5}, {"th": 15}], cap=10)
    c["A5"] = single(build_a5, {}, [{"th": 3}, {"th": 10}])
    c["B1"] = single(build_b1, {}, [{"d_in": -1}, {"d_in": 1}, {"d_out": -1}, {"d_out": 1}])
    c["B2"] = single(build_b2, {}, [{"nth": 4}, {"nth": 6}])
    c["C1"] = single(build_c, {"kind": "mom"}, [{"top": 5}, {"top": 15}])
    c["C2"] = single(build_c, {"kind": "rev"}, [{"look": 3}, {"look": 10}])
    c["C3"] = single(build_c, {"kind": "high"}, [{"top": 5}, {"top": 15}])
    for e in ("E1", "E2"):
        c[e] = (_etf(e), [_etf(e, 0.10), _etf(e, 0.20)])
    c["F1"] = single(build_f, {"kind": "F1", "th": 0.92}, [{"th": 0.90}, {"th": 0.94}])
    c["F2"] = single(build_f, {"kind": "F2", "th": 0.95}, [{"th": 0.93}, {"th": 0.97}])
    for g in PAIRS:
        c[g] = (_pair(g), [_pair(g, 1.75), _pair(g, 2.25)])
    c["H1"] = single(build_h, {}, [{"k": 2.0}, {"k": 3.0}])
    c["I1"] = single(build_i, {}, [{"look": 126}, {"look": 189}])
    return c


US_CONFIGS = ["A1", "A2", "A3", "A4", "B1", "B2", "C1", "C2", "C3", "E1", "E2", "F1", "F2", "G3", "G4", "H1"]


def start_of(name: str) -> pd.Timestamp:
    return STOCK_START if name == "A4" or name[0] == "C" else MAIN_START


# ---------------------------------------------------------------- 對照

def controls(name: str, main: pd.DataFrame, ctx, px, rng) -> dict[str, list[dict]]:
    """每筆 20 個；回傳 {對照名稱: 交易}。"""
    fam = name[0]
    out: dict[str, list] = {"ctl": []}
    add = out["ctl"].append
    if fam == "G":
        for t in main.itertuples():
            i = ctx.d.index.get_loc(t.sig_t)
            for s in rng.choice((-1, 1), DRAWS):
                add(pair_trade(ctx, i, int(s)))
    elif fam == "E":
        ms = months(ctx.index)
        for _ in range(DRAWS):
            day = [int(rng.choice(m)) for m in ms]
            for a, b in itertools.pairwise(day):
                if ctx.index[a] >= MAIN_START:
                    add(short_both(ctx, a, b, 0.15, E_PAIRS[name], only_first=True))
    else:
        legs = ctx
        days = {s: day_no(g.ix) for s, g in legs.items()}
        run = lambda g, i, s, end=None: one_trade(g, i, s, next_open(g.sym), next_open(g.sym), end, days[g.sym])
        pools = {}
        if fam in "AF":
            lo = start_of(name)
            for s, g in legs.items():
                ok = (g.end >= 0) & (g.ix >= lo) & np.isfinite(g.atr) & np.isfinite(g.c)
                if fam == "A" and name != "A5":
                    ok &= (g.c > sma(pd.Series(g.c), 200).to_numpy())
                pools[s] = np.flatnonzero(ok)
        if fam == "C":
            alive = np.array([np.isfinite(g.c) & np.isfinite(g.atr) for g in legs.values()]).T
            names = list(legs)
        for t in main.itertuples():
            g = legs[t.symbol]
            i = g.ix.get_loc(t.sig_t)
            if fam in "AF":
                for k in rng.choice(pools[t.symbol], DRAWS):
                    add(run(g, int(k), t.side))
            elif fam == "B":
                length = int(g.end[i]) - i
                month = np.flatnonzero((g.ix.year == g.ix[i].year) & (g.ix.month == g.ix[i].month))
                pool = month[month + length <= month[-1]]
                for k in rng.choice(pool, DRAWS):
                    add(run(g, int(k), t.side, int(k) + length))
            elif fam == "C":
                for j in rng.choice(np.flatnonzero(alive[i]), DRAWS):
                    add(run(legs[names[j]], i, t.side, int(g.end[i])))
            else:  # H、I：同日期、方向隨機
                for s in rng.choice((-1, 1), DRAWS):
                    add(run(g, i, int(s)))
    out = {k: [x for x in v if x] for k, v in out.items()}
    out = {k: add_costs(v) for k, v in out.items()}
    if fam == "F":
        out["ctl_spy"] = spy_control(main, px)
    return out


def spy_control(main: pd.DataFrame, px) -> pd.DataFrame:
    """同一段持有期做多 SPY，名目放大到和 UVXY 同波動（進場前 60 日）。"""
    u, spy = px["UVXY"]["close"], px["SPY"]["close"]
    k = (u.pct_change().rolling(60).std() / spy.pct_change().reindex(u.index).rolling(60).std())
    out = main[["sig_t", "time", "exit_t", "plan_t", "risk_pct", "reason"]].copy()
    scale = k.reindex(out["time"]).to_numpy()
    ret = spy.reindex(out["exit_t"]).to_numpy() / spy.reindex(out["time"]).to_numpy() - 1
    days = (out["exit_t"] - out["time"]).dt.days.to_numpy()
    out["symbol"], out["side"] = "SPY", 1
    out["r"] = scale * ret / out["risk_pct"].to_numpy()
    for col, mult in (("r_net", 1.0), ("r_slip2", 2.0)):
        out[col] = out["r"] - scale * np.array([cost_frac("SPY", 1, n, mult) for n in days]) / out["risk_pct"].to_numpy()
    return out.dropna(subset=["r_net"])


# ---------------------------------------------------------------- 實際永續

def close_utc(sym: str, day: pd.Timestamp) -> pd.Timestamp:
    """標的收盤時刻（UTC，不帶時區）：美股 16:00 ET，期貨外匯 17:00 ET。"""
    t = day + pd.Timedelta(hours=17 if next_open(sym) else 16)
    return t.tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


def first_bar(k: pd.DataFrame, t: pd.Timestamp) -> int | None:
    """t 之後第一根 5 分 K；缺超過 1 小時視為沒資料。"""
    j = k.index.searchsorted(t)
    return int(j) if j < len(k) and k.index[j] - t <= pd.Timedelta(hours=1) else None


def fund_sum(f: pd.DataFrame, a: pd.Timestamp, b: pd.Timestamp) -> float:
    if not len(f):
        return np.nan
    t = f["time"].dt.tz_localize(None).dt.floor("s")
    return float(f["rate"][(t > a) & (t <= b)].sum())


def perp_trade(t, legs: tuple, stop: float | None, days: list, kl: dict, fd: dict) -> dict | None:
    """同一筆（訊號日、預定出場日相同）改用永續價格與實際資金費率。legs：(代號, 方向, 名目比例)。
    單腿：5 分 K 盤中停損；兩腿：每天收盤時刻看停損（和標的版一樣）。"""
    pos = []
    for s, _, _ in legs:
        k = kl.get(s)
        if k is None or not len(k):
            return None
        pos.append([first_bar(k, close_utc(s, d)) for d in [t.sig_t, *days]])
        if any(v is None for v in pos[-1]):
            return None
    px = [kl[s]["open"].to_numpy()[p] for (s, _, _), p in zip(legs, pos)]
    rp = t.risk_pct
    n = len(days)  # days = 進場後到預定出場日的每個交易日
    last = n
    x_px = [p[n] for p in px]
    x_t = [kl[s].index[p[n]] for (s, _, _), p in zip(legs, pos)]
    reason = "plan"
    if len(legs) == 1:
        s, side, _ = legs[0]
        k = kl[s].iloc[pos[0][0]:pos[0][n]]
        level = px[0][0] * (1 - side * rp)
        bad = (k["low"].to_numpy() <= level) if side > 0 else (k["high"].to_numpy() >= level)
        if bad.any():
            j = int(bad.argmax())
            o = k["open"].iloc[j]
            x_px, x_t, reason = [min(level, o) if side > 0 else max(level, o)], [k.index[j]], "stop"
        elif (side > 0 and px[0][n] <= level) or (side < 0 and px[0][n] >= level):
            reason = "stop"
    else:
        for d in range(1, n + 1):
            ra, rb = px[0][d] / px[0][0] - 1, px[1][d] / px[1][0] - 1
            bad = (legs[0][1] * (np.log(px[0][d] / px[1][d]) - np.log(px[0][0] / px[1][0])) <= -rp if stop is None
                   else -(ra + rb) / 2 <= -stop)
            if bad:
                last, reason = d, "stop"
                break
        x_px = [p[last] for p in px]
        x_t = [kl[s].index[p[last]] for (s, _, _), p in zip(legs, pos)]
    gross, cost, slip2 = 0.0, 0.0, 0.0
    for (s, side, w), p, ps, x, xt in zip(legs, px, pos, x_px, x_t):
        paid = fund_sum(fd[s], kl[s].index[ps[0]], xt)
        if not np.isfinite(paid):
            return None
        gross += w * side * (x / p[0] - 1)
        cost += w * (2 * (FEE + SLIP.get(s, 5) / 1e4) + side * paid)
        slip2 += w * 2 * SLIP.get(s, 5) / 1e4
    return {"symbol": t.symbol, "side": t.side, "time": kl[legs[0][0]].index[pos[0][0]], "exit_t": max(x_t), "r": gross / rp,
            "r_net": (gross - cost) / rp, "r_slip2": (gross - cost - slip2) / rp, "reason": reason, "sig_t": t.sig_t,
            "und_r": t.r, "und_r_net": t.r_net}


def perp_compare(name: str, main: pd.DataFrame, px, ctx) -> pd.DataFrame:
    kl, fd, rows = {}, {}, []
    if name[0] == "G":
        ix = ctx.d.index
    elif name[0] == "E":
        ix = ctx.index
    onboard = tradfi_onboard()   # 上架前的同名 K 線是別的東西（T、C、CVX、MDT… 以前是幣；CL 是原油）
    for t in main[main["plan_t"] >= "2025-12-01"].itertuples():
        legs = getattr(t, "legs", None) or ((t.symbol, t.side, 1.0),)
        if any(close_utc(s, t.sig_t) < onboard.get(data.perp_symbol(s), pd.Timestamp.max)
               or (s in STOCKS and s not in binance_stocks()) for s, _, _ in legs):
            continue
        if name[0] not in "GE":
            ix = ctx[t.symbol].ix
        for s, _, _ in legs:
            if s not in kl:
                kl[s] = data.fetch_perp(data.perp_symbol(s))
                fd[s] = funding(data.perp_symbol(s)) if len(kl[s]) else pd.DataFrame()
        days = list(ix[(ix > t.sig_t) & (ix <= t.plan_t)])
        r = perp_trade(t, legs, t.risk_pct if name[0] == "E" else None, days, kl, fd)
        if r:
            rows.append(r)
    return pd.DataFrame(rows)


def funding(sym: str) -> pd.DataFrame:
    """實際資金費率；快取沒涵蓋到 2026-11 就重抓。"""
    from denny_quant.costs import fetch_funding
    f = fetch_funding(sym)
    if len(f) and f["time"].max() < pd.Timestamp("2026-11-29", tz="UTC"):
        f = fetch_funding(sym, refresh=True)
    return f


# ---------------------------------------------------------------- 執行

def utc(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ("time", "exit_t"):
        out[c] = pd.to_datetime(out[c]).dt.tz_localize("UTC")
    return out


def period(df: pd.DataFrame, name: str, pre: bool = False) -> pd.DataFrame:
    if not len(df):
        return df
    return df[df["time"] < PRE_END] if pre else df[df["time"] >= start_of(name)]


def save(df: pd.DataFrame, path: Path) -> None:
    cols = ["symbol", "side", "time", "exit_t", "r_net", "r_slip2", "r"]
    extra = [c for c in ("sig_t", "risk_pct", "reason", "und_r", "und_r_net") if c in df.columns]
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.gz")
    (utc(df)[cols + extra] if len(df) else pd.DataFrame(columns=cols)).to_csv(tmp, index=False)
    os.replace(tmp, path)


_PX: dict = {}


def run_config(args) -> dict:
    name, out = args
    px = _PX or _PX.update(data.load_all()) or _PX
    rng = np.random.default_rng([SEED, sum(map(ord, name)), int(name[1])])
    main_fn, nb_fns = configs()[name]
    rows, ctx = main_fn(px)
    full = add_costs(rows)
    main, pre = period(full, name), period(full, name, True)
    res = {"name": name, "main": main, "pre": pre, "full": full,
           "controls": controls(name, main, ctx, px, rng),
           "neighbors": [period(add_costs(f(px)[0]), name) for f in nb_fns]}
    res["nopen"] = period(add_costs(main_fn(px, True)[0]), name) if name in US_CONFIGS else None
    res["flagged"] = ctx.flagged if name[0] == "G" else None
    res["perp"] = perp_compare(name, main, px, ctx)
    for tag, df in [("main", main), ("pre2014", pre), ("perp", res["perp"]), *res["controls"].items(),
                    *[(f"nb{k + 1}", d) for k, d in enumerate(res["neighbors"])],
                    *([("nextopen", res["nopen"])] if res["nopen"] is not None else [])]:
        save(df, out / f"{name}_{tag}.csv.gz")
    return res


def gate(res: dict, base: pd.DataFrame | None, family: int | None = None) -> dict:
    """validation_gate；商品 <= 5 的組把「拿掉前 5 大幣」換成每個商品（G：每個方向）都 > 0。"""
    from research.validation_gate import GateConfig, evaluate

    name, main = res["name"], utc(res["main"])
    cfg = GateConfig(family_trials=family or FAMILY[name[0]], risk=0.003, n_trials=2250)
    out = evaluate(main, baseline=base, random_baseline=[utc(c) for c in res["controls"].values()], cfg=cfg,
                   neighbors=[utc(n) for n in res["neighbors"]])
    key = "side" if name[0] == "G" else "symbol"
    if name[0] == "G" or main["symbol"].nunique() <= 5:
        m = main.groupby(key)["r_net"].mean()
        ok = bool((m > 0).all()) and (name[0] != "G" or len(m) == 2)
        out["checks"]["robust_drop_coins"] = {
            "label": "每個商品（方向）都 > 0", "value": float(m.min()), "threshold": "> 0", "passed": ok,
            "status": "pass" if ok else "fail", "detail": "、".join(f"{k} {v:+.4f}R" for k, v in m.items())}
        out["failed"] = [k for k, c in out["checks"].items() if c["status"] == "fail"]
        out["passed"] = not out["failed"] and not out["incomplete"]
        out["verdict"] = "PASS" if out["passed"] else ("FAIL " if out["failed"] else "INCOMPLETE ") + "、".join(
            out["checks"][k]["label"] for k in (out["failed"] or out["skipped"]))
    return out


def summary_row(res: dict, g: dict, base_note: str = "") -> dict:
    from research.validation_gate import cluster_t_values

    name, m = res["name"], res["main"]
    ck = g["checks"]
    x = m.sort_values("time", kind="stable")["r_net"].to_numpy()
    month = m.groupby(m["exit_t"].dt.strftime("%Y-%m"))["r_net"].sum()
    mean = lambda d: float(d["r_net"].mean()) if d is not None and len(d) else np.nan
    lo, sh = m[m["side"] > 0], m[m["side"] < 0]
    row = {"config": name, "n": len(m), "symbols": m["symbol"].nunique(), "months": m["time"].dt.strftime("%Y%m").nunique(),
           "mean_net_r": x.mean(), "mean_gross_r": m["r"].mean(), "win": (x > 0).mean(),
           "t_worst": min(cluster_t_values(utc(m), "r_net").values()), "p": ck["family_p"].get("p"),
           "family": FAMILY[name[0]], "p_x_family": ck["family_p"]["value"], "half1": x[: len(x) // 2].mean(),
           "half2": x[len(x) // 2:].mean(), "r_slip2": m["r_slip2"].mean(),
           **{f"{k}_mean": mean(v) for k, v in res["controls"].items()},
           "neighbors": "/".join(f"{mean(v):+.4f}" for v in res["neighbors"]),
           "neighbor_n": "/".join(str(len(v)) for v in res["neighbors"]),
           "vegas_corr": ck["baseline_corr"]["value"], "pre2014_n": len(res["pre"]), "pre2014_mean": mean(res["pre"]),
           "nextopen_n": None if res["nopen"] is None else len(res["nopen"]), "nextopen_mean": mean(res["nopen"]),
           "long_n": len(lo), "long_mean": mean(lo), "short_n": len(sh), "short_mean": mean(sh),
           "worst_trade": x.min(), "worst_month": month.idxmin(), "worst_month_r": month.min(),
           "perp_n": len(res["perp"]), "perp_mean": mean(res["perp"]),
           "und_same_mean": float(res["perp"]["und_r_net"].mean()) if len(res["perp"]) else np.nan,
           "gate": "PASS" if g["passed"] else "FAIL", "failed": ",".join(g["failed"]), "skipped": ",".join(g["skipped"])}
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="實盤維加斯帳本 csv(.gz)（symbol, side, time, exit_t, r_net）")
    ap.add_argument("--out", type=Path, default=Path("/mnt/project-files/reports/tradfi_swing_20261230"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    data.load_all()
    data.PERP_CACHE.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(a.baseline, parse_dates=["time", "exit_t"])
    names = list(configs())
    with ProcessPoolExecutor(a.workers) as ex:
        results = dict(zip(names, ex.map(run_config, [(n, a.out) for n in names])))
    rows, checks, years, extra = [], [], [], []
    listed = set(binance_stocks())
    for n, res in results.items():
        g = gate(res, base)
        rows.append(summary_row(res, g))
        checks += [{"config": n, "check": k, "status": c["status"], "value": c["value"], "detail": c["detail"]}
                   for k, c in g["checks"].items()]
        for y, v in res["main"].groupby(res["main"]["time"].dt.year)["r_net"]:
            years.append({"config": n, "year": y, "n": len(v), "mean_net_r": v.mean(), "sum_r": v.sum()})
        if res["flagged"] is not None:
            extra.append({"config": n, "item": "換月/壞資料而不進場的訊號日（2014 起）", "n": res["flagged"]})
        if n[0] == "C" or n == "A4":
            sub = res["main"][res["main"]["symbol"].isin(listed)]
            extra.append({"config": n, "item": f"只看幣安有合約的 {len(listed)} 檔", "n": len(sub), "mean_net_r": sub["r_net"].mean(),
                          "long": sub[sub["side"] > 0]["r_net"].mean(), "short": sub[sub["side"] < 0]["r_net"].mean()})
        if n[0] in "EF":
            m = res["main"]
            day = pd.Timestamp("2018-02-05")
            for t in m[(m["time"] <= day) & (m["exit_t"] >= day)].itertuples():
                extra.append({"config": n, "item": f"持有跨 2018-02-05：{t.time.date()}→{t.exit_t.date()} {t.reason}",
                              "n": 1, "mean_net_r": t.r_net})
            for mon in ("2018-02", "2020-03"):
                for col, lab in (("exit_t", "出場在"), ("time", "進場在")):
                    sub = m[m[col].dt.strftime("%Y-%m") == mon]
                    extra.append({"config": n, "item": f"{lab} {mon}", "n": len(sub), "mean_net_r": sub["r_net"].mean(),
                                  "sum_r": sub["r_net"].sum(), "worst": sub["r_net"].min()})
        # 只供參考的敏感度
        if n == "H1":
            flags = 0
            etf = {"SI=F": "SLV", "PL=F": "PPLT"}
            px = data.load_all()
            for s, e in etf.items():
                bad = roll_flags(px, s, e)
                for t in res["main"][res["main"]["symbol"] == s].itertuples():
                    flags += bool(bad[(bad.index <= t.sig_t)].iloc[-5:].any())
            extra.append({"config": n, "item": "H1 的白銀/鉑訊號 5 日窗內有換月/壞資料旗標（沒有排除）", "n": flags})
    # 有過的 A、C：併入以前的反轉指標／幣橫斷面組數再算
    for n, res in results.items():
        if n[0] == "A":
            g = gate(res, base, 121)
            extra.append({"config": n, "item": "家族改 121 組：p x 121", "mean_net_r": g["checks"]["family_p"]["value"]})
    pd.DataFrame(rows).to_csv(OUTDIR / "tradfi_swing_summary_20261230.csv", index=False)
    pd.DataFrame(checks).to_csv(OUTDIR / "tradfi_swing_gate_20261230.csv", index=False)
    pd.DataFrame(years).to_csv(OUTDIR / "tradfi_swing_years_20261230.csv", index=False)
    pd.DataFrame(extra).to_csv(OUTDIR / "tradfi_swing_extra_20261230.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 60, "display.max_colwidth", 200):
        print(pd.DataFrame(rows).set_index("config").T.to_string())
        print(pd.DataFrame(extra).to_string(index=False))


@functools.cache
def exchange_tradfi() -> dict[str, dict]:
    """幣安現在的非加密幣合約（www.binance.com 的 exchangeInfo）。"""
    import requests
    j = requests.get("https://www.binance.com/fapi/v1/exchangeInfo", timeout=60).json()
    return {x["symbol"]: x for x in j["symbols"] if x.get("contractType") == "TRADIFI_PERPETUAL" and x["status"] == "TRADING"}


def tradfi_onboard() -> dict[str, pd.Timestamp]:
    return {s: pd.Timestamp(x["onboardDate"], unit="ms") for s, x in exchange_tradfi().items()}


def binance_stocks() -> list[str]:
    """SP100_2015 裡現在有幣安股票合約的（CLUSDT 是原油，不是高露潔）。"""
    live = exchange_tradfi()
    return [s for s in STOCKS if live.get(data.perp_symbol(s), {}).get("underlyingType") == "EQUITY"]


if __name__ == "__main__":
    main()
