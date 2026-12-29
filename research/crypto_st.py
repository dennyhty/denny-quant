"""加密幣短線策略回測（2026-12-29，只做研究）。規格：reports/signals/prereg_crypto_shortterm_20261229.md。

python -m research.crypto_st_data      # 先下載
python -m research.crypto_st           # 全部重跑，輸出 reports/signals/crypto_st_*

流程：每個幣各自算訊號 → 跨幣挑選 → 下單表（symbol, t_in, t_out, side, risk, stop）→ 統一模擬與扣成本。
時間都是 UTC 毫秒；t_in、t_out 是「那根 5 分 K 的開盤時間」，訊號只用 t_in 以前收盤的 K。
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from denny_quant.data_cache import data_dir
from research.crypto_st_data import ROOT, STEP

LOCAL = Path(os.environ.get("CRYPTO_ST_LOCAL", ROOT))  # 可指到本機複本，讀得比較快
OUT = Path("reports/signals")
DAY, HOUR = 288, 12
MAIN = (pd.Timestamp("2024-12-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC"))
OLD = (pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2024-12-01", tz="UTC"))
FEE, MAKER = 5e-4, 2e-4
MAJORS = ("BTCUSDT", "ETHUSDT")
FAMILY = {"A": 30, "B": 20, "C": 20, "D": 10, "E": 6, "F": 18, "G": 15}
PARAM = {"A1": (1.5, 1.25, 2.0), "A2": (1.5, 1.25, 2.0), "B1": (1.0, 0.8, 1.2), "B2": (1.0, 0.8, 1.2), "C1": (1.0, 0.5, 1.5),
         "D1": (10, 5, 20), "D2": (16, 15, 17), "E1": (5, 3, 8), "E2": (5, 3, 8), "F1": (5, 4, 6), "F2": (5, 4, 6), "G1": (4, 3, 5)}
WEEKDAY_ONLY = ("A1", "C1")
COLS = ["symbol", "t_in", "t_out", "side", "risk", "stop"]


# ---------------------------------------------------------------- 資料

class Bars:
    """補滿的 5 分格子；缺的 K 用前一根收盤補平、量為 0。"""

    def __init__(self, t, o, h, l, c, q, b, p):
        self.t = np.arange(t[0], t[-1] + STEP, STEP)
        k = (t - t[0]) // STEP
        self.real = np.zeros(len(self.t), bool)
        self.real[k] = True
        self.c = pd.Series(self._put(k, c)).ffill().to_numpy()
        prev = np.r_[np.nan, self.c[:-1]]
        self.o, self.h, self.l = (np.where(self.real, self._put(k, x), prev) for x in (o, h, l))
        self.q, self.b = (np.nan_to_num(self._put(k, x)) for x in (q, b))
        self.p = self._put(k, p)
        self.utc = pd.to_datetime(self.t, unit="ms", utc=True)

    def _put(self, k, x):
        out = np.full(len(self.t), np.nan)
        out[k] = x
        return out

    def pos(self, t):
        """時間 → 位置；不在範圍內回傳 -1。"""
        i = (np.asarray(t) - self.t[0]) // STEP
        return np.where((i >= 0) & (i < len(self.t)), i, -1)

    @property
    def ny(self):
        if not hasattr(self, "_ny"):
            loc = self.utc.tz_convert("America/New_York")
            self._ny = (loc.hour * 60 + loc.minute).to_numpy(), loc.dayofweek.to_numpy()
        return self._ny

    @property
    def atr(self):
        """每根 5 分 K 收盤時已知的 ATR（最近 24 根已收 1 小時 K 的平均真實波幅 ÷ 收盤價）。"""
        if not hasattr(self, "_atr"):
            f = pd.DataFrame({"h": self.h, "l": self.l, "c": self.c}).groupby(self.t // (HOUR * STEP)).agg({"h": "max", "l": "min", "c": "last"})
            pc = f["c"].shift(1)
            tr = pd.concat([f["h"] - f["l"], (f["h"] - pc).abs(), (f["l"] - pc).abs()], axis=1).max(axis=1)
            a = (tr.rolling(24).mean() / f["c"]).to_numpy()
            hour = np.searchsorted(f.index.to_numpy(), self.t // (HOUR * STEP))
            done = (self.t // STEP) % HOUR == HOUR - 1  # 這根收盤時整點那根也收完
            use = np.where(done, hour, hour - 1)
            self._atr = np.where(use >= 0, a[np.maximum(use, 0)], np.nan)
        return self._atr


@lru_cache(maxsize=2)
def load(sym: str) -> Bars:
    z = np.load(LOCAL / f"{sym}.npz")
    return Bars(*(z[k].astype(np.float64) if k != "t" else z[k] for k in "tohlcqbp"))


def cs(x) -> np.ndarray:
    return np.r_[0.0, np.cumsum(x)]


# ---------------------------------------------------------------- 模擬

@njit(cache=True)
def run_one(o, h, l, i, x, side, stop):
    """i 開盤進、最晚 x 開盤出；stop = 止損距離（比例，inf = 沒有）。回傳 (出場價, 出場根, 是否止損)。"""
    sp = o[i] * (1 - side * stop) if np.isfinite(stop) else (0.0 if side > 0 else np.inf)
    for j in range(i, x):
        if side > 0 and l[j] <= sp:
            return min(sp, o[j]), j, True
        if side < 0 and h[j] >= sp:
            return max(sp, o[j]), j, True
    return o[x], x, False


@njit(cache=True)
def sequential(o, h, l, i, x, side, stop):
    """同一幣同時只有一張：前一張出場後才接受下一個訊號。"""
    keep, free = np.zeros(len(i), np.bool_), -1
    for k in range(len(i)):
        if i[k] < free or x[k] >= len(o):
            continue
        _, j, s = run_one(o, h, l, i[k], x[k], side[k], stop[k])
        keep[k], free = True, j + (1 if s else 0)
    return keep


def execute(sym: str, od: pd.DataFrame, b: Bars | None = None, fund: pd.DataFrame | None = None) -> pd.DataFrame:
    b = b or load(sym)
    i, x = b.pos(od["t_in"]), b.pos(od["t_out"])
    ok = (i > 0) & (x > i)
    ok &= np.where(ok, b.real[np.maximum(i, 0)], False) & np.isfinite(od["risk"].to_numpy()) & (od["risk"].to_numpy() > 0)
    od, i, x = od[ok].reset_index(drop=True), i[ok], x[ok]
    if od.empty:
        return pd.DataFrame()
    side = od["side"].to_numpy(np.int64)
    r = [run_one(b.o, b.h, b.l, *a) for a in zip(i, x, side, od["stop"].to_numpy(float))]
    px, j, st = np.array([y[0] for y in r]), np.array([y[1] for y in r]), np.array([y[2] for y in r])
    t_exit = b.t[j] + np.where(st, STEP, 0)
    if fund is None:
        fund = pd.read_csv(data_dir("binance_funding") / f"{sym}.csv.gz")
    ft, fr = fund["time"].to_numpy(np.int64) // 60_000 * 60_000, cs(fund["rate"].to_numpy(float))
    n_f = (fr[np.searchsorted(ft, t_exit, "right")] - fr[np.searchsorted(ft, b.t[i], "right")]) * -side
    gross = side * (px / b.o[i] - 1)
    slip = 1e-4 if sym in MAJORS else 3e-4
    s_tot = slip * np.where(st, 3, 2)
    risk = od["risk"].to_numpy(float)
    net = gross + n_f - 2 * FEE - s_tot
    return pd.DataFrame({
        "symbol": sym, "side": side, "time": pd.to_datetime(b.t[i], unit="ms", utc=True), "exit_t": pd.to_datetime(t_exit, unit="ms", utc=True),
        "t_in": b.t[i], "hold": j + st - i, "risk": risk, "stop": od["stop"].to_numpy(float), "stopped": st, "gross_bp": gross * 1e4, "fund_bp": n_f * 1e4,
        "net_bp": net * 1e4, "r_net": net / risk, "r_slip2": (net - s_tot) / risk,
        "r_maker": (gross + n_f - MAKER - np.where(st, FEE + 2 * slip, MAKER)) / risk})


# ---------------------------------------------------------------- 各策略訊號（單幣）

def orders(sym, b, i, x, side, risk, stop=None, **extra) -> pd.DataFrame:
    i, x = np.asarray(i, np.int64), np.asarray(x, np.int64)
    d = pd.DataFrame({"symbol": sym, "t_in": b.t[0] + i * STEP, "t_out": b.t[0] + x * STEP, "side": np.asarray(side, np.int64),
                      "risk": np.asarray(risk, float), "stop": np.asarray(risk if stop is None else stop, float), **extra})
    return d


def orb(sym: str, b: Bars, us: bool) -> pd.DataFrame:
    """開盤區間候選（含沒突破的，跨幣排名要用）。side = 0 代表沒進場。"""
    mod, dow = b.ny if us else ((b.t // 60_000) % 1440, np.zeros(len(b.t)))
    st = np.flatnonzero((mod == (570 if us else 0)) & (dow < 5))
    last, end = (30, 78) if us else (48, 288)
    cq = cs(b.q)
    st = st[st + 6 <= len(b.t)]
    v = cq[st + 6] - cq[st]
    ref = pd.Series(v).shift(1).rolling(14).mean().to_numpy()
    rel = np.divide(v, ref, out=np.full(len(v), np.nan), where=ref > 0)
    rows = []
    for i0, rv in zip(st, rel):
        if not np.isfinite(rv) or rv < 1.0:
            continue
        hi, lo = b.h[i0:i0 + 6].max(), b.l[i0:i0 + 6].min()
        d = np.sign(b.c[i0 + 5] - b.o[i0])
        seg = b.c[i0 + 6:i0 + last]
        hit = np.flatnonzero(seg > hi if d > 0 else seg < lo) if d else []
        if len(hit) == 0 or i0 + 6 + hit[0] + 1 >= len(b.t):
            rows.append((b.t[i0], rv, 0, 0, 0, np.nan))
            continue
        i = i0 + 6 + hit[0] + 1
        ref = b.c[i - 1]
        risk = (ref - lo) / ref if d > 0 else (hi - ref) / ref
        rows.append((b.t[i0], rv, d if risk >= 0.003 else 0, b.t[i], b.t[0] + (i0 + end) * STEP, risk))
    return pd.DataFrame(rows, columns=["open_t", "rel", "side", "t_in", "t_out", "risk"]).assign(symbol=sym, stop=lambda x: x["risk"])


@njit(cache=True)
def _noise(o, h, l, c, vwap, sig, risk, starts, n):
    out = []
    for d in range(len(starts)):
        i0 = starts[d]
        if not risk[d] > 0:
            continue
        k = 12
        while k <= 264 and i0 + k < n:
            i = i0 + k
            up, dn = o[i0] * (1 + sig[d, k // 6]), o[i0] * (1 - sig[d, k // 6])
            s = 1 if c[i - 1] > up else (-1 if c[i - 1] < dn else 0)
            if s == 0:
                k += 6
                continue
            x = i0 + 288
            for m in range(k + 6, 288, 6):
                if i0 + m >= n:
                    break
                y = c[i0 + m - 1]
                u, w = o[i0] * (1 + sig[d, m // 6]), o[i0] * (1 - sig[d, m // 6])
                if (s > 0 and y < max(u, vwap[i0 + m - 1])) or (s < 0 and y > min(w, vwap[i0 + m - 1])):
                    x = i0 + m
                    break
            if x >= n:
                break
            out.append((i, x, s, risk[d]))
            _, j, st = run_one(o, h, l, i, x, s, risk[d])
            k = 6 * ((j + (1 if st else 0) - i0 + 5) // 6)
            if k <= i - i0:
                k = i - i0 + 6
    return out


def noise(sym: str, b: Bars, mult: float) -> pd.DataFrame:
    off = int((-(b.t[0] // STEP)) % DAY)
    starts = np.arange(off, len(b.t), DAY)
    if len(starts) < 16:
        return pd.DataFrame(columns=COLS)
    ks = np.arange(0, 288, 6)
    pos = starts[:, None] + ks[None, :] - 1
    px = np.where((pos >= 0) & (pos < len(b.t)), b.c[np.clip(pos, 0, len(b.t) - 1)], np.nan)
    mv = np.abs(px / b.o[starts][:, None] - 1)
    sig = pd.DataFrame(mv).shift(1).rolling(14).mean().to_numpy() * mult
    oc = np.abs(np.r_[b.o[starts][1:], np.nan] / b.o[starts] - 1)
    risk = pd.Series(oc).shift(1).rolling(14).mean().to_numpy()
    tp = (b.h + b.l + b.c) / 3
    day = pd.Series(b.t // (DAY * STEP))
    vw = (pd.Series(b.q).groupby(day).cumsum() / pd.Series(b.q / tp).groupby(day).cumsum()).ffill().to_numpy()
    r = _noise(b.o, b.h, b.l, b.c, vw, sig, risk, starts, len(b.t))
    a = np.array(r, float).reshape(-1, 4)
    return orders(sym, b, a[:, 0], a[:, 1], a[:, 2], a[:, 3])


def us_hour(sym: str, b: Bars, mult: float) -> pd.DataFrame:
    mod, dow = b.ny
    i0 = np.flatnonzero((mod == 570) & (dow < 5))
    i0 = i0[i0 + 12 < len(b.t)]
    r = b.c[i0 + 11] / b.o[i0] - 1
    ref = pd.Series(np.abs(r)).shift(1).rolling(14).mean().to_numpy()
    k = np.abs(r) > mult * ref
    i = i0[k] + 12
    return orders(sym, b, i, i0[k] + 78, np.sign(r[k]), 2 * b.atr[i - 1])


def overnight(sym: str, b: Bars, high: int | None, hour: int = 16) -> pd.DataFrame:
    """high = 新高回看天數（D1）；None = 每個平日晚上（D2）。"""
    mod, dow = b.ny
    i = np.flatnonzero((mod == hour * 60) & (dow < 5))
    i = i[i > 0]
    ten = np.flatnonzero(mod == 600)
    if high is None:
        nxt = np.searchsorted(ten, i, "right")
        ok = nxt < len(ten)
    else:
        px = pd.Series(b.c[i - 1])
        ok = (px >= px.shift(1).rolling(high).max()).to_numpy() & np.isin(dow[i], (4, 0, 1))
        nxt = np.searchsorted(ten, i, "right") + np.where(dow[i] == 4, 2, 0)
        ok &= nxt < len(ten)
    i, nxt = i[ok], nxt[ok]
    return orders(sym, b, i, ten[nxt], np.ones(len(i)), np.full(len(i), 0.03))


def xsec_rows(sym: str, b: Bars) -> pd.DataFrame:
    i = np.flatnonzero((b.t // STEP) % 48 == 0)
    i = i[(i > DAY + 48) & (i + 48 < len(b.t))]
    imb = cs(2 * b.b - b.q)
    return pd.DataFrame({"symbol": sym, "t_in": b.t[i], "t_out": b.t[i] + 48 * STEP, "ret": b.c[i - 1] / b.c[i - 49] - 1,
                         "imb": imb[i] - imb[i - 48], "risk": 3 * b.atr[i - 1], "live": b.real[i]})


def hourly(b: Bars) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i = np.flatnonzero((b.t // STEP) % HOUR == 0)
    i = i[i >= HOUR + 1]
    cq = cs(b.q)
    return i, b.c[i - 1] / b.c[i - HOUR - 1] - 1, cq[i] - cq[i - HOUR]


def shock(sym: str, b: Bars, btc: pd.Series, mult: float, follow: bool) -> pd.DataFrame:
    i, r, q = hourly(b)
    r = r - btc.reindex(b.t[i]).to_numpy()
    sd, qm = pd.Series(r).shift(1).rolling(168).std().to_numpy(), pd.Series(q).shift(1).rolling(168).mean().to_numpy()
    k = (np.abs(r) >= mult * sd) & (q >= 5 * qm) & (sd > 0)
    i, side = i[k], np.sign(r[k]).astype(np.int64) * (1 if follow else -1)
    risk = 2 * b.atr[i - 1]
    ok = np.isfinite(risk)
    i, side, risk = i[ok], side[ok], risk[ok]
    keep = sequential(b.o, b.h, b.l, i, i + 8 * HOUR, side, risk)
    return orders(sym, b, i[keep], i[keep] + 8 * HOUR, side[keep], risk[keep])


@njit(cache=True)
def _prem(o, h, l, dev, thr, atr, n):
    out, i = [], 1
    while i < n - 49:
        d = dev[i - 1]
        if not (abs(d) >= thr[i - 1] and atr[i - 1] > 0):
            i += 1
            continue
        s, x = (1 if d < 0 else -1), i + 48
        for m in range(i, i + 48):
            if dev[m] * s >= 0:
                x = m + 1
                break
        out.append((i, x, s, 2 * atr[i - 1]))
        _, j, st = run_one(o, h, l, i, x, s, 2 * atr[i - 1])
        i = max(j + (1 if st else 0), i + 1)
    return out


def premium(sym: str, b: Bars, mult: float) -> pd.DataFrame:
    p = pd.Series(b.p)
    ref = p.shift(1).rolling(DAY, min_periods=200)
    dev = (p - ref.mean()).to_numpy()
    thr = np.maximum(mult * ref.std().to_numpy(), 1e-3)
    thr = np.where(np.isfinite(thr), thr, np.inf)
    a = np.array(_prem(b.o, b.h, b.l, dev, thr, b.atr, len(b.t)), float).reshape(-1, 4)
    return orders(sym, b, a[:, 0], a[:, 1], a[:, 2], a[:, 3])


# ---------------------------------------------------------------- 組合

@lru_cache(maxsize=1)
def btc_hourly() -> pd.Series:
    b = load("BTCUSDT")
    i, r, _ = hourly(b)
    return pd.Series(r, index=b.t[i])


def signals(sym: str) -> dict[str, pd.DataFrame]:
    b, out = load(sym), {}
    out["A1"], out["A2"] = orb(sym, b, True), orb(sym, b, False)
    for m in PARAM["B1"]:
        out[f"B|{m}"] = noise(sym, b, m)
    if sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        for m in PARAM["C1"]:
            out[f"C1|{m}"] = us_hour(sym, b, m)
    if sym == "BTCUSDT":
        for m in PARAM["D1"]:
            out[f"D1|{m}"] = overnight(sym, b, m)
    if sym in MAJORS:
        for m in PARAM["D2"]:
            out[f"D2|{m}"] = overnight(sym, b, None, m)
    out["E"] = xsec_rows(sym, b)
    if sym != "BTCUSDT":
        for m in PARAM["F1"]:
            out[f"F1|{m}"] = shock(sym, b, btc_hourly(), m, True)
            out[f"F2|{m}"] = shock(sym, b, btc_hourly(), m, False)
    for m in PARAM["G1"]:
        out[f"G1|{m}"] = premium(sym, b, m)
    return out


def in_pool(d: pd.DataFrame, pool: pd.DataFrame, top: int = 30, col: str = "t_in") -> pd.DataFrame:
    m = pd.to_datetime(d[col], unit="ms", utc=True).dt.strftime("%Y-%m")
    rk = pool.set_index(["symbol", "month"])["rank"].reindex(pd.MultiIndex.from_arrays([d["symbol"], m])).to_numpy()
    return d[rk <= top]


def pick_orb(c: pd.DataFrame, thr: float) -> pd.DataFrame:
    c = c[c["rel"] >= thr].sort_values(["open_t", "rel"], ascending=[True, False])
    c = c[c.groupby("open_t").cumcount() < 3]
    return c[c["side"] != 0]


def pick_xsec(e: pd.DataFrame, n: int, flow: bool) -> pd.DataFrame:
    e = e[e["live"] & np.isfinite(e["ret"]) & (e["risk"] > 0)]
    e = e.assign(res=e["ret"] - e.groupby("t_in")["ret"].transform("median"))
    if flow:
        e = e[np.sign(e["res"]) == np.sign(e["imb"])]
    e = e.sort_values(["t_in", "res"])
    g = e.groupby("t_in")
    lo, hi = g.cumcount() < n, g.cumcount(ascending=False) < n
    a = pd.concat([e[lo & (e["res"] < 0)].assign(side=1), e[hi & (e["res"] > 0)].assign(side=-1)])
    return a.assign(stop=np.inf)


def build(raw: dict[str, pd.DataFrame], pool: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for n, ps in PARAM.items():
        for p in ps:
            k = f"{n}|{p}"
            if n[0] == "A":
                d = pick_orb(in_pool(raw[n], pool, col="open_t"), p)
            elif n[0] == "B":
                d = in_pool(raw[f"B|{p}"], pool, 10)
                d = d[d["symbol"].isin(MAJORS)] if n == "B1" else d
            elif n[0] == "E":
                d = pick_xsec(in_pool(raw["E"], pool), p, n == "E2")
            else:
                d = in_pool(raw[k], pool)
            out[k] = d[COLS].astype({"side": int}).reset_index(drop=True)
    return out


def controls(name: str, tr: pd.DataFrame, seed: int) -> list[pd.DataFrame]:
    """依實際交易的進場時間、抱的時間與止損距離做對照。"""
    rng = np.random.default_rng(seed)
    d = tr.loc[tr.index.repeat(5)].reset_index(drop=True)
    dur = d["hold"].to_numpy() * STEP
    base = pd.DataFrame({"symbol": d["symbol"], "t_in": d["t_in"], "t_out": d["t_in"] + np.maximum(dur, STEP), "side": d["side"],
                         "risk": d["risk"], "stop": d["stop"]})
    one, two = base.copy(), base.copy()
    if name[0] == "D":
        sh = rng.integers(1, 13, len(d)) * HOUR * STEP  # 只往後挪：往前挪會買在新高之前，等於偷看
        one["t_in"] += sh
        one["t_out"] += sh
    else:
        one["side"] = rng.choice([-1, 1], len(d))
    sh = rng.choice(np.r_[-30:0, 1:31], len(d))
    if name in WEEKDAY_ONLY:
        for _ in range(50):
            w = (pd.to_datetime(d["t_in"] + sh * DAY * STEP, unit="ms").dt.dayofweek >= 5).to_numpy()
            sh[w] = rng.choice(np.r_[-30:0, 1:31], w.sum())
    two["t_in"] += sh * DAY * STEP
    two["t_out"] += sh * DAY * STEP
    return [one, two]


def _exec_many(arg) -> list[tuple[str, pd.DataFrame]]:
    sym, jobs = arg
    return [(k, execute(sym, d)) for k, d in jobs]


def run_orders(book: dict[str, pd.DataFrame], ex) -> dict[str, pd.DataFrame]:
    by: dict[str, list] = {}
    for k, d in book.items():
        for s, g in d.groupby("symbol"):
            by.setdefault(s, []).append((k, g))
    got: dict[str, list] = {k: [] for k in book}
    for res in ex.map(_exec_many, by.items(), chunksize=4):
        for k, d in res:
            got[k].append(d)
    return {k: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for k, v in got.items() if v}


# ---------------------------------------------------------------- 統計

def tday(d: pd.DataFrame, col: str = "r_net") -> float:
    x = d[col] - d[col].mean()
    g = x.groupby(d["time"].dt.floor("D")).sum()
    return float(d[col].mean() * len(d) / np.sqrt((g ** 2).sum())) if len(d) > 1 else np.nan


def within(d: pd.DataFrame, w) -> pd.DataFrame:
    return d[(d["time"] >= w[0]) & (d["time"] < w[1])].reset_index(drop=True)


def row(name: str, sample: str, d: pd.DataFrame, ctl: list[pd.DataFrame], years: float) -> dict:
    return {"cfg": name, "sample": sample, "n": len(d), "win": (d["net_bp"] > 0).mean(), "hold_h": d["hold"].mean() / HOUR,
            "gross_bp": d["gross_bp"].mean(), "t_gross": tday(d, "gross_bp"), "net_bp": d["net_bp"].mean(), "r_net": d["r_net"].mean(), "t": tday(d),
            "r_slip2": d["r_slip2"].mean(), "r_maker": d["r_maker"].mean(), "t_maker": tday(d, "r_maker"), "long_r": d.loc[d["side"] > 0, "r_net"].mean(),
            "short_r": d.loc[d["side"] < 0, "r_net"].mean(), "ctl1": ctl[0]["r_net"].mean(), "ctl2": ctl[1]["r_net"].mean(),
            "r_per_year": d["r_net"].sum() / years}


def describe() -> pd.DataFrame:
    out = []
    for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"):
        b = load(s)
        i, r, _ = hourly(b)
        r = pd.Series(np.log1p(r), index=b.utc[i])
        for nm, w in (("old", OLD), ("main", MAIN)):
            x = r[(r.index >= w[0]) & (r.index < w[1])]
            v = {f"vr{k}": x.rolling(k).sum().var() / (k * x.var()) for k in (4, 8, 24)}
            out.append({"symbol": s, "sample": nm, "day_vol_bp": x.std() * np.sqrt(24) * 1e4, **v})
    return pd.DataFrame(out)


def gate(name: str, main: dict[str, pd.DataFrame], ctl: list[pd.DataFrame]) -> dict:
    from research.validation_gate import GateConfig, evaluate
    ks = [f"{name}|{p}" for p in PARAM[name]]
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    return evaluate(main[ks[0]][c + ["r_slip2"]], random_baseline=[x[c] for x in ctl], cfg=GateConfig(family_trials=FAMILY[name[0]], risk=0.003),
                    neighbors=[main[k][c] for k in ks[1:]])


def main() -> None:
    pool = pd.read_csv(ROOT / "pool.csv")
    syms = [s for s in sorted(pool["symbol"].unique()) if (LOCAL / f"{s}.npz").exists()]
    print(f"{len(syms)} 個幣，缺資料：{sorted(set(pool['symbol']) - set(syms))}", flush=True)
    with ProcessPoolExecutor(4) as ex:
        parts: dict[str, list] = {}
        for r in ex.map(signals, syms, chunksize=4):
            for k, d in r.items():
                parts.setdefault(k, []).append(d)
        raw = {k: pd.concat([x for x in v if len(x)], ignore_index=True) for k, v in parts.items()}
        book = build(raw, pool)
        tr = run_orders(book, ex)
        heads = {n: f"{n}|{p[0]}" for n, p in PARAM.items()}
        co = {}
        for z, (n, k) in enumerate(heads.items()):
            for j, c in enumerate(controls(n, tr[k], 20261229 + z)):
                co[f"{n}#{j}"] = c
        ct = run_orders(co, ex)
    rows, gates = [], []
    keep = Path(os.environ.get("CRYPTO_ST_TRADES", "output/crypto_st"))
    keep.mkdir(parents=True, exist_ok=True)
    for n, k in heads.items():
        for nm, w, yrs in (("main", MAIN, 2.0), ("old", OLD, 2.92)):
            rows.append(row(n, nm, within(tr[k], w), [within(ct[f"{n}#{j}"], w) for j in (0, 1)], yrs))
        res = gate(n, {q: within(tr[q], MAIN) for q in tr if q.startswith(n + "|")}, [within(ct[f"{n}#{j}"], MAIN) for j in (0, 1)])
        gates.append({"cfg": n, "verdict": res["verdict"], "failed": " ".join(res["failed"]), "family_p": res["checks"]["family_p"]["value"]}
                     | {f"nb{j}": within(tr[f"{n}|{p}"], MAIN)["r_net"].mean() for j, p in enumerate(PARAM[n][1:])})
        tr[k].to_csv(keep / f"{n}.csv.gz", index=False)
    pd.set_option("display.width", 300, "display.max_columns", 50, "display.max_colwidth", 200)
    for nm, d in (("summary", pd.DataFrame(rows)), ("gate", pd.DataFrame(gates)), ("describe", describe())):
        d.to_csv(OUT / f"crypto_st_{nm}_20261229.csv", index=False, float_format="%.5g")
        print(d.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
