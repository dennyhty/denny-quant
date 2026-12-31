"""回踩均線、窄止損、跟著日線均線抱（2026-12-31，只做研究）。規格：docs/prereg/prereg_ema_pullback_20261231.md（凍結）。

CRYPTO_ST_LOCAL=/tmp/cstm python -m research.ema_pullback fetch        # 抓美股 1 小時 K 到共用快取
CRYPTO_ST_LOCAL=/tmp/cstm python -m research.ema_pullback [C|S|D ...]  # 回測；/tmp/cstm 的做法見 chart_patterns2 merge

規格沒寫死的地方（取最直接的讀法）：
- 止損距離的範圍，訊號收盤量一次、實際進場價再量一次（跳空後太窄或已穿過止損就不做）。
- 當天第一個訊號因止損太寬或太窄不做時，當天後面的訊號也不做。
- 出場的 EMA21 是當天收盤後的值；最長 60 天 = 60 根日 K。資料斷掉（出池）就在斷掉前出場。
- 做空的「當天最低」鏡像成當天最高；「大盤回踩」鏡像成大盤反彈到 EMA21 − 0.5 ATR 以上。
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from denny_quant.data_cache import data_dir
from research import chart_patterns as m
from research.crypto_st import LOCAL, in_pool, load, tday, within

DMS = 86_400_000
OUT, KEEP = Path("reports/signals"), Path("output/ema_pullback")
FAMILY = 42
FEE, SLIP = 5e-4, 3e-4
RMIN, RMAX = 0.005, {"C": 0.05, "S": 0.05, "D": 0.08}
MAXDAYS = 60
# 代號 -> [(L, X 簇聚或 None, N 同步或 None) 主設定、鄰居、鄰居]
GROUPS = {f"{k}{i}": v for k in "CSD" for i, v in ((1, [(21, None, None), (15, None, None), (30, None, None)]),
                                                 (2, [(21, 1.5, None), (21, 1.0, None), (21, 2.0, None)]),
                                                 (3, [(21, None, 20), (21, None, 10), (21, None, 40)]),
                                                 (4, [(21, 1.5, 20), (21, 1.0, 20), (21, 2.0, 20)])) if not (k == "D" and i > 2)}
WIN = {"C": m.FULL, "S": (pd.Timestamp("2024-02-02", tz="UTC"), m.FULL[1]), "D": (pd.Timestamp("2014-01-01", tz="UTC"), m.FULL[1])}


# ---------------------------------------------------------------- 日線

class Daily:
    """key = 第幾天（1970 起算）。at_*[k] 只用到第 k-1 天收盤；trail[k] 是第 k 天收盤後的 EMA21。"""

    def __init__(self, key, o, h, l, c):
        self.key, self.o, self.h, self.l, self.c = np.asarray(key, np.int64), *(np.asarray(x, float) for x in (o, h, l, c))
        s = pd.Series(self.c)
        self.ema = {n: s.ewm(span=n, adjust=False).mean().to_numpy() for n in (9, 15, 21, 30, 50, 150)}
        pc = np.r_[np.nan, self.c[:-1]]
        tr = np.fmax(self.h - self.l, np.fmax(np.abs(self.h - pc), np.abs(self.l - pc)))
        self.atr = pd.Series(tr).rolling(14).mean().to_numpy()
        e9, e21, e50, e150 = (self.ema[n] for n in (9, 21, 50, 150))
        old = np.arange(len(self.c)) >= 149
        env = np.zeros(len(self.c), np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):  # 停牌的平盤日 ATR = 0
            self.width = (np.maximum(np.maximum(e9, e21), e50) - np.minimum(np.minimum(e9, e21), e50)) / self.atr
        self.run = np.zeros(len(self.c), np.int64)  # 目前這個排列方向連續幾天
        for s_, al in ((1, (e9 > e21) & (e21 > e50)), (-1, (e9 < e21) & (e21 < e50))):
            side = (self.c > e50) & (self.c > e150) if s_ > 0 else (self.c < e50) & (self.c < e150)
            env[al & side & old] = s_
            grp = np.cumsum(~al)
            self.run = np.where(al, pd.Series(al).groupby(grp).cumsum().to_numpy(), self.run)
        self.env = env

    def prev(self, x):
        x = np.asarray(x, float)
        return np.r_[np.nan, x[:-1]]

    def side_at(self) -> np.ndarray:
        """第 k 天可以做的方向（昨天收盤的環境）。"""
        return np.r_[0, self.env[:-1]].astype(np.int64)

    def exit_day(self, k, side, span=21, maxd=MAXDAYS) -> np.ndarray:
        """第 k 天進場 → 在第幾天的收盤決定出場（含第 k 天，最多抱 maxd 天）。span=None 不看均線。"""
        e = self.ema[span or 21]
        bad = {1: np.flatnonzero((self.c < e) & (span is not None)), -1: np.flatnonzero((self.c > e) & (span is not None))}
        k, side = np.asarray(k, np.int64), np.asarray(side, np.int64)
        out = k + maxd - 1
        for s in (1, -1):
            j = np.searchsorted(bad[s], k)
            hit = np.where(j < len(bad[s]), bad[s][np.minimum(j, len(bad[s]) - 1)] if len(bad[s]) else 0, 1 << 40)
            out = np.where(side == s, np.minimum(out, hit), out)
        return out


def allowed(d: Daily, x, n, mk: Daily | None) -> np.ndarray:
    """每天可以做的方向，0 = 不做（同步的「大盤當天回踩」在日內另外判斷）。"""
    s = d.side_at()
    if x is not None:
        s = np.where((d.prev(d.width) <= x) & (d.prev(d.run) <= 20), s, 0)
    if n is not None:
        ret = lambda z: z.prev(z.c / np.r_[np.full(min(n, len(z.c)), np.nan), z.c[:-n]] - 1)
        j = np.searchsorted(mk.key, d.key)
        ok = (j < len(mk.key)) & (mk.key[np.minimum(j, len(mk.key) - 1)] == d.key)
        at = lambda v: np.where(ok, v[np.minimum(j, len(v) - 1)], np.nan)
        diff, trend = ret(d) - at(ret(mk)), at(mk.prev(mk.c - mk.ema[50]))
        s = np.where((s * diff > 0) & (s * trend > 0), s, 0)
    return s


# ---------------------------------------------------------------- 日內訊號

@njit(cache=True)
def extremes(k, h, l):
    """當天到目前為止的最高、最低。"""
    hi, lo = h.copy(), l.copy()
    for t in range(1, len(k)):
        if k[t] == k[t - 1]:
            hi[t], lo[t] = max(hi[t], hi[t - 1]), min(lo[t], lo[t - 1])
    return hi, lo


@njit(cache=True)
def scan(k, o, h, l, c, hi, lo, side, level, mkt, daily):
    """每天第一次「碰到均線後收回」。side/level 以日索引；mkt = 大盤當根是否也回踩（+1 多可、-1 空可、2 都可）。回傳根的位置。"""
    out = []
    done = -1
    for t in range(1, len(k)):
        d = k[t]
        if d < 0 or d == done or side[d] == 0:
            continue
        s, lv = side[d], level[d]
        far = lo[t] <= lv if s > 0 else hi[t] >= lv
        up = c[t] > o[t] if s > 0 else c[t] < o[t]
        brk = c[t] > h[t - 1] if s > 0 else c[t] < l[t - 1]
        if far and s * c[t] > s * lv and (up if daily else brk) and (mkt[t] == 2 or mkt[t] == s):
            out.append(t)
            done = d
    return out


def mkt_ok(t, mk_t, mk_k, mk_hi, mk_lo, mk: Daily) -> np.ndarray:
    """大盤當天到這根為止有沒有碰到 EMA21 附近。沒有對應的根就是 0（不做）。"""
    j = np.searchsorted(mk_t, t)
    ok = (j < len(mk_t)) & (mk_t[np.minimum(j, len(mk_t) - 1)] == t)
    j = np.minimum(j, len(mk_t) - 1)
    k = mk_k[j]
    ok &= k > 0
    k = np.maximum(k, 1)
    e, a = mk.ema[21][k - 1], mk.atr[k - 1]
    up, dn = ok & (mk_lo[j] <= e + 0.5 * a), ok & (mk_hi[j] >= e - 0.5 * a)
    return np.where(up & dn, 2, np.where(up, 1, np.where(dn, -1, 0)))


class Intra:
    """日內 K（或日 K 本身）。k = 對應 Daily 的列，沒有就 -1。"""

    def __init__(self, t, o, h, l, c, key, d: Daily):
        self.t, self.o, self.h, self.l, self.c = np.asarray(t, np.int64), *(np.asarray(x, float) for x in (o, h, l, c))
        j = np.searchsorted(d.key, key)
        self.k = np.where((j < len(d.key)) & (d.key[np.minimum(j, len(d.key) - 1)] == key), j, -1)
        self.hi, self.lo = extremes(np.asarray(key, np.int64), self.h, self.l)


def signals(f: Intra, d: Daily, cfg, rmax: float, daily: bool, mk: tuple[Intra, Daily] | None = None) -> pd.DataFrame:
    """欄位 at（訊號根）、side、stop（價）。"""
    lv, x, n = cfg
    ok = mkt_ok(f.t, mk[0].t, mk[0].k, mk[0].hi, mk[0].lo, mk[1]) if n is not None else np.full(len(f.t), 2)
    at = np.asarray(scan(f.k, f.o, f.h, f.l, f.c, f.hi, f.lo, allowed(d, x, n, mk and mk[1]), d.prev(d.ema[lv]), ok, daily), np.int64)
    side = d.side_at()[f.k[at]] if len(at) else np.zeros(0, np.int64)
    stop = np.where(side > 0, f.lo[at], f.hi[at])
    risk = side * (f.c[at] - stop) / f.c[at]
    good = (risk >= RMIN) & (risk <= rmax)
    return pd.DataFrame({"at": at, "side": side, "stop": stop})[good].reset_index(drop=True)


# ---------------------------------------------------------------- 加密幣

def coin_daily(sym: str) -> Daily:
    p = LOCAL / "sym4" / f"{sym}_4h.csv.gz"  # 本機複本
    d = pd.read_csv(p if p.exists() else data_dir("binance_sym") / f"{sym}_4h.csv.gz")
    g = d.groupby(d["time"] // DMS).agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), n=("close", "size"))
    return Daily(g.index, g["o"], g["h"], g["l"], g["c"])


def coin_frame(b, d: Daily) -> Intra:
    f = m.Frame(b, 3)
    x = Intra(f.t, f.o, f.h, f.l, f.c, f.t // DMS, d)
    x.k = np.where(f.real, x.k, -1)
    x.end = f.end
    return x


def coin_out(b, d: Daily, t_in, side, **kw) -> np.ndarray:
    """依日線 EMA21 決定的出場時間（毫秒）；資料斷掉一天以上就在斷掉前出。"""
    day = np.asarray(t_in) // DMS
    k = np.searchsorted(d.key, day)
    x = d.exit_day(k, side, **kw)
    last = len(d.key) - 1
    t = np.where(x > last, b.t[-1], (d.key[np.minimum(x, last)] + 1) * DMS)
    real = np.flatnonzero(b.real)
    gap = real[:-1][np.diff(real) >= 288]  # 斷掉前最後一根
    ends = np.r_[b.t[gap], b.t[real[-1]]]
    return np.minimum(t, ends[np.minimum(np.searchsorted(ends, t_in), len(ends) - 1)])


def _coin_exec(sym, b, d, od, seq=True):
    od = od.assign(symbol=sym, t_out=coin_out(b, d, od["t_in"], od["side"]), tp=100.0)
    return m.execute(sym, m.within_ms(od), b, seq=seq)


def _coin(arg):
    sym, pool = arg
    b, d = load(sym), coin_daily(sym)
    f = coin_frame(b, d)
    bb, bd = load("BTCUSDT"), coin_daily("BTCUSDT")
    mk = (coin_frame(bb, bd), bd)
    out = {}
    for g, cfgs in GROUPS.items():
        if g[0] != "C":
            continue
        for z, cfg in enumerate(cfgs):
            s = signals(f, d, cfg, RMAX["C"], False, mk)
            i = f.end[s["at"]]
            s, i = s[i < len(b.t)], i[i < len(b.t)]
            e, side = b.o[i], s["side"].to_numpy()
            risk = side * (e - s["stop"].to_numpy()) / e
            od = pd.DataFrame({"symbol": sym, "t_in": b.t[i], "side": side, "risk": risk})[(risk >= RMIN) & (risk <= RMAX["C"])]
            r = _coin_exec(sym, b, d, in_pool(od, pool, 100)) if len(od) else od
            if len(r):
                out[g, z] = r
    s = d.side_at()
    return sym, out, {int(k): int(v) for k, v in zip(d.key, s) if v}


def _coin_ctl(arg):
    sym, jobs = arg
    b, d = load(sym), coin_daily(sym)
    out = []
    for key, od in jobs:
        i = b.pos(od["t_in"])
        od = od[(i > 0) & b.real[np.maximum(i, 0)]]
        r = _coin_exec(sym, b, d, od, seq=False) if len(od) else od
        if len(r):
            out.append((key, r[["symbol", "side", "time", "exit_t", "r_net"]]))
    return out


# ---------------------------------------------------------------- 美股

def us_daily_raw(tk: str) -> pd.DataFrame:
    p = LOCAL / "yus" / f"{tk}_1d.csv.gz"
    p = p if p.exists() else data_dir("yahoo_us") / f"{tk}_1d.csv.gz"
    if not p.exists():  # QQQ 只在另一個資料夾
        d = pd.read_csv(data_dir("yahoo_tradfi") / f"{tk}.csv.gz").rename(columns={"date": "time"})
    else:
        d = pd.read_csv(p)
    d["key"] = pd.to_datetime(d["time"].astype(str).str[:10]).astype("datetime64[s]").astype("int64") // 86_400
    d = d.dropna(subset=["open", "high", "low", "close"])
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1) & (d["key"] < int(m.FULL[1].timestamp()) // 86_400)].drop_duplicates("key")
    d["high"], d["low"] = d[["open", "high", "close"]].max(axis=1), d[["open", "low", "close"]].min(axis=1)
    return d


def us_pool() -> pd.DataFrame:
    """每月：前一個月日均成交額前 100 名（至少 15 個交易日）。"""
    out = []
    for p in sorted(data_dir("yahoo_us").glob("*_1d.csv.gz")):
        tk = p.name[:-10]
        try:
            d = us_daily_raw(tk)
        except pd.errors.EmptyDataError:  # 抓不到日線的代號留了空檔
            continue
        mth = pd.to_datetime(d["key"], unit="D").dt.to_period("M")
        g = (d["close"] * d["volume"]).groupby(mth).agg(["mean", "size"])
        g = g[g["size"] >= 15]["mean"]
        out.append(pd.DataFrame({"month": (g.index + 1).astype(str), "symbol": tk, "v": g.to_numpy()}))
    x = pd.concat(out)
    x["rank"] = x.groupby("month")["v"].rank(ascending=False, method="first")
    return x[(x["rank"] <= 100) & (x["month"] >= "2014-01")][["month", "symbol", "rank"]].reset_index(drop=True)


def fetch_1h(tk: str) -> None:
    import requests
    p = data_dir("yahoo_us_1h") / f"{tk}.csv.gz"
    if p.exists():
        return
    now = int(time.time())
    span = {"range": "730d"}  # 730 個交易日
    for a in range(4):
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}", params={"interval": "1h"} | span,
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        if r.status_code in (200, 404):
            break
        if r.status_code == 422:  # 上市不滿 730 個交易日
            span = {"period1": now - 729 * 86_400, "period2": now}
            continue
        time.sleep(3 * (a + 1))
    if r.status_code != 200:
        print(tk, r.status_code)
        return
    z = r.json()["chart"]["result"][0]
    if "timestamp" not in z:
        print(tk, "沒有資料")
        return
    q = z["indicators"]["quote"][0]
    d = pd.DataFrame({"t": np.array(z["timestamp"], np.int64) * 1000, **{k: q[k] for k in ("open", "high", "low", "close", "volume")}}).dropna()
    tmp = p.with_name(p.name + ".tmp.gz")
    d.to_csv(tmp, index=False)
    tmp.replace(p)


def us_bars(tk: str, kind: str):
    """(日內或日 K, Daily)。D：日 K 自己；S：1 小時 K。"""
    r = us_daily_raw(tk)
    d = Daily(r["key"], r["open"], r["high"], r["low"], r["close"])
    if kind == "D":
        return Intra(d.key * DMS, d.o, d.h, d.l, d.c, d.key, d), d
    p = data_dir("yahoo_us_1h") / f"{tk}.csv.gz"
    if not p.exists():
        return None, d
    x = pd.read_csv(p).drop_duplicates("t").sort_values("t")
    x = x[x["t"] < m.FULL[1].timestamp() * 1000]
    x["high"], x["low"] = x[["open", "high", "close"]].max(axis=1), x[["open", "low", "close"]].min(axis=1)
    loc = pd.to_datetime(x["t"], unit="ms", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    key = (loc.dt.normalize() - pd.Timestamp(0)) // pd.Timedelta("1D")
    f = Intra(x["t"], x["open"], x["high"], x["low"], x["close"], key.to_numpy(), d)
    return (f if len(f.t) > 1 else None), d


def us_exec(tk, f: Intra, d: Daily, i, side, risk, seq=True, tp=None, **kw) -> pd.DataFrame:
    """i = 進場根（開盤價進）。出場日收盤破線 → 下一個交易日第一根開盤。"""
    i, side, risk = np.asarray(i, np.int64), np.asarray(side, np.int64), np.asarray(risk, float)
    tp = np.full(len(i), 100.0) if tp is None else np.asarray(tp, float)
    ok = (i > 0) & (i < len(f.t) - 1)
    ok &= f.k[np.minimum(i, len(f.t) - 1)] >= 0
    i, side, risk, tp = i[ok], side[ok], risk[ok], tp[ok]
    if not len(i):
        return pd.DataFrame()
    x = d.exit_day(f.k[i], side, **kw)
    kk = np.where(f.k >= 0, f.k, np.maximum.accumulate(f.k))
    x = np.minimum(np.searchsorted(kk, x, "right"), len(f.t) - 1)
    good = x > i
    i, side, risk, x, tp = i[good], side[good], risk[good], x[good], tp[good]
    keep, px, j, kind = m.sim(f.o, f.h, f.l, i, x, side, risk, tp, seq)
    i, side, risk, px, j, kind = (a[keep] for a in (i, side, risk, px, j, kind))
    gross = side * (px / f.o[i] - 1)
    s_tot = SLIP * np.where(kind == 1, 3, np.where(kind == 2, 1, 2))  # 止盈掛單不算滑價
    net = gross - FEE - np.where(kind == 2, m.MAKER, FEE) - s_tot
    return pd.DataFrame({"symbol": tk, "side": side, "time": pd.to_datetime(f.t[i], unit="ms", utc=True), "exit_t": pd.to_datetime(f.t[j] + (kind > 0) * 3_600_000, unit="ms", utc=True),
                         "t_in": f.t[i], "risk": risk, "kind": kind, "gross_bp": gross * 1e4, "fund_bp": 0.0, "net_bp": net * 1e4,
                         "r_net": net / risk, "r_slip2": (net - s_tot) / risk, "hold": (f.t[j] - f.t[i]) / 300_000})


def _us(arg):
    tk, pool, kind = arg
    f, d = us_bars(tk, kind)
    if f is None:
        return tk, {}, {}
    mk = us_bars("QQQ", kind) if kind == "S" else None
    out = {}
    lo, hi = (int(t.timestamp() * 1000) for t in WIN[kind])
    for g, cfgs in GROUPS.items():
        if g[0] != kind:
            continue
        for z, cfg in enumerate(cfgs):
            s = signals(f, d, cfg, RMAX[kind], kind == "D", mk)
            i = s["at"].to_numpy() + 1
            s, i = s[i < len(f.t)], i[i < len(f.t)]
            e, side = f.o[i], s["side"].to_numpy()
            risk = side * (e - s["stop"].to_numpy()) / e
            od = pd.DataFrame({"symbol": tk, "t_in": f.t[i], "i": i, "side": side, "risk": risk})
            od = od[(risk >= RMIN) & (risk <= RMAX[kind]) & (od["t_in"] >= lo) & (od["t_in"] < hi)]
            od = in_pool(od, pool, 100) if len(od) else od
            r = us_exec(tk, f, d, od["i"], od["side"], od["risk"]) if len(od) else od
            if len(r):
                out[g, z] = r
    first = f.k[f.k >= 0].min()
    s = d.side_at()
    return tk, out, {int(k): int(v) for k, v in zip(d.key[first:], s[first:]) if v}


def _us_ctl(arg):
    tk, jobs, kind = arg
    f, d = us_bars(tk, kind)
    out = []
    for key, od in jobs:
        i = np.searchsorted(f.t, od["t_in"])
        ok = (i < len(f.t)) & (f.t[np.minimum(i, len(f.t) - 1)] == od["t_in"].to_numpy())
        r = us_exec(tk, f, d, i[ok], od["side"][ok], od["risk"][ok], seq=False)
        if len(r):
            out.append((key, r[["symbol", "side", "time", "exit_t", "r_net"]]))
    return out


# ---------------------------------------------------------------- 對照

def controls(tr: pd.DataFrame, env: dict[str, dict[int, int]], pool: pd.DataFrame, ny: bool, seed: int) -> list[pd.DataFrame]:
    """(1) 同檔同方向挪日期（當天環境也成立）；(2) 同時間換另一檔環境成立的。每筆 5 份，止損距離不變。"""
    rng = np.random.default_rng(seed)
    t = pd.to_datetime(tr["t_in"], unit="ms", utc=True)
    loc = t.dt.tz_convert("America/New_York").dt.tz_localize(None) if ny else t.dt.tz_localize(None)
    day = ((loc.dt.normalize() - pd.Timestamp(0)) // pd.Timedelta("1D")).to_numpy()
    mem = {mo: set(g) for mo, g in pool[pool["rank"] <= 100].groupby("month")["symbol"]}
    byday: dict[tuple[int, int], list[str]] = {}
    for s, e in env.items():
        for k, v in e.items():
            byday.setdefault((k, v), []).append(s)
    a, b = [], []
    for sym, k, side, risk, ti, lo, mo in zip(tr["symbol"], day, tr["side"], tr["risk"], tr["t_in"], loc, t.dt.strftime("%Y-%m")):
        c = [q for q in range(k - 30, k + 31) if q != k and env[sym].get(q) == side]
        if c:
            for q in rng.choice(c, 5):
                n = lo + pd.Timedelta(days=int(q - k))
                n = n.tz_localize("America/New_York") if ny else n.tz_localize("UTC")
                a.append((sym, int(n.timestamp() * 1000), side, risk))
        c = sorted(s for s in byday.get((k, side), []) if s != sym and s in mem.get(mo, ()))
        if c:
            b += [(s, ti, side, risk) for s in rng.choice(c, 5)]
    return [pd.DataFrame(x, columns=["symbol", "t_in", "side", "risk"]) for x in (a, b)]


# ---------------------------------------------------------------- 流程

def row(d: pd.DataFrame, ctl) -> dict:
    if d.empty:
        return {"n": 0}
    r = d["r_net"]
    top = r.nlargest(max(1, round(len(r) * 0.01))).index
    return {"n": len(d), "win": (r > 0).mean(), "avg_win_r": r[r > 0].mean(), "avg_loss_r": r[r <= 0].mean(), "r_max": r.max(), "risk_med": d["risk"].median(),
            "stop_rate": (d["kind"] == 1).mean(), "hold_d": d["hold"].mean() / 288, "gross_r": (d["gross_bp"] / 1e4 / d["risk"]).mean(), "r_net": r.mean(), "t": tday(d),
            "r_slip2": d["r_slip2"].mean(), "long_n": (d["side"] > 0).sum(), "long_r": r[d["side"] > 0].mean(), "short_r": r[d["side"] < 0].mean(),
            "r_no_top1pct": r.drop(top).mean(), "ctl_day": ctl[0]["r_net"].mean() if len(ctl[0]) else np.nan, "ctl_swap": ctl[1]["r_net"].mean() if len(ctl[1]) else np.nan}


def run(kind: str, ex) -> tuple[list, list, list, list]:
    from research.validation_gate import GateConfig, evaluate
    if kind == "C":
        pool, syms = m.universe()
        jobs, fn, cf = [(s, pool) for s in syms], _coin, _coin_ctl
    else:
        data_dir("yahoo_us_1h").mkdir(parents=True, exist_ok=True)
        pool = us_pool()
        syms = sorted(pool["symbol"].unique() if kind == "D" else pool[pool["month"] >= "2024-02"]["symbol"].unique())
        jobs, fn, cf = [(s, pool, kind) for s in syms], _us, _us_ctl
    parts, env = {}, {}
    for s, out, e in ex.map(fn, jobs, chunksize=4):
        env[s] = e
        for k, d in out.items():
            parts.setdefault(k, []).append(d)
    tr = {k: within(pd.concat(v, ignore_index=True), WIN[kind]).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
    by: dict[str, list] = {}
    for g in GROUPS:
        if g[0] == kind and (g, 0) in tr:
            for j, c in enumerate(controls(tr[g, 0], env, pool, kind == "S", 20261231 + int(g[1]))):
                for s, x in c.groupby("symbol"):
                    by.setdefault(s, []).append(((g, j), x))
    co: dict = {}
    for res in ex.map(cf, [(s, v) if kind == "C" else (s, v, kind) for s, v in by.items()], chunksize=4):
        for k, d in res:
            co.setdefault(k, []).append(d)
    empty = pd.DataFrame({"symbol": [], "side": [], "time": pd.to_datetime([], utc=True), "exit_t": pd.to_datetime([], utc=True), "r_net": []})
    co = {k: within(pd.concat(v, ignore_index=True), WIN[kind]) for k, v in co.items()}
    rows, gates, years, widths = [], [], [], []
    KEEP.mkdir(parents=True, exist_ok=True)
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    for g, cfgs in GROUPS.items():
        if g[0] != kind:
            continue
        ctl = [co.get((g, j), empty) for j in (0, 1)]
        for z, cfg in enumerate(cfgs):
            rows.append({"cfg": g, "param": str(cfg), "role": "nb" if z else "main"} | row(tr.get((g, z), empty), ctl if not z else [empty, empty]))
        if (g, 0) not in tr:
            gates.append({"cfg": g, "verdict": "沒有交易"})
            continue
        d = tr[g, 0]
        d.to_csv(KEEP / f"{g}.csv.gz", index=False, float_format="%.6g")
        res = evaluate(d[c + ["r_slip2"]], random_baseline=ctl, cfg=GateConfig(family_trials=FAMILY, risk=0.003),
                       neighbors=[tr.get((g, z), empty)[c] for z in (1, 2)])
        fp = res["checks"]["family_p"]
        gates.append({"cfg": g, "n": len(d), "r_net": d["r_net"].mean(), "raw_p": fp["p"], "family_p": fp["value"], "failed": " ".join(res["failed"]),
                      "skipped": " ".join(res["skipped"]), "verdict": res["ledger_verdict"]})
        for y, x in d.groupby(d["time"].dt.year):
            years.append({"cfg": g, "year": y, "n": len(x), "win": (x["r_net"] > 0).mean(), "r_net": x["r_net"].mean(), "r_sum": x["r_net"].sum()})
        q = pd.qcut(d["risk"], 3, labels=["窄", "中", "寬"])
        for w, x in d.groupby(q, observed=True):
            widths.append({"cfg": g, "stop": w, "risk_med": x["risk"].median(), "n": len(x), "win": (x["r_net"] > 0).mean(), "r_max": x["r_net"].max(),
                           "gross_r": (x["gross_bp"] / 1e4 / x["risk"]).mean(), "r_net": x["r_net"].mean(), "net_bp": x["net_bp"].mean(), "t": tday(x)})
    return rows, gates, years, widths


def main(argv: list[str]) -> None:
    if argv == ["fetch"]:
        data_dir("yahoo_us_1h").mkdir(parents=True, exist_ok=True)
        pool = us_pool()
        tks = sorted(pool[pool["month"] >= "2024-02"]["symbol"].unique()) + ["QQQ"]
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(fetch_1h, tks))
        print(len(tks), "檔")
        return
    kinds = argv or list("CSD")
    with ProcessPoolExecutor(4) as ex:
        for k in kinds:
            res = run(k, ex)
            for nm, d in zip(("summary", "gate", "yearly", "stopwidth"), res):
                pd.DataFrame(d).to_csv(KEEP / f"part_{nm}_{k}.csv", index=False, float_format="%.5g")
    for nm in ("summary", "gate", "yearly", "stopwidth"):
        ps = [p for k in "CSD" if (p := KEEP / f"part_{nm}_{k}.csv").exists()]
        d = pd.concat([pd.read_csv(p) for p in ps])
        d.to_csv(OUT / f"ema_pullback_{nm}_20261231.csv", index=False)
        if nm != "yearly":
            print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
