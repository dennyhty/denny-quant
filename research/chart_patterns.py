"""短線型態與技術分析回測（2026-12-31，只做研究）。規格：docs/prereg/prereg_chart_patterns_20261231.md（凍結）。

CRYPTO_ST_LOCAL=/tmp/cst python -m research.chart_patterns [SYM ...]   # 規則組；給幣名 = 試跑，不寫報告
python -m research.chart_patterns_ml                                   # ML 組

流程：各幣算訊號（只用收完的 K）→ 用進場開盤價換成止損／止盈距離 → 時點幣池 → 同組同幣一張 → 模擬扣成本。
"""

from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from denny_quant.data_cache import data_dir
from research.crypto_st import DAY, FEE, HOUR, LOCAL, MAIN, MAJORS, MAKER, OLD, Bars, cs, in_pool, load, tday, within
from research.crypto_st_data import STEP

OUT = Path("reports/signals")
KEEP = Path("output/chart_patterns")
FULL = (pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC"))
SAMPLES = (("full", FULL, 4.92), ("old", OLD, 2.92), ("last2y", MAIN, 2.0))
TF = {"15m": 3, "1h": 12, "4h": 48}
HOLD = {"15m": 288, "1h": 576}                       # 最長持有（5 分根數）
NR_HOLD = {"1h": 288, "4h": 576}
# (規則, 週期) -> (主參數, 鄰居, 鄰居)
GROUPS = {(r, t): p for r, p in (("DT", (3.0, 2.5, 4.0)), ("HS", (2.0, 1.5, 2.5)), ("TR", (2.0, 1.5, 2.5)), ("FL", (5.0, 4.0, 6.0)),
                                 ("SR", (3, 2, 4)), ("RT", (3, 2, 4))) for t in ("15m", "1h")}
GROUPS |= {("NR", "1h"): (50, 30, 80), ("NR", "4h"): (50, 30, 80), ("FB", "15m"): (96, 48, 192), ("FB", "1h"): (72, 36, 144),
           ("VW", "utc"): (8, 6, 12), ("VW", "ny"): (8, 6, 12), ("ML", "15m"): (0.02, 0.01, 0.04), ("ML", "1h"): (0.02, 0.01, 0.04)}
FAMILY = {"DT": 4, "HS": 4, "TR": 44, "FL": 44, "NR": 44, "FB": 255, "SR": 16, "RT": 16, "VW": 30, "ML": 28}
SIG_COLS = ["t_in", "t_out", "side", "ref", "stop_px", "stop_off", "tp_px", "tp_off", "tp_r"]
NAN = np.nan


def key(rule: str, tf: str, p) -> str:
    return f"{rule}|{tf}|{p:g}"


# ---------------------------------------------------------------- K 線合成

class Frame:
    """由 5 分合成的大週期 K，對齊 UTC，只留完整的根。end[k] = 第 k 根收盤後第一根 5 分的位置。"""

    def __init__(self, b: Bars, m: int):
        off = int((-(b.t[0] // STEP)) % m)
        n = max(0, (len(b.t) - off) // m)
        cut = lambda x: x[off:off + n * m].reshape(n, m)
        self.m, self.off = m, off
        self.o, self.c = cut(b.o)[:, 0].copy(), cut(b.c)[:, -1].copy()
        self.h, self.l = cut(b.h).max(axis=1), cut(b.l).min(axis=1)
        self.q = cut(b.q).sum(axis=1)
        self.real = cut(b.real).any(axis=1)
        self.t = b.t[0] + (off + np.arange(n) * m) * STEP
        self.end = off + (np.arange(n) + 1) * m
        pc = np.r_[NAN, self.c[:-1]]
        tr = np.fmax(self.h - self.l, np.fmax(np.abs(self.h - pc), np.abs(self.l - pc)))
        self.atr = pd.Series(tr).rolling(24).mean().to_numpy()

    @property
    def arr(self):
        return self.o, self.h, self.l, self.c, self.q, self.atr


# ---------------------------------------------------------------- 訊號核心
# 每列 = (訊號 K 位置, 方向, 止損價, 止損價距, 止盈價, 止盈價距, 止盈 R 倍數)，用不到的填 nan

@njit(cache=True)
def zigzag(h, l, c, atr, k):
    """收盤從極端價反向走 k×ATR 才確認。回傳 (轉折根, 價, 型態 +1 高 -1 低, 確認根)。"""
    n = len(c)
    pi, pp, pt, pc = np.zeros(n, np.int64), np.zeros(n), np.zeros(n, np.int64), np.zeros(n, np.int64)
    m, d, hi, lo = 0, 0, 0, 0
    for t in range(n):
        if d >= 0 and (hi < 0 or h[t] > h[hi]):
            hi = t
        if d <= 0 and (lo < 0 or l[t] < l[lo]):
            lo = t
        a = atr[t]
        if not a > 0:
            continue
        top = d >= 0 and hi >= 0 and c[t] <= h[hi] - k * a
        bot = not top and d <= 0 and lo >= 0 and c[t] >= l[lo] + k * a
        if top:
            pi[m], pp[m], pt[m], pc[m] = hi, h[hi], 1, t
            m, d, lo = m + 1, -1, -1
            for j in range(hi + 1, t + 1):
                if lo < 0 or l[j] < l[lo]:
                    lo = j
        elif bot:
            pi[m], pp[m], pt[m], pc[m] = lo, l[lo], -1, t
            m, d, hi = m + 1, 1, -1
            for j in range(lo + 1, t + 1):
                if hi < 0 or h[j] > h[hi]:
                    hi = j
    return pi[:m], pp[:m], pt[:m], pc[:m]


@njit(cache=True)
def dt_sig(o, h, l, c, q, atr, k):
    """雙重頂／底。s=+1 頂（做空），s=-1 底（做多），價格乘 s 後共用同一套條件。"""
    pi, pp, pt, pc = zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    pend = np.full(2, -1)  # 每一邊等待中的型態（最後轉折的編號）
    m = 0
    for t in range(len(c)):
        while m < len(pc) and pc[m] <= t:
            if m >= 3:
                pend[0 if pt[m] > 0 else 1] = m
            m += 1
        for z in range(2):
            j = pend[z]
            if j < 0:
                continue
            s = 1.0 if z == 0 else -1.0
            l0, h1, lw, h2 = s * pp[j - 3], s * pp[j - 2], s * pp[j - 1], s * pp[j]
            span = pi[j] - pi[j - 2]
            top = max(h1, h2)
            hi = h[t] if s > 0 else -l[t]
            if t > pc[j] + span or hi > top:
                pend[z] = -1
                continue
            if s * c[t] < lw:
                pend[z] = -1
                a = atr[t]
                if abs(h2 - h1) <= a and 10 <= span <= 100 and l0 <= lw:
                    out.append((float(t), -s, s * (top + 0.1 * a), np.nan, s * (lw - (top - lw)), np.nan, np.nan))
    return out


@njit(cache=True)
def hs_sig(o, h, l, c, q, atr, k):
    """頭肩頂／底。"""
    pi, pp, pt, pc = zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    pend = np.full(2, -1)
    m = 0
    for t in range(len(c)):
        while m < len(pc) and pc[m] <= t:
            if m >= 5:
                pend[0 if pt[m] > 0 else 1] = m
            m += 1
        for z in range(2):
            j = pend[z]
            if j < 0:
                continue
            s = 1.0 if z == 0 else -1.0
            l0, s1, l1, hd, l2, s2 = s * pp[j - 5], s * pp[j - 4], s * pp[j - 3], s * pp[j - 2], s * pp[j - 1], s * pp[j]
            span = pi[j] - pi[j - 4]
            hi = h[t] if s > 0 else -l[t]
            if t > pc[j] + span or hi > hd:
                pend[z] = -1
                continue
            slope = (l2 - l1) / (pi[j - 1] - pi[j - 3])
            neck = l2 + slope * (t - pi[j - 1])
            if s * c[t] < neck:
                pend[z] = -1
                a = atr[t]
                if hd - s1 >= a and hd - s2 >= a and abs(s1 - s2) <= 1.5 * a and abs(l1 - l2) <= 1.5 * a and l0 < min(l1, l2):
                    tp = neck - (hd - (l2 + slope * (pi[j - 2] - pi[j - 1])))
                    out.append((float(t), -s, s * (s2 + 0.1 * a), np.nan, s * tp, np.nan, np.nan))
    return out


@njit(cache=True)
def tr_sig(o, h, l, c, q, atr, k):
    """三角收斂帶量突破。"""
    pi, pp, pt, pc = zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    cq = np.zeros(len(c) + 1)
    for t in range(len(c)):
        cq[t + 1] = cq[t] + q[t]
    m, j = 0, -1
    for t in range(len(c)):
        while m < len(pc) and pc[m] <= t:
            if m >= 3:
                j = m
            m += 1
        if j < 0 or t < 20:
            continue
        hb, lb = (j, j - 1) if pt[j] > 0 else (j - 1, j)
        ha, la = hb - 2, lb - 2
        a = atr[t]
        dh, dl = pp[hb] - pp[ha], pp[lb] - pp[la]
        if not (dh <= 0.5 * a and dl >= -0.5 * a and (dh < -0.5 * a or dl > 0.5 * a)):
            continue
        x0 = pi[j - 3]
        su, sd = dh / (pi[hb] - pi[ha]), dl / (pi[lb] - pi[la])
        u, d = pp[hb] + su * (t - pi[hb]), pp[lb] + sd * (t - pi[lb])
        w0 = (pp[hb] + su * (x0 - pi[hb])) - (pp[lb] + sd * (x0 - pi[lb]))
        w = u - d
        if not (t - x0 >= 20 and w > 0 and w <= 0.6 * w0 and q[t] >= 1.5 * (cq[t] - cq[t - 20]) / 20):
            continue
        if c[t] > u + 0.1 * a:
            out.append((float(t), 1.0, d - 0.1 * a, np.nan, np.nan, w0, np.nan))
            j = -1
        elif c[t] < d - 0.1 * a:
            out.append((float(t), -1.0, u + 0.1 * a, np.nan, np.nan, w0, np.nan))
            j = -1
    return out


@njit(cache=True)
def fl_sig(o, h, l, c, q, atr, f):
    """旗形。s=+1 多、-1 空。"""
    out = [(0.0,) * 7][:0]
    n = len(c)
    for z in range(2):
        s = 1.0 if z == 0 else -1.0
        hi, lo = (h, l) if z == 0 else (-l, -h)
        for t in range(22, n):
            top, low = -np.inf, np.inf  # 整理區 p+1..t-1 的最高、最低
            for p in range(t - 1, t - 22, -1):
                if t - 1 - p >= 5 and hi[p] >= top and s * c[t] > hi[p]:
                    a0 = p
                    for i in range(p - 1, max(p - 12, -1), -1):
                        if lo[i] < lo[a0]:
                            a0 = i
                    if 1 <= a0 < p:
                        pole = hi[p] - lo[a0]
                        ok = pole >= f * atr[a0 - 1] and hi[p] - low <= 0.4 * pole
                        for i in range(a0, p):
                            if hi[i] > hi[p]:
                                ok = False
                        if ok:
                            out.append((float(t), s, s * (low - 0.1 * atr[t]), np.nan, np.nan, pole, np.nan))
                            break
                top, low = max(top, hi[p]), min(low, lo[p])
    return out


@njit(cache=True)
def nr_sig(h, l, c, ema, end, c5, m):
    """內包＋NR7。回傳的第一欄是「觸發的那根 5 分 K」位置。"""
    out = [(0.0,) * 7][:0]
    for k in range(6, len(c)):
        if not (h[k] <= h[k - 1] and l[k] >= l[k - 1]):
            continue
        small = True
        for i in range(k - 6, k):
            if h[i] - l[i] < h[k] - l[k]:
                small = False
        if not small or c[k] == ema[k]:
            continue
        s = 1.0 if c[k] > ema[k] else -1.0
        for j in range(end[k], min(end[k] + 3 * m, len(c5))):
            if (s > 0 and c5[j] > h[k]) or (s < 0 and c5[j] < l[k]):
                out.append((float(j), s, l[k - 1] if s > 0 else h[k - 1], np.nan, np.nan, np.nan, 2.0))
                break
    return out


@njit(cache=True)
def fb_sig(o, h, l, c, q, atr, look):
    """假突破反向。z=0 刺穿前高做空。"""
    out = [(0.0,) * 7][:0]
    n = len(c)
    for z in range(2):
        s = 1.0 if z == 0 else -1.0
        hi = h if z == 0 else -l
        for t in range(look, n):
            a = t - look
            for i in range(t - look + 1, t):
                if hi[i] >= hi[a]:
                    a = i
            level = hi[a]
            if t - a < 12 or not hi[t] > level:
                continue
            top = hi[t]
            for u in range(t, min(t + 3, n)):
                top = max(top, hi[u])
                if s * c[u] < level:
                    out.append((float(u), -s, s * (top + 0.1 * atr[u]), np.nan, np.nan, np.nan, 2.0))
                    break
    return out


@njit(cache=True)
def levels(px, a, need):
    """每個轉折價 ±0.5 ATR 內有 >= need 個轉折（含自己）就取平均。px 要先排序。"""
    out = np.zeros(len(px))
    m, i0, i1, tot = 0, 0, 0, 0.0
    for k in range(len(px)):
        while i1 < len(px) and px[i1] <= px[k] + 0.5 * a:
            tot += px[i1]
            i1 += 1
        while px[i0] < px[k] - 0.5 * a:
            tot -= px[i0]
            i0 += 1
        if i1 - i0 >= need:
            out[m] = tot / (i1 - i0)
            m += 1
    return out[:m]


@njit(cache=True)
def sr_sig(o, h, l, c, q, atr, need):
    """多次測試的支撐壓力＋反轉 K。"""
    pi, pp, pt, pc = zigzag(h, l, c, atr, 2.0)
    out = [(0.0,) * 7][:0]
    m, first = 0, 0
    for t in range(5, len(c)):
        while m < len(pc) and pc[m] <= t:
            m += 1
        while first < m and pi[first] <= t - 300:
            first += 1
        a, rng = atr[t], h[t] - l[t]
        if not (a > 0 and rng >= a):
            continue
        bull = (min(o[t], c[t]) - l[t] >= 0.6 * rng) or (c[t - 1] < o[t - 1] and c[t] > o[t] and o[t] <= c[t - 1] and c[t] >= o[t - 1])
        bear = (h[t] - max(o[t], c[t]) >= 0.6 * rng) or (c[t - 1] > o[t - 1] and c[t] < o[t] and o[t] >= c[t - 1] and c[t] <= o[t - 1])
        if not (bull or bear) or m - first < need:
            continue
        lv = levels(np.sort(pp[first:m]), a, need)
        if len(lv) == 0:
            continue
        x = lv[np.argmin(np.abs(lv - c[t]))]
        if bull and l[t] <= x + 0.25 * a and c[t] > x and c[t - 5] > x + a:
            out.append((float(t), 1.0, min(l[t], x) - 0.25 * a, np.nan, np.nan, np.nan, 2.0))
        if bear and h[t] >= x - 0.25 * a and c[t] < x and c[t - 5] < x - a:
            out.append((float(t), -1.0, max(h[t], x) + 0.25 * a, np.nan, np.nan, np.nan, 2.0))
    return out


@njit(cache=True)
def rt_sig(o, h, l, c, q, atr, need):
    """突破水平後回踩站穩。"""
    pi, pp, pt, pc = zigzag(h, l, c, atr, 2.0)
    out = [(0.0,) * 7][:0]
    n = len(c)
    m, first = 0, 0
    for t in range(10, n):
        while m < len(pc) and pc[m] <= t:
            m += 1
        while first < m and pi[first] <= t - 300:
            first += 1
        a = atr[t]
        if not a > 0 or m - first < need:
            continue
        mx, mn = c[t - 10:t].max(), c[t - 10:t].min()
        if not (c[t] > mx or c[t] < mn):
            continue
        lv = levels(np.sort(pp[first:m]), a, need)
        for z in range(2):
            s = 1.0 if z == 0 else -1.0
            prev = mx if z == 0 else -mn
            best = -np.inf  # 符合突破的水平裡離收盤最近的
            for x in lv:
                if s * c[t] > s * x + 0.5 * a and prev <= s * x + 0.5 * a:
                    best = max(best, s * x)
            if best == -np.inf:
                continue
            low, touched = np.inf, False
            for u in range(t + 1, min(t + 25, n)):
                au = atr[u]
                lo = l[u] if z == 0 else -h[u]
                if s * c[u] < best - 0.25 * au:
                    break
                if lo <= best + 0.25 * au:
                    touched = True
                if touched:
                    low = min(low, lo)
                if lo <= best + 0.25 * au and s * c[u] > best and s * (c[u] - o[u]) > 0:
                    out.append((float(u), s, s * (low - 0.5 * au), np.nan, np.nan, np.nan, 2.0))
                    break
    return out


@njit(cache=True)
def vw_sig(o, h, l, c, vw, seg, ok, atr1h, need):
    """強勢日第一次回踩當日均價。seg = 第幾天（起算點切），ok = 這天可交易。"""
    out = [(0.0,) * 7][:0]
    k0, top, bot, done, up, dn = 0, -np.inf, np.inf, False, 0, 0  # up/dn = 之前連續幾根收在均價上／下
    for t in range(len(c)):
        if t == 0 or seg[t] != seg[t - 1]:
            k0, top, bot, done, up, dn = t, -np.inf, np.inf, False, 0, 0
        top, bot = max(top, h[t]), min(bot, l[t])
        a = atr1h[t]
        if ok[t] and not done and t - k0 + 1 >= 16 and a > 0:
            s = 0.0
            if up >= need and top - o[k0] >= 2 * a and l[t] <= vw[t] and c[t] > vw[t]:
                s = 1.0
            elif dn >= need and o[k0] - bot >= 2 * a and h[t] >= vw[t] and c[t] < vw[t]:
                s = -1.0
            if s != 0:
                out.append((float(t), s, np.nan, a, np.nan, np.nan, 2.0))
                done = True
        up = up + 1 if c[t] > vw[t] else 0
        dn = dn + 1 if c[t] < vw[t] else 0
    return out


KERNEL = {"DT": dt_sig, "HS": hs_sig, "TR": tr_sig, "FL": fl_sig, "FB": fb_sig, "SR": sr_sig, "RT": rt_sig}


# ---------------------------------------------------------------- 單幣訊號

def table(b: Bars, i, x, ref, rows, rmax: float = 0.08) -> pd.DataFrame:
    """決策時點就知道的資訊；用訊號收盤價篩 R（0.6%~rmax，預設 8%）與止盈 >= 0.5R。"""
    a = np.asarray(rows, float).reshape(-1, 7)
    side, sp, so, tp, to, tr = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    risk = np.where(np.isfinite(so), so / ref, side * (ref - sp) / ref)
    tpd = np.where(np.isfinite(tp), side * (tp - ref) / ref, np.where(np.isfinite(to), to / ref, tr * risk))
    ok = (risk >= 0.006) & (risk <= rmax) & (tpd >= 0.5 * risk) & (x > i)
    d = pd.DataFrame(dict(zip(SIG_COLS, (b.t[0] + i * STEP, b.t[0] + x * STEP, side.astype(np.int64), ref, sp, so, tp, to, tr))))
    return d[ok].sort_values("t_in", kind="stable").reset_index(drop=True)


def rows_of(r) -> np.ndarray:
    return np.asarray(r, float).reshape(-1, 7)


def anchors(f: Frame, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """15 分根的 (第幾天, 這天能不能交易, 下一個起算點 UTC 毫秒)。"""
    day = DAY * STEP
    if kind == "utc":
        seg = f.t // day
        start, nxt, week = seg * day, (seg + 1) * day, np.ones(len(seg), bool)
    else:
        loc = pd.to_datetime(f.t, unit="ms", utc=True).tz_convert("America/New_York").tz_localize(None)
        date = (loc - pd.Timedelta("9h30min")).normalize()
        ms = lambda d: ((d + pd.Timedelta("9h30min")).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
                        - pd.Timestamp(0)) // pd.Timedelta("1ms")
        seg = ((date - pd.Timestamp(0)) // pd.Timedelta("1D")).to_numpy()
        start, nxt, week = np.asarray(ms(date)), np.asarray(ms(date + pd.Timedelta("1D"))), np.asarray(date.dayofweek < 5)
    full = f.t[0] == start[0] if len(seg) else False  # 資料開頭不完整的那天不做
    return seg.astype(np.int64), week & (full | (seg != seg[:1])), nxt.astype(np.int64)


def vw_table(b: Bars, f: Frame, hr: Frame, kind: str, need: int, vw: np.ndarray) -> pd.DataFrame:
    seg, ok, nxt = anchors(f, kind)
    k = (f.end - hr.off) // hr.m - 1  # 15 分收盤時已收完的 1 小時根
    a1 = np.where((k >= 0) & (k < len(hr.atr)), hr.atr[np.clip(k, 0, max(len(hr.atr) - 1, 0))], NAN)
    r = rows_of(vw_sig(f.o, f.h, f.l, f.c, vw, seg, ok, a1, need))
    t = r[:, 0].astype(np.int64)
    i = f.end[t]
    x = np.minimum((nxt[t] - b.t[0]) // STEP, i + HOLD["15m"])
    return table(b, i, x, f.c[t], r)


def day_vwap(b: Bars, f: Frame, kind: str) -> np.ndarray:
    """從起算點累計的均價，取每根 15 分收盤時的值（以 5 分典型價估成交量）。"""
    seg5 = anchors(Frame(b, 1), kind)[0]
    g = pd.Series(seg5)
    num = pd.Series(b.q).groupby(g).cumsum().to_numpy()
    den = pd.Series(b.q / ((b.h + b.l + b.c) / 3)).groupby(g).cumsum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        v = pd.Series(num / den).ffill().to_numpy()
    return v[f.end - 1]


def signals(b: Bars, only=None) -> dict[str, pd.DataFrame]:
    """所有規則組的訊號表（不含 ML）。"""
    fr = {n: Frame(b, m) for n, m in TF.items()}
    out = {}
    for (rule, tf), ps in GROUPS.items():
        if rule == "ML" or (only and rule not in only):
            continue
        if rule == "VW":
            f = fr["15m"]
            vw = day_vwap(b, f, tf)
            for p in ps:
                out[key(rule, tf, p)] = vw_table(b, f, fr["1h"], tf, p, vw)
            continue
        f = fr[tf]
        for p in ps:
            if rule == "NR":
                ema = pd.Series(f.c).ewm(span=p, adjust=False).mean().to_numpy()
                r = rows_of(nr_sig(f.h, f.l, f.c, ema, f.end, b.c, f.m))
                j = r[:, 0].astype(np.int64)
                out[key(rule, tf, p)] = table(b, j + 1, j + 1 + NR_HOLD[tf], b.c[j], r)
                continue
            r = rows_of(KERNEL[rule](*f.arr, p))
            k = r[:, 0].astype(np.int64)
            i = f.end[k]
            out[key(rule, tf, p)] = table(b, i, i + HOLD[tf], f.c[k], r)
    return out


def to_orders(sym: str, b: Bars, s: pd.DataFrame) -> pd.DataFrame:
    """用實際進場開盤價換成止損／止盈距離（比例）；開盤已超過止損或止盈就不做。"""
    i, x = b.pos(s["t_in"]), b.pos(s["t_out"])
    ok = (i > 0) & (x > i) & b.real[np.maximum(i, 0)]
    s, i = s[ok], i[ok]
    e, side = b.o[i], s["side"].to_numpy(float)
    sp, so, tp, to, tr = (s[c].to_numpy(float) for c in SIG_COLS[4:])
    stop = np.where(np.isfinite(sp), sp, e - side * so)
    risk = side * (e - stop) / e
    tpd = np.where(np.isfinite(tp), side * (tp - e) / e, np.where(np.isfinite(to), to / e, tr * risk))
    d = pd.DataFrame({"symbol": sym, "t_in": s["t_in"].to_numpy(), "t_out": s["t_out"].to_numpy(), "side": s["side"].to_numpy(), "risk": risk, "tp": tpd})
    return d[(risk > 0) & (tpd > 0)].reset_index(drop=True)


# ---------------------------------------------------------------- 模擬

@njit(cache=True)
def sim(o, h, l, i, x, side, risk, tpd, seq):
    """回傳 (有沒有做, 出場價, 出場根, 0 到時／1 止損／2 止盈)。同一根同時碰到算止損；止盈要穿過 1bp。"""
    n = len(i)
    keep, px, ex, kind = np.zeros(n, np.bool_), np.zeros(n), np.zeros(n, np.int64), np.zeros(n, np.int64)
    free = -1
    for k in range(n):
        if seq and i[k] < free:
            continue
        s, e = side[k], o[i[k]]
        sp, tp = e * (1 - s * risk[k]), e * (1 + s * tpd[k])
        p, j, r = o[x[k]], x[k], 0
        for u in range(i[k], x[k]):
            if (s > 0 and l[u] <= sp) or (s < 0 and h[u] >= sp):
                p, j, r = (min(sp, o[u]) if s > 0 else max(sp, o[u])), u, 1
                break
            if (s > 0 and h[u] >= tp * 1.0001) or (s < 0 and l[u] <= tp * 0.9999):
                p, j, r = tp, u, 2
                break
        keep[k], px[k], ex[k], kind[k] = True, p, j, r
        free = j + (1 if r else 0)
    return keep, px, ex, kind


def fund_path(sym: str) -> Path:
    p = LOCAL / "funding" / f"{sym}.csv.gz"
    return p if p.exists() else data_dir("binance_funding") / f"{sym}.csv.gz"


def execute(sym: str, od: pd.DataFrame, b: Bars | None = None, fund: pd.DataFrame | None = None, seq: bool = True) -> pd.DataFrame:
    """od：t_in、t_out、side、risk、tp（距離比例）。成本與資金費用沿用 crypto_st。"""
    b = b or load(sym)
    od = od.sort_values("t_in", kind="stable")
    i, x = b.pos(od["t_in"]), b.pos(od["t_out"])
    ok = (i > 0) & (x > i)
    ok &= b.real[np.maximum(i, 0)] & (od["risk"].to_numpy() > 0) & (od["tp"].to_numpy() > 0)
    od, i, x = od[ok], i[ok], x[ok]
    if od.empty:
        return pd.DataFrame()
    side, risk, tpd = od["side"].to_numpy(np.int64), od["risk"].to_numpy(float), od["tp"].to_numpy(float)
    keep, px, j, kind = sim(b.o, b.h, b.l, i, x, side, risk, tpd, seq)
    i, x, side, risk, tpd, px, j, kind = (a[keep] for a in (i, x, side, risk, tpd, px, j, kind))
    t_exit = b.t[j] + np.where(kind > 0, STEP, 0)
    if fund is None:
        fund = pd.read_csv(fund_path(sym))
    ft, fr = fund["time"].to_numpy(np.int64) // 60_000 * 60_000, cs(fund["rate"].to_numpy(float))
    n_f = (fr[np.searchsorted(ft, t_exit, "right")] - fr[np.searchsorted(ft, b.t[i], "right")]) * -side
    gross = side * (px / b.o[i] - 1)
    slip = 1e-4 if sym in MAJORS else 3e-4
    s_tot = slip * np.where(kind == 1, 3, np.where(kind == 2, 1, 2))  # 進場一次；止損加倍；止盈掛單不算
    net = gross + n_f - FEE - np.where(kind == 2, MAKER, FEE) - s_tot
    return pd.DataFrame({
        "symbol": sym, "side": side, "time": pd.to_datetime(b.t[i], unit="ms", utc=True), "exit_t": pd.to_datetime(t_exit, unit="ms", utc=True),
        "t_in": b.t[i], "plan": x - i, "hold": j + (kind > 0) - i, "risk": risk, "tp": tpd, "kind": kind, "gross_bp": gross * 1e4,
        "fund_bp": n_f * 1e4, "net_bp": net * 1e4, "r_net": net / risk, "r_slip2": (net - s_tot) / risk})


def controls(name: str, tr: pd.DataFrame, seed: int) -> list[pd.DataFrame]:
    """每筆 5 份：(1) 隨機方向 (2) 同方向、進場日挪 ±1~30 天。距離與最長持有不變。"""
    rng = np.random.default_rng(seed)
    d = tr.loc[tr.index.repeat(5)].reset_index(drop=True)
    base = pd.DataFrame({"symbol": d["symbol"], "t_in": d["t_in"], "t_out": d["t_in"] + d["plan"] * STEP, "side": d["side"],
                         "risk": d["risk"], "tp": d["tp"]})
    one, two = base.copy(), base.copy()
    one["side"] = rng.choice([-1, 1], len(d))
    sh = rng.choice(np.r_[-30:0, 1:31], len(d))
    if name.startswith("VW|ny"):
        for _ in range(50):
            w = (pd.to_datetime(d["t_in"] + sh * DAY * STEP, unit="ms").dt.dayofweek >= 5).to_numpy()
            sh[w] = rng.choice(np.r_[-30:0, 1:31], w.sum())
    two["t_in"] += sh * DAY * STEP
    two["t_out"] += sh * DAY * STEP
    return [one, two]


# ---------------------------------------------------------------- 流程

def _coin(arg) -> dict[str, pd.DataFrame]:
    sym, pool = arg
    b = load(sym)
    out = {}
    for k, s in signals(b).items():
        od = within_ms(to_orders(sym, b, s))
        d = execute(sym, in_pool(od, pool), b) if len(od) else od
        if len(d):
            out[k] = d
    return out


def within_ms(od: pd.DataFrame) -> pd.DataFrame:
    lo, hi = (int(t.timestamp() * 1000) for t in FULL)
    return od[(od["t_in"] >= lo) & (od["t_in"] < hi)]


def _ctl(arg):
    sym, jobs = arg
    b, fund = load(sym), pd.read_csv(fund_path(sym))
    out = []
    for k, d in jobs:
        r = execute(sym, d, b, fund, seq=False)
        if len(r):
            out.append((k, r[["symbol", "side", "time", "exit_t", "r_net"]]))
    return out


def stats_row(d: pd.DataFrame, ctl: list[pd.DataFrame], years: float) -> dict:
    if d.empty:
        return {"n": 0}
    r = d["r_net"]
    w, l = r[r > 0].mean(), -r[r <= 0].mean()
    return {"n": len(d), "n_per_year": len(d) / years, "win": (r > 0).mean(), "be_win": l / (w + l), "hold_h": d["hold"].mean() / HOUR,
            "tp_rate": (d["kind"] == 2).mean(), "stop_rate": (d["kind"] == 1).mean(), "risk_med": d["risk"].median(),
            "gross_bp": d["gross_bp"].mean(), "r_net": r.mean(), "t": tday(d), "r_slip2": d["r_slip2"].mean(),
            "long_r": d.loc[d["side"] > 0, "r_net"].mean(), "short_r": d.loc[d["side"] < 0, "r_net"].mean(),
            "ctl_side": ctl[0]["r_net"].mean(), "ctl_day": ctl[1]["r_net"].mean(), "r_min": r.min(), "r_max": r.max()}


def gate(rule: str, mains: list[pd.DataFrame], ctl: list[pd.DataFrame]) -> dict:
    """mains = [主設定, 鄰居, 鄰居]，整段樣本。"""
    from research.validation_gate import GateConfig, evaluate
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    return evaluate(mains[0][c + ["r_slip2"]], random_baseline=ctl, cfg=GateConfig(family_trials=FAMILY[rule], risk=0.003),
                    neighbors=[m[c] for m in mains[1:]])


def evaluate_all(tr: dict[str, pd.DataFrame], groups: list[tuple], ex, part: str) -> None:
    """對照、統計、逐年、過關判定；寫出 part 的部分表再合併成三個報告。"""
    co, keys = {}, [key(r, t, p) for r, t in groups for p in GROUPS[r, t]]
    by: dict[str, list] = {}
    for z, k in enumerate(keys):
        if k not in tr:
            continue
        for j, c in enumerate(controls(k, tr[k], 20261231 + z)):
            for s, g in c.groupby("symbol"):
                by.setdefault(s, []).append(((k, j), g))
    for res in ex.map(_ctl, by.items(), chunksize=2):
        for kj, d in res:
            co.setdefault(kj, []).append(d)
    co = {kj: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for kj, v in co.items()}
    empty = pd.DataFrame({"symbol": [], "side": [], "time": pd.to_datetime([], utc=True), "exit_t": pd.to_datetime([], utc=True),
                          "r_net": [], "r_slip2": []})
    rows, years, gates = [], [], []
    for rule, tf in groups:
        ks = [key(rule, tf, p) for p in GROUPS[rule, tf]]
        for z, k in enumerate(ks):
            d = tr.get(k, empty)
            ctl = [co.get((k, j), empty) for j in (0, 1)]
            for nm, w, yrs in SAMPLES:
                rows.append({"cfg": k, "group": f"{rule}|{tf}", "role": "nb" if z else "main", "sample": nm}
                            | stats_row(within(d, w), [within(c, w) for c in ctl], yrs - (rule == "ML" and nm != "last2y")))  # ML 從 2023 起
            if len(d):
                y = d.groupby(d["time"].dt.year)
                for yr, g in y:
                    cy = [c[c["time"].dt.year == yr]["r_net"].mean() for c in ctl]
                    years.append({"cfg": k, "year": yr, "n": len(g), "win": (g["r_net"] > 0).mean(), "r_net": g["r_net"].mean(),
                                  "r_sum": g["r_net"].sum(), "ctl_side": cy[0], "ctl_day": cy[1]})
        mains = [within(tr.get(k, empty), FULL) for k in ks]
        g = {"group": f"{rule}|{tf}", "cfg": ks[0], "family": FAMILY[rule], "n": len(mains[0])}
        if len(mains[0]):
            res = gate(rule, mains, [within(co.get((ks[0], j), empty), FULL) for j in (0, 1)])
            fp = res["checks"]["family_p"]
            g |= {"verdict": res["verdict"], "failed": " ".join(res["failed"]), "skipped": " ".join(res["skipped"]),
                  "only_corr_missing": not res["failed"] and res["skipped"] == ["baseline_corr"], "family_p": fp["value"], "raw_p": fp["p"],
                  "r_net": mains[0]["r_net"].mean(), "nb1": mains[1]["r_net"].mean(), "nb2": mains[2]["r_net"].mean()}
        else:
            g |= {"verdict": "沒有交易", "only_corr_missing": False}
        gates.append(g)
    KEEP.mkdir(parents=True, exist_ok=True)
    for k in keys:
        if k in tr:
            tr[k].to_csv(KEEP / f"{k.replace('|', '_')}.csv.gz", index=False, float_format="%.6g")
    for nm, d in (("summary", rows), ("gate", gates), ("yearly", years)):
        pd.DataFrame(d).to_csv(KEEP / f"part_{nm}_{part}.csv", index=False, float_format="%.5g")
        parts = [KEEP / f"part_{nm}_{p}.csv" for p in ("rules", "ml")]
        pd.concat([pd.read_csv(p) for p in parts if p.exists()], ignore_index=True).to_csv(
            OUT / f"chart_patterns_{nm}_20261231.csv", index=False, float_format="%.5g")


def copy_funding(syms) -> None:
    (LOCAL / "funding").mkdir(exist_ok=True)
    for s in syms:
        src, dst = data_dir("binance_funding") / f"{s}.csv.gz", LOCAL / "funding" / f"{s}.csv.gz"
        if not dst.exists() and src.exists():
            shutil.copy(src, dst)


def universe() -> tuple[pd.DataFrame, list[str]]:
    pool = pd.read_csv(LOCAL / "pool.csv")
    syms = [s for s in sorted(pool["symbol"].unique()) if (LOCAL / f"{s}.npz").exists()]
    miss = sorted(set(pool["symbol"]) - set(syms))
    copy_funding(syms)
    nofund = [s for s in syms if not fund_path(s).exists()]
    print(f"{len(syms)} 個幣，缺 K 線：{miss}，缺資金費用：{nofund}", flush=True)
    return pool, [s for s in syms if s not in nofund]


def main(argv: list[str]) -> None:
    pool, syms = universe()
    trial = bool(argv)
    syms = argv or syms
    with ProcessPoolExecutor(4) as ex:
        parts: dict[str, list] = {}
        for r in ex.map(_coin, [(s, pool) for s in syms], chunksize=1):
            for k, d in r.items():
                parts.setdefault(k, []).append(d)
        tr = {k: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
        print("訊號與模擬完成", flush=True)
        if trial:
            for (rule, tf), ps in GROUPS.items():
                for p in ps:
                    k = key(rule, tf, p)
                    if rule != "ML":
                        d = tr.get(k)
                        print(k, 0 if d is None else (len(d), round(d["r_net"].mean(), 3), d["kind"].value_counts().to_dict()))
            return
        evaluate_all(tr, [g for g in GROUPS if g[0] != "ML"], ex, "rules")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main(sys.argv[1:])
