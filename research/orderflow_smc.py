"""逐筆訂單流、SMC＋時段、自估爆倉區回測（2026-12-31，只做研究）。規格：docs/prereg/prereg_orderflow_smc_20261231.md（凍結）。

python -m research.tick_flow_data ticks / oi                                   # 先彙整資料
CRYPTO_ST_LOCAL=/tmp/cst TICK_LOCAL=/tmp/tick python -m research.orderflow_smc [SYM ...]   # 給幣名 = 試跑

模擬、成本、對照、關卡沿用 chart_patterns.py，這裡只有資料對齊和訊號。
核心都用「s=+1 做多、-1 做空」鏡像；每列同 chart_patterns：(訊號根, 方向, 止損價, 止損距, 止盈價, 止盈距, 止盈R)。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from denny_quant import smc
from research import chart_patterns as m
from research.chart_patterns import NAN, Frame, rows_of, table
from research.crypto_st import DAY, HOUR, Bars, cs, in_pool, load
from research.crypto_st_data import STEP
from research.tick_flow_data import BIN, LOCAL as TICK, NB

TF = {"5m": 1, "15m": 3, "30m": 6, "1h": 12, "4h": 48}
HOLD = {"5m": DAY, "15m": DAY, "1h": 2 * DAY, "4h": 10 * DAY}
RMAX = {"4h": 0.16}
P = {"LS": (2.0, 1.5, 2.5), "LV": (3, 2, 5), "LB": (1.0, 0.5, 1.5), "SF": (3.0, 2.5, 3.5), "AB": (2.0, 1.5, 2.5), "SI": (3, 2, 4),
     "CD": (2.0, 1.5, 2.5), "VA": (2, 1, 3), "VB": (1.0, 0.5, 1.5), "VP": (5, 3, 10), "KZ": (2, 1, 3), "KF": (2, 1, 3),
     "SB": (0.1, 0.05, 0.2), "FV": (0.25, 0.15, 0.4), "SM": (3, 2, 4), "HM": (3.0, 2.0, 5.0), "HR": (0.98, 0.96, 0.99),
     "HF": (0.98, 0.96, 0.99), "HC": (0.98, 0.96, 0.99)}
TFS = {"LS": ("15m", "1h", "4h"), "LV": ("15m", "1h"), "LB": ("15m", "1h"), "SF": ("1h",), "AB": ("15m", "1h"), "SI": ("15m", "1h"),
       "CD": ("1h", "4h"), "VA": ("day", "week"), "VB": ("1h",), "VP": ("15m",), "KZ": ("asia", "london", "ny"),
       "KF": ("asia", "london", "ny"), "SB": ("5m",), "FV": ("15m", "1h"), "SM": ("4h",), "HM": ("1h", "4h"), "HR": ("15m", "1h"),
       "HF": ("15m", "1h"), "HC": ("1h",)}
GROUPS = {(r, t): P[r] for r in P for t in TFS[r]}
FAMILY = {**dict.fromkeys(("LS", "LV", "LB", "SF", "AB", "SI", "CD"), 154), **dict.fromkeys(("VA", "VB", "VP"), 20),
          **dict.fromkeys(("KZ", "KF", "SB", "FV", "SM"), 265), **dict.fromkeys(("HM", "HR", "HF", "HC"), 28)}
# 紐約時間（分鐘）：參考區間、狙擊時段
KZ = {"asia": ((570, 960), (1200, 1440)), "london": ((1200, 1440), (120, 300)), "ny": ((120, 300), (420, 600))}
LEV = np.array([[10.0, 0.25], [25.0, 0.35], [50.0, 0.25], [100.0, 0.15]])
DAY_MS = DAY * STEP


# ---------------------------------------------------------------- 逐筆資料對齊到 5 分格

def size_weights(day_hist: np.ndarray, share: float = 0.2, back: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """每天的（大單權重, 小單權重）[天, 16]：前 back 天（不含當天）成交額由大往下、由小往上各 share。缺資料的天 = nan。"""
    s = pd.DataFrame(day_hist).rolling(back).sum().shift(1).to_numpy()
    tot = s.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(tot > 0, s / tot, np.nan)
        up = np.cumsum(f, axis=1)                       # 由小往上
        dn = np.cumsum(f[:, ::-1], axis=1)[:, ::-1]     # 由大往下
        part = lambda c: np.where(f > 0, np.clip((share - (c - f)) / f, 0, 1), 0.0)
        big, small = part(dn), part(up)
    bad = ~np.isfinite(tot[:, 0]) | ~(tot[:, 0] > 0)
    big[bad], small[bad] = np.nan, np.nan
    return big, small


class Flow:
    """和 Bars 同一個 5 分格子的逐筆彙整。沒有逐筆檔的月份是 nan。"""

    def __init__(self, sym: str, b: Bars, months=None):
        n = len(b.t)
        hist = np.full((n, 2, NB), np.nan, np.float32)
        ptr = np.zeros(n + 1, np.int64)
        parts = []
        month = pd.DatetimeIndex(b.utc).tz_localize(None).to_period("M")
        for mo in month.unique():
            p = TICK / "ticks" / f"{sym}_{mo}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            i0 = (int(mo.start_time.value // 1_000_000) - b.t[0]) // STEP  # 可能早於 b.t[0]
            h = z["hist"]
            a, e = max(i0, 0), min(i0 + len(h), n)
            hist[a:e] = h[a - i0:e - i0]
            k = z["fp_bar"].astype(np.int64) + i0
            ok = (k >= 0) & (k < n)
            ptr[1:] += np.bincount(k[ok], minlength=n)
            parts.append([z[c][ok] for c in ("fp_bin", "fp_sell", "fp_buy")])
        self.ptr = np.cumsum(ptr)
        self.bin, self.sell, self.buy = ((np.concatenate([p[j] for p in parts]) if parts else np.zeros(0)).astype(ty)
                                         for j, ty in enumerate((np.int64, np.float64, np.float64)))
        self.has = np.isfinite(hist[:, 0, 0])
        day = b.t // DAY_MS
        self.day = day - day[0]
        dh = np.zeros((self.day[-1] + 1, NB))
        np.add.at(dh, self.day, np.nan_to_num(hist.sum(axis=1)))
        full = np.bincount(self.day, self.has, len(dh)) == DAY
        dh[~full] = np.nan
        self.full_day = full
        big, small = size_weights(dh)
        net = hist[:, 1] - hist[:, 0]
        self.L = (net * big[self.day]).sum(axis=1)
        self.S = (net * small[self.day]).sum(axis=1)
        self.tot = hist.sum(axis=(1, 2)).astype(float)
        self.net = net.sum(axis=1).astype(float)


class FF:
    """某週期的 K ＋ 訂單流。"""

    def __init__(self, b: Bars, fl: Flow, k: int):
        self.f = f = Frame(b, k)
        n = len(f.c)
        cut = lambda x: x[f.off:f.off + n * k].reshape(n, k).sum(axis=1)
        self.L, self.S, self.tot, self.net = (cut(x) for x in (fl.L, fl.S, fl.tot, fl.net))
        self.per_day = DAY // k
        self.bar_L = self.z(self.L, 1)
        self.zL, self.zS, self.zD = self.z(self.L, 4), self.z(self.S, 4), self.z(self.net, 1)
        i5 = f.off + np.arange(n + 1) * k
        self.p0 = fl.ptr[i5]
        self.day = f.t // DAY_MS

    def z(self, x, w):
        with np.errstate(invalid="ignore", divide="ignore"):
            r = pd.Series(pd.Series(x).rolling(w).sum().to_numpy() / pd.Series(self.tot).rolling(w).sum().to_numpy())
        r = r.replace([np.inf, -np.inf], np.nan)
        g = r.shift(1).rolling(30 * self.per_day, min_periods=10 * self.per_day)
        return ((r - g.mean()) / g.std()).to_numpy()

    def quant(self, x, q):
        """之前 30 天（不含這根）的 q 分位。"""
        return pd.Series(x).shift(1).rolling(30 * self.per_day, min_periods=10 * self.per_day).quantile(q).to_numpy()


def prev_hl(f: Frame, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每根對應的「前一段」（日或週）高低點；前一段不連續就 nan。"""
    g = pd.DataFrame({"s": seg, "h": f.h, "l": f.l}).groupby("s").agg(h=("h", "max"), l=("l", "min"))
    g = g.reindex(np.arange(seg[0], seg[-1] + 1)).shift(1)
    if len(g) > 1:
        g.iloc[1] = np.nan  # 第一段可能不完整
    return g["h"].to_numpy()[seg - seg[0]], g["l"].to_numpy()[seg - seg[0]]


# ---------------------------------------------------------------- A 訂單流

def ext_rows(cond_long, cond_short, f, atr):
    """逐根條件 → 列；止損 = 這根極端價外 0.25 ATR。"""
    k = np.flatnonzero(cond_long | cond_short)
    s = np.where(cond_long[k], 1.0, -1.0)
    o = np.full(len(k), NAN)
    return np.c_[k, s, np.where(s > 0, f.l[k], f.h[k]) - s * 0.25 * atr[k], o, o, o, np.full(len(k), 2.0)]


def side_rows(cond_long, cond_short, off, tp_r=2.0):
    """逐根條件 → 列；止損用距離。"""
    k = np.flatnonzero(cond_long | cond_short)
    s = np.where(cond_long[k], 1.0, -1.0)
    o = np.full(len(k), NAN)
    return np.c_[k, s, o, off[k], o, o, np.full(len(k), tp_r)]


@njit(cache=True)
def lv_sig(h, l, c, atr, seg, ph, pl, L, S, n):
    """刺穿前一日／週低點後 n 根內收回，期間小單賣、大單買。每段每邊只看第一次刺穿。"""
    out = [(0.0,) * 7][:0]
    done = np.full(2, -1)
    for t in range(1, len(c)):
        for z in range(2):
            s = 1.0 if z == 0 else -1.0
            lv = pl[t] if z == 0 else ph[t]
            lo = l if z == 0 else -h
            if done[z] == seg[t] or not lo[t] < s * lv:
                continue
            done[z] = seg[t]
            if not s * c[t - 1] >= s * lv:  # 前一根已經在外面：不是新的刺穿
                continue
            low, a, b = np.inf, 0.0, 0.0
            for u in range(t, min(t + n, len(c))):
                low, a, b = min(low, lo[u]), a + s * L[u], b + s * S[u]
                if s * c[u] > s * lv:
                    if a > 0 and b < 0:
                        out.append((float(u), s, s * (low - 0.1 * atr[u]), np.nan, np.nan, np.nan, 2.0))
                    break
    return out


@njit(cache=True)
def third_share(p0, bn, sell, buy, h, l):
    """(主動賣落在下三分之一的比例, 主動買落在上三分之一的比例)。"""
    n = len(h)
    a, b = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n):
        lo, hi = np.log(l[t] + (h[t] - l[t]) / 3) / 5e-4, np.log(h[t] - (h[t] - l[t]) / 3) / 5e-4
        s = s3 = u = u3 = 0.0
        for j in range(p0[t], p0[t + 1]):
            s += sell[j]
            u += buy[j]
            if bn[j] + 0.5 <= lo:
                s3 += sell[j]
            if bn[j] + 0.5 >= hi:
                u3 += buy[j]
        if s > 0 and u > 0:
            a[t], b[t] = s3 / s, u3 / u
    return a, b


@njit(cache=True)
def si_zones(p0, bn, sell, buy, atr, c, need):
    """每根的堆疊失衡區（買：下緣、上緣；賣：下緣、上緣，自然對數價）。多段取最長，同長取離收盤近的。"""
    n = len(c)
    out = np.full((n, 4), np.nan)
    for t in range(n):
        a, b = p0[t], p0[t + 1]
        if b - a < need or not atr[t] > 0:
            continue
        w = max(1, int(round(atr[t] / c[t] / 10 / 5e-4)))
        lo, hi = bn[a:b].min() // w, bn[a:b].max() // w
        R = hi - lo + 1
        if R < need + 1:
            continue
        se, bu = np.zeros(R), np.zeros(R)
        for j in range(a, b):
            se[bn[j] // w - lo] += sell[j]
            bu[bn[j] // w - lo] += buy[j]
        avg = (se.sum() + bu.sum()) / R
        x = np.log(c[t]) / 5e-4 / w - lo
        for z in range(2):
            run, best, bd = 0, 0, np.inf
            for r in range(R + 1):
                ok = False
                if r < R:
                    if z == 0:
                        ok = r > 0 and bu[r] >= 3 * se[r - 1] and bu[r] >= 0.5 * avg
                    else:
                        ok = r < R - 1 and se[r] >= 3 * bu[r + 1] and se[r] >= 0.5 * avg
                if ok:
                    run += 1
                    continue
                if run >= need:
                    d = abs(r - run / 2 - x)
                    if run > best or (run == best and d < bd):
                        best, bd = run, d
                        out[t, 2 * z], out[t, 2 * z + 1] = (lo + r - run) * w * 5e-4, (lo + r) * w * 5e-4
                run = 0
    return out


@njit(cache=True)
def retest(o, h, l, c, atr, T, side, bot, top, stop, ref, buf, leave, wait):
    """區間回踩。side=+1：bot < top 是支撐區。stop=nan 時止損用 ref 根以來最低 − buf ATR，否則用 stop − buf ATR。"""
    out = [(0.0,) * 7][:0]
    for q in range(len(T)):
        s = side[q]
        lo, near, far = (l, top[q], bot[q]) if s > 0 else (-h, -bot[q], -top[q])
        left, low = not leave, np.inf
        for u in range(ref[q], T[q] + 1):
            low = min(low, lo[u])
        for u in range(T[q] + 1, min(T[q] + 1 + wait, len(c))):
            low = min(low, lo[u])
            if s * c[u] < far:
                break
            if left and lo[u] <= near and s * c[u] > far and s * (c[u] - o[u]) > 0:
                base = low if np.isnan(stop[q]) else s * stop[q]
                out.append((float(u), s, s * (base - buf * atr[u]), np.nan, np.nan, np.nan, 2.0))
                break
            if lo[u] > near:
                left = True
    return out


def cd_rows(x: FF, k: float) -> np.ndarray:
    f = x.f
    pi, pp, pt, pc = m.zigzag(f.h, f.l, f.c, f.atr, k)
    bad, cL, cS = cs(~np.isfinite(x.L)), cs(np.nan_to_num(x.L)), cs(np.nan_to_num(x.S))
    j = np.arange(2, len(pi))
    s = -pt[j].astype(float)
    a, e = pi[j - 2] + 1, pi[j] + 1
    ok = (s * (pp[j] - pp[j - 2]) < 0) & (bad[e] == bad[a]) & (s * (cL[e] - cL[a]) > 0) & (s * (cS[e] - cS[a]) < 0)
    j, s = j[ok], s[ok]
    o = np.full(len(j), NAN)
    return np.c_[pc[j], s, pp[j] - s * 0.1 * f.atr[pc[j]], o, o, o, np.full(len(j), 2.0)]


# ---------------------------------------------------------------- B 成交量分布

@njit(cache=True)
def profiles(ptr, bn, vol, seg, nseg, w):
    """每段的 (POC, 價值區下緣, 上緣) 價格。列寬 w 格；從 POC 往量較大的一側一列一列擴到 70%。"""
    out = np.full((nseg, 3), np.nan)
    i = 0
    while i < len(seg):
        e = i
        while e < len(seg) and seg[e] == seg[i]:
            e += 1
        a, b = ptr[i], ptr[e]
        if b > a:
            lo, hi = bn[a:b].min() // w, bn[a:b].max() // w
            v = np.zeros(hi - lo + 1)
            for j in range(a, b):
                v[bn[j] // w - lo] += vol[j]
            p = int(np.argmax(v))
            d = u = p
            s, goal = v[p], 0.7 * v.sum()
            while s < goal and (d > 0 or u < len(v) - 1):
                dn = v[d - 1] if d > 0 else -1.0
                up = v[u + 1] if u < len(v) - 1 else -1.0
                if up >= dn:
                    u += 1
                    s += up
                else:
                    d -= 1
                    s += dn
            out[seg[i]] = (np.exp((lo + p + 0.5) * w * 5e-4), np.exp((lo + d) * w * 5e-4), np.exp((lo + u + 1) * w * 5e-4))
        i = e
    return out


@njit(cache=True)
def va_sig(o, c, seg, pr, a1, n):
    """80% 法則：開盤在前一段價值區外，連續 n 根收在區內 → 走到另一邊。"""
    out = [(0.0,) * 7][:0]
    run, side, done = 0, 0.0, True
    for t in range(len(c)):
        g = seg[t]
        if t == 0 or g != seg[t - 1]:
            lo, hi = (pr[g - 1, 1], pr[g - 1, 2]) if g > 0 else (np.nan, np.nan)
            run, done = 0, t == 0
            side = 1.0 if o[t] < lo else (-1.0 if o[t] > hi else 0.0)
        if done or side == 0:
            continue
        run = run + 1 if lo <= c[t] <= hi else 0
        if run >= n:
            done = True
            if side > 0:
                out.append((float(t), 1.0, lo - 0.5 * a1[t], np.nan, hi, np.nan, np.nan))
            else:
                out.append((float(t), -1.0, hi + 0.5 * a1[t], np.nan, lo, np.nan, np.nan))
    return out


@njit(cache=True)
def vb_sig(o, c, seg, pr, atr, zL, z):
    out = [(0.0,) * 7][:0]
    inside, hit = False, np.zeros(2, np.bool_)
    lo = hi = np.nan
    for t in range(len(c)):
        g = seg[t]
        if t == 0 or g != seg[t - 1]:
            lo, hi = (pr[g - 1, 1], pr[g - 1, 2]) if g > 0 else (np.nan, np.nan)
            inside = t > 0 and lo <= o[t] <= hi
            hit[:] = False
        if not inside:
            continue
        for k in range(2):
            s = 1.0 if k == 0 else -1.0
            if not hit[k] and (c[t] > hi if k == 0 else c[t] < lo):
                hit[k] = True
                if s * zL[t] >= z:
                    out.append((float(t), s, np.nan, 2 * atr[t], np.nan, np.nan, 2.0))
    return out


@njit(cache=True)
def vp_sig(h, l, c, seg, pr, a1, d):
    """最近 d 天沒碰過的 POC 第一次被碰到就守住。"""
    out = [(0.0,) * 7][:0]
    live = np.zeros(len(pr), np.bool_)
    for t in range(1, len(c)):
        g = seg[t]
        if g != seg[t - 1]:
            live[seg[t - 1]] = np.isfinite(pr[seg[t - 1], 0])
        for q in range(max(0, g - d), g):
            if not live[q]:
                continue
            x = pr[q, 0]
            if min(l[t], c[t - 1]) <= x <= max(h[t], c[t - 1]):
                live[q] = False
                s = 1.0 if c[t - 1] > x else -1.0
                if s * c[t] > s * x:
                    out.append((float(t), s, x - s * a1[t], np.nan, np.nan, np.nan, 2.0))
    return out


# ---------------------------------------------------------------- C SMC＋時段

def pivot_px(f: Frame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """每根收盤時最近一個已確認擺動（高, 低）價。"""
    ph, pl = smc.pivots(pd.DataFrame({"high": f.h, "low": f.l}), k)
    hi, lo = np.full(len(f.c), NAN), np.full(len(f.c), NAN)
    i, j = np.flatnonzero(ph), np.flatnonzero(pl)
    hi[i], lo[j] = f.h[i - k], f.l[j - k]
    return pd.Series(hi).ffill().to_numpy(), pd.Series(lo).ffill().to_numpy()


@njit(cache=True)
def kz_sig(h, l, c, atr, mn, r0, r1, w0, w1, sh, sl, L, S, flow):
    """參考區間 → 時段內掃 → 8 根內收盤突破最近擺動點。"""
    out = [(0.0,) * 7][:0]
    rh, rl = np.nan, np.nan
    done = np.zeros(2, np.bool_)
    for t in range(1, len(c)):
        if r0 <= mn[t] < r1:
            if not r0 <= mn[t - 1] < r1:
                rh, rl = -np.inf, np.inf
            rh, rl = max(rh, h[t]), min(rl, l[t])  # 起頭不完整時 rh 是 nan，比較都不成立
        if not w0 <= mn[t] < w1:
            continue
        if not w0 <= mn[t - 1] < w1:
            done[:] = False
        for z in range(2):
            s = 1.0 if z == 0 else -1.0
            lo, lv, br = (l, rl, sh) if z == 0 else (-h, -rh, sl)
            if done[z] or not lo[t] < lv:
                continue
            done[z] = True
            low, a, b = np.inf, 0.0, 0.0
            for u in range(t, min(t + 8, len(c))):
                low, a, b = min(low, lo[u]), a + s * L[u], b + s * S[u]
                if s * c[u] > s * br[u]:
                    if not flow or (a > 0 and b < 0):
                        out.append((float(u), s, s * (low - 0.1 * atr[u]), np.nan, np.nan, np.nan, 2.0))
                    break
    return out


@njit(cache=True)
def sb_sig(h, l, c, atr, win, g):
    """銀彈：掃 → 時段內 FVG → 同時段第一次回踩。win = 時段編號，0 = 不在時段。"""
    out = [(0.0,) * 7][:0]
    n = len(c)
    for z in range(2):
        s = 1.0 if z == 0 else -1.0
        lo, hi = (l, h) if z == 0 else (-h, -l)
        swept = -1            # 最近一次掃低
        near, far, at = np.nan, np.nan, -1  # 等待回踩的缺口
        done = False
        for t in range(36, n):
            if lo[t] < lo[t - 36:t].min():
                swept = t
            if win[t] == 0:
                at = -1
                continue
            if win[t] != win[t - 1]:
                done, at = False, -1
            if done:
                continue
            if at >= 0:
                if s * c[t] < far:
                    at = -1
                elif lo[t] <= near and s * c[t] > far:
                    out.append((float(t), s, s * (lo[max(at - 13, 0):t + 1].min() - 0.1 * atr[t]), np.nan, np.nan, np.nan, 2.0))
                    done = True
                    continue
            if at < 0 and win[t - 2] == win[t] and swept >= 0 and swept < t and t - swept <= 12 and lo[t] - hi[t - 2] >= g * atr[t]:
                near, far, at = lo[t], hi[t - 2], t
    return out


def sm_rows(b: Bars, x: FF, k: int) -> np.ndarray:
    f, d = x.f, Frame(b, DAY)
    df = lambda q: pd.DataFrame({"time": pd.to_datetime(q.t, unit="ms", utc=True), "open": q.o, "high": q.h, "low": q.l, "close": q.c})
    lt = df(f)
    trend, br = smc.htf_trend(lt, df(d), 4, 24, k), smc.structure(lt, k)[1]
    out = []
    for e in br:
        s, i, w = e.direction, e.bar, e.sweep
        if w < 0 or w < e.pivot or i - w > 20 or trend[i] != s or not s * x.L[w:i + 1].sum() > 0:
            continue
        ext = f.l[e.pivot:i + 1].min() if s > 0 else f.h[e.pivot:i + 1].max()
        out.append((i, s, ext - s * 0.1 * f.atr[i], NAN, NAN, NAN, 2.0))
    return rows_of(out)


# ---------------------------------------------------------------- D 自估爆倉區

def align_oi(sym: str, b: Bars) -> np.ndarray:
    """每根收盤時已公布的未平倉量（個）；最多沿用 1 小時前的。"""
    p = TICK / "oi" / f"{sym}.npz"
    out = np.full(len(b.t), NAN)
    if not p.exists():
        return out
    z = np.load(p)
    t = -(-z["t"] // STEP) * STEP  # 不在整 5 分的快照往後算，不提早用
    ok = z["oi"] > 0
    t, v = t[ok], z["oi"][ok]
    i = np.searchsorted(t, b.t + STEP, "right") - 1
    good = (i >= 0) & (b.t + STEP - t[np.maximum(i, 0)] <= 12 * STEP)
    out[good] = v[i[good]]
    return out


@njit(cache=True)
def heat(h, l, c, share, oi, atr1, lev, ask, half_life):
    """逐根更新爆倉圖。回傳每根：掃掉的多單、空單量 ÷ 未平倉額；ask 那些根再給 4 ATR 內的
    (上方空單量, 下方多單量) ÷ 未平倉額、上方與下方最密價位、以及對稱另一邊的檢查用同值。"""
    n = len(c)
    ok = np.isfinite(oi)
    x0 = int(np.log(np.nanmin(l)) / 5e-4) - 400
    size = int(np.log(np.nanmax(h)) / 5e-4) - x0 + 400
    ML, MS = np.zeros(size), np.zeros(size)
    out = np.full((n, 6), np.nan)
    topL, botS, g, last, gap = -1, size, 1.0, np.nan, 0
    decay = 0.5 ** (1.0 / half_life)
    bin_ = lambda p: int(np.floor(np.log(p) / 5e-4)) - x0
    for t in range(n):
        if not ok[t]:
            gap += 1
            if gap == 288:
                ML[:], MS[:], g, last, topL, botS = 0, 0, 1.0, np.nan, -1, size
            g *= decay  # 缺未平倉量時照樣掃格子，只是不加倉、不輸出
            k = bin_(l[t])
            if topL >= k:
                ML[k:topL + 1] = 0
                topL = k - 1
            k = bin_(h[t])
            if botS <= k:
                MS[botS:k + 1] = 0
                botS = k + 1
            continue
        gap = 0
        val = oi[t] * c[t]
        g *= decay
        if last > 0 and oi[t] < last:
            g *= oi[t] / last
        if g < 1e-50:
            ML *= g
            MS *= g
            g = 1.0
        a = b = 0.0
        k = bin_(l[t])
        for j in range(k, topL + 1):
            a += ML[j]
            ML[j] = 0
        topL = min(topL, k - 1)
        k = bin_(h[t])
        for j in range(botS, k + 1):
            b += MS[j]
            MS[j] = 0
        botS = max(botS, k + 1)
        out[t, 0], out[t, 1] = a * g / val, b * g / val
        if last > 0 and oi[t] > last and np.isfinite(share[t]):
            px = (h[t] + l[t] + c[t]) / 3
            add = (oi[t] - last) * px / g
            for q in range(len(lev)):
                d = 1 / lev[q, 0] - 0.005
                i, j = bin_(px * (1 - d)), bin_(px * (1 + d))
                ML[i] += add * share[t] * lev[q, 1]
                MS[j] += add * (1 - share[t]) * lev[q, 1]
                topL, botS = max(topL, i), min(botS, j)
        last = oi[t]
        if ask[t] and atr1[t] > 0:
            r = min(4 * atr1[t] / c[t], 0.9)
            z, u, d = bin_(c[t]), min(bin_(c[t] * (1 + r)), size - 3), max(bin_(c[t] * (1 - r)), 2)
            U = D = 0.0
            pu = pd_ = -1
            bu = bd = 0.0
            for j in range(z + 1, u + 1):
                U += MS[j]
                v = MS[j - 2:j + 3].sum()
                if v > bu:
                    bu, pu = v, j
            for j in range(d, z):
                D += ML[j]
                v = ML[j - 2:j + 3].sum()
                if v > bd:
                    bd, pd_ = v, j
            out[t, 2], out[t, 3] = U * g / val, D * g / val
            if pu >= 0:
                out[t, 4] = np.exp((pu + x0 + 0.5) * 5e-4)
            if pd_ >= 0:
                out[t, 5] = np.exp((pd_ + x0 + 0.5) * 5e-4)
    return out


def heat_of(sym: str, b: Bars, fl: Flow) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(b.q > 0, np.clip(b.b / b.q, 0, 1), NAN)
    ask = (b.t // STEP) % HOUR == HOUR - 1
    return heat(b.h, b.l, b.c, share, align_oi(sym, b), b.atr * b.c, LEV, ask, 3.0 * DAY)


# ---------------------------------------------------------------- 組裝

def signals(sym: str, b: Bars, fl: Flow, only=None) -> dict[str, pd.DataFrame]:
    fr = {n: FF(b, fl, k) for n, k in TF.items()}
    a1 = b.atr * b.c  # 每根 5 分收盤時已知的 1 小時 ATR（價格）
    out: dict[str, pd.DataFrame] = {}

    def put(rule, tf, p, x: FF, rows, exit_t=None, hold=None):
        r = rows_of(rows)
        r = r[np.isfinite(r[:, 1])]
        k = r[:, 0].astype(np.int64)
        i = x.f.end[k]
        e = i + HOLD[hold or tf] if exit_t is None else (exit_t[k] - b.t[0]) // STEP
        out[m.key(rule, tf, p)] = table(b, i, e, x.f.c[k], r, RMAX.get(tf, 0.08))

    want = lambda r: only is None or r in only
    segs = {"15m": fr["15m"].day, "1h": (fr["1h"].day + 3) // 7}  # 1970-01-01 是週四，+3 讓週一起算
    for tf in ("15m", "1h", "4h"):
        x = fr[tf]
        f, atr = x.f, x.f.atr
        if tf != "4h":
            ph, pl = prev_hl(f, segs[tf])
            pc = np.r_[NAN, f.c[:-1]]
            s3, b3 = third_share(x.p0, fl.bin, fl.sell, fl.buy, f.h, f.l)
            lo48, hi48 = (pd.Series(v).rolling(48).agg(w).to_numpy() for v, w in ((f.l, "min"), (f.h, "max")))
            mid = (f.h + f.l) / 2
        if want("LS"):
            for p in P["LS"]:
                put("LS", tf, p, x, side_rows((x.zL >= p) & (x.zS <= -1), (x.zL <= -p) & (x.zS >= 1), 2 * atr))
        if tf == "4h":
            continue
        if want("LV"):
            for p in P["LV"]:
                put("LV", tf, p, x, lv_sig(f.h, f.l, f.c, atr, segs[tf], ph, pl, x.L, x.S, p))
        if want("LB"):
            for p in P["LB"]:
                put("LB", tf, p, x, side_rows((f.c > ph) & (pc <= ph) & (x.zL >= p) & (x.zS <= 0),
                                             (f.c < pl) & (pc >= pl) & (x.zL <= -p) & (x.zS >= 0), 2 * atr))
        if want("AB"):
            for p in P["AB"]:
                lg = (f.l <= lo48) & (x.zD <= -p) & (s3 >= 0.5) & (f.c >= mid)
                sh = (f.h >= hi48) & (x.zD >= p) & (b3 >= 0.5) & (f.c <= mid) & ~lg
                put("AB", tf, p, x, ext_rows(lg, sh, f, atr))
        if want("SI"):
            for p in P["SI"]:
                z = np.exp(si_zones(x.p0, fl.bin, fl.sell, fl.buy, atr, f.c, p))
                T, w = np.nonzero(np.isfinite(z[:, [0, 2]]))
                bo, to = z[T, 2 * w], z[T, 2 * w + 1]
                sd = np.where(w == 0, 1.0, -1.0)
                put("SI", tf, p, x, order(retest(f.o, f.h, f.l, f.c, atr, T, sd, bo, to, np.where(w == 0, bo, to), T, 0.5, True, 24)))
        if want("FV"):
            for p in P["FV"]:
                h2, l2 = shift(f.h, 2), shift(f.l, 2)
                body, a_1, zl = shift(f.c - f.o, 1), shift(atr, 1), shift(x.bar_L, 1)
                lg = (f.l - h2 >= p * atr) & (body >= a_1) & (zl >= 1)
                sh = (l2 - f.h >= p * atr) & (-body >= a_1) & (zl <= -1)
                T = np.flatnonzero(lg | sh)
                sd = np.where(lg[T], 1.0, -1.0)
                bo, to = np.where(lg[T], h2[T], f.h[T]), np.where(lg[T], f.l[T], l2[T])
                put("FV", tf, p, x, order(retest(f.o, f.h, f.l, f.c, atr, T, sd, bo, to, np.full(len(T), NAN), T - 2, 0.1, False, 24)))
    x = fr["1h"]
    if want("SF"):
        for p in P["SF"]:
            put("SF", "1h", p, x, side_rows((x.zS <= -p) & (x.zL >= -1), (x.zS >= p) & (x.zL <= 1), 2 * x.f.atr))
    if want("CD"):
        for tf in TFS["CD"]:
            for p in P["CD"]:
                put("CD", tf, p, fr[tf], cd_rows(fr[tf], p))
    if want("VA") or want("VB") or want("VP"):
        vol = fl.sell + fl.buy
        week5 = (b.t // DAY_MS + 3) // 7
        w0 = week5[0]
        pday = profiles(fl.ptr, fl.bin, vol, fl.day, int(fl.day[-1]) + 1, 2)
        pday[~fl.full_day] = NAN
        pwk = profiles(fl.ptr, fl.bin, vol, week5 - w0, int(week5[-1] - w0) + 1, 2)
        pwk[np.bincount(week5 - w0, fl.has) < 7 * DAY] = NAN
        d0 = b.t[0] // DAY_MS
        for tf, x, seg, pr in (("day", fr["30m"], fr["30m"].day - d0, pday), ("week", fr["1h"], segs["1h"] - w0, pwk)):
            nxt = (seg + 1 + d0) * DAY_MS if tf == "day" else ((seg + 1 + w0) * 7 - 3) * DAY_MS
            for p in P["VA"]:
                put("VA", tf, p, x, va_sig(x.f.o, x.f.c, seg, pr, a1[x.f.end - 1], p), exit_t=nxt)
        x = fr["1h"]
        for p in P["VB"]:
            put("VB", "1h", p, x, vb_sig(x.f.o, x.f.c, x.day - d0, pday, x.f.atr, x.zL, p))
        x = fr["15m"]
        for p in P["VP"]:
            put("VP", "15m", p, x, vp_sig(x.f.h, x.f.l, x.f.c, x.day - d0, pday, a1[x.f.end - 1], p))
    if want("KZ") or want("KF"):
        x = fr["15m"]
        f = x.f
        mn = b.ny[0][f.end - f.m]
        for p in P["KZ"]:
            sh, sl = pivot_px(f, p)
            for tf, ((r0, r1), (w0_, w1)) in KZ.items():
                for rule in ("KZ", "KF"):
                    put(rule, tf, p, x, kz_sig(f.h, f.l, f.c, f.atr, mn, r0, r1, w0_, w1, sh, sl, x.L, x.S, rule == "KF"), hold="15m")
    if want("SB"):
        f = fr["5m"].f
        hr = b.ny[0] // 60
        win = np.where(np.isin(hr, (3, 10, 14)), b.t // (HOUR * STEP), 0)
        for p in P["SB"]:
            put("SB", "5m", p, fr["5m"], order(sb_sig(f.h, f.l, f.c, f.atr, win, p)))
    if want("SM"):
        for p in P["SM"]:
            put("SM", "4h", p, fr["4h"], sm_rows(b, fr["4h"], p))
    if want("HM") or want("HR") or want("HF") or want("HC"):
        ht = heat_of(sym, b, fl)
        for tf in ("1h", "4h"):
            x = fr[tf]
            U, D, pu, pd_ = ht[x.f.end - 1, 2:].T
            qU, qD = x.quant(U, 0.9), x.quant(D, 0.9)
            for p in P["HM"]:
                lg, sh = (U > 0) & (U >= p * D) & (U >= qU), (D > 0) & (D >= p * U) & (D >= qD)
                k = np.flatnonzero(lg | sh)
                s = np.where(lg[k], 1.0, -1.0)
                tp = np.where(lg[k], pu[k], pd_[k])
                o = np.full(len(k), NAN)
                put("HM", tf, p, x, np.c_[k, s, 2 * x.f.c[k] - tp, o, tp, o, o])
        for tf in ("15m", "1h"):
            x = fr[tf]
            f = x.f
            n = len(f.c)
            aL, aS = (ht[f.off:f.off + n * f.m, j].reshape(n, f.m).sum(axis=1) for j in (0, 1))
            mid, rng = (f.h + f.l) / 2, f.h - f.l
            for p in P["HR"]:
                hL, hS = (aL > 0) & (aL >= x.quant(aL, p)), (aS > 0) & (aS >= x.quant(aS, p))
                lg, sh = hL & (f.c >= mid), hS & (f.c <= mid)
                sh &= ~lg
                put("HR", tf, p, x, ext_rows(lg, sh, f, f.atr))
                put("HF", tf, p, x, ext_rows(lg & (x.S < 0) & (x.L > 0), sh & (x.S > 0) & (x.L < 0), f, f.atr))
                if tf == "1h":
                    dn, up = hL & (f.c <= f.l + rng / 4) & (x.L < 0), hS & (f.c >= f.h - rng / 4) & (x.L > 0)
                    put("HC", tf, p, x, side_rows(up, dn, 2 * f.atr))
    return out


def shift(x, k):
    return np.r_[np.full(k, NAN), x[:-k]]


def order(r) -> np.ndarray:
    r = rows_of(r)
    return r[np.argsort(r[:, 0], kind="stable")]


TOP = 30


def _coin(arg) -> dict[str, pd.DataFrame]:
    sym, pool = arg
    b = load(sym)
    fl, out = Flow(sym, b), {}
    for k, s in signals(sym, b, fl).items():
        od = m.within_ms(m.to_orders(sym, b, s))
        d = m.execute(sym, in_pool(od, pool, TOP), b) if len(od) else od
        if len(d):
            out[k] = d
    return out


def main(argv: list[str]) -> None:
    pool, syms = m.universe()
    m.GROUPS, m.FAMILY = GROUPS, FAMILY
    m.KEEP = Path("output/orderflow_smc")
    m.OUT = m.KEEP / "tables"
    m.OUT.mkdir(parents=True, exist_ok=True)
    syms = argv or syms
    with ProcessPoolExecutor(4) as ex:
        parts: dict[str, list] = {}
        for r in ex.map(_coin, [(s, pool) for s in syms], chunksize=1):
            for k, d in r.items():
                parts.setdefault(k, []).append(d)
        tr = {k: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
        if argv:  # 試跑只看筆數，不看績效
            for (rule, tf), ps in GROUPS.items():
                print(rule, tf, [len(tr.get(m.key(rule, tf, p), ())) for p in ps])
            return
        m.evaluate_all(tr, list(GROUPS), ex, "rules")
    for nm in ("summary", "gate", "yearly"):
        (m.OUT / f"chart_patterns_{nm}_20261231.csv").replace(Path("reports/signals") / f"orderflow_smc_{nm}_20261231.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
