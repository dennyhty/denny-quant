"""ML 組：只看 K 線形狀（固定卷積核，MiniRocket 類）＋ 嶺迴歸。規格：docs/prereg/prereg_chart_patterns_20261231.md。

CRYPTO_ST_LOCAL=/tmp/cst python -m research.chart_patterns_ml      # 分數存 output/chart_patterns/ml_scores_*.npz，有檔就不重算

做法：8 個半年測試窗（2023-01 起），每窗只用「標籤在測試開始 3 天前就結束」的樣本解正規方程。
門檻 = 前 180 天（不含當下這小時）全部幣的分數分位；2023 以前的分數用第一個模型算，只拿來定門檻。
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd
from numba import njit

from research.chart_patterns import (FULL, GROUPS, HOLD, KEEP, TF, Frame, evaluate_all, execute, key, sim, universe)
from research.crypto_st import DAY, Bars, in_pool, load
from research.crypto_st_data import STEP

WIN = {"15m": 96, "1h": 48}
DILS = {"15m": (1, 2, 4, 8), "1h": (1, 2, 3, 5)}
NB, LAM, SEED = 6, 1000.0, 20261231
STARTS = np.array([int(pd.Timestamp(f"{y}-{m:02d}-01", tz="UTC").timestamp() * 1000) for y in range(2023, 2027) for m in (1, 7)])
CUT = STARTS - 3 * DAY * STEP
TRIPLES = np.array(list(combinations(range(9), 3)), np.int64)  # 84 組：權重 -1，其中三格 +2
NFEAT = len(TRIPLES) * 4 * NB
HMS = 3_600_000


# ---------------------------------------------------------------- 樣本

def samples(b: Bars, tf: str, every_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """回傳 (進場的 5 分位置, 1 小時 ATR, 視窗 [n, 5, L])。視窗只含進場前收完的 K。"""
    f, hr, L = Frame(b, TF[tf]), Frame(b, 12), WIN[tf]
    empty = np.zeros(0, np.int64), np.zeros(0), np.zeros((0, 5, L), np.float32)
    if len(f.c) < L or len(hr.c) < 24:
        return empty
    i = f.end
    k = np.arange(len(f.c))
    h = (i - hr.off) // 12 - 1
    ok = (k >= L - 1) & (h >= 0) & ((b.t[0] + i * STEP) % (every_h * HMS) == 0) & (i < len(b.t))
    nreal = np.r_[0, np.cumsum(f.real)]
    ok &= (nreal[k + 1] - nreal[np.maximum(k + 1 - L, 0)] == L) & (f.atr > 0)
    k, i, h = k[ok], i[ok], h[ok]
    a1 = hr.atr[h]
    good = a1 > 0
    k, i, a1 = k[good], i[good], a1[good]
    if not len(k):
        return empty
    view = lambda x: np.lib.stride_tricks.sliding_window_view(x, L)[k - L + 1]
    last, atr = f.c[k][:, None], f.atr[k][:, None]
    q = view(f.q)
    vol = np.log(np.maximum(q / np.maximum(q.mean(axis=1, keepdims=True), 1e-12), 1e-3))
    x = np.stack([(view(a) - last) / atr for a in (f.o, f.h, f.l, f.c)] + [vol], axis=1).astype(np.float32)
    return i, a1, x


def label(b: Bars, i, a1, hold: int) -> tuple[np.ndarray, np.ndarray]:
    """多單 2×1h ATR 止損止盈先碰哪邊（到時看正負）。回傳 (標籤, 有沒有完整走完)。"""
    ok = i + hold < len(b.t)
    y = np.zeros(len(i))
    j = i[ok]
    if len(j):
        r = 2 * a1[ok] / b.o[j]
        _, px, _, kind = sim(b.o, b.h, b.l, j, j + hold, np.ones(len(j), np.int64), r, r, False)
        y[ok] = np.where(kind == 2, 1.0, np.where(kind == 1, -1.0, np.sign(px / b.o[j] - 1)))
    return y, ok


def bucket(t_in, hold: int) -> np.ndarray:
    """第一個用得到這筆樣本的測試窗；len(CUT) = 都用不到。"""
    return np.searchsorted(CUT, np.asarray(t_in) + hold * STEP, "left")


# ---------------------------------------------------------------- 固定卷積核

@njit(cache=True)
def _shift(x, d, A, S):
    C, L = x.shape
    for c in range(C):
        for t in range(L):
            tot = 0.0
            for g in range(9):
                u = t + (g - 4) * d
                v = x[c, u] if 0 <= u < L else 0.0
                A[c, g, t] = v
                tot -= v
            S[c, t] = tot


@njit(cache=True)
def _conv(A, S, tri, mask, out):
    C, L = S.shape
    out[:] = 0.0
    for c in range(C):
        if mask[c]:
            i, j, k = tri[0], tri[1], tri[2]
            for t in range(L):
                out[t] += S[c, t] + 3.0 * (A[c, i, t] + A[c, j, t] + A[c, k, t])


@njit(cache=True)
def transform(X, dils, tris, masks, bias):
    """每個（卷積核, 膨脹）取 PPV（大於偏置的比例）。奇偶交替補零／不補零。"""
    n, C, L = X.shape
    nd, nk, nb = len(dils), len(tris), bias.shape[2]
    F = np.zeros((n, nd * nk * nb), np.float32)
    A, S, out = np.zeros((C, 9, L), np.float32), np.zeros((C, L), np.float32), np.zeros(L, np.float32)
    for s in range(n):
        for a in range(nd):
            d = dils[a]
            _shift(X[s], d, A, S)
            for k in range(nk):
                _conv(A, S, tris[k], masks[a, k], out)
                lo, hi = (0, L) if (a + k) % 2 == 0 else (4 * d, L - 4 * d)
                for q in range(nb):
                    b, m = bias[a, k, q], 0
                    for t in range(lo, hi):
                        m += out[t] > b
                    F[s, (a * nk + k) * nb + q] = m / (hi - lo)
    return F


def make_kernels(tf: str, windows: np.ndarray) -> tuple:
    """固定種子：每個卷積核挑通道子集；偏置 = 某個訓練樣本卷積輸出的分位。"""
    rng = np.random.default_rng(SEED)
    dils = np.array(DILS[tf], np.int64)
    masks = np.zeros((len(dils), len(TRIPLES), 5), bool)
    bias = np.zeros((len(dils), len(TRIPLES), NB), np.float32)
    A, S, out = np.zeros((5, 9, WIN[tf]), np.float32), np.zeros((5, WIN[tf]), np.float32), np.zeros(WIN[tf], np.float32)
    f = 0
    for a, d in enumerate(dils):
        for k, tri in enumerate(TRIPLES):
            nc = int(2 ** rng.uniform(0, np.log2(6)))
            masks[a, k, rng.choice(5, nc, replace=False)] = True
            _shift(windows[rng.integers(len(windows))], d, A, S)
            _conv(A, S, tri, masks[a, k], out)
            qs = (np.arange(f + 1, f + NB + 1) * 0.6180339887) % 1
            bias[a, k] = np.quantile(out, qs)
            f += NB
    return dils, TRIPLES, masks, bias


# ---------------------------------------------------------------- 訓練

def train_samples(b: Bars, tf: str) -> tuple:
    """(進場時間, 視窗, 標籤, 樣本桶)：每 4 小時取一筆。"""
    i, a1, x = samples(b, tf, 4)
    y, ok = label(b, i, a1, HOLD[tf])
    t = b.t[0] + i * STEP
    w = bucket(t, HOLD[tf])
    ok &= (w < len(CUT)) & (t >= int(FULL[0].timestamp() * 1000))
    return t[ok], x[ok], y[ok], w[ok]


def pooled(sym: str, t, pool) -> np.ndarray:
    d = in_pool(pd.DataFrame({"symbol": sym, "t_in": t}), pool)
    z = np.zeros(len(t), bool)
    z[d.index] = True
    return z


def _stats(arg):
    """一批幣的充分統計量（各樣本桶的 n、Σx、Σy、X'X、X'y）。"""
    syms, pool, tf, kern = arg
    W = len(CUT)
    n, sy = np.zeros(W), np.zeros(W)
    sx, xy = np.zeros((W, NFEAT)), np.zeros((W, NFEAT))
    xx = np.zeros((W, NFEAT, NFEAT))
    buf = [[] for _ in range(W)]

    def flush(w):
        F, y = np.concatenate([a for a, _ in buf[w]]), np.concatenate([a for _, a in buf[w]]).astype(np.float32)
        n[w] += len(y)
        sy[w] += y.sum()
        sx[w] += F.sum(axis=0, dtype=np.float64)
        xy[w] += F.T @ y
        xx[w] += F.T @ F
        buf[w] = []

    for s in syms:
        b = load(s)
        t, x, y, w = train_samples(b, tf)
        keep = pooled(s, t, pool)
        if not keep.any():
            continue
        F = transform(x[keep], *kern)
        for v in np.unique(w[keep]):
            m = w[keep] == v
            buf[v].append((F[m], y[keep][m]))
            if sum(len(a) for a, _ in buf[v]) >= 3000:
                flush(v)
    for w in range(W):
        if buf[w]:
            flush(w)
    return n, sx, sy, xx, xy


def solve(n, sx, sy, xx, xy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """累積樣本桶，逐窗解標準化後的嶺迴歸。回傳 (權重 [窗, 特徵], 截距, 訓練筆數)。"""
    W, c = len(n), np.zeros((len(n), NFEAT))
    b0 = np.zeros(W)
    n, sx, sy, xx, xy = (np.cumsum(a, axis=0, out=a) for a in (n, sx, sy, xx, xy))
    for w in range(W):
        mean = sx[w] / n[w]
        C = xx[w] - np.outer(sx[w], mean)
        sd = np.sqrt(np.maximum(np.diag(C) / n[w], 0))
        sd[sd < 1e-6] = 1.0
        C /= np.outer(sd, sd)
        C[np.diag_indices_from(C)] += LAM
        c[w] = np.linalg.solve(C, (xy[w] - mean * sy[w]) / sd) / sd
        b0[w] = sy[w] / n[w] - mean @ c[w]
    return c, b0, n


def bias_windows(syms, pool, tf) -> np.ndarray:
    """偏置用的視窗：只取第一個訓練窗的樣本。"""
    rng = np.random.default_rng(SEED)
    early = pool[pool["month"] < "2022-12"]["symbol"].unique()
    out = []
    for s in rng.choice(sorted(set(early) & set(syms)), 40, replace=False):
        t, x, _, w = train_samples(load(s), tf)
        k = np.flatnonzero((w == 0) & pooled(s, t, pool))
        if len(k):
            out.append(x[rng.choice(k, min(50, len(k)), replace=False)])
    return np.concatenate(out)


# ---------------------------------------------------------------- 評分與下單

def score_coin(b: Bars, tf: str, kern, coef, b0, since: int) -> pd.DataFrame:
    """每小時評分；用當時生效的模型（2023 以前用第一個）。"""
    i, a1, x = samples(b, tf, 1)
    t = b.t[0] + i * STEP
    m = (t >= since) & (t < int(FULL[1].timestamp() * 1000))
    i, a1, x, t = i[m], a1[m], x[m], t[m]
    if not len(i):
        return pd.DataFrame(columns=["t_in", "score", "close", "atr1h"])
    F = transform(x, *kern)
    w = np.clip(np.searchsorted(STARTS, t, "right") - 1, 0, len(STARTS) - 1)
    sc = np.zeros(len(i))
    for v in np.unique(w):
        sc[w == v] = F[w == v] @ coef[v].astype(np.float32) + b0[v]
    return pd.DataFrame({"t_in": t, "score": sc, "close": b.c[i - 1], "atr1h": a1})


def _score(arg):
    sym, pool, tf, kern, coef, b0 = arg
    d = score_coin(load(sym), tf, kern, coef, b0, int(pd.Timestamp("2022-07-01", tz="UTC").timestamp() * 1000))
    d = d.assign(symbol=sym)
    return in_pool(d, pool) if len(d) else d


def sides(t: np.ndarray, sc: np.ndarray, p: float, start: int) -> np.ndarray:
    """t 由小到大。分數高於（低於）前 180 天分數最高（最低）p → +1（-1）。"""
    out = np.zeros(len(t), np.int64)
    u, first = np.unique(t, return_index=True)
    last = np.r_[first[1:], len(t)]
    lo = np.searchsorted(t, u - 180 * DAY * STEP, "left")
    for h, a, z, z2 in zip(u, lo, first, last):
        if h < start or z - a == 0:
            continue
        q_lo, q_hi = np.quantile(sc[a:z], (p, 1 - p))
        out[z:z2] = np.where(sc[z:z2] > q_hi, 1, np.where(sc[z:z2] < q_lo, -1, 0))
    return out


def orders(sym: str, b: Bars, d: pd.DataFrame, hold: int) -> pd.DataFrame:
    """R = 2×1h ATR：用訊號收盤價篩 0.6%~8%，距離從實際開盤價量。"""
    r = 2 * d["atr1h"] / d["close"]
    d = d[(r >= 0.006) & (r <= 0.08)]
    i = b.pos(d["t_in"])
    d, i = d[(i > 0) & b.real[np.maximum(i, 0)]], i[(i > 0) & b.real[np.maximum(i, 0)]]
    risk = 2 * d["atr1h"].to_numpy() / b.o[i]
    return pd.DataFrame({"symbol": sym, "t_in": d["t_in"].to_numpy(), "t_out": d["t_in"].to_numpy() + hold * STEP, "side": d["side"].to_numpy(),
                         "risk": risk, "tp": risk})


def _trade(arg):
    sym, jobs = arg
    b = load(sym)
    return [(k, execute(sym, orders(sym, b, d, hold), b)) for k, hold, d in jobs]


def main() -> None:
    pool, syms = universe()
    KEEP.mkdir(parents=True, exist_ok=True)
    by: dict[str, list] = {}
    with ProcessPoolExecutor(4) as ex:
        for tf in ("15m", "1h"):
            path = KEEP / f"ml_scores_{tf}.csv.gz"
            if not path.exists():
                bw = bias_windows(syms, pool, tf)
                kern = make_kernels(tf, bw)
                st = None
                for r in ex.map(_stats, [(syms[z::12], pool, tf, kern) for z in range(12)]):
                    st = list(r) if st is None else [a + x for a, x in zip(st, r)]
                coef, b0, n = solve(*st)
                del st
                print(tf, "訓練筆數", n.astype(int).tolist(), flush=True)
                d = pd.concat([x for x in ex.map(_score, [(s, pool, tf, kern, coef, b0) for s in syms], chunksize=1) if len(x)],
                              ignore_index=True).sort_values(["t_in", "symbol"], ignore_index=True)
                d.to_csv(path, index=False, float_format="%.9g")
                print(tf, "評分", len(d), flush=True)
            d = pd.read_csv(path)
            for p in GROUPS["ML", tf]:
                s = sides(d["t_in"].to_numpy(), d["score"].to_numpy(), p, int(STARTS[0]))
                for sym, g in d[s != 0].assign(side=s[s != 0]).groupby("symbol"):
                    by.setdefault(sym, []).append((key("ML", tf, p), HOLD[tf], g))
        parts: dict[str, list] = {}
        for res in ex.map(_trade, by.items(), chunksize=2):
            for k, t in res:
                if len(t):
                    parts.setdefault(k, []).append(t)
        tr = {k: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
        evaluate_all(tr, [g for g in GROUPS if g[0] == "ML"], ex, "ml")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
