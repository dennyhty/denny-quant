"""天馬行空的 12 組點子（只做研究）。規格：docs/prereg/prereg_wild_ideas_20270101.md（凍結）。

    python -m research.papers_xsec_data      # 先準備資料（/tmp/papers/inputs.pkl）
    python -m research.wild_ideas [代號 ...]  # 全部跑完才寫 reports/signals/wild_ideas_*_20270101.csv；K1 在 research/wild_evolve.py

時間：第 i 天收盤決定並進場，第 i+1 天起才有損益。規格沒寫死的地方：滿月用相鄰兩次新月的中點；
E1 百分位至少要有 120 個過去值；C1 的幣池是「配對裡的合約＋曾在幣池的合約」。
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

LOCAL = Path("/tmp/papers/cache")
if LOCAL.exists():
    os.environ["GRID_DATA_CACHE"] = str(LOCAL)     # 要在匯入 denny_quant 之前設定：讀本機副本

import numpy as np
import pandas as pd

import research.candidates_xsec as cx
import research.papers_xsec as px
from research.books_papers import Crypto, FIRST, frame, mean, utc
from research.multifactor import vegas_daily, vegas_rows

SEED, DRAWS = 20270101, 10
OUTDIR, OUT = Path("reports/signals"), Path("output/wild")
FAMILY = {"A1": 46, "A2": 46, "B1": 18, "C1": 1, "D1": 14, "E1": 26, "E2": 2, "F1": 2, "F2": 2, "G1": 25, "G2": 25, "K1": 133}
START = {"K1": "2022-01-01"}


# ================================================================ 事件單：收盤進場、盤中停損

def ev(g: Crypto, j: int, i: int, hold: int, side: int, hedge: bool = False):
    """1R = 3×ATR。停損從隔天起看，跳空用開盤價。"""
    i, j = int(i), int(j)
    risk = 3 * g.atr[i, j] / g.c[i, j]
    if not risk > 0 or i >= g.last[j]:
        return None
    k = min(i + hold, int(g.last[j]))
    e = g.c[i, j]
    sp = e * (1 - side * risk)
    d = slice(i + 1, k + 1)
    hit = np.flatnonzero((g.l[d, j] <= sp) if side > 0 else (g.h[d, j] >= sp))
    if len(hit):
        k = i + 1 + int(hit[0])
        x = min(g.o[k, j], sp) if side > 0 else max(g.o[k, j], sp)
    else:
        x = g.cff[k, j]
    return g.trade(j, i, k, int(side), e, x, risk, hedge=hedge)


def make_crypto(m, data) -> Crypto:
    g = Crypto(m, data)
    g.cff = pd.DataFrame(g.c).ffill().to_numpy()
    g.elig = g.pool & (g.days >= FIRST)[:, None] & (g.atr > 0) & np.isfinite(g.c)
    return g


def run_events(g, side: np.ndarray, hold: int, hedge: bool, rng=None):
    """side：日 x 幣的 -1/0/1。同一個幣同時只有一張。對照：同幣隨機日、同日隨機幣。"""
    rows, c1, c2 = [], [], []
    for j in np.flatnonzero((side != 0).any(axis=0)):
        free, days = -1, np.flatnonzero(g.elig[:, j])
        for i in np.flatnonzero((side[:, j] != 0) & g.elig[:, j]):
            t = ev(g, j, i, hold, side[i, j], hedge) if i >= free else None
            if t is None:
                continue
            rows.append(t)
            free = t["k"]
            if rng is not None:
                c1 += [ev(g, j, q, hold, side[i, j], hedge) for q in rng.choice(days, DRAWS)]
                pool = np.flatnonzero(g.elig[i])
                pool = pool[pool != g.b] if hedge else pool
                c2 += [ev(g, q, i, hold, side[i, j], hedge) for q in rng.choice(pool, DRAWS)]
    return frame(rows), [frame(c1), frame(c2)]


# ================================================================ A：LPPLS

WINS = (40, 60, 90, 120, 150)
TC, MM, WW = (3, 6, 10, 15, 20, 30), (0.2, 0.35, 0.5, 0.65, 0.8), (5, 7, 9, 11, 13)


def lppls_fit(y: np.ndarray):
    """y：筆 x n 的 log 價。回傳 (R², tc, m, ω, B, |C|)，每筆取殘差最小的網格點。"""
    n = y.shape[1]
    y0 = y - y.mean(axis=1, keepdims=True)
    tot = (y0 ** 2).sum(axis=1)
    best, pick, mats = np.full(len(y), -1.0), np.zeros(len(y), int), []
    grid = list(itertools.product(TC, MM, WW))
    for q, (tc, mm, w) in enumerate(grid):
        tau = (n - 1 + tc - np.arange(n)).astype(float)
        f = tau ** mm
        X = np.column_stack([np.ones(n), f, f * np.cos(w * np.log(tau)), f * np.sin(w * np.log(tau))])
        Q, R = np.linalg.qr(X)
        mats.append((Q, R))
        ess = ((y0 @ Q) ** 2).sum(axis=1)
        up = ess > best
        best[up], pick[up] = ess[up], q
    beta = np.zeros((len(y), 4))
    for q in np.unique(pick):
        s = pick == q
        beta[s] = np.linalg.solve(mats[q][1], (y0[s] @ mats[q][0]).T).T
    p = np.array(grid)[pick]
    with np.errstate(invalid="ignore", divide="ignore"):
        return best / tot, p[:, 0], p[:, 1], p[:, 2], beta[:, 1], np.hypot(beta[:, 2], beta[:, 3])


def lppls_votes(g: Crypto) -> tuple[np.ndarray, np.ndarray]:
    """每天每個幣有幾個窗口合格（正泡沫、負泡沫）。"""
    lc = np.log(g.c)
    pos, neg = np.zeros(g.c.shape, int), np.zeros(g.c.shape, int)
    for n in WINS:
        i, j = np.nonzero(g.elig & (np.arange(len(lc)) >= n - 1)[:, None])
        v = np.lib.stride_tricks.sliding_window_view(lc, n, axis=0)     # [起點, 幣, n]
        for a in range(0, len(i), 40_000):
            ii, jj = i[a:a + 40_000], j[a:a + 40_000]
            y = v[ii - n + 1, jj]
            ok = np.isfinite(y).all(axis=1)
            ii, jj, y = ii[ok], jj[ok], y[ok]
            r2, tc, mm, w, B, C = lppls_fit(y)
            good = (r2 >= 0.8) & (tc <= 20) & (mm * np.abs(B) >= 0.8 * w * C)
            chg = np.exp(y[:, -1] - y[:, 0]) - 1
            pos[ii, jj] += good & (B < 0) & (chg >= 0.3)
            neg[ii, jj] += good & (B > 0) & (chg <= -0.3)
    return pos, neg


# ================================================================ B：月相

def new_moons(lo="2019-11-01", hi="2027-02-01") -> pd.DatetimeIndex:
    """Meeus 第 49 章主要項，誤差幾分鐘。"""
    out = []
    for k in range(-5, 400):
        T = k / 1236.85
        jde = 2451550.09766 + 29.530588861 * k + 0.00015437 * T ** 2
        E = 1 - 0.002516 * T
        M, Mp, F = (math.radians(x % 360) for x in (2.5534 + 29.10535670 * k, 201.5643 + 385.81693528 * k, 160.7108 + 390.67050284 * k))
        s = math.sin
        jde += (-0.40720 * s(Mp) + 0.17241 * E * s(M) + 0.01608 * s(2 * Mp) + 0.01039 * s(2 * F) + 0.00739 * E * s(Mp - M)
                - 0.00514 * E * s(Mp + M) + 0.00208 * E * E * s(2 * M) - 0.00111 * s(Mp - 2 * F) - 0.00057 * s(Mp + 2 * F))
        out.append(pd.Timestamp("2000-01-01 12:00", tz="UTC") + pd.Timedelta(days=jde - 2451545.0) - pd.Timedelta(seconds=69))
    ix = pd.DatetimeIndex(out).floor("min")
    return ix[(ix >= lo) & (ix <= hi)]


def moon_windows(w=7, full=True, shift=0.0) -> list[tuple]:
    """(開始, 結束, 方向)。full：非新月窗口全部做空；否則只做滿月前後 w 天。"""
    nm = new_moons() + pd.Timedelta(days=shift)
    d, out = pd.Timedelta(days=w), []
    for a, b in itertools.pairwise(nm):
        out.append((a - d, a + d, 1))
        out.append((a + d, b - d, -1) if full else (a + (b - a) / 2 - d, a + (b - a) / 2 + d, -1))
    return out


def run_moon(g, w=7, full=True, top=10, rng=None):
    def book(wins, flip=None):
        rows = []
        for a, b, side in wins:
            i, k = (g.days.get_indexer([x.floor("D")])[0] for x in (a, b))
            if i < 0 or k < 0 or a < FIRST:
                continue
            cand = np.flatnonzero(g.elig[i])
            for j in cand[np.argsort(-g.adv[i, cand], kind="stable")][:top]:
                q = min(k, int(g.last[j]))
                if q > i:
                    s = side if flip is None else int(flip.choice((-1, 1)))
                    rows.append(g.trade(j, i, q, s, g.c[i, j], g.cff[q, j], 3 * math.sqrt(5) * g.atr[i, j] / g.c[i, j]))
        return rows
    wins = moon_windows(w, full)
    c1, c2 = [], []
    if rng is not None:
        for s in rng.uniform(3, 26.5, DRAWS):
            c1 += book(moon_windows(w, full, s))
        for _ in range(DRAWS):
            c2 += book(wins, rng)
    return frame(book(wins)), [frame(c1), frame(c2)]


# ================================================================ C：代號搞混

MULT = re.compile(r"^(1000000|100000|10000|1000|1M)(?=[A-Z0-9])")


def coin_name(sym: str) -> tuple[str, float]:
    """(去掉倍數的名字, 倍數)。"""
    s = sym.removesuffix("USDT")
    k = MULT.match(s)
    return (s[k.end():], 1e6 if k[1] == "1M" else float(k[1])) if k else (s, 1.0)


def one_edit(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    a, b = sorted((a, b), key=len)
    return any(b[:k] + b[k + 1:] == a for k in range(len(b)))


def twin_pairs(syms) -> set[tuple[str, str]]:
    name = {s: coin_name(s)[0] for s in syms}
    same = lambda x, y: all(z.startswith(("LUNA", "LUNC")) for z in (x, y))
    return {(s, t) for s, t in itertools.combinations(sorted(name), 2)
            if min(len(name[s]), len(name[t])) >= 4 and one_edit(name[s], name[t]) and not same(name[s], name[t])}


def twin_market(inp) -> tuple[Crypto, set]:
    """配對合約＋曾在幣池的合約，日線從 4 小時線組。"""
    from denny_quant.costs import fetch_funding
    from denny_quant.pit_universe import fetch_symbol
    from research import papers_xsec_data as pd_
    from research.candidates_common import to_daily

    syms = [f[:-10] for f in os.listdir(f"{pd_.SHARED}/binance_sym") if f.endswith("USDT_4h.csv.gz")]
    pairs = twin_pairs(syms)
    extra = sorted({s for p in pairs for s in p} - set(inp.data))
    pd_._copy_many([f"binance_sym/{s}_4h.csv.gz" for s in extra] + [f"binance_funding/{s}.csv.gz" for s in extra])
    data, fund = dict(inp.data), dict(inp.funding)
    for s in extra:
        d = pd_._ms_index(to_daily(fetch_symbol(s, "4h")))
        if len(d) > 30:
            data[s], fund[s] = cut_dead(d), fetch_funding(s)
    p = cx.build_panel(data, funding=fund, cache=False)
    g = make_crypto(SimpleNamespace(p=p, pool_day=np.nan_to_num(p.adv) >= 1e7), data)
    return g, {(a, b) for a, b in pairs if a in data and b in data}


def twin_signal(g, pairs, jump=0.20):
    """B（雙胞胎）該做空的日子，和「同樣贏 BTC 但代號不像」的日子。"""
    ret = g.c / np.vstack([np.full(g.c.shape[1], np.nan), g.c[:-1]]) - 1
    ex = ret - ret[:, [g.b]]
    side, ix = np.zeros(g.c.shape, int), {s: j for j, s in enumerate(g.syms)}
    for a, b in [*pairs, *((b, a) for a, b in pairs)]:
        a, b = ix[a], ix[b]
        side[(ret[:, a] >= jump) & g.elig[:, a] & (ex[:, b] >= 0.05) & (ret[:, b] < ret[:, a]) & g.elig[:, b], b] = -1
    return side, (ex >= 0.05) & g.elig & (side == 0)


def run_twins(g, pairs, jump=0.20, hold=3, rng=None):
    side, other = twin_signal(g, pairs, jump)
    main, ctl = run_events(g, side, hold, True, rng)
    if rng is not None:
        c = []
        for t in main.itertuples():
            cand = np.flatnonzero(other[t.i])
            cand = cand[cand != g.b]
            if len(cand):
                c += [ev(g, q, t.i, hold, -1, True) for q in rng.choice(cand, DRAWS)]
        ctl = [ctl[0], frame(c)]
    return main, ctl


# ================================================================ E：排列熵；F：每小時成交量

def daily_patterns(h: pd.Series, days: pd.DatetimeIndex, order=4) -> np.ndarray:
    """每天 24 種排列各出現幾次（記在排列最後一根所屬的那天）。"""
    h = h[~h.index.duplicated(keep="last")].sort_index()
    x = h.reindex(pd.date_range(days[0], days[-1] + pd.Timedelta(hours=23), freq="h")).to_numpy(float)
    v = np.lib.stride_tricks.sliding_window_view(x, order)
    code = (np.argsort(v, axis=1, kind="stable") * order ** np.arange(order)).sum(axis=1)
    table = {int((np.array(p) * order ** np.arange(order)).sum()): q for q, p in enumerate(itertools.permutations(range(order)))}
    out = np.zeros((len(days), len(table)))
    ok = np.isfinite(v).all(axis=1)
    day = (np.arange(len(v)) + order - 1) // 24
    np.add.at(out, (day[ok], np.array([table[c] for c in code[ok]], int)), 1)
    return out


def entropy(inp, p, n: int, pats: dict) -> np.ndarray:
    """日 x 幣：最近 n 天（含今天）的正規化排列熵，0～1。"""
    out = np.full((len(p.days), len(p.syms)), np.nan)
    for j, s in enumerate(p.syms):
        if s in pats:
            c = np.cumsum(np.vstack([np.zeros(pats[s].shape[1]), pats[s]]), axis=0)
            w = c[n:] - c[:-n]
            tot = w.sum(axis=1)
            q = w / np.maximum(tot, 1)[:, None]
            e = -(q * np.log(np.where(q > 0, q, 1))).sum(axis=1) / math.log(w.shape[1])
            out[n - 1:, j] = np.where(tot >= 0.8 * 24 * n, e, np.nan)
    return out


def entropy_signal(g, pe, pct=0.10, n=14):
    e = pd.DataFrame(pe)
    low = np.full(pe.shape, False)
    past = e.shift().rolling(180, min_periods=120).quantile(pct).to_numpy()
    low[:] = pe < past
    ret = g.c / pd.DataFrame(g.c).shift(n).to_numpy() - 1
    return np.where(low, np.sign(np.nan_to_num(ret)), 0).astype(int)


def hourly_cubes(p) -> tuple[np.ndarray, np.ndarray]:
    """日 x 24 x 幣：成交額（USDT）、1 小時報酬。"""
    grid = pd.date_range(p.days[0], p.days[-1] + pd.Timedelta(hours=23), freq="h")
    qv, r = (np.full((len(p.days), 24, len(p.syms)), np.nan) for _ in range(2))
    for j, s in enumerate(p.syms):
        d = pd.read_csv(LOCAL / "binance_sym" / f"{s}_1h.csv.gz", usecols=["time", "close", "volume"])
        d.index = pd.to_datetime(d["time"].astype("int64"), unit="ms", utc=True)
        d = d[~d.index.duplicated(keep="last")].reindex(grid)
        qv[:, :, j] = (d["close"] * d["volume"]).to_numpy().reshape(-1, 24)
        r[:, :, j] = np.log(d["close"]).diff().to_numpy().reshape(-1, 24)
    return qv, r


def asia_shift(m, qv, n=7):
    day, asia = np.nansum(qv, axis=1), np.nansum(qv[:, :8], axis=1)

    def f(k, a):
        if a - n - 59 < 0:
            return np.full(day.shape[1], np.nan)
        share = lambda s: np.where(day[s].min(axis=0) > 0, asia[s].sum(axis=0) / day[s].sum(axis=0), np.nan)
        return -(share(slice(a - n + 1, a + 1)) - share(slice(a - n - 59, a - n + 1)))
    return px._weekly(m, f)


def vol_follow(m, qv, r, n=28):
    lv, ar = np.log(np.where(qv > 0, qv, np.nan)), np.abs(r)

    def f(k, a):
        if a - n + 1 < 0:
            return np.full(qv.shape[2], np.nan)
        v, x = lv[a - n + 1:a + 1], ar[a - n + 1:a + 1]
        v = (v - np.nanmean(v, axis=0)).reshape(n * 24, -1)
        x = x.reshape(n * 24, -1)
        ok = np.isfinite(v) & np.isfinite(x)
        rv, rx = pd.DataFrame(np.where(ok, v, np.nan)).rank(), pd.DataFrame(np.where(ok, x, np.nan)).rank()
        return np.where(ok.sum(axis=0) >= 0.9 * n * 24, rv.corrwith(rx).to_numpy(), np.nan)
    return px._weekly(m, f)


# ================================================================ G：成交額名次

def ranks(g, qv, n):
    """幣池內（不含 BTC、ETH）n 日均成交額名次，1 = 最大。"""
    q = pd.DataFrame(qv).rolling(n, min_periods=n).mean().to_numpy()
    skip = np.isin(g.syms, ["BTCUSDT", "ETHUSDT"])
    return pd.DataFrame(np.where(g.pool & ~skip, q, np.nan)).rank(axis=1, ascending=False)


def fallen(g, qv, out=25):
    r = ranks(g, qv, 7)
    return np.where((r > out) & (r.shift() <= out) & (r.shift().rolling(30, min_periods=1).min() <= 10), -1, 0)


def crowned(g, qv, hist, top=5):
    r = ranks(g, qv, 1)
    return np.where((r <= top) & ~(r.shift().rolling(90, min_periods=1).min() <= top) & (hist >= 90), -1, 0)


# ================================================================ 執行

_CTX: dict = {}
EVENT = {  # 代號 -> [(訊號鍵, 天數, 對沖)]，第一個是主設定
    "A1": [("a1_3", 10, False), ("a1_2", 10, False), ("a1_4", 10, False), ("a1_3", 5, False), ("a1_3", 20, False)],
    "A2": [("a2_3", 10, False), ("a2_2", 10, False), ("a2_4", 10, False), ("a2_3", 5, False), ("a2_3", 20, False)],
    "E1": [("e1_10", 7, False), ("e1_5", 7, False), ("e1_20", 7, False), ("e1_10", 5, False), ("e1_10", 10, False)],
    "G1": [("g1_25", 14, True), ("g1_20", 14, True), ("g1_30", 14, True), ("g1_25", 7, True), ("g1_25", 21, True)],
    "G2": [("g2_5", 7, True), ("g2_3", 7, True), ("g2_10", 7, True), ("g2_5", 5, True), ("g2_5", 14, True)]}
WEEKLY = {"D1": ("d1", ["d1_raw"]), "E2": ("e2_14", ["e2_7", "e2_28"]), "F1": ("f1_7", ["f1_14"]), "F2": ("f2_28", ["f2_14", "f2_56"]),
          "K1": ("k1_0", ["k1_1", "k1_2"])}


def cut_dead(d):
    """下架後沒有成交的平盤 K 要切掉。"""
    return d.iloc[:int(np.flatnonzero(d["qv"].to_numpy() > 0)[-1]) + 1]


def unit_price(m) -> np.ndarray:
    return np.log(m.p.close[m.reb] / np.array([coin_name(s)[1] for s in m.p.syms]))


def context(names) -> dict:
    from research.papers_xsec_data import load_inputs
    inp = load_inputs()
    inp.data = {s: cut_dead(d) for s, d in inp.data.items()}
    m = px.prepare(inp)
    g = make_crypto(m, inp.data)
    g.adv = m.p.adv
    c = {"m": m, "g": g, "s": {}}
    s = c["s"]
    if {"A1", "A2"} & set(names):
        pos, neg = lppls_votes(g)
        s |= {f"a1_{k}": np.where(pos >= k, -1, 0) for k in (2, 3, 4)} | {f"a2_{k}": np.where(neg >= k, 1, 0) for k in (2, 3, 4)}
    if {"E1", "E2"} & set(names):
        pats = {x: daily_patterns(h, m.p.days) for x, h in inp.hourly.items()}
        pe = {n: entropy(inp, m.p, n, pats) for n in (7, 14, 28)}
        s |= {f"e1_{k}": entropy_signal(g, pe[14], k / 100) for k in (5, 10, 20)} | {f"e2_{n}": -pe[n][m.reb] for n in pe}
    if {"F1", "F2"} & set(names):
        qv, r = hourly_cubes(m.p)
        s |= {f"f1_{n}": asia_shift(m, qv, n) for n in (7, 14)} | {f"f2_{n}": vol_follow(m, qv, r, n) for n in (14, 28, 56)}
    if "C1" in names:
        c["twin"] = twin_market(inp)
    if "K1" in names:
        from research.wild_evolve import evolve_scores
        s |= evolve_scores(m)
    s |= {"d1": unit_price(m), "d1_raw": np.log(m.p.close[m.reb])}
    s |= {f"g1_{k}": fallen(g, m.qv, k) for k in (20, 25, 30)} | {f"g2_{k}": crowned(g, m.qv, m.p.hist, k) for k in (3, 5, 10)}
    return c


def run_config(name: str) -> dict:
    rng = np.random.default_rng([SEED, *map(ord, name)])
    m, g, s = _CTX["m"], _CTX["g"], _CTX["s"]
    if name in EVENT:
        runs = EVENT[name]
        main, ctl = run_events(g, s[runs[0][0]], runs[0][1], runs[0][2], rng)
        nb = [run_events(g, s[k], h, hd)[0] for k, h, hd in runs[1:]]
    elif name == "B1":
        main, ctl = run_moon(g, rng=rng)
        nb = [run_moon(g, 5, False)[0], run_moon(g, top=5)[0]]
    elif name == "C1":
        main, ctl = run_twins(*_CTX["twin"], rng=rng)
        nb = [run_twins(*_CTX["twin"], *a)[0] for a in ((0.15, 3), (0.30, 3), (0.20, 5))]
    else:
        key, others = WEEKLY[name]
        sim = lambda k, q=0.2, **kw: px.simulate(m.p, m.reb, px.ls_picker(s[k], m.elig, q, **kw), start=START.get(name, "2020-01-01"))[0]
        main, nb = sim(key), [sim(key, 0.3)] + [sim(k) for k in others]
        ctl = [*(sim(key, rng=np.random.default_rng(SEED + d)) for d in range(5)), sim(key, stale=px.STALE_WEEKS)]
    return {"name": name, "main": main, "ctl": ctl, "nb": nb}


def summary(res: dict, base: pd.DataFrame) -> tuple[dict, dict]:
    from research.validation_gate import GateConfig, daily_returns, evaluate
    m = utc(res["main"])
    fin = lambda d: utc(d[np.isfinite(d["r_net"])])          # 對照抽到還沒有 BTC 價或 ATR 的列才會是空值
    g = evaluate(m, baseline=base, random_baseline=[fin(c) for c in res["ctl"]], neighbors=[utc(n) for n in res["nb"]],
                 cfg=GateConfig(family_trials=FAMILY[res["name"]], risk=0.003))
    ck, x = g["checks"], m["r_net"]
    day = daily_returns(m, "r_net", 0.003)
    return {"config": res["name"], "n": len(m), "symbols": m["symbol"].nunique(), "months": m["time"].dt.strftime("%Y-%m").nunique(),
            "gross_r": m["r"].mean(), "net_r": x.mean(), "win": (x > 0).mean(), "t_worst": min(ck["cluster_t"]["per_clustering"].values()),
            "p": ck["family_p"].get("p"), "family": FAMILY[res["name"]], "family_p": ck["family_p"]["value"],
            "half1": ck["halves"]["value"][0], "half2": ck["halves"]["value"][1], "r_slip2": m["r_slip2"].mean(),
            "long_r": x[m["side"] > 0].mean(), "short_r": x[m["side"] < 0].mean(), "r_2026": x[m["time"].dt.year == 2026].mean(),
            "controls": "/".join(f"{mean(fin(c)):+.3f}" for c in res["ctl"]), "neighbors": "/".join(f"{mean(c):+.3f}" for c in res["nb"]),
            "neighbor_n": "/".join(str(len(c)) for c in res["nb"]), "vegas_corr": ck["baseline_corr"]["value"],
            "sharpe": day.mean() / day.std() * math.sqrt(365), "gate": "PASS" if g["passed"] else "FAIL" if g["failed"] else "INCOMPLETE",
            "failed": ",".join(g["failed"]), "skipped": ",".join(g["skipped"])}, g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--counts", action="store_true", help="只印筆數，不看報酬")
    a = ap.parse_args()
    names = a.names or list(FAMILY)
    _CTX.update(context(names))
    if a.counts:
        for n in names:
            d = run_config(n)["main"]
            print(n, len(d), d["symbol"].nunique() if len(d) else 0, d["time"].dt.strftime("%Y-%m").nunique() if len(d) else 0)
        return
    print("sanity", px.sanity(_CTX["m"]), flush=True)
    base = vegas_rows(vegas_daily())
    OUT.mkdir(parents=True, exist_ok=True)
    rows, checks, years = [], [], []
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=get_context("fork")) as ex:
        for res in ex.map(run_config, names):
            n = res["name"]
            utc(res["main"]).to_csv(OUT / f"{n}.csv.gz", index=False)
            row, g = summary(res, base)
            rows.append(row)
            checks += [{"config": n, "check": k, "status": c["status"], "value": c["value"], "detail": c["detail"]} for k, c in g["checks"].items()]
            d = utc(res["main"])
            years += [{"config": n, "year": y, "n": len(v), "net_r": v.mean(), "sum_r": v.sum()} for y, v in d.groupby(d["time"].dt.year)["r_net"]]
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    if not a.names:
        for k, v in (("summary", rows), ("gate", checks), ("yearly", years)):
            pd.DataFrame(v).to_csv(OUTDIR / f"wild_ideas_{k}_20270101.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
