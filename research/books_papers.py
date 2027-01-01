"""書、論文、社群裡沒測過的 28 組策略（只做研究）。規格：docs/prereg/prereg_books_papers_20270101.md（凍結）。

python -m research.papers_xsec_data                                    # 幣的日線、資金費率、幣池 → /tmp/papers
python -m research.books_papers --baseline 維加斯帳本.csv.gz [代號 ...]  # 結果寫到 reports/signals/books_papers_*_20270101.csv

規格沒寫死的地方：C1、C3、G2 到資料最後一天還沒出場的單用最後收盤結算；同商品一次一張；
B5 的 2014～2019 會議日是公開行事曆的日期，憑記憶列出（聯準會網站在這個環境連不上），只檢查過都落在週三或週四。
"""

from __future__ import annotations

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from denny_quant.costs import slippage_bps
from research import tradfi_swing as ts
from research import tradfi_swing_data as td
from research.papers_products import FOMC as FOMC_2020

SEED, DRAWS, FEE = 20270101, 10, 5e-4
DAY = pd.Timedelta(days=1)
END = pd.Timestamp("2026-11-30")
OUTDIR = Path("reports/signals")
ETFS = ["SPY", "QQQ", "EWY", "EWT", "EWH", "FXI", "EWZ", "EWJ", "SOXX", "IWM", "XLE", "GDX"]
INDEX = ["SPY", "QQQ"]
MULTI = ETFS + ["GC=F", "SI=F", "HG=F", "USO", "UNG"] + td.FX
CSTOCKS = ["COIN", "MSTR", "MARA", "HUT", "IREN"]
START = {"A": "2014-01-01", "B": "2014-01-01", "C": "2014-01-01", "D": "2015-01-01", "A9": "2015-01-01", "D5": "2014-01-01"}
FAMILY = {"A6": 17, "A7": 17, "A8": 17, "A9": 17, "B3": 17, "B4": 17, "B5": 17, "C1": 25, "C2": 25, "C3": 25,
          "D1": 8, "D2": 8, "D3": 8, "D4": 8, "D5": 8, "X1": 13, "X2": 127, "X3": 127, "X4": 127, "X5": 11, "X6": 13,
          "X7": 5, "I2": 5, "G1": 74, "G2": 17, "H1": 16, "H2": 16, "I1": 9}
FOMC = """2014-01-29 2014-03-19 2014-04-30 2014-06-18 2014-07-30 2014-09-17 2014-10-29 2014-12-17
2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11""".split() + list(FOMC_2020)
COLS = ["symbol", "side", "time", "exit_t", "r", "r_net", "r_slip2"]


def start_of(name: str) -> pd.Timestamp:
    return pd.Timestamp(START.get(name) or START.get(name[0]) or "2020-01-01")


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([r for r in rows if r], columns=None if any(rows) else COLS)


def mean(d: pd.DataFrame) -> float:
    return float(d["r_net"].mean()) if len(d) else float("nan")


# ================================================================ A、B、D：沿用 tradfi_swing 的單腿引擎

def build_a6(px, th=0.10):
    legs = {}
    for s in ETFS:
        d = px[s]
        rng = d["high"] - d["low"]
        ibs = ((d["close"] - d["low"]) / rng.where(rng > 0))
        legs[s] = ts.make_leg(s, d, ibs < th, ts.hold_end(len(d), 1, False))
    return legs


def build_a7(px, hold=5, next_close=False):
    legs = {}
    for s in INDEX:
        d = px[s]
        c = d["close"]
        sig = (d.index.dayofweek == 0) & (c < c.shift()).to_numpy()
        ex = None if next_close else (c > d["high"].shift()).to_numpy()
        legs[s] = ts.make_leg(s, d, sig, ts.hold_end(len(d), 1 if next_close else hold, False), exl=ex)
    return legs


def build_a8(px, n=7):
    legs = {}
    for s in ETFS:
        d = px[s]
        c = d["close"]
        legs[s] = ts.make_leg(s, d, (c > ts.sma(c, 200)) & (c <= c.rolling(n).min()), ts.hold_end(len(d), 20, False),
                              exl=(c >= c.rolling(n).max()).to_numpy())
    return legs


def opex_index(ix: pd.DatetimeIndex) -> list[tuple[int, int]]:
    """(那週之前最後一個交易日, 第三個星期五或前一交易日) 的位置。"""
    out = []
    for p in pd.period_range(ix[0], ix[-1], freq="M"):
        first = p.start_time
        fri = first + pd.Timedelta(days=(4 - first.dayofweek) % 7 + 14)
        if fri > ix[-1]:
            break
        out.append((int(ix.searchsorted(fri - 4 * DAY)) - 1, int(ix.searchsorted(fri, side="right")) - 1))
    return [(a, b) for a, b in out if a >= 0]


def holiday_index(ix: pd.DatetimeIndex) -> list[int]:
    """休市前最後一個交易日的位置（到下個交易日之間有週一到週五沒開市）。"""
    return [i for i in range(len(ix) - 1) if np.busday_count(ix[i].date(), ix[i + 1].date()) > 1]


def window_legs(px, windows, d_in=0, d_out=0):
    """windows(ix) → [(進場日, 出場日)]；d_in、d_out 往後移幾個交易日。"""
    legs = {}
    for s in INDEX:
        d = px[s]
        sig, end = np.zeros(len(d)), np.full(len(d), -1)
        for a, b in windows(d.index):
            a, b = a + d_in, b + d_out
            if 0 <= a < b < len(d):
                sig[a], end[a] = 1, b
        legs[s] = ts.make_leg(s, d, sig, end)
    return legs


def fomc_index(ix):
    pos = ix.get_indexer(pd.DatetimeIndex(FOMC))
    return [(int(i) - 1, int(i)) for i in pos if i > 0]


def etf_panel(px) -> dict:
    cal = px["SPY"].index
    return {s: px[s].reindex(cal) for s in ETFS}


def month_ends(ix) -> np.ndarray:
    return np.array([m[-1] for m in ts.months(ix)])


def build_d(px, kind: str, top=10, n=None):
    panel = etf_panel(px) if kind == "rot" else ts.stock_panel(px)
    close = pd.DataFrame({s: d["close"] for s, d in panel.items()})
    ix, me = close.index, month_ends(close.index)
    score = pd.DataFrame(np.nan, ix, close.columns)
    ret = close.pct_change(fill_method=None)
    if kind == "rot":
        score = close / close.shift(n or 126) - 1
    elif kind == "slope":
        n = n or 90
        x = np.arange(n) - (n - 1) / 2
        lc, big = np.log(close.to_numpy()), (ret.abs() >= 0.15).rolling(n).max().to_numpy()
        for i in me[me >= n]:
            y = lc[i - n + 1:i + 1]
            y0 = y - y.mean(axis=0)
            b = x @ y0 / (x @ x)
            r2 = b ** 2 * (x @ x) / (y0 ** 2).sum(axis=0)
            score.iloc[i] = np.where(big[i] > 0, np.nan, np.expm1(b * 252) * r2)
    elif kind == "max":
        k = n or 5
        for a, m in itertools.pairwise(ts.months(ix)):
            v = ret.iloc[m].to_numpy()
            ok = np.isfinite(v).sum(axis=0) >= len(m) - 1
            w = np.sort(np.where(np.isfinite(v), v, -np.inf), axis=0)
            score.iloc[m[-1]] = np.where(ok, w[-k:].mean(axis=0), np.nan)
    else:
        mc = close.iloc[me]
        mr = mc.pct_change(fill_method=None).to_numpy()
        key = (ix[me].year * 12 + ix[me].month - 1).to_numpy()
        S = list(close.columns)
        full = {s: px[s]["close"] for s in S}
        if kind == "season":       # 用每檔完整歷史（2015 以前也有）
            vals = {}
            for s in S:
                c = full[s].groupby(full[s].index.year * 12 + full[s].index.month - 1).last()
                vals[s] = (c / c.shift() - 1).where(np.r_[False, np.diff(c.index) == 1])
            for i, k0 in zip(me, key):
                want = [k0 + 1 - 12 * y for y in range(1, (n or 10) + 1)]
                z = [vals[s].reindex(want).to_numpy() for s in S]
                score.iloc[i] = [np.nanmean(v) if np.isfinite(v).sum() >= 5 else np.nan for v in z]
        else:                      # 殘差動能
            n = n or 36
            m_spy = px["SPY"]["close"].reindex(ix).iloc[me].pct_change().to_numpy()
            for j in range(n, len(me)):
                y, x = mr[j - n + 1:j + 1], m_spy[j - n + 1:j + 1]
                xd = x - x.mean()
                yd = y - y.mean(axis=0)
                e = (yd - np.outer(xd, xd @ yd / (xd @ xd)))[-12:-1]   # 第 2～12 個月前（不含最近一個月）
                score.iloc[me[j]] = e.sum(axis=0) / e.std(axis=0, ddof=1)
    return ts._rank_legs(panel, score, me[:-1], me[1:], top, kind != "max", 3.0 * np.sqrt(5))


def swing(build, kw, cap=None):
    """回傳 (交易, legs)。"""
    def run(px):
        legs = build(px, **kw)
        rows = []
        for nx in (False, True):
            sub = {s: g for s, g in legs.items() if ts.next_open(s) == nx}
            rows += ts.book(sub, nx, nx, cap)
        return ts.add_costs(rows), legs
    return run


def swing_controls(name, tr, legs, rng) -> list[pd.DataFrame]:
    days = {s: ts.day_no(g.ix) for s, g in legs.items()}
    rows, lo = [], start_of(name)

    def run(s, i, side, end=None):
        nx = ts.next_open(s)
        rows.append(ts.one_trade(legs[s], int(i), side, nx, nx, None if end is None else int(end), days[s]))
    if name[0] == "A":
        pool = {}
        for s, g in legs.items():
            ok = (g.end >= 0) & (g.ix >= lo) & np.isfinite(g.atr)
            if name == "A8":
                ok &= g.c > ts.sma(pd.Series(g.c), 200).to_numpy()
            pool[s] = np.flatnonzero(ok)
    names = list(legs)
    if name[0] == "D":
        alive = np.array([np.isfinite(g.c) & np.isfinite(g.atr) for g in legs.values()]).T
    for t in tr.itertuples():
        g = legs[t.symbol]
        i = g.ix.get_loc(t.sig_t)
        if name[0] == "A":
            for k in rng.choice(pool[t.symbol], DRAWS):
                run(t.symbol, k, t.side)
        elif name[0] == "B":
            length = int(g.end[i]) - i
            month = np.flatnonzero((g.ix.year == g.ix[i].year) & (g.ix.month == g.ix[i].month))
            month = month[month + length < len(g.ix)]
            for k in rng.choice(month, DRAWS):
                run(t.symbol, k, t.side, k + length)
        elif name[0] == "D":
            for j in rng.choice(np.flatnonzero(alive[i]), DRAWS):
                run(names[j], i, t.side, g.end[i])
        else:                     # C2：同日期隨機方向
            for side in rng.choice((-1, 1), DRAWS):
                run(t.symbol, i, int(side))
    return [ts.add_costs([r for r in rows if r])]


# ================================================================ A9：開盤買收盤賣

def a9_tables(px):
    p = ts.stock_panel(px)
    f = {k: pd.DataFrame({s: d[k] for s, d in p.items()}) for k in ("open", "low", "close")}
    atr = pd.DataFrame({s: ts.atr20(d) for s, d in p.items()}).shift()
    return f, atr


def intraday(sym, side, t, o, c, risk, slip=5.0, hours=(9.5, 16)):
    """當天開盤進、收盤出。"""
    r = side * (c / o - 1) / risk
    cost = 2 * (FEE + slip / 1e4) / risk
    return {"symbol": sym, "side": side, "time": t, "exit_t": t, "sig_t": t, "r": r, "r_net": r - cost,
            "r_slip2": r - cost - 2 * slip / 1e4 / risk}


def run_a9(px, k=1.0, controls=False, rng=None):
    f, atr = a9_tables(px)
    o, c = f["open"], f["close"]
    gap = o / f["low"].shift() - 1
    sd = c.pct_change(fill_method=None).rolling(90).std().shift()
    ok = (gap < -k * sd) & (o > c.rolling(20).mean().shift()) & atr.notna() & c.notna()
    g = gap.where(ok).to_numpy()
    O, C, A, ix, S = o.to_numpy(), c.to_numpy(), atr.to_numpy(), o.index, list(o.columns)
    first = int(ix.searchsorted(start_of("A9")))
    valid = np.isfinite(O) & np.isfinite(C) & np.isfinite(A)
    valid[:first] = False
    rows, c1, c2 = [], [], []
    one = lambda i, j: intraday(S[j], 1, ix[i], O[i, j], C[i, j], A[i, j] / O[i, j])
    for i in range(first, len(ix)):
        cand = np.flatnonzero(np.isfinite(g[i]))
        for j in cand[np.argsort(g[i][cand], kind="stable")][:10]:
            rows.append(one(i, j))
            if controls:
                c1 += [one(k2, j) for k2 in rng.choice(np.flatnonzero(valid[:, j]), DRAWS)]
                c2 += [one(i, j2) for j2 in rng.choice(np.flatnonzero(valid[i]), DRAWS)]
    return frame(rows), [frame(c1), frame(c2)]


# ================================================================ C1、C3：沒有固定出場日的順勢

def trail_exit(c, i, side, atr, mult):
    """從 i 之後第一個「從進場後最好收盤回吐 mult×ATR（當天值）」的位置；沒有就是最後一根。"""
    best = np.maximum.accumulate(side * c[i:])
    hit = np.flatnonzero((best - side * c[i:])[1:] >= mult * atr[i + 1:])
    return i + 1 + int(hit[0]) if len(hit) else len(c) - 1


def trend_trade(sym, d, i, j, side, mult):
    """i 收盤決定進、j 收盤決定出；期貨外匯都延到隔日開盤。1R = mult×ATR。"""
    nx = ts.next_open(sym)
    if i + nx >= len(d.ix) or j <= i or not d.atr[i] > 0:
        return None
    e = d.o[i + 1] if nx else d.c[i]
    k = min(j + nx, len(d.ix) - 1)
    x = d.o[k] if nx and j + 1 < len(d.ix) else d.c[k]
    return {"symbol": sym, "side": side, "sig_t": d.ix[i], "time": d.ix[i + nx], "exit_t": d.ix[k], "plan_t": d.ix[k],
            "entry_px": e, "exit_px": x, "risk_pct": mult * d.atr[i] / e, "r": side * (x / e - 1) / (mult * d.atr[i] / e), "reason": "plan"}


def multi(px) -> dict:
    return {s: ts.make_leg(s, px[s], np.zeros(len(px[s])), np.full(len(px[s]), -1)) for s in MULTI}


def book_c1(d, n, mult):
    c = pd.Series(d.c)
    up = (c.ewm(span=50, adjust=False).mean() > c.ewm(span=100, adjust=False).mean()).to_numpy()
    hi, lo = (c >= c.rolling(n).max()).to_numpy(), (c <= c.rolling(n).min()).to_numpy()
    sig = np.where(up & hi, 1, np.where(~up & lo, -1, 0))
    sig[:250] = 0
    out, free = [], -1
    for i in np.flatnonzero(sig):
        if i < free or i + 1 >= len(d.c) or not d.atr[i] > 0:
            continue
        j = trail_exit(d.c, i, int(sig[i]), d.atr, mult)
        out.append((i, j, int(sig[i])))
        free = j
    return out


def ewmac(d) -> np.ndarray:
    c = pd.Series(d.c)
    sd = c.diff().ewm(span=35, min_periods=35).std()
    f = [(k * (c.ewm(span=a, adjust=False).mean() - c.ewm(span=4 * a, adjust=False).mean()) / sd).clip(-20, 20)
         for a, k in ((16, 3.75), (32, 2.65), (64, 1.87))]
    return (sum(f) / 3).to_numpy().copy()


def book_c3(d, th):
    f = ewmac(d)
    f[:250] = np.nan
    out, i, n = [], 0, len(f)
    while i < n - 1:
        if np.isfinite(f[i]) and abs(f[i]) >= th and d.atr[i] > 0:
            s = int(np.sign(f[i]))
            hit = np.flatnonzero(f[i + 1:] * s <= 0)
            j = i + 1 + int(hit[0]) if len(hit) else n - 1
            out.append((i, j, s))
            i = j
        else:
            i += 1
    return out


def run_trend(name, px, main=True, **kw):
    legs = multi(px)
    mult = kw["mult"] if name == "C1" else 3 * np.sqrt(5)
    picks = {s: (book_c1(d, kw["n"], mult) if name == "C1" else book_c3(d, kw["th"])) for s, d in legs.items()}
    rows = [trend_trade(s, legs[s], i, j, side, mult) for s, p in picks.items() for i, j, side in p]
    tr = ts.add_costs([r for r in rows if r])
    return tr, legs, mult


def trend_controls(name, tr, legs, mult, rng):
    a, b = [], []
    for t in tr.itertuples():
        d = legs[t.symbol]
        i = d.ix.get_loc(t.sig_t)
        nx = ts.next_open(t.symbol)
        length = d.ix.get_loc(t.exit_t) - i - nx
        for side in rng.choice((-1, 1), DRAWS):
            j = trail_exit(d.c, i, int(side), d.atr, mult) if name == "C1" else i + length
            a.append(trend_trade(t.symbol, d, i, j, int(side), mult))
        lo = int(d.ix.searchsorted(start_of(name)))
        for k in rng.integers(lo, len(d.c) - 2 if name == "C1" else max(lo + 1, len(d.c) - 1 - length), DRAWS):
            j = trail_exit(d.c, k, t.side, d.atr, mult) if name == "C1" else k + length
            b.append(trend_trade(t.symbol, d, int(k), int(j), t.side, mult))
    return [ts.add_costs([r for r in x if r]) for x in (a, b)]


# ================================================================ X：幣的每週橫向分數（papers_xsec 引擎）

def _panel_ret(p):
    c = pd.DataFrame(p.close, p.days, p.syms)
    return np.log(c / c.shift())


def _resid(r, rb, n):
    """每天用過去 n 天回歸的 (alpha, beta)；回傳函式 a → 那個窗口的殘差矩陣（n x 幣）。"""
    def at(a):
        if a - n + 1 < 1:
            return None
        y, x = r[a - n + 1:a + 1], rb[a - n + 1:a + 1]
        ok = np.isfinite(y).all(axis=0)
        xd = x - x.mean()
        yd = y - y.mean(axis=0)
        e = yd - np.outer(xd, xd @ yd / (xd @ xd))
        return np.where(ok, e, np.nan)
    return at


def x_scores(m) -> dict[str, np.ndarray]:
    from research.candidates_xsec import HEDGE, rolling_beta
    p = m.p
    R = _panel_ret(p)
    r, b = R.to_numpy(), p.syms.index(HEDGE)
    rb = r[:, b]
    K, n = len(m.reb), len(p.syms)
    out = {}
    wk = lambda fn: np.array([v if (v := fn(a)) is not None else np.full(n, np.nan) for a in m.reb])
    for w, mn in ((60, 40), (120, 80)):
        beta = rolling_beta(R, R[HEDGE], w, mn).to_numpy()
        out[f"x1_{w}"] = -beta[m.reb]
    e60, e90 = _resid(r, rb, 60), _resid(r, rb, 90)

    def resmom(a, k):
        e = e60(a)
        return None if e is None else e[-k:].sum(axis=0) / (e.std(axis=0, ddof=1) * np.sqrt(k))

    def skew(a, f):
        e = f(a)
        return None if e is None else -((e ** 3).mean(axis=0) / (e ** 2).mean(axis=0) ** 1.5)
    for k in (14, 28, 56):
        out[f"x2_{k}"] = wk(lambda a: resmom(a, k))
        out[f"x3_{k}"] = (R > 0).where(R.notna()).rolling(k).mean().to_numpy()[m.reb] \
            - (R < 0).where(R.notna()).rolling(k).mean().to_numpy()[m.reb]
    for w in (365, 180):
        hh = pd.DataFrame(m.high).rolling(w, min_periods=180).max().to_numpy()
        out[f"x4_{w}"] = (p.close / hh)[m.reb]
    out["x5_60"], out["x5_90"] = wk(lambda a: skew(a, e60)), wk(lambda a: skew(a, e90))
    ill = pd.DataFrame(np.abs(r) / np.where(m.qv > 0, m.qv, np.nan))
    for w in (14, 30, 60):
        out[f"x6_{w}"] = ill.rolling(w, min_periods=int(0.8 * w)).mean().to_numpy()[m.reb]

    def delay(a, w):
        if a - w - 2 < 1:
            return None
        X = np.column_stack([rb[a - w + 1 - k:a + 1 - k] for k in range(4)])
        X = X - X.mean(axis=0)
        y = r[a - w + 1:a + 1]
        y = y - y.mean(axis=0)
        tot = (y ** 2).sum(axis=0)
        rs = []
        for cols in (X[:, :1], X):
            q, _ = np.linalg.qr(cols)
            rs.append(((q.T @ y) ** 2).sum(axis=0) / tot)
        return 1 - rs[0] / rs[1]
    for w in (60, 90):
        out[f"x7_{w}"] = wk(lambda a: delay(a, w))
    # BTC 對自己的殘差是 0：不給分
    for k in out:
        if k[:2] in ("x2", "x5", "x7"):
            out[k][:, b] = np.nan
    assert all(v.shape == (K, n) for v in out.values())
    return out


X_CONFIG = {"X1": ("x1_60", ["x1_120"]), "X2": ("x2_28", ["x2_14", "x2_56"]), "X3": ("x3_28", ["x3_14", "x3_56"]),
            "X4": ("x4_365", ["x4_180"]), "X5": ("x5_60", ["x5_90"]), "X6": ("x6_30", ["x6_14", "x6_60"]),
            "X7": ("x7_60", ["x7_90"])}


def run_x(name, m, s):
    from research.papers_xsec import STALE_WEEKS, ls_picker, simulate
    key, nb = X_CONFIG[name]
    sim = lambda k, q=0.2, **kw: simulate(m.p, m.reb, ls_picker(s[k], m.elig, q, **kw))[0]
    return {"main": sim(key), "nb": [sim(key, 0.3)] + [sim(k) for k in nb],
            "ctl": [pd.concat([sim(key, rng=np.random.default_rng(SEED + i)) for i in range(5)], ignore_index=True),
                    sim(key, stale=STALE_WEEKS)]}


# ================================================================ G、H：幣的日線

class Crypto:
    """日 x 幣矩陣。open 用當天第一筆；pool[t] = 第 t 天所屬月份在幣池。"""

    def __init__(self, m, data):
        p = m.p
        self.days, self.syms, self.b = p.days, p.syms, p.syms.index("BTCUSDT")
        get = lambda col: pd.DataFrame({s: data[s].set_index("time")[col] for s in p.syms}).reindex(p.days).to_numpy(float)
        self.o, self.h, self.l, self.c = (get(k) for k in ("open", "high", "low", "close"))
        pc = np.vstack([np.full(len(p.syms), np.nan), self.c[:-1]])
        tr = np.fmax(self.h - self.l, np.fmax(np.abs(self.h - pc), np.abs(self.l - pc)))
        self.atr = pd.DataFrame(np.where(np.isfinite(self.c), tr, np.nan)).rolling(20).mean().to_numpy()
        self.pool, self.fund, self.cf = m.pool_day, p.fund, np.nancumsum(p.fund, axis=0)
        self.slip = np.vectorize(slippage_bps)(np.nan_to_num(p.adv)) / 1e4
        self.last = np.array([np.flatnonzero(np.isfinite(self.c[:, j]))[-1] for j in range(len(p.syms))])

    def paid(self, i, k, j):
        """第 i 天收盤到第 k 天收盤之間的費率合計。"""
        return self.cf[k, j] - self.cf[i, j]

    def trade(self, j, i, k, side, e, x, risk, intraday_=False, hedge=False):
        """i = 進場日（收盤進；intraday_ 時是同一天盤中進）、k = 出場日收盤。hedge：同時做反向等金額 BTC。"""
        a = i - 1 if intraday_ else i
        ret = side * (x / e - 1) - side * self.paid(a, k, j)
        slip, fee = 2 * self.slip[max(a, 0), j], 2 * FEE
        if hedge:
            ret += -side * (self.c[k, self.b] / self.c[i, self.b] - 1) + side * self.paid(i, k, self.b)
            slip, fee = slip + 2 * self.slip[i, self.b], 2 * fee
        gross = side * (x / e - 1) - (side * (self.c[k, self.b] / self.c[i, self.b] - 1) if hedge else 0)
        t0 = self.days[i] + (pd.Timedelta(hours=12) if intraday_ else DAY)
        return {"symbol": self.syms[j], "side": int(side), "time": t0, "exit_t": self.days[k] + DAY - pd.Timedelta(seconds=1),
                "r": gross / risk, "r_net": (ret - fee - slip) / risk, "r_slip2": (ret - fee - 2 * slip) / risk, "i": i, "k": k, "j": j}


FIRST = pd.Timestamp("2020-01-01", tz="UTC")


def run_g1(g: Crypto, k=0.5, rng=None):
    pc = np.vstack([np.full(g.c.shape[1], np.nan), g.c[:-1]])
    rg = np.vstack([np.full(g.c.shape[1], np.nan), (g.h - g.l)[:-1]])
    ma = pd.DataFrame(g.c).rolling(5).mean().shift().to_numpy()
    atr = pd.DataFrame(g.atr).shift().to_numpy()
    side = np.where(pc > ma, 1, np.where(pc < ma, -1, 0))
    lvl = g.o + side * k * rg
    live = g.pool & (g.days >= FIRST)[:, None] & np.isfinite(g.c) & (atr > 0) & (rg > 0)
    hit = live & (((side > 0) & (g.h >= lvl)) | ((side < 0) & (g.l <= lvl)))
    rows, c1, c2 = [], [], []
    pools = {j: np.flatnonzero(live[:, j]) for j in range(g.c.shape[1])} if rng is not None else {}
    for i, j in zip(*np.nonzero(hit)):
        e, s, a = lvl[i, j], side[i, j], atr[i, j]
        rows.append(g.trade(j, i, i, s, e, g.c[i, j], a / e, True))
        if rng is not None:
            # 5 份就夠（筆數很多）；同一筆換方向、同幣隨機日開盤進
            c1 += [g.trade(j, i, i, int(z), e, g.c[i, j], a / e, True) for z in rng.choice((-1, 1), 5)]
            c2 += [g.trade(j, d, d, s, g.o[d, j], g.c[d, j], atr[d, j] / g.o[d, j], True) for d in rng.choice(pools[j], 5)]
    return frame(rows), [frame(c1), frame(c2)]


def g2_exit(lr, i, side, gap, last):
    path = side * lr[i:last + 1]
    hit = np.flatnonzero((np.maximum.accumulate(path) - path)[1:] >= gap)
    return i + 1 + int(hit[0]) if len(hit) else last


def run_g2(g: Crypto, n=50, rng=None):
    ratio = np.log(pd.DataFrame(g.c / g.c[:, [g.b]]))
    sd = ratio.diff().rolling(20).std().to_numpy()
    hi, lo = (ratio >= ratio.rolling(n).max()).to_numpy(), (ratio <= ratio.rolling(n).min()).to_numpy()
    L = ratio.ffill().to_numpy()
    ok = g.pool & (g.days >= FIRST)[:, None] & (sd > 0)
    rows, c1, c2 = [], [], []

    def one(i, j, s):
        if i >= g.last[j]:
            return None
        gap = 5 * sd[i, j]
        k = g2_exit(L[:, j], i, s, gap, g.last[j])
        x = g.c[k, j] if np.isfinite(g.c[k, j]) else np.exp(L[k, j]) * g.c[k, g.b]
        return g.trade(j, i, k, s, g.c[i, j], x, gap, hedge=True)
    for j in range(g.c.shape[1]):
        if j == g.b:
            continue
        free, cand = -1, np.flatnonzero(ok[:, j])
        for i in cand:
            s = 1 if hi[i, j] else -1 if lo[i, j] else 0
            if not s or i < free:
                continue
            t = one(i, j, s)
            if t is None:
                continue
            rows.append(t)
            free = t["k"]
            if rng is not None:
                c1 += [one(i, j, int(z)) for z in rng.choice((-1, 1), DRAWS)]
                c2 += [one(int(d), j, s) for d in rng.choice(cand, DRAWS)]
    return frame(rows), [frame(c1), frame(c2)]


def us_to_day(g: Crypto, dates: pd.DatetimeIndex) -> np.ndarray:
    """美股交易日 → 同一個 UTC 日的位置（美股收盤在 UTC 20～21 點，日線收盤在那之後）。"""
    return g.days.get_indexer(dates.tz_localize("UTC"))


def h_trade(g, i, k, side, sym):
    j = g.syms.index(sym)
    return g.trade(j, i, k, side, g.c[i, j], g.c[k, j], 3 * g.atr[i, j] / g.c[i, j])


def run_h1(g, px, n=63, rng=None):
    a, b = (px[s]["close"] for s in ("SPY", "TLT"))
    d = pd.DataFrame({"a": a / a.shift(n) - 1, "b": b / b.shift(n) - 1}).dropna()
    iso = d.index.isocalendar()
    d = d[~(iso["year"] * 100 + iso["week"]).duplicated(keep="last").to_numpy()]
    pos = us_to_day(g, d.index)
    side = np.where((d > 0).all(axis=1), 1, np.where((d < 0).all(axis=1), -1, 0))
    rows, c1, c2 = [], [], []
    lo, hi = g.days.get_loc(FIRST), len(g.days)
    for x in range(len(d) - 1):
        i, k = pos[x], pos[x + 1]
        if i < lo or k < 0 or not side[x]:
            continue
        for s in ("BTCUSDT", "ETHUSDT"):
            rows.append(h_trade(g, i, k, side[x], s))
            if rng is not None:
                c1 += [h_trade(g, i, k, int(z), s) for z in rng.choice((-1, 1), DRAWS)]
                c2 += [h_trade(g, int(q), int(q) + k - i, side[x], s) for q in rng.integers(lo, hi - (k - i), DRAWS)]
    return _fin(rows), [_fin(c1), _fin(c2)]


def _fin(rows):
    """幣還沒上架或 ATR 不足的列拿掉（只看進場時就知道的 ATR 是否存在）。"""
    return frame([r for r in rows if r and np.isfinite(r["r_net"])])


def run_h2(g, px, th=1.2, rng=None):
    v = px["^VIX"]["close"]
    d = v.index[(v > th * ts.sma(v, 10)).to_numpy()]
    lo, free, rows, c1 = g.days.get_loc(FIRST), -1, [], []
    for i in us_to_day(g, d):
        if i < lo or i < free or i + 5 >= len(g.days):
            continue
        free = i + 5
        year = np.flatnonzero(g.days.year == g.days[i].year)
        year = year[year + 5 < len(g.days)]
        for s in ("BTCUSDT", "ETHUSDT"):
            rows.append(h_trade(g, i, i + 5, 1, s))
            if rng is not None:
                c1 += [h_trade(g, int(q), int(q) + 5, 1, s) for q in rng.choice(year, DRAWS)]
    return _fin(rows), [_fin(c1)]


# ================================================================ I：幣概念股

def btc_at(hourly: pd.Series, dates: pd.DatetimeIndex, hour: int) -> np.ndarray:
    """紐約時間 hour 點的 BTC 價 = 前一根（hour-1 開盤）1 小時 K 的收盤。"""
    t = (dates + pd.Timedelta(hours=hour - 1)).tz_localize("America/New_York").tz_convert("UTC")
    return hourly.reindex(t).to_numpy(float)


def cstock(sym) -> pd.DataFrame:
    d = td.clean(td.raw(sym))
    d.index = pd.DatetimeIndex(d.index)
    return d[d.index >= ("2020-09-01" if sym == "MSTR" else "2020-01-02")]


def i_cost(beta, days, mult=1):
    """股票腿滑價 10bp、BTC 腿 1bp；兩腿手續費 5bp、持有 3bp／日。"""
    return 2 * (FEE + mult * 1e-3) + abs(beta) * 2 * (FEE + mult * 1e-4) + days * 3e-4 * (1 + abs(beta))


def run_i1(stk, hourly, zin=2.0, rng=None):
    rows, c1, c2 = [], [], []
    for s, d in stk.items():
        b = btc_at(hourly, d.index, 16)
        r, rb = np.log(d["close"]).diff(), pd.Series(np.log(b), d.index).diff()
        beta = r.rolling(60).cov(rb) / rb.rolling(60).var()
        alpha = r.rolling(60).mean() - beta * rb.rolling(60).mean()
        e5 = (r.rolling(5).sum() - 5 * alpha - beta * rb.rolling(5).sum())
        var = (r.rolling(60).var() - beta ** 2 * rb.rolling(60).var()).clip(lower=0)
        sd5 = np.sqrt(var * 5)
        z, B, S5, c = (e5 / sd5).to_numpy(), beta.to_numpy(), sd5.to_numpy(), d["close"].to_numpy()

        def one(i, side):
            k = i + 5
            if k >= len(c) or not (S5[i] > 0 and np.isfinite(b[i]) and np.isfinite(b[k])):
                return None
            days, risk = (d.index[k] - d.index[i]).days, 2 * S5[i]
            g = side * ((c[k] / c[i] - 1) - B[i] * (b[k] / b[i] - 1)) / risk
            return {"symbol": s, "side": side, "time": d.index[i], "exit_t": d.index[k], "r": g, "k": k,
                    "r_net": g - i_cost(B[i], days) / risk, "r_slip2": g - i_cost(B[i], days, 2) / risk}
        free = -1
        for i in np.flatnonzero(np.abs(z) >= zin):
            t = one(i, -int(np.sign(z[i]))) if i >= free else None
            if t is None:
                continue
            rows.append(t)
            free = t["k"]
            if rng is not None:
                c1 += [one(i, int(q)) for q in rng.choice((-1, 1), DRAWS)]
                c2 += [one(int(q), t["side"]) for q in rng.integers(60, len(c) - 5, DRAWS)]
    return frame(rows), [frame(c1), frame(c2)]


def run_i2(stk, hourly, th=0.03, rng=None):
    rows, c1, c2 = [], [], []
    for s, d in stk.items():
        pre, now = btc_at(hourly, d.index, 16), btc_at(hourly, d.index, 9)
        mv = np.r_[np.nan, now[1:] / pre[:-1] - 1]
        # 週末後第一個交易日 = 和前一交易日之間跨過星期六
        gap = np.r_[0, np.diff(d.index.values).astype("timedelta64[D]").astype(int)]
        wk = (gap >= 3) & (np.r_[0, d.index.dayofweek[:-1]] > d.index.dayofweek)
        atr = ts.atr20(d).shift().to_numpy()
        o, c = d["open"].to_numpy(), d["close"].to_numpy()
        ok = np.flatnonzero(wk & np.isfinite(mv) & (atr > 0))
        one = lambda i, side: intraday(s, side, d.index[i], o[i], c[i], atr[i] / o[i], slip=10.0)
        for i in ok[np.abs(mv[ok]) >= th]:
            side = int(np.sign(mv[i]))
            rows.append(one(i, side))
            if rng is not None:
                c1 += [one(i, int(q)) for q in rng.choice((-1, 1), DRAWS)]
                c2 += [one(q, side) for q in rng.choice(ok, DRAWS)]
    return frame(rows), [frame(c1), frame(c2)]


# ================================================================ 執行

SWING = {"A6": (build_a6, [{}, {"th": 0.05}, {"th": 0.20}]), "A7": (build_a7, [{}, {"hold": 3}, {"next_close": True}]),
         "A8": (build_a8, [{}, {"n": 5}, {"n": 10}]),
         "B3": (window_legs, [{"windows": opex_index}, {"windows": opex_index, "d_in": 1}, {"windows": opex_index, "d_out": -1}]),
         "B4": (window_legs, [{"windows": lambda ix: [(i - 1, i) for i in holiday_index(ix)]},
                              {"windows": lambda ix: [(i - 1, i) for i in holiday_index(ix)], "d_in": -1},
                              {"windows": lambda ix: [(i - 1, i) for i in holiday_index(ix)], "d_out": 1}]),
         "B5": (window_legs, [{"windows": fomc_index}, {"windows": fomc_index, "d_in": -1}, {"windows": fomc_index, "d_out": 1}]),
         "D1": (build_d, [{"kind": "slope"}, {"kind": "slope", "n": 60}, {"kind": "slope", "n": 120}]),
         "D2": (build_d, [{"kind": "season"}, {"kind": "season", "n": 5}, {"kind": "season", "n": 20}]),
         "D3": (build_d, [{"kind": "max"}, {"kind": "max", "n": 1}, {"kind": "max", "n": 3}]),
         "D4": (build_d, [{"kind": "resid"}, {"kind": "resid", "n": 24}, {"kind": "resid", "n": 60}]),
         "D5": (build_d, [{"kind": "rot", "top": 3}, {"kind": "rot", "top": 3, "n": 63}, {"kind": "rot", "top": 3, "n": 252}])}


def build_c2(px, looks=(21, 63, 252)):
    legs = {}
    for s in MULTI:
        d = px[s]
        c = d["close"]
        side = np.sign(sum(np.sign(c / c.shift(n) - 1) for n in looks)).to_numpy()
        me = month_ends(d.index)
        sig, end = np.zeros(len(d)), np.full(len(d), -1)
        for i, e in itertools.pairwise(me):
            if e + 1 < len(d):
                sig[i], end[i] = np.nan_to_num(side[i]), e
        legs[s] = ts.make_leg(s, d, sig, end, mult=3.0 * np.sqrt(5))
    return legs


SWING["C2"] = (build_c2, [{}, {"looks": (42, 63, 252)}, {"looks": (21, 126, 252)}])
TREND = {"C1": [dict(n=50, mult=3), dict(n=30, mult=3), dict(n=100, mult=3), dict(n=50, mult=2), dict(n=50, mult=4)],
         "C3": [dict(th=5), dict(th=2.5), dict(th=7.5)]}
_CTX: dict = {}


def context() -> dict:
    if not _CTX:
        from research.papers_xsec import prepare
        from research.papers_xsec_data import load_inputs
        inp = load_inputs()
        for s, d in inp.data.items():      # 快取在下架後還留著沒有成交的平盤 K，要切掉
            inp.data[s] = d.iloc[:int(np.flatnonzero(d["qv"].to_numpy() > 0)[-1]) + 1]
        m = prepare(inp)
        _CTX.update(px=td.load_all(), m=m, g=Crypto(m, inp.data), hourly=inp.hourly["BTCUSDT"], x=x_scores(m),
                    stk={s: cstock(s) for s in CSTOCKS})
        h = _CTX["hourly"]
        _CTX["hourly"] = h[~h.index.duplicated()].sort_index()
    return _CTX


def run_config(name: str) -> dict:
    ctx, rng = context(), np.random.default_rng([SEED, *map(ord, name)])
    px, lo = ctx["px"], start_of(name)
    cut = lambda d: d[d["time"] >= lo].reset_index(drop=True) if len(d) else d
    if name in SWING:
        build, kws = SWING[name]
        runs = [swing(build, kw) (px) for kw in kws]
        main = cut(runs[0][0])
        res = {"main": main, "nb": [cut(r[0]) for r in runs[1:]], "ctl": swing_controls(name, main, runs[0][1], rng)}
    elif name in TREND:
        tr, legs, mult = run_trend(name, px, **TREND[name][0])
        main = cut(tr)
        res = {"main": main, "nb": [cut(run_trend(name, px, **kw)[0]) for kw in TREND[name][1:]],
               "ctl": trend_controls(name, main, legs, mult, rng)}
    elif name in X_CONFIG:
        res = run_x(name, ctx["m"], ctx["x"])
    else:
        fn, args, vals = {"A9": (run_a9, (px,), (1.0, 0.75, 1.5)), "G1": (run_g1, (ctx["g"],), (0.5, 0.4, 0.6)),
                          "G2": (run_g2, (ctx["g"],), (50, 30, 100)), "H1": (run_h1, (ctx["g"], px), (63, 42, 126)),
                          "H2": (run_h2, (ctx["g"], px), (1.2, 1.15, 1.25)),
                          "I1": (run_i1, (ctx["stk"], ctx["hourly"]), (2.0, 1.5, 2.5)),
                          "I2": (run_i2, (ctx["stk"], ctx["hourly"]), (0.03, 0.02, 0.04))}[name]
        if name == "A9":
            main, ctl = run_a9(px, vals[0], True, rng)
        else:
            main, ctl = fn(*args, vals[0], rng=rng)
        res = {"main": main, "ctl": ctl, "nb": [fn(*args, v)[0] for v in vals[1:]]}
    return {"name": name} | res


def utc(d: pd.DataFrame) -> pd.DataFrame:
    out = d[COLS].copy()
    for c in ("time", "exit_t"):
        out[c] = pd.to_datetime(out[c], utc=True)
    return out


def gate(res: dict, base: pd.DataFrame | None, family: int | None = None) -> dict:
    """validation_gate；商品 <= 5 個的組把「拿掉前 5 大幣」換成每個商品都 > 0。"""
    from research.validation_gate import GateConfig, evaluate
    main = utc(res["main"])
    out = evaluate(main, baseline=base, random_baseline=[utc(c) for c in res["ctl"]], neighbors=[utc(n) for n in res["nb"]],
                   cfg=GateConfig(family_trials=family or FAMILY[res["name"]], risk=0.003))
    if main["symbol"].nunique() <= 5:
        g = main.groupby("symbol")["r_net"].mean()
        ok = bool((g > 0).all())
        out["checks"]["robust_drop_coins"] = {"label": "每個商品都 > 0", "value": float(g.min()), "threshold": "> 0", "passed": ok,
                                              "status": "pass" if ok else "fail", "detail": "、".join(f"{k} {v:+.4f}R" for k, v in g.items())}
        out["failed"] = [k for k, c in out["checks"].items() if c["status"] == "fail"]
        out["passed"] = not out["failed"] and not out["incomplete"]
    return out


def summary(res: dict, g: dict, base: pd.DataFrame | None) -> dict:
    from research.validation_gate import cluster_t_values, daily_returns
    m, ck = utc(res["main"]), g["checks"]
    x = m["r_net"]
    day = daily_returns(m, "r_net", 0.003)
    row = {"config": res["name"], "n": len(m), "symbols": m["symbol"].nunique(), "first": f"{m['time'].min():%Y-%m-%d}", "gross_r": m["r"].mean(),
           "net_r": x.mean(), "win": (x > 0).mean(), "t_worst": min(cluster_t_values(m, "r_net").values()), "p": ck["family_p"].get("p"),
           "family": ck["family_p"].get("family_trials"), "family_p": ck["family_p"]["value"], "half1": ck["halves"]["value"][0], "half2": ck["halves"]["value"][1],
           "r_slip2": m["r_slip2"].mean(), "long_r": x[m["side"] > 0].mean(), "short_r": x[m["side"] < 0].mean(),
           "r_2026": x[m["time"].dt.year == 2026].mean(), "controls": "/".join(f"{mean(c):+.3f}" for c in res["ctl"]),
           "neighbors": "/".join(f"{mean(c):+.3f}" for c in res["nb"]), "vegas_corr": ck["baseline_corr"]["value"],
           "sharpe": day.mean() / day.std() * np.sqrt(365), "vegas_worst_days_r": np.nan}
    if base is not None:   # 維加斯最差 5% 的日子，這個策略平均一天賺賠多少 R（看能不能分散）
        v = daily_returns(base, "r_net", 0.003)
        both = pd.concat([day, v], axis=1, join="inner").dropna()
        row["vegas_worst_days_r"] = both.iloc[:, 0][both.iloc[:, 1] <= both.iloc[:, 1].quantile(0.05)].mean() / 0.003
    return row | {"gate": "PASS" if g["passed"] else "FAIL" if g["failed"] else "INCOMPLETE", "failed": ",".join(g["failed"]),
                  "skipped": ",".join(g["skipped"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--baseline", help="實盤規則維加斯帳本 csv(.gz)")
    ap.add_argument("--trades-out", type=Path, default=Path("output/books_papers"))
    a = ap.parse_args()
    base = pd.read_csv(a.baseline, parse_dates=["time", "exit_t"]) if a.baseline else None
    names = a.names or list(FAMILY)
    context()
    a.trades_out.mkdir(parents=True, exist_ok=True)
    rows, checks, years = [], [], []
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=get_context("fork")) as ex:    # fork：共用已載入的資料
        for res in ex.map(run_config, names):
            n = res["name"]
            utc(res["main"]).to_csv(a.trades_out / f"{n}.csv.gz", index=False)
            g = gate(res, base)
            rows.append(summary(res, g, base))
            checks += [{"config": n, "check": k, "status": c["status"], "value": c["value"], "detail": c["detail"]} for k, c in g["checks"].items()]
            m = utc(res["main"])
            years += [{"config": n, "year": y, "n": len(v), "net_r": v.mean(), "sum_r": v.sum()} for y, v in m.groupby(m["time"].dt.year)["r_net"]]
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    if a.names:
        return
    for k, v in (("summary", rows), ("gate", checks), ("yearly", years)):
        pd.DataFrame(v).to_csv(OUTDIR / f"books_papers_{k}_20270101.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
