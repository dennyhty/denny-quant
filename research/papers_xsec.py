"""每週橫斷面組合 X1～X6、L1、L2、M1、M2（reports/signals/prereg_papers_20261230.md，只做研究，規格已凍結）。

    python -m research.papers_xsec          # 全部 10 組＋鄰近＋對照＋關卡（資料快取在 /tmp/papers）

組合規則沿用 research/candidates_xsec.py（select、target_notional、build_panel）。這裡的 simulate 和 cx.run 的
帳務相同（測試比對日損益一致），差別是把 BTC 對沖的損益、資金費率與成本攤回各部位，一列 = 一個幣一週：
- 對沖量 h_i = -w_i × beta_i / beta_BTC，損益與資金費率照 h_i 拆（線性、剛好加總）；
- BTC 淨部位的換手成本按 |h_i| 分攤（本週沒有部位時分給上週的部位）；
- BTC 自己被選進多空時，它的部位和它自己的對沖剛好抵銷，不出現在各列（淨部位 = 其他部位的對沖合計）。

時間：第 a 天（週日）收盤 = 週一 00:00 = T。分數只用 T 之前就知道的資料。
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import research.candidates_xsec as cx
from denny_quant.costs import slippage_bps
from research.candidates_common import FEE, RISK
from research.universe_buckets import base_coin
from research.validation_gate import GateConfig, evaluate, report_md

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "papers"
SUMMARY = ROOT / "reports" / "signals" / "papers_xsec_20261230.csv"
SEED = 20261230
HEDGE = cx.HEDGE
FIRST_BAR = pd.Timestamp("2020-01-01", tz="UTC")   # K 線資料起點；第一根就在這天的合約，上架日不明
STALE_WEEKS = 4


# ---------------------------------------------------------------- 矩陣

@dataclass
class Mat:
    p: cx.Panel
    reb: np.ndarray          # 每週再平衡的日索引（週日）
    high: np.ndarray
    low: np.ndarray
    qv: np.ndarray
    flow: dict               # quote_volume / trades / taker_buy_quote（日 x 幣）
    h_pos: np.ndarray        # 每天 1h 報酬的正平方和
    h_neg: np.ndarray
    h_n: np.ndarray
    top: np.ndarray          # 每天大戶持倉多空比（該日各小時平均）
    acct: np.ndarray
    pool_day: np.ndarray     # 日 x 幣：該日所屬月份的幣池
    in_pool: np.ndarray      # 週 x 幣：週一所在月份的幣池
    elig: np.ndarray         # 週 x 幣：引擎合格條件
    base: np.ndarray         # 週 x 幣：在池、有價有波動（L1 用，不要求 61 天）
    age: np.ndarray          # 週 x 幣：T 時上架天數（上架日不明為 NaN）
    rank: np.ndarray         # 週 x 幣：週一所在月份的 CMC 名次


def prepare(inp) -> Mat:
    data = inp.data
    funding = {s: inp.funding.get(s) for s in data}
    p = cx.build_panel(data, funding=funding, cache=False)
    days, syms = p.days, p.syms
    assert (np.diff(days.values).astype("timedelta64[D]").astype(int) == 1).all(), "日線索引要連續"

    def mat(frames: dict, col: str) -> np.ndarray:
        cols = {s: frames[s].set_index("time")[col] for s in syms if s in frames}
        return pd.DataFrame(cols, columns=syms).reindex(days).to_numpy(float)

    high, low, qv = (mat(data, c) for c in ("high", "low", "qv"))
    flow = {c: mat(inp.flow, c) for c in ("quote_volume", "trades", "taker_buy_quote")}
    n = len(syms)
    h_pos, h_neg, h_n, top, acct = (np.full((len(days), n), np.nan) for _ in range(5))
    for j, s in enumerate(syms):
        h = inp.hourly.get(s)
        if h is not None and len(h):
            h = h[~h.index.duplicated(keep="last")].sort_index()
            h = h.reindex(pd.date_range(h.index[0], h.index[-1], freq="h"))
            r = np.log(h / h.shift(1))
            g = pd.DataFrame({"pos": r.clip(lower=0) ** 2, "neg": r.clip(upper=0) ** 2, "n": r.notna().astype(float)})
            g = g.groupby(g.index.floor("D")).sum().reindex(days)
            h_pos[:, j], h_neg[:, j], h_n[:, j] = g["pos"], g["neg"], g["n"]
        m = inp.metrics.get(s)
        if m is not None and len(m):
            g = m.where(m > 0).groupby(m.index.floor("D")).mean().reindex(days)
            top[:, j], acct[:, j] = g["top_position_ratio"], g["account_ratio"]

    reb = cx.rebalance_days(days)
    reb = reb[days[reb] >= FIRST_BAR - pd.Timedelta(days=1)]
    months = (days + pd.Timedelta(days=1)).strftime("%Y-%m")
    day_month = days.strftime("%Y-%m")
    uniq = sorted(set(months) | set(day_month))
    table = {m: np.array([(s, m) in inp.pool for s in syms]) for m in uniq}
    pool_day = np.array([table[m] for m in day_month])
    in_pool = np.array([table[m] for m in months[reb]])

    ok_price = np.isfinite(p.close[reb]) & np.isfinite(p.vol[reb]) & (p.vol[reb] > 0)
    elig = in_pool & ok_price & (p.hist[reb] >= cx.MIN_HIST) & np.isfinite(p.beta[reb])
    base = in_pool & ok_price

    first = np.array([data[s]["time"].iloc[0] for s in syms])
    age = np.full((len(reb), n), np.nan)
    for j in range(n):
        if first[j] > FIRST_BAR:
            age[:, j] = (days[reb] + pd.Timedelta(days=1) - first[j]).days
    age[age < 0] = np.nan

    look = {(m, s): r for m, s, r in zip(inp.ranks["month"], inp.ranks["symbol"], inp.ranks["rank"])}
    rank = np.full((len(reb), n), np.nan)
    for k, m in enumerate(months[reb]):
        for j, s in enumerate(syms):
            rank[k, j] = next((look[(m, c)] for c in base_coin(s) if (m, c) in look), np.nan)
    return Mat(p, reb, high, low, qv, flow, h_pos, h_neg, h_n, top, acct, pool_day, in_pool, elig, base, age, rank)


def _win(x: np.ndarray, a: int, n: int) -> np.ndarray:
    """第 a 天（含）往前 n 天；資料不夠回傳全 NaN。"""
    if a - n + 1 < 0:
        return np.full((n, x.shape[1]), np.nan)
    return x[a - n + 1:a + 1]


def _weekly(m: Mat, fn) -> np.ndarray:
    return np.array([fn(k, a) for k, a in enumerate(m.reb)])


def _mean_min(x: np.ndarray, minn: int) -> np.ndarray:
    cnt = np.isfinite(x).sum(axis=0)
    return np.where(cnt >= minn, np.nansum(x, axis=0) / np.maximum(cnt, 1), np.nan)


# ---------------------------------------------------------------- X1～X6 分數（越大越想做多）

def supply_tables(supply: pd.DataFrame) -> dict:
    return {d: {s: (slug, q) for s, slug, q in zip(g["symbol"], g["slug"], g["supply"])}
            for d, g in supply.groupby("date")}


def x1_score(m: Mat, supply: pd.DataFrame, window: int = 90) -> np.ndarray:
    """-流通量成長。快照日 D = 週日 - 7 天；起點 = 至少 window 天前的週快照。"""
    tab = supply_tables(supply)
    lag = math.ceil(window / 7)
    jumpw = max(lag, 13)                      # 單週 >50% 的資料錯誤：90 天（至少涵蓋整個成長窗口）不給分
    week = pd.Timedelta(days=7)
    out = np.full((len(m.reb), len(m.p.syms)), np.nan)
    for k, a in enumerate(m.reb):
        d = m.p.days[a] - week
        snaps = [tab.get(d - week * i, {}) for i in range(jumpw + 1)]
        for j, s in enumerate(m.p.syms):
            coin = next((c for c in base_coin(s) if c in snaps[0]), None)
            if coin is None:
                continue
            slug = snaps[0][coin][0]
            vals = []
            for i in range(jumpw + 1):
                e = snaps[i].get(coin)
                vals.append(e[1] if e is not None and e[0] == slug and e[1] is not None and e[1] > 0 else np.nan)
            v = np.array(vals, float)
            if not np.isfinite(v[:lag + 1]).all():          # 成長窗口內每週都要是同一個 slug
                continue
            chg = v[:-1] / v[1:] - 1
            if (np.abs(chg[np.isfinite(chg)]) > 0.5).any():
                continue
            out[k, j] = -(v[0] / v[lag] - 1)
    return out


def x2_score(m: Mat, window: int = 7) -> np.ndarray:
    def f(k, a):
        pos, neg, n = (np.nansum(_win(x, a, window), axis=0) for x in (m.h_pos, m.h_neg, m.h_n))
        return np.where((n >= 0.8 * 24 * window) & (pos + neg > 0), -(pos - neg) / (pos + neg), np.nan)
    return _weekly(m, f)


def x3_score(m: Mat, window: int = 7) -> np.ndarray:
    size = m.flow["quote_volume"] / m.flow["trades"]
    size = np.where(np.isfinite(size) & (size > 0), size, np.nan)

    def f(k, a):
        if a - window - 59 < 0:
            return np.full(len(m.p.syms), np.nan)
        now = _mean_min(_win(size, a, window), math.ceil(0.7 * window))
        prior = _mean_min(_win(size, a - window, 60), 40)
        return np.log(now / prior)
    return _weekly(m, f)


def x4_score(m: Mat, window: int = 7) -> np.ndarray:
    q = m.flow["quote_volume"]
    ok = np.isfinite(q) & (q > 0) & np.isfinite(m.flow["taker_buy_quote"])
    q = np.where(ok, q, np.nan)
    net = np.where(ok, 2 * m.flow["taker_buy_quote"] - q, np.nan)

    def imb(a, n, minn):
        num, den = _win(net, a, n), _win(q, a, n)
        return np.where(np.isfinite(num).sum(axis=0) >= minn, np.nansum(num, axis=0) / np.nansum(den, axis=0), np.nan)

    def f(k, a):
        if a - window - 59 < 0:
            return np.full(len(m.p.syms), np.nan)
        return imb(a, window, math.ceil(0.7 * window)) - imb(a - window, 60, 40)
    return _weekly(m, f)


def x5_score(m: Mat, window: int = 30, delta: float = 0.7, theta: float = 0.1) -> np.ndarray:
    """-Cov(顯著權重, 報酬)。市場報酬 = 當天（所屬月份）幣池的等權平均日報酬。"""
    c = m.p.close
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1
    inpool = np.where(m.pool_day, ret, np.nan)
    mkt = np.nansum(inpool, axis=1) / np.isfinite(inpool).sum(axis=1)

    def f(k, a):
        r, rm = _win(ret, a, window), _win(mkt[:, None], a, window)
        sal = np.abs(r - rm) / (np.abs(r) + np.abs(rm) + theta)
        ok = np.isfinite(sal)
        order = np.argsort(np.where(ok, -sal, np.inf), axis=0, kind="stable")
        place = np.argsort(order, axis=0, kind="stable") + 1          # 最顯著 = 1
        w = np.where(ok, delta ** place.astype(float), 0.0)
        n = ok.sum(axis=0)
        w = w / (w.sum(axis=0) / np.maximum(n, 1))
        rr = np.where(ok, r, 0.0)
        cov = (w * rr).sum(axis=0) / n - rr.sum(axis=0) / n
        return np.where(n >= 0.8 * window, -cov, np.nan)
    return _weekly(m, f)


def x6_score(m: Mat, window: int = 7) -> np.ndarray:
    """大戶持倉多空比百分位 - 全體帳戶多空比百分位（各取 window 天平均；百分位在本週合格幣內）。"""
    need = math.ceil(0.7 * window)

    def f(k, a):
        t = _mean_min(_win(m.top, a, window), need)
        u = _mean_min(_win(m.acct, a, window), need)
        ok = m.elig[k] & np.isfinite(t) & np.isfinite(u)
        return cx.pct_rank(np.where(ok, t, np.nan)) - cx.pct_rank(np.where(ok, u, np.nan))
    return _weekly(m, f)


# ---------------------------------------------------------------- M1 CTREND

SMA_N = (3, 5, 10, 20, 50, 100, 200)


def indicators_one(d: pd.DataFrame) -> pd.DataFrame:
    """一個幣的 28 個指標（只用到當天為止）。價格類除以收盤、量類除以當天成交額。"""
    c, h, lo = d["close"], d["high"], d["low"]
    v = d["qv"].where(d["qv"] > 0)
    out = {}
    diff = c.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 * up / (up + dn)
    out["rsi"] = rsi
    ll, hh = lo.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - ll) / (hh - ll).where(hh > ll)
    out["stoch_k"] = k
    out["stoch_d"] = k.rolling(3).mean()
    rlo, rhi = rsi.rolling(14).min(), rsi.rolling(14).max()
    out["stoch_rsi"] = (rsi - rlo) / (rhi - rlo).where(rhi > rlo)
    tp = ((h + lo + c) / 3).to_numpy(float)
    cci = np.full(len(tp), np.nan)
    if len(tp) >= 20:
        w = np.lib.stride_tricks.sliding_window_view(tp, 20)
        mean = w.mean(axis=1)
        md = np.abs(w - mean[:, None]).mean(axis=1)
        cci[19:] = (tp[19:] - mean) / (0.015 * np.where(md > 0, md, np.nan))
    out["cci"] = pd.Series(cci, index=d.index)
    for n in SMA_N:
        out[f"sma{n}"] = c.rolling(n).mean() / c
    for name, x, scale in (("macd", c, c), ("vmacd", v, v)):
        line = x.ewm(span=12, adjust=False, min_periods=12).mean() - x.ewm(span=26, adjust=False, min_periods=26).mean()
        sig = line.ewm(span=9, adjust=False, min_periods=9).mean()
        out[name] = line / scale
        out[f"{name}_diff"] = (line - sig) / scale
    for n in SMA_N:
        out[f"vsma{n}"] = v.rolling(n).mean() / v
    mfm = ((c - lo) - (h - c)) / (h - lo).where(h > lo)
    vol = d["qv"]
    out["cmf"] = (mfm.fillna(0) * vol).rolling(20).sum() / vol.rolling(20).sum().where(lambda s: s > 0)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    out["boll_low"] = (mid - 2 * sd) / c
    out["boll_mid"] = mid / c
    out["boll_high"] = (mid + 2 * sd) / c
    out["boll_width"] = 4 * sd / mid
    return pd.DataFrame(out).replace([np.inf, -np.inf], np.nan)


def indicator_cube(m: Mat, data: dict) -> np.ndarray:
    """週 x 幣 x 28。"""
    cube = None
    days = m.p.days[m.reb]
    for j, s in enumerate(m.p.syms):
        d = data[s].set_index("time")[["high", "low", "close", "qv"]]
        ind = indicators_one(d).reindex(days)
        if cube is None:
            cube = np.full((len(m.reb), len(m.p.syms), ind.shape[1]), np.nan)
        cube[:, j, :] = ind.to_numpy(float)
    return cube


def xs_rank(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """一週的橫斷面名次，落在 [-0.5, 0.5]；缺值補中位數 0；不在 ok 的回傳 NaN。x: 幣 x 特徵。"""
    out = np.full(x.shape, np.nan)
    if ok.any():
        r = pd.DataFrame(x[ok]).rank()
        cnt = r.count()
        out[ok] = ((r - 0.5) / cnt - 0.5).fillna(0.0).to_numpy()
    return out


def next_week_returns(m: Mat) -> np.ndarray:
    """y[k] = 第 k 週持有期報酬（週日收盤到下週日收盤）；資料不到的週為 NaN。下架的幣停在最後價。"""
    c, cf = m.p.close, m.p.close_ff
    y = np.full((len(m.reb), len(m.p.syms)), np.nan)
    for k, a in enumerate(m.reb):
        if a + 7 < len(m.p.days):
            y[k] = cf[a + 7] / c[a] - 1
    return y


def enet_positive(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """elastic net（L1 比 0.5），懲罰強度用 AICc 選；回傳權重 > 0 的欄位索引。"""
    from sklearn.linear_model import enet_path

    sx = x.std(axis=0)
    keep = np.flatnonzero(sx > 1e-12)
    sy = y.std()
    if not len(keep) or sy <= 0:
        return np.array([], int)
    xs = (x[:, keep] - x[:, keep].mean(axis=0)) / sx[keep]
    ys = (y - y.mean()) / sy
    xs = np.asfortranarray(xs)
    n = len(ys)
    top = np.abs(xs.T @ ys).max() / (n * 0.5)          # 全部係數為 0 的最小懲罰（和 glmnet 一樣往下 60 格）
    alphas = top * np.logspace(0, -3, 60)
    _, coefs, _ = enet_path(xs, ys, l1_ratio=0.5, alphas=alphas, max_iter=100_000, tol=1e-5, precompute=True,
                            check_input=True)
    rss = ((ys[:, None] - xs @ coefs) ** 2).sum(axis=0)
    df = (coefs != 0).sum(axis=0) + 1
    aicc = n * np.log(rss / n) + 2 * df + 2 * df * (df + 1) / (n - df - 1)
    best = int(np.argmin(aicc))
    return keep[coefs[:, best] > 0]


def m1_score(m: Mat, cube: np.ndarray, window: int = 52, leak: int = 0) -> np.ndarray:
    """CTREND。leak 只給測試用：>0 會把還不知道結果的週拿去訓練。"""
    K, n, J = cube.shape
    y = next_week_returns(m)
    z = np.array([xs_rank(cube[k], m.elig[k]) for k in range(K)])
    a_c, b_c = np.full((K, J), np.nan), np.full((K, J), np.nan)
    for s in range(K):
        ok = m.elig[s] & np.isfinite(y[s])
        if ok.sum() < cx.MIN_ELIG:
            continue
        x, t = z[s][ok], y[s][ok]
        dx = x - x.mean(axis=0)
        var = (dx ** 2).sum(axis=0)
        b_c[s] = np.where(var > 0, dx.T @ (t - t.mean()) / np.where(var > 0, var, 1), 0.0)
        a_c[s] = t.mean() - b_c[s] * x.mean(axis=0)
    valid = np.isfinite(b_c).all(axis=1)
    fc = np.full((K, n, J), np.nan)
    have = np.zeros(K, bool)
    for k in range(window, K):
        sl = slice(k - window + leak, k + leak)
        if valid[sl].sum() == window:
            fc[k] = a_c[sl].mean(axis=0) + b_c[sl].mean(axis=0) * z[k]
            have[k] = True
    out = np.full((K, n), np.nan)
    for k in range(2 * window, K):
        weeks = range(k - window + leak, k + leak)
        if not have[k] or not all(s < K and have[s] and valid[s] for s in weeks):
            continue
        xs, ys = [], []
        for s in weeks:
            ok = m.elig[s] & np.isfinite(y[s])
            x, t = fc[s][ok], y[s][ok]
            xs.append(x - x.mean(axis=0))              # 週內去平均：只看橫斷面
            ys.append(t - t.mean())
        pick = enet_positive(np.vstack(xs), np.concatenate(ys))
        if len(pick):
            out[k] = fc[k][:, pick].mean(axis=1)
    return out


# ---------------------------------------------------------------- M2 全資料綜合分數

def m2_features(m: Mat, xs: list[np.ndarray]) -> np.ndarray:
    """週 x 幣 x 13：X1～X6、28/7 天報酬、30 天波動、7 天資金費率、上架天數、市值名次、成交額變化。"""
    c = m.p.close

    def ret(n):
        return _weekly(m, lambda k, a: c[a] / c[a - n] - 1 if a >= n else np.full(len(m.p.syms), np.nan))

    fund = _weekly(m, lambda k, a: np.nansum(_win(m.p.fund, a, 7), axis=0))

    def turnover(k, a):
        if a - 66 < 0:
            return np.full(len(m.p.syms), np.nan)
        return np.log(_mean_min(_win(m.qv, a, 7), 5) / _mean_min(_win(m.qv, a - 7, 60), 40))

    first = m.p.hist[m.reb].astype(float)                       # 上架天數（資料起點之前上架的被截短）
    feats = [*xs, ret(28), ret(7), m.p.vol[m.reb], fund, first, m.rank, _weekly(m, turnover)]
    cube = np.stack(feats, axis=2)
    cube = np.where(np.isfinite(cube), cube, np.nan)
    return np.array([xs_rank(cube[k], m.elig[k]) for k in range(len(m.reb))])


def m2_score(m: Mat, feats: np.ndarray, model: str = "ridge", alpha: float = 10.0, min_weeks: int = 104,
             every: int = 13, leak: int = 0) -> np.ndarray:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import Ridge

    K, n, _ = feats.shape
    y = next_week_returns(m)
    b = m.p.syms.index(HEDGE)
    target = np.full((K, n), np.nan)
    for s, a in enumerate(m.reb):
        adj = y[s] - m.p.beta[a] * y[s, b]
        ok = m.elig[s] & np.isfinite(adj)
        if ok.sum() >= cx.MIN_ELIG:
            target[s] = xs_rank(np.where(ok, adj, np.nan)[:, None], ok)[:, 0]
    out = np.full((K, n), np.nan)
    fitted, since = None, 0
    for k in range(K):
        weeks = [s for s in range(min(k + leak, K)) if np.isfinite(target[s]).any()]
        if len(weeks) < min_weeks:
            continue
        if fitted is None or since >= every:
            x = np.vstack([feats[s][np.isfinite(target[s])] for s in weeks])
            t = np.concatenate([target[s][np.isfinite(target[s])] for s in weeks])
            fitted = Ridge(alpha=alpha) if model == "ridge" else GradientBoostingRegressor(random_state=SEED)
            fitted.fit(x, t)
            since = 0
        since += 1
        ok = m.elig[k]
        if ok.any():
            out[k, ok] = fitted.predict(feats[k][ok])
    return out


# ---------------------------------------------------------------- L1 / L2 名單

def l1_members(m: Mat, lo: int = 30, hi: int = 180) -> np.ndarray:
    age = np.nan_to_num(m.age, nan=-1.0)
    mem = m.base & (age >= lo) & (age <= hi)
    mem[:, m.p.syms.index(HEDGE)] = False
    return mem


def l2_members(m: Mat, frac: float = 1 / 3) -> np.ndarray:
    """本週合格幣裡市值名次最後面的 frac。"""
    mem = np.zeros_like(m.elig)
    for k in range(len(m.reb)):
        cand = np.flatnonzero(m.elig[k] & np.isfinite(m.rank[k]))
        if len(cand) < cx.MIN_ELIG:
            continue
        order = cand[np.argsort(m.rank[k][cand], kind="stable")]
        mem[k, order[-int(len(order) * frac):]] = True
    mem[:, m.p.syms.index(HEDGE)] = False
    return mem


# ---------------------------------------------------------------- 選股器

NONE = (np.array([], int), np.array([], int))


def ls_picker(score: np.ndarray, elig: np.ndarray, q: float, rng=None, stale: int = 0):
    def pick(k, a):
        if k - stale < 0:
            return NONE
        return cx.select(score[k - stale], elig[k], q, rng)
    return pick


def short_picker(members: np.ndarray, pool: np.ndarray, tradable: np.ndarray, hedge: int, rng=None, stale: int = 0):
    """只做空名單；合格 >= 3 才做。rng：從幣池隨機抽同樣檔數；stale：用幾週前的名單。"""
    def pick(k, a):
        if k - stale < 0:
            return NONE
        names = np.flatnonzero(members[k - stale] & tradable[k])
        if len(names) < cx.MIN_SIDE or pool[k].sum() < cx.MIN_SIDE:
            return NONE
        if rng is not None:
            cand = np.flatnonzero(pool[k])
            cand = cand[cand != hedge]
            if len(cand) < len(names):
                return NONE
            names = np.sort(rng.permutation(cand)[:len(names)])
        return np.array([], int), names
    return pick


# ---------------------------------------------------------------- 模擬（一列 = 幣 x 週）

COLS = ("sym_i", "week", "day", "pnl", "fund", "fee", "slip", "side")


def simulate(p: cx.Panel, reb: np.ndarray, picker, start: str = "2020-01-01", slip_mult: float = 1.0, fee: float = FEE,
             hedge: str = HEDGE, slip_by_sym: np.ndarray | None = None, borrow: np.ndarray | None = None):
    """回傳 (各列, 組合日損益)。各列的損益單位是 R（1R = 帳戶 0.25%）；日損益是帳戶比例。
    slip_mult 只放大滑價（r_slip2 另外也一併算好）。
    非加密幣用：hedge 對沖標的、slip_by_sym 每標的每邊滑價 bp（取代成交額分級）、borrow 每標的每天多空都要付的持有成本（比例）。"""
    n, T = len(p.syms), len(p.days)
    b = p.syms.index(hedge)
    first = pd.Timestamp(start, tz="UTC")
    ks = [k for k, a in enumerate(reb) if p.days[a] >= first - pd.Timedelta(days=1)]
    slip_bps = np.vectorize(slippage_bps)
    qty = np.zeros(n)                     # 淨持有數量（含 BTC）
    prev_legs, prev_h = np.array([], int), np.array([])
    chunks: list[np.ndarray] = []

    def add(sym, week, day, side, pnl=0.0, fund=0.0, fee_=0.0, slip_=0.0):
        row = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float))
                                    for v in (sym, week, day, pnl, fund, fee_, slip_, side)))
        chunks.append(np.column_stack(row))

    prev_side = np.zeros(n)
    for i, k in enumerate(ks):
        a = reb[k]
        px = p.close_ff[a]
        old = np.nan_to_num(qty * px)
        pick = picker(k, a)
        beta = np.nan_to_num(p.beta[a], nan=1.0)
        w = np.zeros(n)
        if isinstance(pick, np.ndarray):                            # 直接給每個幣的名目（不含 BTC），對沖照樣由這裡算
            if pick[b] != 0:
                raise ValueError("權重不可以包含 BTC（BTC 只當對沖）")
            w = pick.copy()
            legs = np.flatnonzero(w)
            new = w.copy()
            new[b] = -float((w * beta).sum()) / (beta[b] if beta[b] else 1.0)
        else:
            longs, shorts = pick
            if len(longs) or len(shorts):
                new = cx.target_notional(longs, shorts, p.vol[a], p.beta[a], b, n)
                sel = np.concatenate([longs, shorts]).astype(int)
                legs = np.sort(sel[sel != b])
            else:
                new, legs = np.zeros(n), np.array([], int)
            if len(legs):
                w[longs] = RISK / (p.vol[a][longs] * math.sqrt(7))
                w[shorts] = -RISK / (p.vol[a][shorts] * math.sqrt(7))
        h = -w[legs] * beta[legs] / (beta[b] if beta[b] else 1.0)
        end = reb[ks[i + 1]] if i + 1 < len(ks) else T - 1
        holding = a + 1 <= end

        trade = np.abs(new - old)
        fee_c = trade * fee
        slip_c = trade * (slip_bps(p.adv[a]) if slip_by_sym is None else slip_by_sym) / 1e4 * slip_mult
        for s in np.flatnonzero(trade > 0):
            if s == b:
                continue
            if new[s] != 0 and holding:
                add(s, k, a + 1, np.sign(new[s]), fee_=-fee_c[s], slip_=-slip_c[s])
            else:
                add(s, k - 1, a, np.sign(old[s]), fee_=-fee_c[s], slip_=-slip_c[s])
        if trade[b] > 0:                                            # BTC 淨部位的成本攤回各部位
            if len(legs) and np.abs(h).sum() > 0 and holding:
                share = np.abs(h) / np.abs(h).sum()
                add(legs, k, a + 1, np.sign(w[legs]), fee_=-fee_c[b] * share, slip_=-slip_c[b] * share)
            elif len(prev_legs) and np.abs(prev_h).sum() > 0:
                share = np.abs(prev_h) / np.abs(prev_h).sum()
                add(prev_legs, k - 1, a, prev_side[prev_legs], fee_=-fee_c[b] * share, slip_=-slip_c[b] * share)
            else:
                raise AssertionError("BTC 有成交但沒有部位可分攤")

        with np.errstate(invalid="ignore", divide="ignore"):
            qty = np.where(new != 0, new / px, 0.0)
        prev_legs, prev_h, prev_side = legs, h, np.sign(w)
        if not holding or not len(legs):
            continue
        d = np.arange(a + 1, end + 1)
        c = p.close_ff[a:end + 1][:, legs]
        cb = p.close_ff[a:end + 1][:, b]
        q_leg = w[legs] / px[legs]
        q_hedge = h / px[b]
        pnl = q_leg * np.diff(c, axis=0) + q_hedge * np.diff(cb)[:, None]
        fund = -(q_leg * c[:-1] * p.fund[d][:, legs] + q_hedge * (cb[:-1] * p.fund[d, b])[:, None])
        if borrow is not None:
            share = np.abs(h) / max(np.abs(h).sum(), 1e-12)          # 對沖只付淨部位的成本，再攤回各部位
            fund = fund - (np.abs(q_leg) * c[:-1] * borrow[legs] + np.abs(q_hedge.sum()) * cb[:-1][:, None] * borrow[b] * share)
        sym = np.broadcast_to(legs, pnl.shape).ravel()
        day = np.repeat(d, len(legs))
        side = np.broadcast_to(np.sign(w[legs]), pnl.shape).ravel()
        add(sym, k, day, side, pnl=pnl.ravel(), fund=fund.ravel())

    empty = pd.DataFrame(columns=["symbol", "side", "time", "exit_t", "week", "r", "funding_r", "fee_r", "slip_r",
                                  "r_net", "r_slip2"])
    if not chunks:
        return empty, pd.DataFrame(columns=["gross", "net", "slip2"], dtype=float)
    f = pd.DataFrame(np.vstack(chunks), columns=list(COLS))
    f[["sym_i", "week", "day"]] = f[["sym_i", "week", "day"]].astype(int)
    f = f[p.days[f["day"]] >= first]
    f["net"] = f["pnl"] + f["fund"] + f["fee"] + f["slip"]
    f["slip2"] = f["net"] + f["slip"]
    day = f.groupby("day")[["pnl", "net", "slip2"]].sum().rename(columns={"pnl": "gross"})
    day = day.reindex(range(day.index.min(), T), fill_value=0.0)
    day.index = p.days[day.index]
    g = f.groupby(["sym_i", "week"], sort=True).agg(side=("side", "first"), pnl=("pnl", "sum"), fund=("fund", "sum"),
                                                    fee=("fee", "sum"), slip=("slip", "sum")).reset_index()
    out = pd.DataFrame({"symbol": np.array(p.syms)[g["sym_i"]], "side": g["side"].astype(int),
                        "time": p.days[reb[g["week"]] + 1 - (reb[g["week"]] + 1 >= T)],
                        "week": g["week"], "r": g["pnl"] / RISK, "funding_r": g["fund"] / RISK,
                        "fee_r": g["fee"] / RISK, "slip_r": g["slip"] / RISK})
    last = f.groupby(["sym_i", "week"], sort=True)["day"].max().to_numpy()
    out["exit_t"] = p.days[last] + pd.Timedelta(seconds=86_399)
    out["r_net"] = out["r"] + out["funding_r"] + out["fee_r"] + out["slip_r"]
    out["r_slip2"] = out["r_net"] + out["slip_r"]
    return out.sort_values(["time", "symbol"]).reset_index(drop=True), day


# ---------------------------------------------------------------- 設定

FAMILY = {"X1": 7, "X2": 10, "X3": 128, "X4": 128, "X5": 10, "X6": 128, "L1": 11, "L2": 12, "M1": 124, "M2": 124}
Q = 0.2
Q2 = 0.3
# 名稱 -> (主設定, [鄰近])；每一項 = (分數鍵, q)。L 組的分數鍵是名單。
CONFIGS = {
    "X1": (("x1_90", Q), [("x1_90", Q2), ("x1_30", Q), ("x1_180", Q)]),
    "X2": (("x2_7", Q), [("x2_7", Q2), ("x2_14", Q)]),
    "X3": (("x3_7", Q), [("x3_7", Q2), ("x3_14", Q)]),
    "X4": (("x4_7", Q), [("x4_7", Q2), ("x4_3", Q), ("x4_14", Q)]),
    "X5": (("x5", Q), [("x5", Q2), ("x5_60", Q), ("x5_d05", Q), ("x5_d09", Q)]),
    "X6": (("x6_7", Q), [("x6_7", Q2), ("x6_3", Q)]),
    "L1": (("l1_30_180", None), [("l1_30_120", None), ("l1_60_240", None)]),
    "L2": (("l2_third", None), [("l2_quarter", None), ("l2_half", None)]),
    "M1": (("m1_52", Q), [("m1_52", Q2), ("m1_78", Q)]),
    "M2": (("m2_a10", Q), [("m2_a10", Q2), ("m2_a1", Q), ("m2_a100", Q), ("m2_gbt", Q)]),
}
START = {"X6": "2022-01-01"}


def build_scores(inp, m: Mat | None = None, m1_window=(52, 78), m2_min: int = 104) -> dict[str, np.ndarray]:
    """所有分數與名單（週 x 幣）。"""
    m = m or prepare(inp)
    s = {f"x1_{w}": x1_score(m, inp.supply, w) for w in (30, 90, 180)}
    s |= {f"x2_{w}": x2_score(m, w) for w in (7, 14)}
    s |= {f"x3_{w}": x3_score(m, w) for w in (7, 14)}
    s |= {f"x4_{w}": x4_score(m, w) for w in (3, 7, 14)}
    s |= {"x5": x5_score(m), "x5_60": x5_score(m, 60), "x5_d05": x5_score(m, delta=0.5),
          "x5_d09": x5_score(m, delta=0.9)}
    s |= {f"x6_{w}": x6_score(m, w) for w in (3, 7)}
    s |= {"l1_30_180": l1_members(m), "l1_30_120": l1_members(m, 30, 120), "l1_60_240": l1_members(m, 60, 240),
          "l2_third": l2_members(m), "l2_quarter": l2_members(m, 1 / 4), "l2_half": l2_members(m, 1 / 2)}
    cube = indicator_cube(m, inp.data)
    s["m1_52"], s["m1_78"] = m1_score(m, cube, m1_window[0]), m1_score(m, cube, m1_window[1])
    feats = m2_features(m, [s[k] for k in ("x1_90", "x2_7", "x3_7", "x4_7", "x5", "x6_7")])
    for name, kw in (("m2_a10", {"alpha": 10}), ("m2_a1", {"alpha": 1}), ("m2_a100", {"alpha": 100}),
                     ("m2_gbt", {"model": "gbt"})):
        s[name] = m2_score(m, feats, min_weeks=m2_min, **kw)
    return s


def picker_for(m: Mat, s: dict, key: str, q, rng=None, stale: int = 0):
    b = m.p.syms.index(HEDGE)
    if key.startswith("l1"):
        return short_picker(s[key], m.base, m.base, b, rng, stale)
    if key.startswith("l2"):
        return short_picker(s[key], m.elig, m.base, b, rng, stale)
    return ls_picker(s[key], m.elig, q, rng, stale)


# ---------------------------------------------------------------- 彙整

def portfolio_stats(day: pd.Series) -> dict:
    eq = (1 + day).cumprod()
    peak = np.maximum(eq.cummax(), 1.0)
    return {"ann_return_pct": (eq.iloc[-1] ** (365 / len(day)) - 1) * 100,
            "sharpe": day.mean() / day.std() * math.sqrt(365) if day.std() > 0 else np.nan,
            "max_dd_pct": (eq / peak - 1).min() * 100}


def _mean(df: pd.DataFrame, col: str = "r_net") -> float:
    return float(df[col].mean()) if len(df) else float("nan")


def evaluate_config(name: str, m: Mat, s: dict) -> dict:
    (key, q), neigh = CONFIGS[name]
    start = START.get(name, "2020-01-01")
    rows, day = simulate(m.p, m.reb, picker_for(m, s, key, q), start=start)
    if not len(rows):
        return {"config": name, "rows": 0, "verdict": "沒有交易"}
    rand = [simulate(m.p, m.reb, picker_for(m, s, key, q, rng=np.random.default_rng(SEED + d)), start=start)[0]
            for d in range(5)]
    stale = simulate(m.p, m.reb, picker_for(m, s, key, q, stale=STALE_WEEKS), start=start)[0]
    nb = {f"{k}|q{qq}" if qq else k: simulate(m.p, m.reb, picker_for(m, s, k, qq), start=start)[0] for k, qq in neigh}
    res = evaluate(rows, random_baseline=rand + [stale], neighbors=list(nb.values()),
                   cfg=GateConfig(family_trials=FAMILY[name]))
    rows.to_csv(OUT / f"{name}_trades.csv.gz", index=False)
    text = report_md(res, name) + "\n鄰近：" + "、".join(f"{k} {_mean(v):+.4f}R（{len(v)} 列）" for k, v in nb.items()) \
        + "\n對照：隨機 " + "、".join(f"{_mean(c):+.4f}" for c in rand) + f"；過期 4 週 {_mean(stale):+.4f}\n" \
        + "維加斯相關性：沒有計算（未提供基準）。\n"
    (OUT / f"{name}_gate.md").write_text(text, encoding="utf-8")
    c = res["checks"]
    half = c["halves"]["value"]
    years = rows.groupby(rows["time"].dt.year)["r_net"].mean()
    active = rows[["r", "r_net"]]
    out = {"config": name, "period": f"{rows['time'].min():%Y-%m-%d}~{rows['exit_t'].max():%Y-%m-%d}",
           "weeks": rows["week"].nunique(), "rows": len(rows), "gross_r": active["r"].mean(),
           "net_r": _mean(rows), "r_slip2": _mean(rows, "r_slip2"), "funding_r": rows["funding_r"].mean(),
           "long_r": _mean(rows[rows["side"] > 0]), "short_r": _mean(rows[rows["side"] < 0]),
           "first_half_r": half[0], "second_half_r": half[1],
           **{f"r_{y}": years.get(y, np.nan) for y in range(2020, 2027)},
           "ctrl_random_r": float(np.mean([_mean(x) for x in rand])), "ctrl_random_max_r": max(_mean(x) for x in rand),
           "ctrl_stale_r": _mean(stale), **{f"neighbor{i + 1}": f"{k}:{_mean(v):+.4f}" for i, (k, v) in enumerate(nb.items())},
           "neighbor_mean_r": float(np.mean([_mean(v) for v in nb.values()])),
           "worst_t": min(c["cluster_t"]["per_clustering"].values()),
           "single_p": c["family_p"]["p"], "family_trials": FAMILY[name], "family_p": c["family_p"]["value"],
           **portfolio_stats(day["net"]), "failed": ",".join(res["failed"]), "skipped": ",".join(res["skipped"]),
           "verdict": "不完整（相關性未算）" if not res["failed"] else "不過"}
    return out


def sanity(m: Mat) -> dict:
    """完美預知分數要大賺、反向要大賠（檢查時間對齊與正負號）。"""
    y = next_week_returns(m)
    b = m.p.syms.index(HEDGE)
    oracle = y - m.p.beta[m.reb] * y[:, [b]]
    out = {}
    for name, sc in (("oracle", oracle), ("flipped", -oracle)):
        rows, day = simulate(m.p, m.reb, ls_picker(sc, m.elig, Q))
        out[name] = {"net_r": _mean(rows), **portfolio_stats(day["net"])}
    return out


def main() -> None:
    from research.papers_xsec_data import load_inputs

    OUT.mkdir(parents=True, exist_ok=True)
    inp = load_inputs()
    m = prepare(inp)
    print("sanity", sanity(m), flush=True)
    s = build_scores(inp, m)
    weeks = m.p.days[m.reb] + pd.Timedelta(days=1)
    for k, v in s.items():
        usable = (v if v.dtype == bool else (np.isfinite(v) & m.elig)).sum(axis=1)
        floor = cx.MIN_SIDE if k.startswith("l1") else cx.MIN_ELIG if v.dtype != bool else 1
        on = np.flatnonzero(usable >= floor)
        print(f"{k}: 有效週 {len(on)}" + (f"，{weeks[on[0]]:%Y-%m-%d} 起，中位數 {int(np.median(usable[on]))} 檔" if len(on) else ""))
    rows = []
    for name in CONFIGS:
        rows.append(evaluate_config(name, m, s))
        print(name, {k: rows[-1].get(k) for k in ("rows", "net_r", "family_p", "failed")}, flush=True)
    pd.DataFrame(rows).to_csv(SUMMARY, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
