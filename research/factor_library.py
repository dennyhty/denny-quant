"""因子庫：只用開高低收和成交額的因子（三個市場共用）＋加密幣專屬因子。

規格：docs/prereg/prereg_factor_factory_20270102.md。每個公式只用當天（含）以前的資料，輸出 日 x 標的。
數值越大不代表越該做多，方向由探索期決定。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Bars:
    """日 x 標的的寬表；索引是交易日。v 是成交額（沒有就 NaN），bench 是對沖標的的日報酬。"""

    o: pd.DataFrame
    h: pd.DataFrame
    l: pd.DataFrame  # noqa: E741
    c: pd.DataFrame
    v: pd.DataFrame
    bench: pd.Series
    member: pd.DataFrame | None = None      # 當天在池子裡的標的；橫向名次只在裡面排（不能用以後才進池的幣）


def roll(x, n: int, minp: float = 0.8):
    return x.rolling(n, min_periods=max(2, int(np.ceil(minp * n))))


def cs_in(b: Bars):
    """當天橫向名次（0~1）：拿當天池內標的當尺，池外的幣也給相對位置（之後進池才有歷史可算）。"""
    def cs(x: pd.DataFrame) -> pd.DataFrame:
        if b.member is None:
            return x.rank(axis=1, pct=True)
        a, ok = x.to_numpy(float), b.member.reindex_like(x).to_numpy(bool)
        out = np.full(a.shape, np.nan)
        for i in range(len(a)):
            ref = np.sort(a[i][ok[i] & np.isfinite(a[i])])
            if len(ref):
                use = np.isfinite(a[i])
                lo, hi = np.searchsorted(ref, a[i][use], "left"), np.searchsorted(ref, a[i][use], "right")
                out[i, use] = (lo + hi) / 2 / len(ref)
        return pd.DataFrame(out, x.index, x.columns)
    return cs


def corr(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    """逐標的滾動相關，兩邊都要有值；其中一邊幾乎不動時不給分。"""
    ok = x.notna() & y.notna()
    x, y = x.where(ok), y.where(ok)
    mx, my = roll(x, n).mean(), roll(y, n).mean()
    vx, vy = roll(x * x, n).mean() - mx * mx, roll(y * y, n).mean() - my * my
    vx, vy = (a.where(a > 1e-9 * (b * b + 1e-12)) for a, b in ((vx, mx), (vy, my)))
    return ((roll(x * y, n).mean() - mx * my) / np.sqrt(vx * vy)).clip(-1, 1)


def since_extreme(x: pd.DataFrame, n: int, high: bool) -> pd.DataFrame:
    """距離 n 天內最高（低）點過了幾天，除以 n。"""
    a = x.to_numpy(float)
    out = np.full(a.shape, np.nan)
    if len(a) >= n:
        w = np.lib.stride_tricks.sliding_window_view(a, n, axis=0)[:, :, ::-1]   # 最新的在前
        ok = np.isfinite(w).all(axis=2)
        k = np.where(np.isfinite(w), w, -np.inf).argmax(axis=2) if high else np.where(np.isfinite(w), w, np.inf).argmin(axis=2)
        out[n - 1:] = np.where(ok, k / n, np.nan)
    return pd.DataFrame(out, x.index, x.columns)


def price_factors(b: Bars) -> dict[str, tuple[str, pd.DataFrame]]:
    """名稱 -> (類別, 日 x 標的)。"""
    cs = cs_in(b)
    o, h, l, c, v = b.o, b.h, b.l, b.c, b.v.where(b.v > 0)  # noqa: E741
    pc = c.shift(1)
    r = c / pc - 1
    lr = np.log(c / pc)
    lc, lv = np.log(c), np.log(v)
    m = pd.DataFrame({s: b.bench for s in c.columns}).where(r.notna())
    rng = ((h - l) / c).where(h > l)
    vol = {n: roll(lr, n).std() for n in (5, 10, 20, 60, 120)}
    adv = {n: roll(v, n).mean() for n in (5, 20, 60, 120)}
    f: dict[str, tuple[str, pd.DataFrame]] = {}

    def add(cat, name, x):
        f[name] = (cat, x.replace([np.inf, -np.inf], np.nan))

    # 動能／反轉
    for n in (1, 3, 5, 10, 20, 40, 60, 120, 250):
        add("動能反轉", f"ret_{n}", c / c.shift(n) - 1)
    for n, s in ((60, 5), (120, 20), (250, 20)):
        add("動能反轉", f"ret_{n}_skip{s}", c.shift(s) / c.shift(n) - 1)
    for n in (20, 60, 120):
        add("動能反轉", f"ret_over_vol_{n}", roll(lr, n).sum() / roll(lr, n).std())
    beta60 = roll(r * m, 60).mean().sub(roll(r, 60).mean() * roll(m, 60).mean()) / roll(m, 60).var()
    res = r - beta60.shift(1) * m
    for n in (5, 20, 60, 120):
        add("動能反轉", f"resid_ret_{n}", roll(res, n).sum())
    add("動能反轉", "accel_20_60", c / c.shift(20) - c.shift(20) / c.shift(40))
    add("動能反轉", "up_share_20", roll((r > 0).where(r.notna()).astype(float), 20).mean())
    add("動能反轉", "up_share_60", roll((r > 0).where(r.notna()).astype(float), 60).mean())
    info = roll((r > 0).where(r.notna()).astype(float), 120).mean() - roll((r < 0).where(r.notna()).astype(float), 120).mean()
    add("動能反轉", "smooth_mom_120", np.sign(c / c.shift(120) - 1) * info)
    # 趨勢
    for n in (10, 20, 50, 100, 200):
        add("趨勢", f"ma_gap_{n}", c / roll(c, n).mean() - 1)
    for a, z in ((5, 20), (10, 50), (20, 100), (50, 200)):
        add("趨勢", f"ma_cross_{a}_{z}", roll(c, a).mean() / roll(c, z).mean() - 1)
    for n in (20, 60, 250):
        add("趨勢", f"from_high_{n}", c / roll(h, n).max() - 1)
        add("趨勢", f"from_low_{n}", c / roll(l, n).min() - 1)
    for n in (20, 60):
        add("趨勢", f"days_since_high_{n}", since_extreme(h, n, True))
        add("趨勢", f"days_since_low_{n}", since_extreme(l, n, False))
    t = pd.DataFrame(np.broadcast_to(np.arange(len(c), dtype=float)[:, None], c.shape), c.index, c.columns).where(c.notna())
    for n in (20, 60):
        add("趨勢", f"trend_fit_{n}", corr(lc, t, n))
    up, dn = r.clip(lower=0), -r.clip(upper=0)
    add("趨勢", "rsi_14", roll(up, 14).mean() / (roll(up, 14).mean() + roll(dn, 14).mean()))
    add("趨勢", "efficiency_20", (c - c.shift(20)).abs() / roll((c - pc).abs(), 20).sum())
    # 風險
    for n in (10, 20, 60, 120):
        add("風險", f"vol_{n}", vol[n])
    add("風險", "vol_change_10_60", vol[10] / vol[60])
    add("風險", "vol_change_20_120", vol[20] / vol[120])
    add("風險", "down_vol_60", np.sqrt(roll(dn ** 2, 60).mean()))
    add("風險", "down_share_60", roll(dn ** 2, 60).mean() / roll(r ** 2, 60).mean())
    add("風險", "beta_60", beta60)
    b120 = roll(r * m, 120).mean().sub(roll(r, 120).mean() * roll(m, 120).mean()) / roll(m, 120).var()
    add("風險", "beta_120", b120)
    add("風險", "beta_change", beta60 - b120)
    dm = m.clip(upper=0)
    add("風險", "down_beta_120", roll(r * dm, 120).mean().sub(roll(r, 120).mean() * roll(dm, 120).mean()) / roll(dm, 120).var())
    add("風險", "idio_vol_60", roll(res, 60).std())
    add("風險", "market_corr_60", corr(r, m, 60))
    add("風險", "max_day_20", roll(r, 20).max())
    add("風險", "min_day_20", roll(r, 20).min())
    add("風險", "max_day_60", roll(r, 60).max())
    for n in (20, 60, 120):
        add("風險", f"skew_{n}", roll(r, n).skew())
    add("風險", "kurt_60", roll(r, 60).kurt())
    add("風險", "drawdown_60", c / roll(c, 60).max() - 1)
    add("風險", "vol_of_vol_60", roll(vol[5], 60).std() / roll(vol[5], 60).mean())
    add("風險", "range_20", roll(rng, 20).mean())
    add("風險", "range_change_5_60", roll(rng, 5).mean() / roll(rng, 60).mean())
    add("風險", "range_over_vol_20", roll(rng, 20).mean() / vol[20])
    add("風險", "autocorr_60", corr(r, r.shift(1), 60))
    add("風險", "delay_60", corr(r, m.shift(1), 60))
    # 成交量
    add("成交量", "dollar_volume_20", adv[20])
    add("成交量", "volume_change_5_20", adv[5] / adv[20])
    add("成交量", "volume_change_5_60", adv[5] / adv[60])
    add("成交量", "volume_change_20_120", adv[20] / adv[120])
    add("成交量", "volume_vol_20", roll(v, 20).std() / adv[20])
    for n in (20, 60):
        ill = (r.abs() / v)
        add("成交量", f"illiquidity_{n}", roll(ill, n).mean())
        add("成交量", f"price_volume_corr_{n}", corr(r, lv.diff(), n))
        add("成交量", f"signed_volume_{n}", roll(np.sign(r) * v, n).sum() / roll(v, n).sum())
        add("成交量", f"vwap_gap_{n}", c / (roll(c * v, n).sum() / roll(v.where(c.notna()), n).sum()) - 1)
    add("成交量", "illiquidity_change", roll(r.abs() / v, 20).mean() / roll(r.abs() / v, 120).mean())
    share = v / adv[20]
    add("成交量", "volume_weighted_ret_20", roll(r * share, 20).sum() - roll(r, 20).sum())
    add("成交量", "abs_ret_volume_corr_60", corr(r.abs(), lv, 60))
    add("成交量", "volume_trend_60", corr(lv, t.where(v.notna()), 60))
    # K 線形狀
    clv = ((2 * c - h - l) / (h - l)).where(h > l)
    body = ((c - o) / (h - l)).where(h > l)
    add("K線", "close_location_1", clv)
    add("K線", "close_location_5", roll(clv, 5).mean())
    add("K線", "close_location_20", roll(clv, 20).mean())
    add("K線", "body_20", roll(body, 20).mean())
    top, bot = np.maximum(o, c), np.minimum(o, c)
    add("K線", "upper_shadow_20", roll(((h - top) / (h - l)).where(h > l), 20).mean())
    add("K線", "lower_shadow_20", roll(((bot - l) / (h - l)).where(h > l), 20).mean())
    gap = (o / pc - 1)
    gap = gap.where(gap.abs() > 1e-5)        # 24 小時連續交易沒有缺口
    add("K線", "overnight_20", roll(gap, 20, 0.6).sum())
    add("K線", "overnight_60", roll(gap, 60, 0.6).sum())
    add("K線", "intraday_20", roll(c / o - 1, 20).sum())
    add("K線", "intraday_60", roll(c / o - 1, 60).sum())
    add("K線", "overnight_minus_intraday_60", roll(gap, 60, 0.6).sum() - roll(c / o - 1, 60).sum())
    # 公開的 WorldQuant 101 條裡，用日線算得出來的（vwap 用 (高+低+收)/3 代替；第 15 條相關用 5 天，原版 3 天常算不出來）
    vw = (h + l + c) / 3
    add("WQ101", "wq_2", -corr(cs(lv.diff(2)), cs((c - o) / o), 6))
    add("WQ101", "wq_3", -corr(cs(o), cs(v), 10))
    add("WQ101", "wq_4", -roll(cs(l), 9).rank())
    add("WQ101", "wq_6", -corr(o, v, 10))
    add("WQ101", "wq_12", -np.sign(v.diff()) * r)
    add("WQ101", "wq_13", -cs(roll(cs(c), 5).cov(cs(v))))
    add("WQ101", "wq_15", -roll(cs(corr(cs(h), cs(v), 5)), 3).sum())
    add("WQ101", "wq_33", cs(o / c - 1))
    add("WQ101", "wq_41", np.sqrt(h * l) / vw - 1)
    add("WQ101", "wq_44", -corr(h, cs(v), 5))
    add("WQ101", "wq_53", -(((c - l) - (h - c)) / (c - l)).where(c > l).diff(9))
    lo12, hi12 = roll(l, 12).min(), roll(h, 12).max()
    add("WQ101", "wq_55", -corr(cs((c - lo12) / (hi12 - lo12)), cs(v), 6))
    return f


def crypto_factors(m, supply: pd.DataFrame, oi: np.ndarray) -> dict[str, tuple[str, np.ndarray]]:
    """加密幣專屬（週 x 幣），沿用已測過的算法與時間對齊。m 是 papers_xsec.Mat。"""
    import research.multifactor as mf
    import research.papers_xsec as px

    f: dict[str, tuple[str, np.ndarray]] = {}
    for n in (1, 7, 30, 90):
        f[f"funding_{n}"] = ("資金費率", mf.funding_sum(m, n))
    f["funding_change_7_30"] = ("資金費率", f["funding_7"][1] / 7 - f["funding_30"][1] / 30)
    f["funding_vol_30"] = ("資金費率", px._weekly(m, lambda k, a: np.where(m.p.hist[a] >= 30, np.nanstd(px._win(m.p.fund, a, 30), axis=0), np.nan)))
    for n in (30, 90, 180):
        f[f"supply_growth_{n}"] = ("供給", -px.x1_score(m, supply, n))
    f["size_rank"] = ("規模", -m.rank)
    f["age"] = ("規模", m.age)
    for n in (7, 28):
        f[f"oi_growth_{n}"] = ("擁擠度", mf.oi_growth(m, oi, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        f["oi_over_volume"] = ("擁擠度", px._weekly(m, lambda k, a: px._mean_min(px._win(oi, a, 7), 5) * m.p.close[a] / m.p.adv[a]))
    for n in (7, 30):
        f[f"top_minus_retail_{n}"] = ("擁擠度", px.x6_score(m, n))
    need = lambda x, n: px._weekly(m, lambda k, a: px._mean_min(px._win(x, a, n), int(np.ceil(0.7 * n))))  # noqa: E731
    f["retail_ratio_7"] = ("擁擠度", need(m.acct, 7))
    f["retail_ratio_change"] = ("擁擠度", need(m.acct, 7) / need(m.acct, 30))
    f["top_ratio_7"] = ("擁擠度", need(m.top, 7))
    for n in (7, 30):
        f[f"trade_size_change_{n}"] = ("訂單流", px.x3_score(m, n))
        f[f"taker_change_{n}"] = ("訂單流", px.x4_score(m, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        buy = np.where(m.flow["quote_volume"] > 0, m.flow["taker_buy_quote"] / m.flow["quote_volume"], np.nan)
    f["taker_share_7"] = ("訂單流", need(buy, 7))
    f["taker_share_30"] = ("訂單流", need(buy, 30))
    f["good_bad_vol_7"] = ("日內", px.x2_score(m, 7))
    f["good_bad_vol_30"] = ("日內", px.x2_score(m, 30))
    f["salience_30"] = ("日內", px.x5_score(m))
    return f
