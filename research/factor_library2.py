"""第二批因子（只做加密幣）：小時 K 線、主動買賣、成交筆數、結算費率、未平倉。

規格：docs/prereg/prereg_factor_factory_20270102.md「補充登記」。輸出 日 x 幣，只用當天（含）以前的資料。
TAINTED：看到第一批確認期結果後才加的同類變體，確認期不算證據。NO_OTHER：沒用過的幣沒有這種資料，第三關無法驗。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.factor_library import Bars, corr, cs, roll

TAINTED = ("taker_share_", "taker_minus_", "taker_z", "taker_up_days", "taker_down_days", "absorb_")
NO_OTHER = ("oi_", "price_oi_")
MIN_HOURS = 20


def daily_from_hours(h: pd.DataFrame) -> pd.DataFrame:
    """一個幣的小時 K（time, open, high, low, close, volume）濃縮成每天一列。少於 20 根的日子不用。"""
    h = h.drop_duplicates("time").set_index("time").sort_index()
    c, v = h["close"], h["volume"] * h["close"]
    r = np.log(c / c.shift(1)).where(h.index.to_series().diff() == pd.Timedelta(hours=1))
    hr = h.index.hour
    d = pd.DataFrame({"n": 1.0, "v": v, "rv": r ** 2, "r3": r ** 3, "ac": r * r.shift(1), "sv": np.sign(r) * v, "v2": v ** 2,
                      "asia": r.where(hr < 8, 0), "eu": r.where((hr >= 8) & (hr < 16), 0), "us": r.where(hr >= 16, 0),
                      "v_asia": v.where(hr < 8, 0), "v_us": v.where(hr >= 16, 0), "last4": r.where(hr >= 20, 0)}, h.index)
    day = h.index.floor("D")
    g = d.groupby(day).sum()
    x = r.groupby(day)
    g["max_h"], g["min_h"], g["max_abs"] = x.max(), x.min(), r.abs().groupby(day).max()
    g["vwap"] = (v.groupby(day).sum() / h["volume"].groupby(day).sum().replace(0, np.nan))
    return g.where(g["n"] >= MIN_HOURS)


def _one(path: str) -> pd.DataFrame:
    h = pd.read_csv(path, usecols=["time", "open", "high", "low", "close", "volume"])
    h["time"] = pd.to_datetime(h["time"], unit="ms", utc=True)
    return daily_from_hours(h)


def load_hours(paths: dict[str, str], days: pd.DatetimeIndex, syms: list[str]) -> dict[str, pd.DataFrame]:
    """欄位 -> 日 x 幣。paths：幣 -> 小時檔。"""
    with ProcessPoolExecutor(4) as ex:
        got = dict(zip(paths, ex.map(_one, paths.values(), chunksize=8)))
    cols = next(iter(got.values())).columns
    return {k: pd.DataFrame({s: got[s][k] for s in syms if s in got}, columns=syms).reindex(days).astype(float) for k in cols}


def factors(b: Bars, hours: dict[str, pd.DataFrame], flow: dict[str, pd.DataFrame], fund: pd.DataFrame,
            oi: pd.DataFrame | None, size_rank: pd.DataFrame) -> dict[str, tuple[str, pd.DataFrame]]:
    c = b.c
    r = c / c.shift(1) - 1
    lr = np.log(c / c.shift(1))
    vol30 = roll(lr, 30).std()
    f: dict[str, tuple[str, pd.DataFrame]] = {}

    def add(cat, name, x):
        f[name] = (cat, x.replace([np.inf, -np.inf], np.nan))

    # 主動買賣
    qv = flow["quote_volume"].where(flow["quote_volume"] > 0)
    buy = (flow["taker_buy_quote"] / qv).where(lambda z: (z > 0) & (z < 1))
    net = (2 * buy - 1) * qv
    for n in (3, 14, 60, 90):
        add("主動買賣", f"taker_share_{n}", roll(buy, n).mean())
    add("主動買賣", "taker_z_7_90", (roll(buy, 7).mean() - roll(buy, 90).mean()) / roll(buy, 90).std())
    add("主動買賣", "taker_minus_ret_30", cs(roll(buy, 30).mean()) - cs(c / c.shift(30) - 1))
    add("主動買賣", "taker_up_days_30", buy.where(r > 0).rolling(30, min_periods=8).mean())
    add("主動買賣", "taker_down_days_30", buy.where(r < 0).rolling(30, min_periods=8).mean())
    add("主動買賣", "taker_vol_30", roll(buy, 30).std())
    add("主動買賣", "taker_autocorr_30", corr(buy, buy.shift(1), 30))
    add("主動買賣", "taker_price_corr_30", corr(r, buy, 30))
    flow_n = net / roll(qv, 30).mean()
    imp = (roll(r * flow_n, 30).mean() - roll(r, 30).mean() * roll(flow_n, 30).mean()) / roll(flow_n, 30).var()
    add("主動買賣", "price_impact_30", imp)
    add("主動買賣", "absorb_30", roll(flow_n, 30).sum() - roll(r, 30).sum() / vol30)
    add("主動買賣", "taker_lead_30", corr(r, buy.shift(1), 30))
    # 成交筆數
    tr = flow["trades"].where(flow["trades"] > 0)
    size = qv / tr
    add("成交筆數", "trades_growth_7_60", roll(tr, 7).mean() / roll(tr, 60).mean())
    add("成交筆數", "trades_growth_30_90", roll(tr, 30).mean() / roll(tr, 90).mean())
    add("成交筆數", "trade_size_level_30", roll(size, 30).mean())
    add("成交筆數", "trade_size_vol_30", roll(size, 30).std() / roll(size, 30).mean())
    add("成交筆數", "trade_size_price_corr_30", corr(r, np.log(size).diff(), 30))
    add("成交筆數", "trades_price_corr_30", corr(r, np.log(tr).diff(), 30))
    # 資金費率
    f7, f30 = roll(fund, 7).sum(), roll(fund, 30).sum()
    add("資金費率", "funding_z_90", (roll(fund, 7).mean() - roll(fund, 90).mean()) / roll(fund, 90).std())
    add("資金費率", "funding_negative_share_30", roll((fund < 0).where(fund.notna()).astype(float), 30).mean())
    add("資金費率", "funding_over_vol_30", f30 / vol30)
    add("資金費率", "funding_plus_ret_30", cs(f30) + cs(c / c.shift(30) - 1))
    add("資金費率", "funding_minus_ret_7", cs(f7) - cs(c / c.shift(7) - 1))
    add("資金費率", "funding_ret_corr_60", corr(r, fund, 60))
    # 時段
    for s in ("asia", "eu", "us"):
        for n in (7, 30):
            add("時段", f"ret_{s}_{n}", roll(hours[s], n).sum())
    add("時段", "ret_us_minus_asia_30", roll(hours["us"] - hours["asia"], 30).sum())
    add("時段", "volume_asia_share_30", roll(hours["v_asia"], 30).sum() / roll(hours["v"], 30).sum())
    add("時段", "volume_us_share_30", roll(hours["v_us"], 30).sum() / roll(hours["v"], 30).sum())
    add("時段", "last4h_ret_7", roll(hours["last4"], 7).sum())
    add("時段", "last4h_ret_30", roll(hours["last4"], 30).sum())
    wk = np.broadcast_to((c.index.dayofweek >= 5)[:, None], c.shape)
    add("時段", "weekend_ret_60", lr.where(wk).rolling(60, min_periods=12).sum())
    add("時段", "weekend_minus_weekday_60", lr.where(wk).rolling(60, min_periods=12).mean() - lr.where(~wk).rolling(60, min_periods=30).mean())
    # 小時內部結構
    rv = hours["rv"]
    add("小時", "rv_7", roll(rv, 7).sum())
    add("小時", "rv_30", roll(rv, 30).sum())
    add("小時", "rv_change_7_30", roll(rv, 7).mean() / roll(rv, 30).mean())
    add("小時", "trendiness_30", roll(lr ** 2, 30).sum() / roll(rv, 30).sum())
    add("小時", "hour_autocorr_30", roll(hours["ac"], 30).sum() / roll(rv, 30).sum())
    add("小時", "hour_skew_30", roll(hours["r3"], 30).sum() / roll(rv, 30).sum() ** 1.5)
    add("小時", "jump_share_30", roll(hours["max_abs"] ** 2, 30).sum() / roll(rv, 30).sum())
    add("小時", "max_hour_30", roll(hours["max_h"], 30).max())
    add("小時", "min_hour_30", roll(hours["min_h"], 30).min())
    for n in (7, 30):
        add("小時", f"hour_signed_volume_{n}", roll(hours["sv"], n).sum() / roll(hours["v"], n).sum())
    add("小時", "volume_burst_30", roll(hours["v2"] / hours["v"] ** 2, 30).mean())
    add("小時", "close_vs_vwap_1", c / hours["vwap"] - 1)
    add("小時", "close_vs_vwap_7", roll(c / hours["vwap"] - 1, 7).mean())
    # 換手（成交額名次 - 市值名次）
    rk = -size_rank
    add("換手", "turnover_rank_30", cs(roll(qv, 30).mean()) - cs(rk))
    add("換手", "turnover_change_7_90", roll(qv, 7).mean() / roll(qv, 90).mean())
    add("換手", "hype_30", cs(roll(qv, 30).mean() / roll(qv, 90).mean()) + cs(c / c.shift(30) - 1))
    # 未平倉
    if oi is not None:
        g7 = roll(oi, 7).mean() / roll(oi, 7).mean().shift(7) - 1
        add("未平倉", "price_oi_7", np.sign(c / c.shift(7) - 1) * g7)
        add("未平倉", "price_oi_corr_30", corr(r, oi.pct_change(fill_method=None), 30))
        add("未平倉", "oi_vol_30", roll(oi.pct_change(fill_method=None), 30).std())
        add("未平倉", "oi_minus_ret_28", cs(oi / oi.shift(28)) - cs(c / c.shift(28)))
        add("未平倉", "oi_trend_60", roll(oi, 7).mean() / roll(oi, 60).mean())
    return f
