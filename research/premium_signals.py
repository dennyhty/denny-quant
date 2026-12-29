"""跨交易所溢價與 BTC 鏈上指標的訊號（純函式，不連網）。2026-12-29，只做研究。

規則：reports/signals/prereg_premium_onchain_20261229.md。
時間對齊：小時資料標籤 h（開盤時間）在 h+1h 收盤；進場時間 t 只能用標籤 ≤ t−1h（onchain_signals.at_hour）。
Coin Metrics 日期 D 的值最早 D+2 00:00 UTC 才能用 → 進場時間 t 能用的最後一天 = floor_day(t) − 2 天。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.onchain_signals import HOUR, at_hour  # noqa: F401  (at_hour 給呼叫端用)

DAY = pd.Timedelta(days=1)
FFILL_HOURS = 3        # 某小時沒有成交：沿用前一根收盤，最多 3 小時
MIN_LIST_DAYS = 30     # 上市滿 30 天才開始算訊號


def hourly(df: pd.DataFrame, col: str = "close", ffill: int = FFILL_HOURS, listing_days: int = 0) -> pd.Series:
    """df 欄位 time（開盤時間）與 col → 完整小時序列（缺的小時沿用前值最多 ffill 小時）。
    listing_days>0：第一根 K 線之後的前 listing_days 天設為 NaN。"""
    t = pd.DatetimeIndex(pd.to_datetime(df["time"], utc=True))
    s = pd.Series(df[col].to_numpy(float), index=t)
    s = s[~s.index.duplicated()].sort_index()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")).ffill(limit=ffill)
    if listing_days:
        s[s.index < s.index.min() + pd.Timedelta(days=listing_days)] = np.nan
    return s


def daily_fx_hourly(fx: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """美元兌韓元：小時標籤 h（日期 d）用前一個已收盤日（d−1）的收盤匯率。fx 索引為日期 UTC 00:00。"""
    d = (index.floor("D") - DAY)
    return pd.Series(fx.reindex(d, method="ffill").to_numpy(float), index=index)


def cb_premium(cb_x: pd.Series, bn_x: pd.Series, cb_usdt: pd.Series) -> pd.Series:
    """CP_X ＝ Coinbase X-USD ÷（幣安 X-USDT × Coinbase USDT-USD）− 1。"""
    return cb_x / (bn_x * cb_usdt) - 1


def rel_premium(venue_x: pd.Series, bn_x: pd.Series, venue_btc: pd.Series, bn_btc: pd.Series) -> pd.Series:
    """相對溢價 ＝（該所 X ÷ 幣安 X）÷（該所 BTC ÷ 幣安 BTC）− 1。報價幣別（USDT 匯率、韓元匯率）自動消掉。"""
    return (venue_x / bn_x) / (venue_btc / bn_btc) - 1


def kimchi_btc(up_btc: pd.Series, bn_btc: pd.Series, usdkrw: pd.Series) -> pd.Series:
    """KP_BTC ＝ Upbit KRW-BTC ÷（幣安 BTC-USDT × 美元兌韓元）− 1。"""
    return up_btc / (bn_btc * usdkrw) - 1


def korea_share(up_turnover_krw: pd.Series, usdkrw: pd.Series, bn_quote: pd.Series, n: int = 24) -> pd.Series:
    """KV ＝ 近 n 小時 Upbit 成交金額（換成美元）÷ 近 n 小時幣安現貨成交金額。缺的小時算 0 成交。"""
    idx = bn_quote.index
    up = (up_turnover_krw.reindex(idx).fillna(0.0) / usdkrw.reindex(idx)).rolling(n, min_periods=n).sum()
    bn = bn_quote.rolling(n, min_periods=n).sum()
    return (up / bn.where(bn > 0))


def avg_n(x: pd.Series, n: int) -> pd.Series:
    """標籤 h 的近 n 小時平均（含 h；h 在 h+1h 收盤）。至少 75% 的小時有值。"""
    return x.rolling(n, min_periods=max(1, int(n * 0.75))).mean()


def z_prev(x: pd.Series, n: int = 720) -> pd.Series:
    """相對自己前 n 小時（不含當下）的 z 值。"""
    m = x.shift(1).rolling(n, min_periods=int(n * 0.8)).mean()
    sd = x.shift(1).rolling(n, min_periods=int(n * 0.8)).std()
    return (x - m) / sd.where(sd > 0)


def cross_up(x: pd.Series, thr: float) -> pd.Series:
    prev = x.shift(1)
    return (x >= thr) & (prev < thr)


def usable_day2(times) -> pd.DatetimeIndex:
    """Coin Metrics：日期 D 最早 D+2 00:00 才能用 → t 能用的最後一天 ＝ floor_day(t) − 2。"""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    return t.floor("D") - 2 * DAY


def lookup_cm(s: pd.Series, times) -> np.ndarray:
    return s.reindex(usable_day2(times)).to_numpy()


def rolling_pct_rank(x: pd.Series, window: int, min_periods: int) -> pd.Series:
    """今天的值在過去 window 天（含今天）裡的百分位（0~1）。"""
    return x.rolling(window, min_periods=min_periods).apply(lambda w: (w[:-1] < w[-1]).mean() + 0.5 * (w[:-1] == w[-1]).mean(),
                                                           raw=True)


def nfb(cm: pd.DataFrame, n: int) -> pd.Series:
    """BTC 交易所淨流入 NFB(n) ＝ 近 n 天（FlowInExNtv − FlowOutExNtv）總和 ÷ n 天前的 SplyExNtv。"""
    net = (cm["FlowInExNtv"] - cm["FlowOutExNtv"]).rolling(n, min_periods=n).sum()
    sup = cm["SplyExNtv"].shift(n)
    return net / sup.where(sup > 0)


def addr_ratio(cm: pd.DataFrame) -> pd.Series:
    """活躍地址 30 天平均 ÷ 365 天平均。"""
    a = cm["AdrActCnt"]
    return a.rolling(30, min_periods=30).mean() / a.rolling(365, min_periods=365).mean()
