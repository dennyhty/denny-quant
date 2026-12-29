"""research/premium_signals.py 與 premium_data 解析函式的驗收測試（合成資料）。"""
import numpy as np
import pandas as pd
import pytest

from research import premium_data as pdata
from research import premium_signals as ps


def idx(n, start="2024-01-01"):
    return pd.date_range(start, periods=n, freq="h", tz="UTC")


def test_coinbase_rows_new_to_old_are_sorted_ascending():
    rows = [[1704070800, 1, 3, 2, 2.5, 10], [1704067200, 1, 2, 1.5, 1.8, 5]]   # 新到舊
    d = pdata.parse_cb(rows)
    assert d["time"].is_monotonic_increasing
    assert d["time"].iloc[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert d["close"].tolist() == [1.8, 2.5]               # 收盤是第 5 欄，不是第 4 欄（開盤）


def test_upbit_uses_utc_column_not_kst():
    rows = [{"candle_date_time_utc": "2024-01-01T01:00:00", "candle_date_time_kst": "2024-01-01T10:00:00",
             "trade_price": 2.0, "candle_acc_trade_price": 20.0},
            {"candle_date_time_utc": "2024-01-01T00:00:00", "candle_date_time_kst": "2024-01-01T09:00:00",
             "trade_price": 1.0, "candle_acc_trade_price": 10.0}]
    d = pdata.parse_up(rows)
    assert d["time"].iloc[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert d["close"].tolist() == [1.0, 2.0]


def test_relative_kimchi_premium_invariant_to_krw_scaling():
    i = idx(50)
    rng = np.random.default_rng(1)
    up_x, up_btc = pd.Series(rng.uniform(1, 2, 50), index=i), pd.Series(rng.uniform(100, 200, 50), index=i)
    bn_x, bn_btc = pd.Series(rng.uniform(1, 2, 50), index=i), pd.Series(rng.uniform(100, 200, 50), index=i)
    a = ps.rel_premium(up_x, bn_x, up_btc, bn_btc)
    b = ps.rel_premium(up_x * 1.1, bn_x, up_btc * 1.1, bn_btc)      # 韓元匯率整體乘 1.1
    assert np.allclose(a, b)
    # 絕對泡菜溢價則會變：(1+kp)*1.1 − 1
    fx = pd.Series(1300.0, index=i)
    kp = ps.kimchi_btc(up_btc, bn_btc, fx)
    kp2 = ps.kimchi_btc(up_btc * 1.1, bn_btc, fx)
    assert np.allclose(1 + kp2, (1 + kp) * 1.1)


def test_hourly_ffill_limited_to_three_hours():
    t = [pd.Timestamp("2024-01-01 00:00", tz="UTC"), pd.Timestamp("2024-01-01 08:00", tz="UTC")]
    s = ps.hourly(pd.DataFrame({"time": t, "close": [1.0, 2.0]}))
    assert s.iloc[1:4].tolist() == [1.0, 1.0, 1.0]           # 補 3 小時
    assert s.iloc[4:8].isna().all()                          # 超過 3 小時視為沒資料
    assert s.iloc[8] == 2.0


def test_listing_days_masks_first_30_days():
    t = pd.date_range("2024-01-01", periods=24 * 40, freq="h", tz="UTC")
    s = ps.hourly(pd.DataFrame({"time": t, "close": 1.0}), listing_days=30)
    assert s.iloc[: 24 * 30].isna().all() and s.iloc[24 * 30:].notna().all()


def test_usable_day_for_coinmetrics_is_two_days_back():
    t = pd.Timestamp("2024-03-05 12:00", tz="UTC")
    assert ps.usable_day2([t])[0] == pd.Timestamp("2024-03-03", tz="UTC")
    s = pd.Series(np.arange(10.0), index=pd.date_range("2024-03-01", periods=10, freq="D", tz="UTC"))
    assert ps.lookup_cm(s, [t])[0] == 2.0                    # 3/3 的值
    s2 = s.copy()
    s2.iloc[3:] = 999                                        # 改 3/4 以後
    assert ps.lookup_cm(s2, [t])[0] == 2.0


def test_cross_up_only_on_first_hour():
    x = pd.Series([0.0, 0.02, 0.04, 0.05, 0.01, 0.035], index=idx(6))
    assert ps.cross_up(x, 0.03).tolist() == [False, False, True, False, False, True]


def test_z_prev_does_not_include_current_value():
    x = pd.Series(np.r_[np.zeros(800) + np.random.default_rng(0).normal(0, 1, 800), 50.0], index=idx(801))
    z = ps.z_prev(x)
    assert z.iloc[-1] > 20                                   # 極端值 vs 之前的分布，沒被自己稀釋


def test_korea_share_units():
    i = idx(30)
    up = pd.Series(1300.0 * 10, index=i)                     # 每小時 13,000 韓元
    fx = pd.Series(1300.0, index=i)
    bn = pd.Series(100.0, index=i)                           # 每小時 100 美元
    kv = ps.korea_share(up, fx, bn)
    assert kv.iloc[-1] == pytest.approx(0.1)                 # 10 美元 ÷ 100 美元


def test_nfb_and_addr_ratio():
    d = pd.date_range("2023-01-01", periods=400, freq="D", tz="UTC")
    cm = pd.DataFrame({"FlowInExNtv": 3.0, "FlowOutExNtv": 1.0, "SplyExNtv": 100.0, "AdrActCnt": 10.0}, index=d)
    assert ps.nfb(cm, 7).iloc[-1] == pytest.approx(14 / 100)
    assert ps.addr_ratio(cm).iloc[-1] == pytest.approx(1.0)
