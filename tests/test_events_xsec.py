import pandas as pd
import pytest

from research.events_xsec import FEE, HOUR, MIN, _split_coins, trade

F0 = pd.DataFrame({"time": [], "rate": []})


def bars(px, hi=None, lo=None, step=HOUR):
    return pd.DataFrame({"time": [k * step for k in range(len(px))], "open": px, "high": hi or px, "low": lo or px,
                         "close": px, "volume": [1.0] * len(px)})


def test_short_costs_and_funding():
    d = bars([100.0] * 3 + [80.0] * 400)
    f = pd.DataFrame({"time": [HOUR, 50 * HOUR], "rate": [-0.5, -0.01]})  # 進場當下那筆不算；做空付負費率
    x = trade(d, f, 0, 48 * HOUR, -1, 0.30, 0.005, 0.0025, 0.01, HOUR)
    assert x["entry_px"] == 100.0
    assert x["gross_r"] == pytest.approx(0.2 / 0.30)
    assert x["fund_r"] == pytest.approx(-0.5 / 0.30)
    assert x["r"] == pytest.approx((0.2 - 0.5 - FEE - 0.005 - 0.0025 * 0.8) / 0.30)


def test_long_stop_gap_uses_open_and_stop_slip():
    d = bars([100.0] * 5 + [70.0] * 400, lo=[100.0] * 5 + [70.0] * 400)
    x = trade(d, F0, 0, 100 * HOUR, +1, 0.20, 0.0, 0.0, 0.01, HOUR)
    assert x["stopped"] and x["gross_r"] == pytest.approx(-0.3 / 0.20)  # 跳空到 70，不是 80
    assert x["r"] == pytest.approx((-0.3 - FEE - 0.01 * 0.7) / 0.20)


def test_censored_and_delisted():
    d = bars([100.0] * 100)
    assert trade(d, F0, 0, 500 * HOUR, -1, 0.3, 0, 0, 0, HOUR, alive_after=50 * HOUR) is None  # 合約還在、資料沒走完：不算
    x = trade(d, F0, 0, 500 * HOUR, -1, 0.3, 0, 0, 0, HOUR, alive_after=10_000 * HOUR)  # 合約先關閉：最後 60 分鐘前平倉
    assert x["exit"] == 99 * HOUR  # 最後一根 K 結束在第 100 小時，往前 60 分鐘
    assert trade(bars([100.0] * 2), F0, 0, 500 * HOUR, -1, 0.3, 0, 0, 0, HOUR, alive_after=10_000 * HOUR) is None  # 剩不到 2 小時


def test_entry_must_be_near_target():
    assert trade(bars([100.0] * 10), F0, 30 * HOUR, HOUR, -1, 0.3, 0, 0, 0, HOUR) is None


def test_split_coins():
    assert _split_coins("BANK, INIT, MITO, ONE, THE & ZIL") == ["BANK", "INIT", "MITO", "ONE", "THE", "ZIL"]
    assert _split_coins("BICO & CVC") == ["BICO", "CVC"]
