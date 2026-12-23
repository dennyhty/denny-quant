import pandas as pd
import pytest

from research.delist_short import FEE, MIN, SLIP_IN, SLIP_OUT, SLIP_STOP, STOP, short_1m

F0 = pd.DataFrame({"time": [], "rate": []})


def bars(px, high=None):
    return pd.DataFrame({"time": [k * MIN for k in range(len(px))], "open": px, "high": high or px, "low": px, "close": px})


def test_entry_is_after_delay_and_costs_and_funding():
    d = bars([100.0] * 5 + [80.0] * 5 + [60.0] * 2000)
    f = pd.DataFrame({"time": [5 * MIN, 100 * MIN], "rate": [-0.5, -0.01]})  # 第一筆在進場當下，不算
    x = short_1m(d, f, 0, 5, 1440)
    assert x["gross_r"] == pytest.approx(0.25 / STOP)
    assert x["r"] == pytest.approx((0.25 - 0.01 - FEE - SLIP_IN[5] - SLIP_OUT * 0.75) / STOP)


def test_stop_gap_uses_open():
    px = [100.0] * 50 + [150.0] * 2000
    x = short_1m(bars(px), F0, 0, 1, 1440)
    assert x["stopped"] and x["r"] == pytest.approx((-0.5 - FEE - SLIP_IN[1] - SLIP_STOP * 1.5) / STOP)


def test_close_by_and_not_trading():
    d = bars([100.0] * 200 + [50.0] * 2000)
    assert short_1m(d, F0, 0, 1, 1440, close_by=100 * MIN) is None
    assert short_1m(d, F0, 0, 1, 1440, close_by=150 * MIN)["gross_r"] == 0
    assert short_1m(d, F0, 3000 * MIN, 1, 1440) is None
