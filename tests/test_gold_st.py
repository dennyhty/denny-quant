"""黃金短線回測的成本、資金費、時間換算（research/gold_st.py）。"""

import numpy as np
import pandas as pd
import pytest

from research import gold_st as g


def _sample(fund_bp: float = 2.0) -> g.Sample:
    idx = pd.date_range("2026-03-02", "2026-03-07", freq="1h", tz="UTC")
    h = pd.DataFrame({"o": 100.0, "h": 100.0, "l": 100.0, "c": 100.0}, index=idx)
    stamps = pd.date_range("2026-03-02", "2026-03-07", freq="4h", tz="UTC")
    return g.Sample("x", h, pd.DatetimeIndex([], tz="UTC"), pd.Series(fund_bp, index=stamps), fund_bp)


def _one(side, t0, t1, p_in=100.0, p_out=101.0, out_taker=False):
    return g.frame([pd.Timestamp(t0, tz="UTC")], [pd.Timestamp(t1, tz="UTC")], [side], [p_in], [p_out], 50.0, False, out_taker)


def test_long_pays_funding_short_receives():
    s = _sample()
    long = g.finish(_one(1, "2026-03-03 03:00", "2026-03-03 09:00"), s).iloc[0]     # 跨過 04:00、08:00 兩次結算
    short = g.finish(_one(-1, "2026-03-03 03:00", "2026-03-03 09:00"), s).iloc[0]
    assert long["fund_bp"] == pytest.approx(4.0) and short["fund_bp"] == pytest.approx(-4.0)
    assert long["net_bp"] == pytest.approx(100.0 - 2 * g.MAKER - 4.0)
    assert long["r_net"] == pytest.approx(long["net_bp"] / 50.0)


def test_no_funding_when_no_stamp_crossed():
    assert g.finish(_one(1, "2026-03-03 05:00", "2026-03-03 07:00"), _sample()).iloc[0]["fund_bp"] == pytest.approx(0.0)


def test_stop_exit_pays_taker_and_double_slippage_is_worse():
    r = g.finish(_one(1, "2026-03-03 05:00", "2026-03-03 07:00", p_out=99.5, out_taker=True), _sample()).iloc[0]
    assert r["net_bp"] == pytest.approx(-50.0 - g.MAKER - g.TAKER_FEE - g.TAKER_SLIP)
    assert r["r_slip2"] < r["r_net"] < 0


def test_weekend_entry_costs_more_but_friday_close_does_not():
    s = _sample()
    sat = g.finish(_one(1, "2026-03-07 05:00", "2026-03-07 07:00", p_out=100.0), s).iloc[0]
    assert sat["net_bp"] == pytest.approx(-2 * g.MAKER_WKND)
    fri = g.finish(_one(1, "2026-03-06 21:00", "2026-03-06 22:00", p_out=100.0), s).iloc[0]     # 紐約 16:00 -> 17:00 整
    assert fri["net_bp"] == pytest.approx(-2 * g.MAKER)


def test_at_uses_new_york_time_with_dst():
    d = pd.DatetimeIndex(["2026-01-15", "2026-07-15"])
    assert list(g.at(d, 3).hour) == [8, 7]                      # 冬令 UTC-5、夏令 UTC-4
    assert list(g.at(d, 18).strftime("%m-%d %H")) == ["01-14 23", "07-14 22"]   # 18 點算前一個日曆日


def test_roll_gap_trade_is_dropped():
    s = _sample()
    s.roll = pd.DatetimeIndex([pd.Timestamp("2026-03-03 06:00", tz="UTC")])
    assert len(g.finish(_one(1, "2026-03-03 05:00", "2026-03-03 07:00"), s)) == 0
    assert len(g.finish(_one(1, "2026-03-03 07:00", "2026-03-03 09:00"), s)) == 1


def test_breakout_long_stopped_at_range_mid():
    idx = pd.date_range("2026-03-02 23:00", periods=22, freq="1h", tz="UTC")       # 紐約 3/2 18:00 起（冬令）
    o = np.full(22, 100.0)
    w = np.where(np.arange(22) < 9, 0.5, 0.2)          # 亞洲盤 99.5～100.5，之後變窄
    h = pd.DataFrame({"o": o, "h": o + w, "l": o - w, "c": o}, index=idx)
    h.iloc[10, h.columns.get_loc("h")] = 101.0        # 04:00 突破 100.5
    h.iloc[12, h.columns.get_loc("l")] = 99.0         # 06:00 跌回中點 100
    s = g.Sample("x", h, pd.DatetimeIndex([], tz="UTC"), pd.Series(dtype=float), 0.0)
    t = g.breakout(s, 3)
    assert len(t) == 1 and t["side"].iloc[0] == 1
    assert t["p_in"].iloc[0] == pytest.approx(100.5) and t["p_out"].iloc[0] == pytest.approx(100.0)
    assert bool(t["out_taker"].iloc[0])
