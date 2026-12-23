"""解鎖、財報、美元指數研究的核心規則：不偷看未來、間隔去重、停損跳空。"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")

from research.earnings_drift import Book
from research.macro_metals import signals_d, trades
from research.token_unlock import events, spaced


def _ohlc(n=700, seed=0):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    ix = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c}, ix)


def test_unlock_pct_uses_supply_before_event_and_ignores_treasury():
    day = 19000
    ts = lambda d: d * 86400
    d = {"categories": {"insiders": ["Team"], "airdrop": ["Drop"], "noncirculating": ["Treasury"]},
         "documentedData": {"data": [
             {"label": "Drop", "data": [{"timestamp": ts(day - 1), "unlocked": 100}]},
             {"label": "Team", "data": [{"timestamp": ts(day - 1), "unlocked": 0}, {"timestamp": ts(day), "unlocked": 50}]},
             {"label": "Treasury", "data": [{"timestamp": ts(day - 1), "unlocked": 900}]}]},
         "metadata": {"unlockEvents": [{"timestamp": ts(day) + 5, "cliffAllocations": [
             {"recipient": "Team", "amount": 50}, {"recipient": "Treasury", "amount": 500}]}]}}
    e = events(d)
    assert e.loc[day, "all"] == pytest.approx(0.5) and e.loc[day, "inside"] == pytest.approx(0.5)


def test_spaced_keeps_largest_within_30_days():
    assert list(spaced(pd.Series({0: 0.1, 10: 0.3, 45: 0.2})).index) == [10, 45]


def test_dollar_signals_do_not_change_when_future_changes():
    a, x = _ohlc(seed=1)["close"], _ohlc(seed=2)["close"]
    a2, x2 = a.copy(), x.copy()
    a2.iloc[600:] *= 3
    x2.iloc[600:] *= 0.5
    for k, (s, _, _) in signals_d(a, x).items():
        assert (s.iloc[:600] == signals_d(a2, x2)[k][0].iloc[:600]).all(), k


def test_trade_enters_next_open_and_gap_stop_fills_at_open():
    d = _ohlc()
    sig = pd.Series(0.0, d.index)
    sig.iloc[300] = 1
    d.iloc[302, :4] = [50, 51, 49, 50]
    t = trades(d, sig, 20, 0.0).iloc[0]
    assert t["exit_t"] == d.index[302]
    assert t["r"] * t["risk_pct"] == pytest.approx(50 / d["open"].iloc[301] - 1)


def test_earnings_trade_is_net_of_spy():
    d = _ohlc()
    a = Book(d, d).trade(300, 1.0, 5)
    assert a["r"] * a["risk_pct"] == pytest.approx(-0.003, abs=1e-9)
