"""E／O／S／D 研究程式的測試：選擇權定價、手續費、最大虧損、偷看未來。不需要下載資料。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research import papers_products as P


def make_bars(n=3000, seed=1, start="2022-01-01", level=1.0, vol=0.002):
    rng = np.random.default_rng(seed)
    close = level * (1 + rng.normal(0, vol, n))
    t = pd.date_range(start, periods=n, freq="h", tz="UTC")
    open_ = np.concatenate([[level], close[:-1]])
    return pd.DataFrame({"time": t, "open": open_, "high": np.maximum(open_, close), "low": np.minimum(open_, close),
                         "close": close, "volume": 1000.0, "quote_volume": 1e6})


def garbage_after(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """第 k 根之後（含）全部換成垃圾。"""
    g = d.copy()
    rng = np.random.default_rng(99)
    for c in ("open", "high", "low", "close", "quote_volume"):
        g.loc[k:, c] = rng.uniform(0.01, 100, len(g) - k)
    return g


def test_put_call_parity():
    for S, K, T, v in [(100, 90, 0.5, 0.4), (60000, 66000, 7 / 365, 0.6)]:
        assert P.bs_price(S, K, T, v, True) - P.bs_price(S, K, T, v, False) == pytest.approx(S - K, abs=1e-8)


def test_known_value():
    assert P.bs_price(100, 100, 1.0, 0.2, True) == pytest.approx(7.965567, abs=1e-5)


@pytest.mark.parametrize("kind,sk", [("O1", 0.0), ("O2", 1.0)])
def test_max_loss_is_one_r(kind, sk):
    worst = 0.0
    for ST in [1.0, 20000, 45000, 55000, 60000, 65000, 80000, 200000]:
        a = P.o_position(60000, ST, 60.0, kind, sk, 2.0, 3.0)
        assert a["r"] >= -1 - 1e-12
        assert a["r_net"] - a["fee_r"] >= -1 - 1e-12
        assert a["r_net"] < a["r"]                       # 手續費有扣
        worst = min(worst, a["r"])
    assert worst == pytest.approx(-1.0)


def test_fee_cap_and_haircut():
    a = P.o_position(100, 100, 60.0, "O1", 0.0, 2.0, 3.0)
    legs = P.o_legs(100, 0.6 * np.sqrt(7 / 365), "O1", 0.0, 2.0)
    prices = [P.bs_price(100, K, 7 / 365, (60 + (3 if q > 0 else -3)) / 100, c) for q, K, c in legs]
    want = sum(min(0.03, 0.1 * p) for p in prices) + 0.00015 * 100 * 4
    assert a["fees"] == pytest.approx(want)
    assert any(0.1 * p < 0.03 for p in [P.bs_price(100, 300, 7 / 365, 0.6, True)])   # 上限情況：極價外
    assert P.o_position(100, 100, 60.0, "O1", 0.0, 2.0, 6.0)["r"] < a["r"]
    assert P.o_position(100, 110, 60.0, "O3", 0.0, 0.0, 6.0)["r"] < P.o_position(100, 110, 60.0, "O3", 0.0, 0.0, 3.0)["r"]


def test_o3_long_loses_at_most_premium():
    a = P.o_position(100, 100, 60.0, "O3", 0.0, 0.0, 3.0)
    assert a["r"] == pytest.approx(-1.0) and a["r_net"] < -1.0


def test_e_window_dst_and_rounding():
    t0, t1 = P.e_window("E1", "2024-01-31", 24, 0)          # 冬令：14:00 NY = 19:00 UTC
    assert str(t0) == "2024-01-30 19:00:00+00:00" and str(t1) == "2024-01-31 19:00:00+00:00"   # 登記是 13:55，取 13:59:59 收完的 1h
    t0, t1 = P.e_window("E2", "2024-07-11", 24, 4)          # 夏令：08:30 NY = 12:30 UTC
    assert str(t0) == "2024-07-10 12:00:00+00:00" and str(t1) == "2024-07-11 17:00:00+00:00"


def test_dates_are_sane():
    for x, per_year in ((P.FOMC, {2020: 7, 2026: 7}), (P.CPI, {2020: 12, 2025: 11, 2026: 11})):
        d = pd.to_datetime(x)
        assert d.is_monotonic_increasing and (d.dayofweek < 5).all()
        for y, n in per_year.items():
            assert (d.year == y).sum() == n
    d = pd.to_datetime(P.CPI)
    assert not d.to_period("M").duplicated().any()


@pytest.mark.parametrize("fn,param", [(P.s1_signal, 0.998), (P.s2_signal, 0.003)])
def test_s_no_lookahead(fn, param):
    d = make_bars()
    k = 2000
    base, dirty = fn(d, param), fn(garbage_after(d, k), param)
    for a, b in zip(base, dirty):
        np.testing.assert_array_equal(a[:k], b[:k])
    adv, adv2 = P.Adv(d), P.Adv(garbage_after(d, k))
    ta = [r for r in P.s_trades("X", d, *base, adv) if r["exit_t"] < d["time"][k]]
    tb = [r for r in P.s_trades("X", garbage_after(d, k), *dirty, adv2) if r["exit_t"] < d["time"][k]]
    assert ta and ta == tb


def test_lookahead_check_catches_leak():
    """故意偷看：置中的中位數。同樣的檢查要抓得到。"""
    def leaky(d, disc):
        m = d["close"].rolling(721, center=True, min_periods=1).median().to_numpy()
        c = d["close"].to_numpy()
        return c <= m * (1 - disc), c >= m, m

    d = make_bars()
    k = 2000
    a, b = leaky(d, 0.003), leaky(garbage_after(d, k), 0.003)
    assert any(not np.array_equal(x[:k], y[:k]) for x, y in zip(a, b))


def test_atr_and_o3_no_lookahead():
    d = make_bars()
    k = 2000
    t = d["time"][k]
    assert P.atr_at(P.daily_atr(d), t) == P.atr_at(P.daily_atr(garbage_after(d, k)), t)
    idx = pd.date_range("2023-01-01", periods=10000, freq="h", tz="UTC")
    bv = pd.Series(np.random.default_rng(3).uniform(30, 90, len(idx)), index=idx)
    when = idx[6000]
    dirty = bv.copy()
    dirty[dirty.index >= when] = 1.0                      # 標籤 >= t 的小時在 t 時還不知道
    assert P.o3_threshold(bv, when, 20) == P.o3_threshold(dirty, when, 20)
    assert P.bvol_at(bv, when) == P.bvol_at(dirty, when)
    assert np.isnan(P.o3_threshold(bv, idx[100 * 24], 20))


def quarterly_fixture():
    d = make_bars(2500, start="2022-01-01", level=100.0, vol=0.0)
    rng = np.random.default_rng(5)
    q = pd.DataFrame({"time": d["time"], "contract": "BTCUSDT_220624",
                      "close": 100 * (1.01 + rng.normal(0, 0.0004, len(d)))})
    q.loc[::97, "close"] *= 1.01
    return q, d


def test_d1_no_lookahead_and_next_bar_fill():
    q, p = quarterly_fixture()
    k = 2000
    q2 = q.copy()
    q2.loc[k:, "close"] = np.random.default_rng(7).uniform(1, 500, len(q) - k)
    a = P.d1_frames(q, p)[0]["f"]
    b = P.d1_frames(q2, garbage_after(p, k))[0]["f"]
    cut = q["time"][k]                                     # 收盤時間 <= cut 的列只用到 k 之前
    pd.testing.assert_frame_equal(a[a.index <= cut], b[b.index <= cut])
    np.testing.assert_array_equal(P.d1_signal(a, 2.5)[a.index <= cut], P.d1_signal(b, 2.5)[b.index <= cut])
    fund = pd.DataFrame({"time": pd.to_datetime([], utc=True), "rate": []})
    tr = P.d1_trades("BTCUSDT", P.d1_frames(q, p), 2.5, P.Adv(p), fund)
    assert tr
    sig = pd.Series(P.d1_signal(a, 2.5), index=a.index)
    for r in tr:
        assert sig[r["time"] - P.H] == r["side"]           # 下一根才成交
        assert r["exit_t"] - r["time"] <= pd.Timedelta(hours=72)
        assert r["r_net"] < r["r"]                          # 兩腿手續費與滑價
