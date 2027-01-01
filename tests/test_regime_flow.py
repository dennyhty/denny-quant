"""research/regime_flow：HMM、風險上限、做市撮合、期限結構的手算與「沒有偷看未來」檢查。"""

import numpy as np
import pandas as pd
import pytest

from research import regime_flow as rf


def utc(s):
    return pd.Timestamp(s, tz="UTC")


def book(rows, ret=None):
    """rows：(代號, 方向, 進場, 出場那根開盤, 淨 R)，都是 2H。"""
    b = pd.DataFrame(rows, columns=["symbol", "side", "time", "exit_t", "r_net"])
    b["time"], b["exit_t"] = pd.to_datetime(b["time"], utc=True, format="mixed"), pd.to_datetime(b["exit_t"], utc=True, format="mixed")
    b = b.assign(interval="2H", risk_pct=0.05, slip_r=-0.01)
    if ret is None:
        ix = pd.date_range("2024-01-01", "2024-03-01", tz="UTC")
        ret = pd.DataFrame(np.random.default_rng(0).normal(0, 0.03, (len(ix), 2)), ix, ["A", "B"])
    return rf.Book(b, None, ret)


def test_hmm_finds_quiet_and_wild_states():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0.002, 0.01, 300), rng.normal(-0.004, 0.05, 300)] * 2)
    mu, sd, A, _ = rf.fit_hmm(x, 2)
    assert sd[0] == pytest.approx(0.01, rel=0.2) and sd[1] == pytest.approx(0.05, rel=0.2)
    assert A[0, 0] > 0.95 and A.sum(axis=1) == pytest.approx([1, 1])
    f, _ = rf._filter(x, mu, sd, A, np.array([0.5, 0.5]))
    assert f[100, 0] > 0.9 and f[450, 0] < 0.1


def test_hmm_path_uses_only_past():
    ix = pd.date_range("2018-01-01", "2020-03-20", tz="UTC")
    r = pd.Series(np.random.default_rng(2).normal(0, 0.03, len(ix)), ix)
    a = rf.hmm_path(r, 2)
    r2 = r.copy()
    r2[r2.index > utc("2020-02-10")] *= 5
    b = rf.hmm_path(r2, 2)
    cut = utc("2020-02-10")
    pd.testing.assert_frame_equal(a[:cut], b[:cut])
    assert not np.allclose(a[cut:].iloc[1:], b[cut:].iloc[1:])


def test_past_quantile_excludes_self():
    assert rf.past_quantile(np.array([1.0, 2.0, 100.0]), 1.0)[1:].tolist() == [1.0, 2.0]


def test_port_vol_hedge_and_same_coin():
    ix = pd.date_range("2024-01-01", periods=61, tz="UTC")
    a = np.random.default_rng(0).normal(0, 0.03, 61)
    B = book([("A", 1, "2024-02-15 00:00", "2024-02-16", 1), ("B", 1, "2024-02-15 02:00", "2024-02-16", 1),
              ("B", -1, "2024-02-15 04:00", "2024-02-16", 1)], pd.DataFrame({"A": a, "B": a}, ix))
    B.sd = B.ret.rolling(30).std().to_numpy()
    d = B.day[0]
    assert B.days[d] == utc("2024-02-14")                    # 只用到前一天收盤
    one = rf.port_vol(B, [0], d, 30)
    assert one == pytest.approx(a[d - 29:d + 1].std(ddof=1) / 0.05)
    assert rf.port_vol(B, [0, 1], d, 30) == pytest.approx(2 * one)
    assert rf.port_vol(B, [0, 2], d, 30) == pytest.approx(0, abs=1e-6)


def test_unprotected_cap_frees_slot_after_tp1():
    B = book([("A", 1, "2024-02-01 00:00", "2024-02-05", 1), ("B", 1, "2024-02-01 02:00", "2024-02-05", 1),
              ("B", 1, "2024-02-02 00:00", "2024-02-05", 1), ("B", -1, "2024-02-01 02:00", "2024-02-05", 1)])
    far = np.iinfo("int64").max
    B.safe = np.full(4, far)
    assert rf.v5(B, 1).tolist() == [1, 0, 1, 0]              # 依時間排序：A多、B多（擋）、B空、B多（擋）
    B.safe[0] = utc("2024-02-01 12:00").value
    assert rf.v5(B, 1).tolist() == [1, 0, 1, 1]


def test_first_tp1_bar_close():
    b = pd.DataFrame({"symbol": ["A", "A"], "interval": "4H", "i": [0, 0], "j": [3, 3], "side": [1, -1], "risk_pct": 0.05})
    k = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC"), "high": [200, 104, 105, 106],
                      "low": [0, 99, 99, 96.0], "close": [100.0] * 4})
    got = rf.first_tp1(b, lambda s, i: k)
    assert got[0] == utc("2024-01-01 12:00").value and got[1] == np.iinfo("int64").max


def test_halt_after_five_stops_same_side_until_end_of_next_day():
    rows = [("A", 1, "2024-02-01 00:00", "2024-02-01 04:00", -1.0)] * 5
    rows += [("A", 1, "2024-02-01 05:00", "2024-02-04", 1), ("A", 1, "2024-02-01 08:00", "2024-02-04", 1), ("A", -1, "2024-02-01 08:00", "2024-02-04", 1),
             ("A", 1, "2024-02-02 22:00", "2024-02-04", 1), ("A", 1, "2024-02-03 00:00", "2024-02-04", 1)]
    B = book(rows)
    assert rf.halt5(B).tolist() == [1] * 5 + [1, 0, 1, 0, 1]
    assert rf.halt5(book(rows[:4] + rows[5:])).tolist() == [1] * 9


def test_v4_uses_only_closed_days():
    ix = pd.date_range("2024-01-01", "2026-01-01", tz="UTC")
    rng = np.random.default_rng(3)
    ret = pd.DataFrame({"A": rng.normal(0, 0.03, len(ix))}, ix)
    rows = [("A", 1, d, d + pd.Timedelta(hours=4), r) for d, r in zip(ix[1:701], rng.normal(0, 1, 700))]
    a = rf.v4(book(rows, ret))
    rows2 = [(*x[:4], x[4] * (10 if k >= 500 else 1)) for k, x in enumerate(rows)]
    b = rf.v4(book(rows2, ret))
    assert np.allclose(a[:501], b[:501]) and b[510] == 0.5 and a.min() >= 0.5 and a.max() <= 1.5


def test_market_maker_fill_and_exit():
    c = np.full(60, 100.0)
    h, l, d = c.copy(), c.copy(), np.full(60, 0.01)
    l[6] = 98.995                                            # 沒有穿過 1bp（要 <= 98.9901）→ 不成交
    assert rf._mm(h, l, c, d, 4) == []
    l[6], c[6], h[6], h[8] = 98.9, 99.2, 100.5, 100.02        # 6 成交；同一分鐘的高點不能出場；8 穿過中間價
    assert rf._mm(h, l, c, d, 4)[0] == (6, 8, 1, 99.0, 100.0, True, 0.01)
    l[6], h[6], c[6] = 98.9, 101.2, 100.9                     # 兩邊都穿過、收高 → 算空單（不利的那邊）
    assert rf._mm(h, l, c, d, 4)[0][2] == -1


def test_mm_cost():
    t = np.arange(50) * 60_000
    f = rf.mm_trades("SOLUSDT", t, [(1, 2, 1, 99.0, 100.0, True, 0.01), (1, 31, -1, 101.0, 102.0, False, 0.01)])
    assert f["r_net"][0] == pytest.approx((100 / 99 - 1 - 4e-4) / 0.03)
    assert f["r_net"][1] == pytest.approx((-(102 / 101 - 1) - 10e-4) / 0.03)
    assert f["r_slip2"][1] == pytest.approx(f["r_net"][1] - 0.01) and f["r_slip2"][0] == f["r_net"][0]


def test_basis_mom_rolls_before_expiry_and_sign():
    ix = pd.date_range("2023-01-01", "2024-06-30", tz="UTC")
    perp = pd.Series(100.0, ix)
    rows = []
    for con, a, b in (("B_231229", "2023-01-01", "2023-12-29"), ("B_240628", "2023-06-01", "2024-06-28")):
        t = pd.date_range(a, b, freq="h", tz="UTC")
        px = 100 * np.exp(0.0001 * np.where(t >= utc("2024-04-01"), -1, 1) * ((t - t[0]) / pd.Timedelta(days=1)))
        rows.append(pd.DataFrame({"contract": con, "time": t, "close": px}))
    x = rf.basis_mom(perp, pd.concat(rows), 14)
    assert abs(x[utc("2023-12-28")]) < 1e-9 and abs(x[utc("2024-01-10")]) < 1e-9    # 換約沒有跳動
    assert x[utc("2024-04-20")] > 0                          # 季度轉弱 → 永續相對強


def test_signals_lag_two_days():
    ix = pd.date_range("2022-01-01", "2024-01-01", tz="UTC")
    s = pd.Series(1e11 * np.exp(np.random.default_rng(4).normal(0, 1e-3, len(ix)).cumsum()), ix)
    s2 = s.copy()
    s2[utc("2023-06-10"):] *= 1.2
    a, b = rf.stable_z(s), rf.stable_z(s2)
    assert a[utc("2023-06-10")] == b[utc("2023-06-10")] and b[utc("2023-06-11")] > a[utc("2023-06-11")] + 5


def test_judge_constant_multiplier_changes_nothing():
    rows = [("A", 1, utc("2024-01-02") + pd.Timedelta(hours=6 * k), utc("2024-01-02") + pd.Timedelta(hours=6 * k + 4), r)
            for k, r in enumerate(np.random.default_rng(5).normal(0.1, 1, 200))]
    B = book(rows)
    x = rf.judge_v("ref", B, np.full(200, 0.5), [])
    assert x["diff_r"] == pytest.approx(0) and x["max_dd"] == pytest.approx(x["max_dd_base"])
    assert x["raw_total_r"] == pytest.approx(x["base_total_r"] / 2)


def test_v1_no_limit_first_year_then_blocks_pileups():
    """前一年不限制；之後突然堆一大疊同方向的單會被擋，反方向的單（降低整包風險）可以開。"""
    ix = pd.date_range("2024-01-01", "2025-06-01", tz="UTC")
    a = np.random.default_rng(6).normal(0, 0.03, len(ix))
    ret = pd.DataFrame({"A": a, "B": a * 1.01}, ix)
    rows = [("A", 1, d, d + pd.Timedelta(hours=4), 0.1) for d in ix[40:420]]
    t = ix[450]
    rows += [("B", 1, t + pd.Timedelta(minutes=k), t + pd.Timedelta(days=5), 0.1) for k in range(6)]
    rows += [("B", -1, t + pd.Timedelta(minutes=9), t + pd.Timedelta(days=5), 0.1)]
    m = rf.v1(book(rows, ret))
    assert m[:365].all() and m[-4:-1].sum() == 0 and m[-1] == 1
