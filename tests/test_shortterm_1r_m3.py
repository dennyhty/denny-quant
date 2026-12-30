import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from research import shortterm_1r as m  # noqa: E402
from research import shortterm_1r_m3 as m3  # noqa: E402
from research import shortterm_1r_ml as ml  # noqa: E402
from research.shortterm_1r_data import derive_funding  # noqa: E402
from tests.test_shortterm_1r import CUT_HI, CUT_LO, T0, ml_world  # noqa: E402

A = ["BTCUSDT", "AAAUSDT", "BBBUSDT"]


def worlds(cut=None, shift=False):
    """A 三個幣是前 30 名；B 用另外兩個不在裡面的幣（資料由 A 的兩個幣換代號＋價格擾動而來）。"""
    coins, members = ml_world(cut=cut, shift=shift)
    b = {new: coins[old] for new, old in (("CCCUSDT", "AAAUSDT"), ("DDDUSDT", "BBBUSDT"))}
    return coins, members, b, {s: members["AAAUSDT"] for s in b}


def frames(cut=None, shift=False):
    coins, members, b, bm = worlds(cut, shift)
    ref = ml.feature_frame(coins, members)
    return ref, m3.feature_frame_b(b, bm, coins["BTCUSDT"]["bars"], ref)


def test_b_features_no_lookahead_and_broken_version_fails():
    _, full = frames()
    assert full[m3.DEPTH].isna().all().all() and full[m3.B_FEATURES].notna().mean().min() > 0.3
    times = np.sort(full["t"].unique())
    picks = times[(times > T0 + CUT_LO * m.STEP) & (times < T0 + CUT_HI * m.STEP)][::97][:8]
    for shift in (False, True):
        base = full if not shift else frames(shift=True)[1]
        bad = 0
        for T in picks:
            got = frames(cut=int(T), shift=shift)[1]
            a, b = (x[x["t"] == T].sort_values("symbol")[["symbol"] + ml.FEATURES].reset_index(drop=True) for x in (base, got))
            assert len(a) == 2
            bad += not a.equals(b)
        assert bad == (len(picks) if shift else 0)


def test_a_coins_through_b_path_have_same_non_depth_features():
    coins, members = ml_world()
    ref = ml.feature_frame(coins, members)
    got = m3.feature_frame_b(coins, members, coins["BTCUSDT"]["bars"], ref)
    cols = ["symbol", "t"] + m3.B_FEATURES
    key = ["t", "symbol"]
    pd.testing.assert_frame_equal(ref.sort_values(key)[cols].reset_index(drop=True), got.sort_values(key)[cols].reset_index(drop=True),
                                  check_exact=True)
    assert ref[m3.DEPTH].notna().any().all() and got[m3.DEPTH].isna().all().all()


def test_cross_against_ranks_outsider_inside_reference_distribution():
    ref = pd.DataFrame({"t": 0, "symbol": list("abcd"), "r1h": [-.02, -.01, .01, .02], "r24h": [-.02, -.01, .01, .02]})
    ref = ml.add_cross(ref)
    f = pd.DataFrame({"t": 0, "symbol": list("xyza"), "r1h": [0.0, .05, -.05, 99.0], "r24h": [0.0, .05, -.05, 99.0]})
    got = m3.cross_against(f, ref)
    assert got["rank1"].tolist() == pytest.approx([3 / 5, 1.0, 1 / 5, 0.25])  # a 本來就在 ref：用 ref 的值
    assert got["up1"].tolist() == pytest.approx([0.5] * 4)


def test_b_rows_must_not_be_in_top30_that_month():
    top = {"AAAUSDT": {"2025-01"}}
    ok = pd.DataFrame({"symbol": ["AAAUSDT"], "t": [m.ms("2025-02-01")]})
    m3.assert_outside_top30(ok, top)
    with pytest.raises(AssertionError):
        m3.assert_outside_top30(ok.assign(t=m.ms("2025-01-31")), top)


def test_b_pool_file_is_disjoint_from_top30():
    if not (m.ROOT / m3.LOW / "pool.csv").exists():
        pytest.skip("沒有資料快取")
    a, b = m.read_pool(), m.read_pool(m3.LOW)
    assert not [(s, x) for s, v in b.items() for x in v & a.get(s, set())]


def test_costs_of_sample_b_and_threshold():
    f = pd.DataFrame({"symbol": ["SOLUSDT"], "atr_exact": [0.01]})
    assert m3.be_of(f, "B")[0] == pytest.approx(m.breakeven(0.015, 5e-4))
    assert m3.be_of(f, "B")[0] > m3.be_of(f, "A")[0]
    p = m3.be_of(f, "A") + 0.099
    assert ml.choose(p, p * 0, m3.be_of(f, "A"), m3.MARGIN).tolist() == [0]
    assert ml.choose(p + 0.002, p * 0, m3.be_of(f, "A"), m3.MARGIN).tolist() == [1]


def test_account_cap_and_drawdown():
    tr = pd.DataFrame({"t_in": [0, 1, 2, 10], "t_exit": [10, 10, 10, 20]})
    keep, peak = m3.cap_open(tr, 2)
    assert keep.tolist() == [True, True, False, True] and peak == 2
    assert m3.cap_open(tr, 0)[1] == 3
    assert m3.max_dd(np.array([1.0, -1, -1, 3, -0.5])) == pytest.approx(2)


def test_derived_funding_formula():
    t = np.arange(96) * m.STEP
    flat = derive_funding
    r = flat(t, np.zeros(96), -1, 8 * m.HOUR_MS, 8)
    assert r["time"].tolist() == [8 * m.HOUR_MS] and r["rate"].iloc[0] == pytest.approx(1e-4)
    assert flat(t, np.full(96, -0.01), -1, 8 * m.HOUR_MS, 8)["rate"].iloc[0] == pytest.approx(-0.0095)


def test_walk_forward_extra_rows_are_never_trained_on():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    t = np.sort(rng.integers(m.ms("2022-01-01"), m.ms("2023-07-01"), 8_000))
    f = pd.DataFrame(rng.normal(size=(len(t), len(ml.FEATURES))), columns=ml.FEATURES).assign(t=t, symbol="X")
    lab = {s: (rng.random(len(t)) < .5, t + 12 * m.HOUR_MS) for s in (1, -1)}
    kw = dict(quarters=["2023Q1"], rounds=5, min_leaf=200)
    plain = ml.walk_forward(f, lab, **kw)
    pred, extra = ml.walk_forward(f, lab, extra=f, **kw)
    np.testing.assert_array_equal(plain[1], pred[1])
    np.testing.assert_array_equal(extra[1], pred[1])


def test_derived_funding_scales_with_interval():
    t = np.arange(96) * m.STEP
    r = derive_funding(t, np.zeros(96), -1, 8 * m.HOUR_MS, 4)
    assert r["rate"].tolist() == pytest.approx([5e-5, 5e-5])
