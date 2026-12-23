import numpy as np
import pytest

pytest.importorskip("numba")
from research.poster_trades import MAKER, TAKER, sim  # noqa: E402


def run(bars, optimistic=False):
    o, h, l, c = (np.array(x, float) for x in zip(*bars))
    n = len(c)
    lv = np.full(n, np.nan)
    lv[0] = 100.0
    return sim(o, h, l, c, np.zeros(n), lv, np.full(n, np.nan), np.ones(n, bool), False,
               0.02, 0.02, 0.02, False, 0.15, 168, optimistic, True)


PAD = [(101, 101, 101, 101)] * 3


def test_first_leg_takes_profit():
    r = run([(101, 101, 101, 101), (101, 101, 99.5, 100), (100, 102.5, 100, 102)] + PAD)
    assert len(r) == 1
    assert r[0][3] == pytest.approx(0.5 * 0.02)
    assert r[0][4] == pytest.approx(0.5 * 0.02 - 2 * 0.5 * MAKER)


def test_both_legs_stopped_equals_planned_loss():
    r = run([(101, 101, 101, 101), (101, 101, 97, 97), (97, 97, 95, 95)] + PAD)
    gross, net, plan = r[0][3], r[0][4], r[0][5]
    assert gross == pytest.approx(-plan, rel=0.01)
    assert net < gross - TAKER


def test_entry_bar_target_not_credited_unless_optimistic():
    bars = [(101, 101, 101, 101), (101, 103, 99.5, 100), (100, 100.5, 99.5, 100)] + [(100, 100.5, 99.5, 100)] * 3
    assert run(bars) == []
    assert run(bars, True)[0][3] > 0
