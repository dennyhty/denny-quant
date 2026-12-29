"""黃金短線回測引擎：成交、止損、方向這些「看起來對其實錯」的地方。"""
import numpy as np
import pytest

pytest.importorskip("numba")
from research.gold_shortterm import SLIP, STOP_SLIP, TAKER, sim  # noqa: E402


def run(o, h, l, c, side=1, sd=5.0, td=0.0, hold=4, maker=False, fund=None):
    n = len(c)
    f = np.zeros(n) if fund is None else fund
    return sim(*(np.array(x, float) for x in (o, h, l, c)), f, np.array([1]), np.array([side]), np.array([sd]), np.array([td]),
               np.array([hold]), maker, False, maker)


def flat(n=14, p=100.0):
    return [np.full(n, p) for _ in range(4)]


def test_taker_enters_next_open_and_pays_both_sides():
    o, h, l, c = flat()
    o[2] = 101.0          # 訊號在第 1 根收盤，第 2 根開盤才進得去
    h[2] = 101.0
    (_, k, x, gross, fee, slip, _, why, tk), = run(o, h, l, c)
    assert (k, why, tk) == (2, 2, 1)
    assert x == 6 and gross == pytest.approx(100 / 101 - 1)
    assert fee == pytest.approx(2 * TAKER) and slip == pytest.approx(2 * SLIP)


def test_limit_touched_but_not_crossed_is_not_a_fill():
    o, h, l, c = flat()     # 價格剛好碰到限價、沒穿過：不能算掛單成交，要吃單追
    (_, k, _, _, fee, _, _, _, tk), = run(o, h, l, c, maker=True)
    assert k == 4 and tk == 1 and fee == pytest.approx(2 * TAKER)


def test_limit_crossed_is_free():
    o, h, l, c = flat()
    l[2], h[6] = 99.9, 100.1
    (_, k, x, gross, fee, slip, _, _, tk), = run(o, h, l, c, maker=True)
    assert (k, x, tk) == (2, 6, 0) and fee == slip == gross == 0


def test_stop_wins_over_target_in_same_bar_and_gap_fills_at_open():
    o, h, l, c = flat()
    h[3], l[3] = 120, 90
    (_, _, x, gross, _, slip, _, why, _), = run(o, h, l, c, td=5.0)
    assert (x, why) == (3, 0) and gross == pytest.approx(-0.05) and slip == pytest.approx(SLIP + STOP_SLIP)
    o, h, l, c = flat()
    o[3] = l[3] = c[3] = 90
    assert run(o, h, l, c)[0][3] == pytest.approx(-0.10)      # 跳空：成交在開盤價，不是止損價


def test_short_is_mirror_and_receives_funding():
    o, h, l, c = flat()
    fund = np.zeros(14)
    fund[4] = 1e-3
    o[6:], l[6:], c[6:], = 98, 98, 98
    r_long, r_short = run(o, h, l, c, 1, fund=fund)[0], run(o, h, l, c, -1, fund=fund)[0]
    assert r_long[3] == pytest.approx(-r_short[3]) and r_short[3] > 0
    assert r_long[6] == pytest.approx(1e-3) and r_short[6] == pytest.approx(-1e-3)
