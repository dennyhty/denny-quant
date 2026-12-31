import numpy as np
import pytest

pytest.importorskip("numba")
from research import chart_patterns as m  # noqa: E402
from research import chart_patterns2 as m2  # noqa: E402
from tests.test_chart_patterns import T0, bars, both, fired, path  # noqa: E402,F401


def test_triple_top():
    def pts(h2):
        return path((0, 105), (8, 99), (18, 108), (28, 103), (38, h2), (48, 103), (58, 108), (75, 95))
    both(m2.tt_sig, pts(108.3), pts(110), 2.0, -1)
    r = fired(m2.tt_sig, pts(108.3), 2.0, -1)[0]
    assert r[2] == pytest.approx(108.45) and r[4] == pytest.approx(2 * 102.95 - 108.35)


def test_rising_wedge():
    def pts(low2):  # 低點抬高得比高點快才是楔形
        return path((0, 112), (10, 100), (20, 110), (30, low2), (40, 112), (56, 98))
    both(m2.wg_sig, pts(105.5), pts(101), 2.0, -1)
    r = fired(m2.wg_sig, pts(105.5), 2.0, -1)[0]
    assert r[2] == pytest.approx(112.15) and r[4] == pytest.approx(99.95)


def test_no_lookahead(monkeypatch):
    """每組抽幾個訊號，把進場那根起的資料全部換掉，之前的訊號（含那筆）要一模一樣。"""
    b = bars()
    full = m2.signals(b)
    checked = 0
    for k, d in full.items():
        for t in d["t_in"].iloc[[len(d) // 3, -2]] if len(d) > 3 else d["t_in"]:
            cut = int((t - b.t[0]) // m.STEP)
            alt = m2.signals(bars(cut=cut))[k]
            a, c = d[d["t_in"] <= t].reset_index(drop=True), alt[alt["t_in"] <= t].reset_index(drop=True)
            np.testing.assert_array_equal(a.to_numpy(float), c.to_numpy(float))
            checked += 1
    assert checked >= 16
