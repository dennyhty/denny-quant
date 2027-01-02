"""收斂三角與 3 日線吞噬回測的驗收：該抓的抓到、不該抓的不抓、不偷看未來、空單盈虧方向。"""
import numpy as np
import pandas as pd
import pytest

from research import triangle_engulf as te


def path(points, step):
    """折線走勢 → K 線（每段 step 根）。"""
    c = np.concatenate([np.linspace(a, b, step, endpoint=False) for a, b in zip(points, points[1:])] + [[points[-1]]])
    o = np.r_[c[0], c[:-1]]
    return o, np.maximum(o, c) + 0.1, np.minimum(o, c) - 0.1, c


def tri_of(points):
    o, h, l, c = path(points, 10)
    return te.tri(h, l, c, te.atr(h, l, c, 24), 2.0)


FLAT = [100, 101, 99, 100]


def test_triangle_breakdown_found():
    s = tri_of(FLAT + [120, 102, 115, 107, 111.5, 90])
    assert len(s) == 1
    assert s[0][1] > 105  # 止損在近 10 根高點之上


@pytest.mark.parametrize("pts", [[120, 102, 115, 107, 111.5, 130],   # 往上突破
                                 [110, 104, 116, 101, 121, 85],      # 擴散，不是收斂
                                 [120, 102, 121, 103, 122, 90]])     # 高點沒有下降
def test_no_short_when_not_a_triangle_breakdown(pts):
    assert tri_of(FLAT + pts) == []


def test_engulf_needs_body_and_high():
    n = 20
    o, c = np.linspace(100, 119, n), np.linspace(101, 120, n)
    o, c = np.r_[o, 120.0], np.r_[c, 117.0]  # 最後一根跌破前一根開盤
    h, l = np.maximum(o, c) + 0.5, np.minimum(o, c) - 0.5
    assert [t for t, _ in te.engulf(o, h, l, c, 10)] == [n]
    c2 = c.copy()
    c2[-1] = 119.5  # 沒有吞掉前一根實體
    assert te.engulf(o, h, l, c2, 10) == []
    h2 = h.copy()
    h2[n - 5] = 200  # 不在高檔
    assert te.engulf(o, h2, l, c, 10) == []


def test_no_lookahead():
    r = np.random.default_rng(1)
    seen = 0
    for _ in range(20):
        c = 100 * np.exp(np.cumsum(r.normal(0, 0.01, 1500)))
        o = np.r_[100, c[:-1]]
        h, l = np.maximum(o, c) * 1.003, np.minimum(o, c) * 0.997
        k = 900
        a, b = (te.tri(h[:x], l[:x], c[:x], te.atr(h[:x], l[:x], c[:x], 24), 2.0) for x in (1500, k))
        assert [x for x in a if x[0] < k] == b
        a, b = (te.engulf(o[:x], h[:x], l[:x], c[:x], 10) for x in (1500, k))
        assert [x for x in a if x[0] < k] == b
        seen += len(b)
    assert seen > 0


def test_short_pnl_and_funding_sign():
    y = object.__new__(te.Sym)
    y.sym, y.kind, y.step = "X", "TC", 4 * te.H
    y.t = np.arange(300) * y.step
    y.o = np.linspace(100, 70, 300)
    y.c, y.h, y.l = y.o, y.o + 0.01, y.o - 0.01
    y.fund = pd.DataFrame({"time": [y.t[5]], "rate": [0.001]})  # 正費率：空單收錢
    od = pd.DataFrame({"symbol": "X", "t_in": [y.t[1]], "side": -1, "risk": 0.05, "tp": 0.10})
    r = y.run(od).iloc[0]
    assert r["kind"] == 2 and r["gross_r"] == pytest.approx(2.0) and r["fund_r"] == pytest.approx(0.02)
    y.o = y.c = np.linspace(100, 130, 300)
    y.h, y.l = y.o + 0.01, y.o - 0.01
    assert y.run(od).iloc[0]["r_net"] < -1


def test_index_is_in_stock_pool(monkeypatch):
    monkeypatch.setattr(te, "us_pool", lambda: pd.DataFrame({"month": ["2024-02", "2024-03"], "symbol": ["AAPL"] * 2, "rank": [1.0, 1.0]}))
    assert set(te.stock_pool().query("symbol == 'QQQ'")["month"]) == {"2024-02", "2024-03"}
