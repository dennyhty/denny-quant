import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from research import crypto_st as m  # noqa: E402

T0 = 1_735_689_600_000  # 2025-01-01 00:00 UTC


def bars(n=288 * 120, seed=1, cut=None):
    rng = np.random.default_rng(seed)
    vol = 0.002 * np.where(rng.random(n) < 0.01, 8, 1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, vol)))
    o = np.r_[100, c[:-1]]
    h, l = np.maximum(o, c) * 1.0005, np.minimum(o, c) * 0.9995
    q = rng.lognormal(10, 1, n) * np.where(rng.random(n) < 0.02, 30, 1)
    b, p = q * rng.random(n), rng.normal(0, 5e-4, n)
    a = [T0 + np.arange(n) * m.STEP, o, h, l, c, q, b, p]
    return m.Bars(*(x[:cut] for x in a))


def flat(o, h, l):
    o, h, l = (np.array(x, float) for x in (o, h, l))
    n = len(o)
    return m.Bars(T0 + np.arange(n) * m.STEP, o, h, l, o, np.ones(n), np.ones(n), np.zeros(n))


NOFUND = pd.DataFrame({"time": [0], "rate": [0.0]})


def order(side, i=1, x=4, risk=0.01):
    return pd.DataFrame({"symbol": "BTCUSDT", "t_in": [T0 + i * m.STEP], "t_out": [T0 + x * m.STEP], "side": [side], "risk": [risk], "stop": [risk]})


def test_stop_fill_and_costs():
    b = flat([100, 100, 100, 100, 105], [100, 100, 100, 100, 105], [100, 100, 98, 100, 105])
    r = m.execute("BTCUSDT", order(1), b, NOFUND).iloc[0]
    assert r["stopped"] and r["gross_bp"] == pytest.approx(-100)
    assert r["net_bp"] == pytest.approx(-100 - 10 - 3)  # 手續費來回 10bp；滑價進 1、止損出 2
    r = m.execute("BTCUSDT", order(-1), b, NOFUND).iloc[0]
    assert not r["stopped"] and r["gross_bp"] == pytest.approx(-500)


def test_gap_through_stop_fills_at_open():
    b = flat([100, 100, 90, 90, 90], [100, 100, 90, 90, 90], [100, 100, 90, 90, 90])
    assert m.execute("BTCUSDT", order(1), b, NOFUND).iloc[0]["gross_bp"] == pytest.approx(-1000)


def test_funding_paid_only_when_crossed():
    b = flat([100] * 6, [100] * 6, [100] * 6)
    at = lambda k: pd.DataFrame({"time": [T0 + k * m.STEP], "rate": [0.001]})
    assert m.execute("BTCUSDT", order(1), b, at(2)).iloc[0]["fund_bp"] == pytest.approx(-10)
    assert m.execute("BTCUSDT", order(-1), b, at(2)).iloc[0]["fund_bp"] == pytest.approx(10)
    assert m.execute("BTCUSDT", order(1), b, at(1)).iloc[0]["fund_bp"] == pytest.approx(0)  # 進場那一刻結算不算


def test_atr_known_only_after_hour_closes():
    b = bars()
    a = b.atr
    assert a[600 // 12 * 12 + 5] == a[600 // 12 * 12 - 1]  # 整點中間沿用上一根
    assert a[600 // 12 * 12 + 11] != a[600 // 12 * 12 - 1]


@pytest.mark.parametrize("name", ["orb_us", "orb_utc", "noise", "us_hour", "night", "shock", "premium", "xsec"])
def test_no_lookahead(name):
    """砍掉未來資料後，砍點以前的進場訊號必須一模一樣。"""
    def sig(b):
        btc = pd.Series(0.0, index=b.t)
        d = {"orb_us": lambda: m.orb("X", b, True).query("side != 0"), "orb_utc": lambda: m.orb("X", b, False).query("side != 0"),
             "noise": lambda: m.noise("X", b, 0.8), "us_hour": lambda: m.us_hour("X", b, 0.5), "night": lambda: m.overnight("X", b, 5),
             "shock": lambda: m.shock("X", b, btc, 1.5, True), "premium": lambda: m.premium("X", b, 3),
             "xsec": lambda: m.xsec_rows("X", b).assign(side=lambda x: np.sign(x["ret"]))}[name]()
        return d[["t_in", "side", "risk"]].astype(float).reset_index(drop=True)
    cut = 288 * 100 + 131
    full, part = sig(bars()), sig(bars(cut=cut))
    lim = T0 + (cut - 288 * 4) * m.STEP
    full, part = full[full["t_in"] < lim], part[part["t_in"] < lim]
    assert len(full) >= 3
    pd.testing.assert_frame_equal(full, part)


def test_xsec_sides_are_reversal():
    e = pd.DataFrame({"symbol": list("abcde"), "t_in": 0, "t_out": 1, "ret": [-.05, -.01, 0, .01, .05], "imb": [1, -1, 0, 1, -1.], "risk": .01, "live": True})
    d = m.pick_xsec(e, 1, False).set_index("symbol")["side"]
    assert d.to_dict() == {"a": 1, "e": -1}
    assert m.pick_xsec(e, 1, True).set_index("symbol")["side"].to_dict() == {"b": 1, "d": -1}
