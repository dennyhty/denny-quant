"""選強股再等回踩：不偷看未來、選股條件照手算、收盤進場的模擬、對照名單。"""
import numpy as np
import pandas as pd
import pytest

from research import ema_pullback as e
from research import leader_pullback as p

BPD = 8


def make(seed, days=420, cut=None, vol=0.022, drift=0.0):
    """趨勢方向每 40 天換一次的隨機走勢；cut（日內根）以後換成另一條路徑。"""
    r, n = np.random.default_rng(seed), days * BPD
    mu = np.repeat(r.normal(drift, 0.02, days // 40 + 1), 40 * BPD)[:n] / BPD
    ret, wick, q = r.normal(mu, vol, n), np.abs(r.normal(0, 0.006, (2, n))), r.uniform(1e8, 3e8, days)
    if cut is not None:
        z = np.random.default_rng(seed + 999)
        ret[cut:], wick[:, cut:] = z.normal(0, 0.05, n - cut), np.abs(z.normal(0, 0.02, (2, n - cut)))
        q[cut // BPD:] = z.uniform(0, 1e8, days - cut // BPD)
    c = 100 * np.exp(np.cumsum(ret))
    o = np.r_[100.0, c[:-1]]
    h, l = np.maximum(o, c) * (1 + wick[0]), np.minimum(o, c) * (1 - wick[1])
    key, g = np.repeat(np.arange(days), BPD) + 1000, lambda x, f: getattr(x.reshape(days, BPD), f)(axis=1)
    d = e.Daily(np.arange(days) + 1000, o[::BPD], g(h, "max"), g(l, "min"), c[BPD - 1::BPD])
    return e.Intra(np.arange(n) * 10_800_000 + 1000 * e.DMS, o, h, l, c, key, d), d, p.Setup(d, q)


CASES = [(r, x) for r in "LWP" for x in p.PARAM[r]]
LOOSE = {"P": {10: 2, 8: 1.5, 12: 2.5}}  # 隨機走勢很少到 10 倍 ADR，測試放低


@pytest.mark.parametrize("rule,x", CASES)
def test_no_lookahead(rule, x):
    x, n = LOOSE.get(rule, {}).get(x, x), 0
    for seed in range(400):
        f, d, z = make(seed)
        s = p.signals(f, z, rule, x, None)
        if s.empty:
            continue
        at = int(s["at"].iloc[-1])
        f2, _, z2 = make(seed, cut=at + 1)
        pd.testing.assert_frame_equal(s, p.signals(f2, z2, rule, x, None).query("at <= @at").reset_index(drop=True))
        n += 1
        if n == 5:
            return
    assert n, "沒有訊號可驗"


def test_long_rules_by_hand():
    n = 0
    for seed in range(400):
        f, d, z = make(seed)
        for w in p.signals(f, z, "L", 0.3, None).itertuples():
            k = f.k[w.at]
            hist = slice(k - 20, k)
            assert (d.h[hist] / d.l[hist] - 1).mean() >= 0.05
            assert max(d.c[k - 1] / d.c[k - 22], d.c[k - 1] / d.c[k - 64]) >= 1.3
            assert 3 <= 20 - int(np.argmax(d.h[hist])) <= 7
            e9, e21, e50, e150 = (d.ema[m][k - 1] for m in (9, 21, 50, 150))
            assert d.c[k - 1] > max(e50, e150) and e9 > e21 > e50
            low = f.l[k * BPD:w.at + 1].min()
            assert w.stop == low <= e9 < f.c[w.at] and f.c[w.at] > f.h[w.at - 1]
            assert 0.005 <= w.risk == pytest.approx(1 - low / f.c[w.at]) and w.risk <= min(0.05, 0.5 * (d.h[hist] / d.l[hist] - 1).mean())
            n += 1
    assert n >= 5


def test_short_rules_by_hand():
    n = 0
    for seed in range(200):
        f, d, z = make(seed)
        for w in p.signals(f, z, "W", 4, None).itertuples():
            k = f.k[w.at]
            assert 2 <= 10 - int(np.argmin(d.l[k - 10:k])) <= 4 and w.tp == d.l[k - 10:k].min() < f.c[w.at]
            e9, e21 = d.ema[9][k - 1], d.ema[21][k - 1]
            assert d.c[k - 1] < e21 and e9 < e21 < d.ema[21][k - 6]
            assert w.stop == f.h[k * BPD:w.at + 1].max() >= e9 > f.c[w.at] and f.c[w.at] < f.l[w.at - 1]
            n += 1
    assert n >= 5


def test_market_breadth_only_blocks():
    for seed in range(400):
        f, d, z = make(seed)
        s = p.signals(f, z, "L", 0.3, None)
        if len(s):
            assert p.signals(f, z, "L", 0.3, np.full(len(d.c), -1)).empty
            pd.testing.assert_frame_equal(s, p.signals(f, z, "L", 0.3, np.ones(len(d.c))))
            return
    raise AssertionError


def test_close_exec_by_hand():
    d = make(7)[1]
    f = e.Intra(d.key * e.DMS, d.o, d.h, d.l, d.c, d.key, d)
    at = np.arange(200, 400, 9)
    r = p.close_exec("X", f, d, at, np.full(len(at), 0.04), seq=False)
    assert set(r["kind"]) == {0, 1}
    for a, w in zip(at, r.itertuples()):
        sp, px = d.c[a] * 0.96, None
        for u in range(a + 1, a + 62):
            if d.o[u] < sp or d.l[u] <= sp and not (u > a + 1 and d.c[u - 1] < d.ema[9][u - 1]):
                px = min(sp, d.o[u])
                break
            if u > a + 1 and (d.c[u - 1] < d.ema[9][u - 1] or u == a + 61):
                px = d.o[u]
                break
        assert w.gross_bp == pytest.approx((px / d.c[a] - 1) * 1e4)


def test_take_profit_exit_for_shorts():
    f, d, _ = make(3)
    i = np.arange(200 * BPD, 380 * BPD, 53)
    r = e.us_exec("X", f, d, i, -np.ones(len(i), int), np.full(len(i), 0.05), False, tp=np.full(len(i), 0.04), span=None, maxd=5)
    w = r[r["kind"] == 2]
    assert len(w) and np.allclose(w["gross_bp"], 400) and np.allclose(w["net_bp"], 400 - 10_000 * (e.FEE + e.m.MAKER + e.SLIP))
    assert r["hold"].max() * 300_000 <= 5 * e.DMS


def test_controls_use_same_time_other_symbol():
    lists = {"L0": {115: ["A", "B", "C"]}, "L1": {115: ["A", "C"]}}
    tr = pd.DataFrame({"symbol": ["A"], "side": 1, "risk": 0.02, "tpd": 100.0, "t_in": 115 * e.DMS})
    a, b = p.controls("CL1", tr, lists, 0)
    assert set(a["symbol"]) <= {"B", "C"} and set(b["symbol"]) == {"C"} and (a["t_in"] == 115 * e.DMS).all()
