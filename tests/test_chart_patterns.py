import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from research import chart_patterns as m  # noqa: E402
from research import chart_patterns_ml as ml  # noqa: E402

T0 = 1_735_689_600_000  # 2025-01-01 00:00 UTC
NOFUND = pd.DataFrame({"time": [0], "rate": [0.0]})


# ---------------------------------------------------------------- 手工走勢（ATR 固定 1）

def path(*pts, bars=(), vol=()):
    """(根, 價) 之間線性內插成收盤；開盤 = 前收。bars 覆寫整根 (k, o, h, l, c)，vol 覆寫量。"""
    x, y = zip(*pts)
    c = np.interp(np.arange(x[-1] + 1), x, y)
    o = np.r_[c[0], c[:-1]]
    h, lo, q = np.maximum(o, c) + 0.05, np.minimum(o, c) - 0.05, np.ones(len(c))
    for k, *v in bars:
        o[k], h[k], lo[k], c[k] = v
    for k, v in vol:
        q[k] = v
    return o, h, lo, c, q, np.ones(len(c))


def mirror(a):
    o, h, lo, c, q, atr = a
    return 200 - o, 200 - lo, 200 - h, 200 - c, q, atr


def fired(fn, a, p, side):
    return [r for r in fn(*a, p) if r[1] == side]


def both(fn, good, bad, p, side):
    """該出現的要出現、幾乎一樣的不能出現；鏡像後方向相反也一樣。"""
    assert fired(fn, good, p, side)
    assert not fired(fn, bad, p, side)
    assert fired(fn, mirror(good), p, -side)
    assert not fired(fn, mirror(bad), p, -side)


def test_double_top():
    pts = lambda h2: path((0, 105), (10, 100), (30, 110), (40, 106), (50, h2), (70, 100))
    both(m.dt_sig, pts(110), pts(112), 3.0, -1)
    r = fired(m.dt_sig, pts(110), 3.0, -1)[0]
    assert r[2] == pytest.approx(110.15) and r[4] == pytest.approx(105.95 - (110.05 - 105.95))


def test_head_and_shoulders():
    pts = lambda head: path((0, 105), (8, 100), (16, 108), (24, 104), (32, head), (40, 104), (48, 108), (65, 96))
    both(m.hs_sig, pts(112), pts(108.5), 2.0, -1)


def test_triangle_needs_volume():
    def tri(v):
        return path((0, 100), (8, 90), (18, 110), (28, 92), (38, 108), (48, 94), (66, 112), vol=[(k, v) for k in range(58, 67)])
    both(m.tr_sig, tri(5.0), tri(1.0), 2.0, 1)


def test_flag_retrace_limit():
    pts = lambda low: path((0, 100), (30, 100), (36, 108), (41, low), (46, 107), (48, 109.5))
    both(m.fl_sig, pts(106), pts(104), 5.0, 1)
    r = fired(m.fl_sig, pts(106), 5.0, 1)[0]
    assert r[5] == pytest.approx(108.05 - 99.95)  # 旗桿長


def test_false_break():
    base = lambda close: path((0, 100), (60, 100), bars=[(5, 100, 103, 99.9, 100)] + [(30, 100, 104, 99.9, close)]
                              + [(k, close, close + .05, close - .05, close) for k in (31, 32)])
    both(m.fb_sig, base(102), base(103.5), 28, -1)


ZIG = [(0, 103), (6, 100), (12, 106), (18, 100), (24, 106), (30, 100), (36, 106)]


def test_support_needs_three_touches():
    hammer = (50, 101.5, 101.9, 99.9, 101.8)
    good = path(*ZIG, (44, 103), (49, 101.5), (55, 103), bars=[hammer])
    bad = path(*ZIG[:5], (30, 102.5), (36, 106), (44, 103), (49, 101.5), (55, 103), bars=[hammer])  # 底部只碰兩次
    both(m.sr_sig, good, bad, 3, 1)


def test_breakout_retest():
    def rt(dip):
        return path(*ZIG, (40, 104), (46, 108), (49, dip), (52, 109), bars=[(50, 106.1, 107.2, 106.0, 107.0)])
    good = path(*ZIG, (40, 104), (46, 108), (49, 106.6), (55, 108), bars=[(50, 106.2, 107.2, 106.0, 107.0)])
    bad = path(*ZIG, (40, 104), (46, 108), (49, 105.0), (55, 108), bars=[(50, 106.2, 107.2, 106.0, 107.0)])  # 回踩前先收破
    both(m.rt_sig, good, bad, 3, 1)


def test_nr7_inside_bar():
    def nr(inside_high, when):
        h = np.array([101, 101, 101, 101, 101, 101, 102, inside_high])
        lo = np.array([99, 99, 99, 99, 99, 99, 98, 99.75])
        c = np.full(8, 100.0)
        c5 = np.full(40, 100.0)
        c5[when] = 101.0
        return m.nr_sig(h, lo, c, np.full(8, 99.0), 3 * (np.arange(8) + 1), c5, 3)
    assert nr(100.25, 26) == [(26.0, 1.0, 98.0, pytest.approx(np.nan, nan_ok=True), pytest.approx(np.nan, nan_ok=True),
                              pytest.approx(np.nan, nan_ok=True), 2.0)]
    assert not nr(102.5, 26)   # 不是內包
    assert not nr(100.25, 33)  # 超過 3 根時間


def test_vwap_first_pullback():
    def run(dip_at):
        n = 30
        c = np.full(n, 101.0)
        c[dip_at] = 99.5
        o = np.full(n, 101.0)
        o[0] = 100
        h, lo = np.full(n, 101.2), np.full(n, 100.8)
        h[10] = 103
        lo[20], c[20] = 99.9, 100.5
        return m.vw_sig(o, h, lo, c, np.full(n, 100.0), np.zeros(n, np.int64), np.ones(n, bool), np.ones(n), 8)
    good = run(2)
    assert [(r[0], r[1], r[3], r[6]) for r in good] == [(20, 1, 1, 2)]
    assert not run(15)  # 前 8 根有一根收在均價下


def test_ny_anchor_and_weekend():
    t = pd.date_range("2025-03-07", "2025-03-11", freq="15min", tz="UTC")  # 跨週末與日光節約
    f = type("F", (), {"t": (t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")})
    f.t = f.t.to_numpy()
    seg, ok, nxt = m.anchors(f, "ny")
    starts = t[np.r_[False, seg[1:] != seg[:-1]]]
    assert [x.strftime("%d %H:%M") for x in starts] == ["07 14:30", "08 14:30", "09 13:30", "10 13:30"]
    assert not ok[t == pd.Timestamp("2025-03-08 16:00", tz="UTC")][0] and ok[t == pd.Timestamp("2025-03-10 16:00", tz="UTC")][0]
    assert nxt[t == pd.Timestamp("2025-03-08 16:00", tz="UTC")][0] == pd.Timestamp("2025-03-09 13:30", tz="UTC").value // 10**6


# ---------------------------------------------------------------- 模擬

def flat(o, h, lo):
    o, h, lo = (np.array(x, float) for x in (o, h, lo))
    n = len(o)
    return m.Bars(T0 + np.arange(n) * m.STEP, o, h, lo, o, np.ones(n), np.ones(n), np.zeros(n))


def run(b, side, risk=0.01, tp=0.02):
    od = pd.DataFrame({"symbol": "BTCUSDT", "t_in": [T0 + m.STEP], "t_out": [T0 + 4 * m.STEP], "side": [side], "risk": [risk], "tp": [tp]})
    return m.execute("BTCUSDT", od, b, NOFUND).iloc[0]


def test_stop_and_tp_same_bar_is_stop():
    b = flat([100] * 6, [100, 103, 100, 100, 100, 100], [100, 98, 100, 100, 100, 100])  # 進場那根就可能碰到
    r = run(b, 1)
    assert r["kind"] == 1 and r["gross_bp"] == pytest.approx(-100) and r["net_bp"] == pytest.approx(-100 - 10 - 3)


def test_gap_through_stop():
    b = flat([100, 100, 90, 90, 90, 90], [100, 100, 90, 90, 90, 90], [100, 100, 90, 90, 90, 90])
    assert run(b, 1)["gross_bp"] == pytest.approx(-1000)


def test_tp_needs_one_bp_through():
    hi = lambda x: flat([100] * 6, [100, 100, x, 100, 100, 100], [100] * 6)
    assert run(hi(102.005), 1)["kind"] == 0
    r = run(hi(102.02), 1)
    assert r["kind"] == 2 and r["gross_bp"] == pytest.approx(200) and r["net_bp"] == pytest.approx(200 - 5 - 2 - 1)
    lo = flat([100] * 6, [100] * 6, [100, 100, 97.995, 100, 100, 100])
    assert run(lo, -1)["kind"] == 0 and run(lo, -1, tp=0.0199)["kind"] == 2


def test_entry_beyond_stop_or_tp_is_skipped():
    b = flat([100, 97, 100, 100], [100, 97, 100, 100], [100, 97, 100, 100])
    s = pd.DataFrame([[T0 + m.STEP, T0 + 3 * m.STEP, 1, 100, 98, np.nan, np.nan, np.nan, 2],
                      [T0 + m.STEP, T0 + 3 * m.STEP, -1, 100, 102, np.nan, 98, np.nan, np.nan]], columns=m.SIG_COLS)
    assert m.to_orders("BTCUSDT", b, s).empty


def test_one_position_per_coin():
    b = flat([100] * 8, [100] * 8, [100] * 8)
    od = pd.DataFrame({"symbol": "BTCUSDT", "t_in": T0 + np.array([1, 2, 4]) * m.STEP, "t_out": T0 + np.array([4, 5, 6]) * m.STEP,
                       "side": [1, 1, 1], "risk": .01, "tp": .02})
    assert list(m.execute("BTCUSDT", od, b, NOFUND)["t_in"]) == [T0 + m.STEP, T0 + 4 * m.STEP]


# ---------------------------------------------------------------- 不偷看未來

def bars(n=288 * 600, seed=1, cut=None):
    """cut（含）以後換成另一條隨機走勢；以前逐根相同。"""
    rng, alt = np.random.default_rng(seed), np.random.default_rng(seed + 100)
    future = np.arange(n) >= (n if cut is None else cut)
    mix = lambda f: np.where(future, f(alt), f(rng))
    vol = 0.0015 * np.where(mix(lambda r: r.random(n)) < 0.01, 5, 1)
    r = mix(lambda g: g.normal(0, 1, n)) * vol
    c = 100 * np.exp(np.cumsum(r))
    if cut is not None:
        c[cut:] = c[cut - 1] * np.exp(np.cumsum(r[cut:]))
    o = np.r_[100, c[:-1]]
    wick = lambda: np.abs(mix(lambda g: g.normal(0, 1, n))) * vol * 0.7
    h, lo = np.maximum(o, c) * (1 + wick()), np.minimum(o, c) * (1 - wick())
    q = mix(lambda g: g.lognormal(10, 1, n))
    return m.Bars(T0 + np.arange(n) * m.STEP, o, h, lo, c, q, q / 2, np.zeros(n))


def upto(d, lim):
    return d[d["t_in"] <= lim].reset_index(drop=True)


def test_no_lookahead_rules():
    """換掉進場那根（含）以後的所有資料，到那裡為止的訊號必須一模一樣；每一組設定都要有訊號。"""
    base = bars()
    full = m.signals(base)
    assert set(full) == {m.key(r, t, p) for (r, t), ps in m.GROUPS.items() if r != "ML" for p in ps}
    rng = np.random.default_rng(0)
    cuts = []
    for k, d in full.items():
        at = base.pos(d["t_in"])
        at = at[(at > 288 * 20) & (at < len(base.t) - 288)]
        assert len(at), k
        cuts += list(rng.choice(at, min(3, len(at)), replace=False))  # 換點就在進場那根，偷看一根也抓得到
    cuts += list(rng.integers(288 * 30, 288 * 590, 5))
    for cut in sorted(set(int(c) for c in cuts)):
        lim = T0 + cut * m.STEP
        other = m.signals(bars(cut=cut))
        for k in full:
            pd.testing.assert_frame_equal(upto(full[k], lim), upto(other[k], lim), obj=f"{k} cut={cut}")


@pytest.mark.parametrize("tf", ["15m", "1h"])
def test_no_lookahead_ml_scores(tf):
    base = bars(288 * 60)
    _, _, x = ml.samples(base, tf, 4)
    kern = ml.make_kernels(tf, x[:200])
    coef = np.random.default_rng(0).normal(0, 1, (len(ml.STARTS), ml.NFEAT))
    b0 = np.zeros(len(ml.STARTS))
    full = ml.score_coin(base, tf, kern, coef, b0, T0)
    assert len(full) > 500
    for cut in (288 * 30, 288 * 30 + 12, 288 * 45 + 132):  # 都在整點
        lim = T0 + cut * m.STEP
        other = ml.score_coin(bars(288 * 60, cut=cut), tf, kern, coef, b0, T0)
        pd.testing.assert_frame_equal(upto(full, lim), upto(other, lim))


def test_ml_training_and_threshold_use_only_past(monkeypatch):
    start = T0 + 40 * 288 * m.STEP
    monkeypatch.setattr(ml, "STARTS", np.array([start]))
    monkeypatch.setattr(ml, "CUT", np.array([start - 3 * 288 * m.STEP]))
    cut = 37 * 288  # 測試開始 3 天前
    a, b = ml.train_samples(bars(288 * 60), "15m"), ml.train_samples(bars(288 * 60, cut=cut), "15m")
    assert len(a[0]) > 100 and a[0].max() + m.HOLD["15m"] * m.STEP <= T0 + cut * m.STEP
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    t = np.repeat(np.arange(3000) * 3_600_000, 3)
    sc = np.random.default_rng(0).normal(size=len(t))
    other = sc.copy()
    other[6000:] += 10
    s1, s2 = ml.sides(t, sc, 0.02, 0), ml.sides(t, other, 0.02, 0)
    assert (s1[:6000] == s2[:6000]).all() and s1[:6000].any()


def test_ml_label():
    b = flat([100] * 6, [100, 100, 103, 100, 100, 100], [100] * 6)
    y, ok = ml.label(b, np.array([1]), np.array([1.0]), 3)
    assert ok[0] and y[0] == 1
