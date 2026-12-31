from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from research import chart_patterns as m  # noqa: E402
from research import chart_patterns3 as m3  # noqa: E402
from tests.test_chart_patterns import T0, both, fired, path  # noqa: E402

H = m3.HMS


def test_trend_line():
    def pts(third):  # 高點 120、116、third；120→116 的線在第三點是 112
        return path((0, 110), (10, 120), (20, 106), (30, 116), (40, 102), (50, third), (60, 98), (75, 115))
    both(m3.tl_sig, pts(112), pts(110.8), 2.0, 1)
    r = fired(m3.tl_sig, pts(112), 2.0, 1)
    assert len(r) == 1 and r[0][0] == 70 and r[0][6] == 2
    assert r[0][2] == pytest.approx(97.95 - 0.1)


def test_cup_handle():
    def pts(low):
        peaks = [(10, 119.2, 121, 119.15, 120), (70, 119.33, 121, 119.3, 120)]  # 杯緣用上影線，免得下一根開盤同價
        return path((0, 112), (10, 120), (40, 100), (70, 120), (78, low), (92, 125), bars=peaks)
    both(m3.cu_sig, pts(114), pts(108), 3.0, 1)
    r = fired(m3.cu_sig, pts(114), 3.0, 1)
    assert len(r) == 1 and r[0][2] == pytest.approx(113.95 - 0.1) and r[0][5] == pytest.approx(121 - 99.95)


def test_one_two_three():
    def pts(low):
        return path((0, 110), (10, 100), (22, 110), (30, low), (40, 112))
    both(m3.w3_sig, pts(105), pts(103.5), 3.0, 1)
    r = fired(m3.w3_sig, pts(105), 3.0, 1)[0]
    assert r[2] == pytest.approx(104.95 - 0.25) and r[4] == pytest.approx(104.95 + 110.05 - 99.95)


def test_cap_three_r():
    rows = np.array([[0, 1, 98, np.nan, np.nan, 20, np.nan], [0, 1, 98, np.nan, 120, np.nan, np.nan],
                     [0, -1, 102, np.nan, 80, np.nan, np.nan], [0, 1, 98, np.nan, 104, np.nan, np.nan]], float)
    r = m3.cap3(rows, np.full(4, 100.0))
    assert r[0, 5] == 6 and r[1, 4] == 106 and r[2, 4] == 94 and r[3, 4] == 104 and np.isnan(r[0, 4])


def week(close, high=105.0, gap=False, down=False):
    n = 400
    h, lo, c, real = np.full(n, 101.0), np.full(n, 99.0), np.full(n, 100.0), np.ones(n, bool)
    h[50] = high
    h[200], c[200] = 106, close
    h[210], c[210] = 107, 106.5  # 同一週第二次不算
    if gap:
        real[20] = False
    if down:
        h, lo, c = 200 - lo, 200 - h, 200 - c
    return SimpleNamespace(t=1_735_516_800_000 + np.arange(n) * H, h=h, l=lo, c=c, real=real, atr=np.ones(n))  # 2024-12-30 是週一


@pytest.mark.parametrize("down,side", [(False, 1), (True, -1)])
def test_week_break(down, side):
    r = m3.wk_sig(week(105.2, down=down), 3.0)
    assert [(x[0], x[1], x[3]) for x in r] == [(200, side, 3.0)]
    bad = m3.wk_sig(week(104.9, down=down), 3.0)
    assert 200 not in bad[:, 0] and list(bad[:, 0]) == [210]
    assert not len(m3.wk_sig(week(105.2, gap=True, down=down), 3.0))


def day(k=17, h=102.0, lo=100.0, c=101.9, q=2.5, down=False):
    n = 20
    a = {"o": np.full(n, 100.0), "h": np.full(n, 100.5), "l": np.full(n, 99.5), "c": np.full(n, 100.0), "q": np.ones(n), "real": np.ones(n, bool)}
    a["h"][k], a["l"][k], a["c"][k], a["q"][k] = h, lo, c, q
    if down:
        a["h"], a["l"], a["c"] = 200 - a["l"], 200 - a["h"], 200 - a["c"]
    return SimpleNamespace(**a)


@pytest.mark.parametrize("down,side", [(False, 1), (True, -1)])
def test_big_volume_day(down, side):
    r = m3.df_sig(day(down=down), 2.0)
    assert [(x[0], x[1]) for x in r] == [(17, side)] and r[0][3] == pytest.approx(0.5 * (13 + 2) / 14)
    for bad in ({"c": 101.6}, {"q": 1.9}, {"h": 101.4, "c": 101.3}):
        assert not len(m3.df_sig(day(down=down, **bad), 2.0))


def pump(top, again=None):
    c = np.r_[np.full(10, 100.0), 110, 120, 130, 140, top, top - 5, top - 9, np.full(8, top - 9)]
    h, lo = c + 1, c - 1
    if again:  # 第二段：again 是第二次高點
        c = np.r_[c, again, again - 8]
        h, lo = np.r_[h, again + 1, again - 7], np.r_[lo, again - 1, again - 9]
    return SimpleNamespace(c=c, h=h, l=lo, real=np.ones(len(c), bool))


def test_pump_short():
    assert [(x[0], x[1]) for x in m3.ps_sig(pump(151), 0.5)] == [(15, -1)]
    assert not len(m3.ps_sig(pump(149), 0.5))
    assert len(m3.ps_sig(pump(151, again=215), 0.5)) == 2   # 又漲 50% 且創新高
    d = pump(151, again=215)
    d.h[-2] = 151.5  # 沒超過上一段的最高價 152
    assert len(m3.ps_sig(d, 0.5)) == 1


def series(*pts, n=120, base=0.5):
    s = pd.Series(np.full(n, base))
    for i, v in pts:
        s[i] = v
    return s


def fires(rule, p, s, side):
    d = m3.triggers(s)[m.key(rule, "1h", p)]
    return [int(t // H - 1) for t in d.loc[d["side"] == side, "t_in"]]


@pytest.mark.parametrize("side", [1, -1])
def test_breadth_thrust(side):
    f = lambda *pts: fires("BT", 0.2, series(*pts) if side > 0 else 1 - series(*pts), side)
    assert f((10, 0.2), (40, 0.8)) == [40]
    assert f((10, 0.21), (40, 0.8)) == []
    assert f((10, 0.2), (59, 0.8)) == []                      # 超過 48 小時
    assert f((10, 0.2), (40, 0.8), (42, 0.8)) == [40]         # 沒回到 20% 不再觸發
    assert f((10, 0.2), (40, 0.8), (42, 0.1), (45, 0.9)) == [40, 45]


@pytest.mark.parametrize("side", [1, -1])
def test_breadth_washout(side):
    f = lambda *pts, base=0.1: fires("BW", 0.05, series(*pts, base=base) if side > 0 else 1 - series(*pts, base=base), side)
    assert f((10, 0.2), (40, 0.05)) == [40]
    assert f((10, 0.19), (40, 0.05)) == []
    assert f((10, 0.2), (40, 0.06)) == []
    assert f((10, 0.2), (40, 0.0), (50, 0.0)) == [40]


def test_event_shift_is_common():
    tr = pd.DataFrame({"symbol": ["A", "B", "C"], "t_in": [T0, T0, T0 + H], "plan": 864, "side": 1, "risk": 0.02, "tp": 0.06})
    two = m3.controls("BT|1h|0.2", tr, 1)[1]
    sh = (two["t_in"].to_numpy() - tr["t_in"].to_numpy().repeat(5)).reshape(3, 5)
    assert (sh[0] == sh[1]).all() and (sh[0] != sh[2]).any() and (sh % (288 * m.STEP) == 0).all()
    assert (two["t_out"] - two["t_in"] == 864 * m.STEP).all()


# ---------------------------------------------------------------- 不偷看未來

def wild(seed, n=288 * 600, cut=None):
    """有暴漲暴跌、量能忽大忽小的隨機走勢；cut（含）以後換成另一條。"""
    a, b = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    fut = np.arange(n) >= (n if cut is None else cut)
    mix = lambda f: np.where(fut, f(b), f(a))
    days = n // 288
    daily = lambda f: mix(lambda g: np.repeat(f(g), 288))
    vm = np.exp(daily(lambda g: g.normal(0, 0.6, days)))
    qm = np.exp(daily(lambda g: g.normal(0, 1.0, days)))

    def jumps(g):
        x = np.zeros(days + 10)
        for d in np.flatnonzero(g.random(days) < 0.015):
            x[d:d + 5] += 0.13
            x[d + 5:d + 9] -= 0.15
        return x[:days]
    drift = daily(jumps) / 288
    vol = 0.0015 * vm
    r = mix(lambda g: g.normal(0, 1, n)) * vol + drift
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100, c[:-1]]
    wick = lambda: np.abs(mix(lambda g: g.normal(0, 1, n))) * vol * 0.7
    h, lo = np.maximum(o, c) * (1 + wick()), np.minimum(o, c) * (1 - wick())
    q = mix(lambda g: g.lognormal(10, 1, n)) * qm
    return m.Bars(T0 + np.arange(n) * m.STEP, o, h, lo, c, q, q / 2, np.zeros(n))


SYMS = [f"C{i}" for i in range(5)]
POOL = pd.DataFrame([(str(mm), s, i + 1) for mm in pd.period_range("2025-01", "2026-12", freq="M") for i, s in enumerate(SYMS)],
                    columns=["month", "symbol", "rank"])


def run(seed, cut=None):
    """5 個幣一起算廣度；回傳每個幣的全部訊號。"""
    bs = [wild(seed + 7 * i, cut=cut) for i in range(len(SYMS))]
    br = m3.breadth({s: m3.flags(b) for s, b in zip(SYMS, bs)}, POOL, min_n=5)
    trig = m3.triggers(br)
    return bs, [m3.signals(b, trig) for b in bs]


def test_no_lookahead():
    """換掉進場那根（含）以後所有幣的資料，到那裡為止的訊號必須一模一樣；每一組設定都要驗到。"""
    keys = {m.key(r, t, p) for (r, t), ps in m3.GROUPS.items() for p in ps}
    left, rng = set(keys), np.random.default_rng(0)
    for seed in range(1, 13):
        if not left:
            break
        bs, full = run(seed)
        assert set(full[0]) == keys
        cuts = {}
        for k in sorted(left):
            for b, sig in zip(bs, full):
                at = b.pos(sig[k]["t_in"])
                at = at[(at > 288 * 20) & (at < len(b.t) - 288)]
                if len(at):
                    cuts[k] = int(rng.choice(at))
                    break
        for cut in sorted(set(cuts.values())):
            lim = T0 + cut * m.STEP
            other = run(seed, cut)[1]
            for a, z in zip(full, other):
                for k in keys:
                    x, y = (d[d["t_in"] <= lim].reset_index(drop=True) for d in (a[k], z[k]))
                    pd.testing.assert_frame_equal(x, y, obj=f"{k} seed={seed} cut={cut}")
        left -= set(cuts)
    assert not left, sorted(left)
