"""research/tradfi_swing：手算交易、成本、沒有偷看未來。"""

import numpy as np
import pandas as pd
import pytest

from research import tradfi_swing as ts
from research import tradfi_swing_data as data

IX = pd.bdate_range("2020-01-06", periods=8)


def leg(o, h, lo, c, atr=2.0, **kw):
    n = len(c)
    return ts.Leg("SPY", IX[:n], *(np.array(x, float) for x in (o, h, lo, c)), np.full(n, atr), np.zeros(n, np.int8),
                  np.full(n, n - 2), **kw)


FLAT = [100.0] * 8


def test_single_leg_time_exit_and_stop():
    g = leg(FLAT, [101] * 8, [99] * 8, [100, 100, 101, 102, 103, 104, 105, 106])
    t = ts.one_trade(g, 0, 1, False, False, end=3)
    # 1R = 3 x 2 = 6；收盤 100 進、102 出
    assert (t["exit_t"], t["reason"]) == (IX[3], "plan")
    assert t["r"] == pytest.approx(2 / 6)
    g.l[2] = 93.0                      # 盤中碰 94 止損
    t = ts.one_trade(g, 0, 1, False, False, end=3)
    assert (t["exit_t"], t["exit_px"], t["r"]) == (IX[2], 94.0, pytest.approx(-1.0))


def test_single_leg_gap_fills_at_open_both_sides():
    o = [100, 100, 90, 100, 100, 100, 100, 100]
    g = leg(o, [101] * 8, [99, 99, 89, 99, 99, 99, 99, 99], FLAT)
    assert ts.one_trade(g, 0, 1, False, False, end=4)["r"] == pytest.approx(-10 / 6)
    g = leg([100, 100, 112, 100, 100, 100, 100, 100], [101, 101, 113] + [101] * 5, [99] * 8, FLAT)
    t = ts.one_trade(g, 0, -1, False, False, end=4)
    assert (t["exit_px"], t["r"]) == (112.0, pytest.approx(-12 / 6))


def test_single_leg_next_open_entry_and_exit():
    o = [100, 101, 102, 103, 107, 100, 100, 100]
    ex = np.zeros(8, bool)
    ex[3] = True
    g = leg(o, [108] * 8, [99] * 8, FLAT, exl=ex)
    t = ts.one_trade(g, 0, 1, True, True, end=5)
    assert (t["time"], t["exit_t"], t["entry_px"], t["exit_px"]) == (IX[1], IX[4], 101.0, 107.0)
    assert t["r"] == pytest.approx((107 / 101 - 1) / (6 / 101))


def test_pair_stop_and_revert(monkeypatch):
    monkeypatch.setattr(ts, "day_no", lambda ix: np.arange(len(ix)))
    n = 25
    ix = pd.bdate_range("2020-01-06", periods=n)
    ac, bc = np.full(n, 100.0), np.full(n, 100.0)
    ac[3], bc[3] = 104.0, 99.0
    z = np.full(n, 2.5)
    d = pd.DataFrame({"ao": ac, "ac": ac, "bo": bc, "bc": bc}, index=ix)
    p = ts.Pair("a/b", "QQQ", "SPY", d, z, np.full(n, 0.02), np.zeros(n), 0, False)
    # 放空 a、多 b：第 3 天 log 比價 +0.0493 >= 0.03 止損；虧 (4% + 1%) / 3%
    t = ts.pair_trade(p, 0, -1)
    assert (t["exit_t"], t["reason"], t["risk_pct"]) == (ix[3], "stop", pytest.approx(0.03))
    assert t["r"] == pytest.approx(-(0.04 - -0.01) / 0.03)
    z[2] = 0.4                                   # 先回到 |z| <= 0.5 就出場
    p.d.iloc[2] = [99.0, 99.0, 101.0, 101.0]
    t = ts.pair_trade(p, 0, -1)
    assert (t["exit_t"], t["reason"], t["r"]) == (ix[2], "back", pytest.approx(0.02 / 0.03))


def test_short_two_etfs():
    ac = [100, 110, 120, 130, 100]
    bc = [100, 92, 88, 85, 100]
    d = pd.DataFrame({"ao": ac, "ac": ac, "bo": bc, "bc": bc}, index=IX[:5], dtype=float)
    t = ts.short_both(d, 0, 2, 0.15, ("SOXL", "SOXS"))      # 兩腿報酬 +20%、-12%，放空虧 4% 總名目
    assert (t["exit_t"], t["r"], t["reason"]) == (IX[2], pytest.approx(-0.04 / 0.15), "plan")
    d.loc[IX[2], "ac"] = 150.0                              # (50% - 12%) / 2 = 19% >= 15%，當天收盤出
    t = ts.short_both(d, 0, 4, 0.15, ("SOXL", "SOXS"))
    assert (t["exit_t"], t["r"], t["reason"]) == (IX[2], pytest.approx(-0.19 / 0.15), "stop")
    half = ts.short_both(d, 0, 4, 0.15, ("SOXL", "SOXS"), only_first=True)   # 只空多頭那一半：50%/2
    assert half["r"] == pytest.approx(-0.25 / 0.15) and len(half["legs"]) == 1


def test_uvxy_rescale():
    ix = pd.to_datetime(["2018-02-23", "2018-02-26", "2018-02-27", "2018-02-28"])
    d = pd.DataFrame({"open": [100.0, 100, 90, 135], "high": [100.0, 120, 135, 150],
                      "low": [100.0, 90, 90, 135], "close": [100.0, 90, 135, 148.5]}, ix)
    out = data.rescale_uvxy(d)
    assert out["close"].tolist() == pytest.approx([100, 92.5, 92.5 * 1.375, 92.5 * 1.375 * 1.10])  # -10%→-7.5%、+50%→+37.5%、之後不動
    assert out["high"].iloc[1] == pytest.approx(115.0)


def test_costs_double_slippage_and_shorts_never_receive_funding():
    assert ts.cost_frac("SPY", 1, 10) == pytest.approx(2 * 6e-4 + 10e-4)        # 指數多單至少 1bp/日
    assert ts.cost_frac("SPY", -1, 10) == pytest.approx(2 * 6e-4 + 7e-4)        # 費率 -0.7：空單付
    assert ts.cost_frac("QQQ", -1, 10) == pytest.approx(2 * 6e-4)               # 費率為正：空單不收
    assert ts.cost_frac("AAPL", 1, 10, 2.0) == pytest.approx(2 * 15e-4 + 30e-4)
    assert ts.cost_frac("AAPL", -1, 10) == pytest.approx(2 * 10e-4 + 20e-4)
    assert ts.cost_frac("UVXY", -1, 1) == pytest.approx(2 * 11e-4 + 11.3e-4)
    assert ts.cost_frac("JPY=X", -1, 1) == ts.cost_frac("JPY=X", 1, 1) == pytest.approx(2 * 9e-4 + 3e-4)
    for s in [*ts.FUND, "AAPL", "EWY"]:
        assert ts.funding_bps(s, -1) >= 0
    row = {"symbol": "SPY", "side": -1, "sig_t": IX[0], "time": IX[0], "exit_t": IX[4], "plan_t": IX[4], "r": 1.0,
           "risk_pct": 0.03, "reason": "plan", "entry_px": 1.0, "exit_px": 1.0}
    t = ts.add_costs([row]).iloc[0]
    assert t["r_net"] == pytest.approx(1 - (12e-4 + 4 * 0.7e-4) / 0.03)
    assert t["r_net"] - t["r_slip2"] == pytest.approx(2e-4 / 0.03)


# ---------------------------------------------------------------- 沒有偷看未來

def fake_px(n=760, seed=1):
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2018-01-01", periods=n)

    def frame(ret, level=100.0):
        c = level * np.exp(np.cumsum(ret))
        o = np.r_[level, c[:-1]] * np.exp(rng.normal(0, 0.003, n))
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004, "low": np.minimum(o, c) * 0.996, "close": c}, ix)

    px = {s: frame(rng.normal(0.0008, 0.02, n)) for s in data.SYMBOLS if s not in ("BK",)}
    for s, e in (("GC=F", "GLD"), ("SI=F", "SLV"), ("PL=F", "PPLT")):
        px[e] = px[s].copy()
    for s in ("^VIX", "^VIX3M"):
        px[s] = frame(np.diff(np.log(18 + 4 * rng.standard_normal(n + 1).clip(-2, 2))), 18.0)
    return px


def scramble(px, t, rng):
    out = {}
    for s, d in px.items():
        d = d.copy()
        m = d.index > t
        d.loc[m] = d.loc[m].to_numpy() * np.exp(rng.normal(0, 0.3, (int(m.sum()), 1)))
        out[s] = d
    return out


def upto(run, px, t, variant=False):
    """到 t 為止看得到的：訊號陣列（方向、ATR、出場條件、排序分數）和已進場的單。"""
    rows, ctx = run(px, variant)
    arrays = []
    if isinstance(ctx, dict):
        for g in ctx.values():
            k = g.ix.searchsorted(t, "right")
            arrays += [x[:k] for x in (g.sig, g.atr, g.c, g.exl, g.exs, g.prio) if x is not None]
    elif isinstance(ctx, ts.Pair):
        k = ctx.d.index.searchsorted(t, "right")
        arrays += [ctx.sig[:k], ctx.z[:k], ctx.sd[:k], ctx.d.to_numpy()[:k]]
    signals = {(r["symbol"], r["side"], r["sig_t"]) for r in rows if r["time"] <= t}
    prices = sorted((r["symbol"], r["time"], r["entry_px"]) for r in rows if r["time"] <= t and np.isfinite(r["entry_px"]))
    return arrays, signals, prices


@pytest.mark.parametrize("name", list(ts.configs()))
def test_no_look_ahead(name):
    px = fake_px()
    run = ts.configs()[name][0]
    rows, _ = run(px)
    assert rows, "假資料要有交易，這個測試才有意義"
    days = sorted({r["sig_t"] for r in rows})
    rng = np.random.default_rng(2)
    for t in days[:: max(1, len(days) // 8)]:
        a, b = upto(run, px, t), upto(run, scramble(px, t, rng), t)
        for x, y in zip(a[0], b[0]):
            np.testing.assert_array_equal(x, y)
        assert a[1:] == b[1:]
