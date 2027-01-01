"""research/books_papers：手算交易、成本、日期規則、沒有偷看未來。"""

import numpy as np
import pandas as pd
import pytest

from research import books_papers as bp
from research import tradfi_swing as ts


def walk(n, seed, start="2012-01-02", vol=0.01):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    o = np.r_[100, c[:-1]] * np.exp(rng.normal(0, vol / 3, n))
    h, lo = np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996
    ix = pd.bdate_range(start, periods=n + n // 40)
    ix = ix.delete(np.arange(20, len(ix), 41)[:n // 40])[:n]      # 每 41 天抽掉一天當假日
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, ix)


@pytest.fixture(scope="module")
def px():
    names = set(bp.MULTI) | {"SPY", "TLT", "^VIX", *bp.td.STOCKS[:25]}
    return {s: walk(2000, i) for i, s in enumerate(sorted(names))}


def test_opex_and_holiday_dates():
    ix = pd.bdate_range("2024-03-01", "2024-07-31").difference(pd.DatetimeIndex(["2024-03-29", "2024-06-19", "2024-07-04"]))
    got = [(ix[a].strftime("%m-%d"), ix[b].strftime("%m-%d")) for a, b in bp.opex_index(ix)]
    assert got[0] == ("03-08", "03-15") and got[3] == ("06-14", "06-21")
    assert [ix[i].strftime("%m-%d") for i in bp.holiday_index(ix)] == ["03-28", "06-18", "07-03"]


def test_fomc_days_are_midweek_and_unique():
    d = pd.DatetimeIndex(bp.FOMC)
    assert d.is_monotonic_increasing and d.is_unique
    assert set(d.dayofweek) <= {2, 3} and (pd.Series(1, d).groupby(d.year).size().loc[2014:2019] == 8).all()


def test_ibs_trade_by_hand():
    d = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}, pd.bdate_range("2020-01-01", periods=30))
    d.iloc[25, d.columns.get_loc("close")] = 99.1            # IBS 0.05
    tr, _ = bp.swing(bp.build_a6, {})({s: d for s in bp.ETFS})
    t = tr[tr["symbol"] == "SPY"]
    assert len(t) == 1 and t["sig_t"].iloc[0] == d.index[25] and t["exit_t"].iloc[0] == d.index[26]
    atr = ts.atr20(d).iloc[25]
    assert t["r"].iloc[0] == pytest.approx(0.9 / (3 * atr))


def test_intraday_cost():
    t = bp.intraday("X", -1, pd.Timestamp("2020-01-01"), 100.0, 98.0, 0.02)
    assert (t["r"], t["r_net"], t["r_slip2"]) == (pytest.approx(1.0), pytest.approx(0.9), pytest.approx(0.85))


def test_trail_exit_long_and_short():
    atr = np.ones(6)
    assert bp.trail_exit(np.array([10, 12, 15, 13, 12, 20.0]), 0, 1, atr, 3) == 4
    assert bp.trail_exit(np.array([10, 8, 5, 7, 8, 1.0]), 0, -1, atr, 3) == 4
    assert bp.trail_exit(np.array([10, 11, 12, 13, 14, 15.0]), 0, 1, atr, 3) == 5


@pytest.mark.parametrize("name", [n for n in bp.SWING] + ["C1", "C3", "A9"])
def test_future_does_not_change_entries(px, name):
    """砍掉最後 200 天，之前就進場且已出場的交易必須完全相同。"""
    cut = px["SPY"].index[1800]

    def run(p):
        if name == "A9":
            return bp.run_a9(p, 0.3)[0]
        if name in bp.TREND:
            return bp.run_trend(name, p, **bp.TREND[name][0])[0]
        build, kws = bp.SWING[name]
        return bp.swing(build, kws[0])(p)[0]
    full, part = run(px), run({s: d[d.index <= cut] for s, d in px.items()})
    lim = cut - pd.Timedelta(days=70)      # 比最長持有的月線組更早，兩邊都已出場
    if name in bp.TREND:
        part = part[part["exit_t"] < cut]
    a, b = (x[(x["sig_t"] < lim)].sort_values(["sig_t", "symbol"]) for x in (full, part))
    if name in bp.TREND:
        a = a[a["exit_t"] < cut]
    assert len(a) > 3
    assert a[["symbol", "side", "sig_t"]].to_numpy().tolist() == b[["symbol", "side", "sig_t"]].to_numpy().tolist()
    np.testing.assert_allclose(a["r_net"], b["r_net"])


class FakeMat:
    pass


def crypto(n=160, seed=3, m=3):
    days = pd.date_range("2020-01-01", periods=n, tz="UTC")
    syms = ["AAAUSDT", "BTCUSDT", "ETHUSDT"][:m]
    data = {}
    for i, s in enumerate(syms):
        d = walk(n, seed + i, vol=0.03)
        d["open"] = np.r_[100, d["close"].to_numpy()[:-1]]
        d["high"], d["low"] = np.maximum(d["open"], d["close"]) * 1.01, np.minimum(d["open"], d["close"]) * 0.99
        data[s] = d.assign(time=days).reset_index(drop=True)
    p = FakeMat()
    p.days, p.syms, p.fund, p.adv = days, syms, np.full((n, m), 1e-4), np.full((n, m), 1e9)
    mat = FakeMat()
    mat.p, mat.pool_day = p, np.ones((n, m), bool)
    return bp.Crypto(mat, data)


def test_crypto_trade_hand():
    g = crypto()
    t = g.trade(0, 50, 53, 1, g.c[50, 0], g.c[53, 0], 0.1)
    gross = (g.c[53, 0] / g.c[50, 0] - 1) / 0.1
    # 3 天費率 3bp、手續費 10bp、滑價 2bp
    assert t["r"] == pytest.approx(gross)
    assert t["r_net"] == pytest.approx(gross - (3e-4 + 1e-3 + 2e-4) / 0.1)
    assert t["r_slip2"] == pytest.approx(t["r_net"] - 2e-4 / 0.1)
    # 避險腿：多 A 空 BTC，兩邊費率抵銷，成本兩倍
    h = g.trade(0, 50, 53, 1, g.c[50, 0], g.c[53, 0], 0.1, hedge=True)
    rel = g.c[53, 0] / g.c[50, 0] - g.c[53, 1] / g.c[50, 1]
    assert h["r_net"] == pytest.approx((rel - 2e-3 - 4e-4) / 0.1)


def test_g1_uses_yesterday_only_and_fills_at_level():
    g = crypto()
    tr, ctl = bp.run_g1(g, 0.5, np.random.default_rng(0))
    assert len(tr) > 50 and all(len(c) == 5 * len(tr) for c in ctl)
    t = tr.iloc[20]
    i, j = int(t["i"]), int(t["j"])
    lvl = g.o[i, j] + t["side"] * 0.5 * (g.h[i - 1, j] - g.l[i - 1, j])
    assert t["side"] == np.sign(g.c[i - 1, j] - g.c[i - 5:i, j].mean())
    assert t["r"] == pytest.approx(t["side"] * (g.c[i, j] / lvl - 1) / (g.atr[i - 1, j] / lvl))


def test_g2_never_trades_btc_and_future_free():
    g = crypto(300)
    a = bp.run_g2(g, 50)[0]
    assert len(a) and "BTCUSDT" not in set(a["symbol"])
    g2 = crypto(300)
    g2.c = g2.c.copy()
    g2.c[250:, 0] *= 1.5
    b = bp.run_g2(g2, 50)[0]
    old = lambda d: d[d["k"] < 249][["i", "k", "side", "r_net"]].to_numpy().tolist()
    assert old(a) == old(b) and old(a)


def test_gate_rejects_noise_and_requires_each_symbol_positive():
    rng = np.random.default_rng(1)
    t = pd.date_range("2018-01-01", periods=600, freq="4D")
    def book(mu):
        r = rng.normal(mu, 1, 600)
        return pd.DataFrame({"symbol": np.where(np.arange(600) % 2, "SPY", "QQQ"), "side": 1, "time": t, "exit_t": t + bp.DAY,
                             "r": r, "r_net": r, "r_slip2": r - 0.01})
    base = bp.utc(book(0))
    bad = bp.gate({"name": "B3", "main": book(0), "nb": [book(0)], "ctl": [book(0)]}, base)
    good = bp.gate({"name": "B3", "main": book(0.5), "nb": [book(0.5)], "ctl": [book(0)]}, base)
    assert not bad["passed"] and good["passed"]
    half = book(0.5)
    half.loc[half["symbol"] == "QQQ", ["r", "r_net", "r_slip2"]] -= 0.6
    assert "robust_drop_coins" in bp.gate({"name": "B3", "main": half, "nb": [half], "ctl": [book(0)]}, base)["failed"]
