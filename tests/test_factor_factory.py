"""research/factor_factory.py、factor_library.py 的測試：不偷看、篩選規則、埋訊號／純雜訊、非加密幣成本。全部合成資料。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import research.factor_factory as ff
import research.multifactor as mf
import research.papers_xsec as px
from research import factor_library2 as lib2
from research.factor_library import Bars, price_factors

COST = {"long": 3.0, "short": 2.0, "slip": 5}


def frames(seed=0, n=20, drift_from_skill=0.0, days=1500):
    """n 檔＋SPY 的日線；drift_from_skill > 0 時前幾檔長期比較強（動能有效）。"""
    rng = np.random.default_rng(seed)
    ix = pd.bdate_range("2014-01-01", periods=days)
    mkt = rng.normal(3e-4, 0.01, days)
    out = {}
    for j in range(n + 1):
        name = "SPY" if j == 0 else f"S{j:02d}"
        skill = np.repeat(rng.normal(0, 1, days // 100 + 1), 100)[:days] * drift_from_skill if j else 0
        r = mkt + (rng.normal(0, 0.012, days) + skill if j else 0)
        c = 100 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.004, days))
        h, lo = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.004, days))), np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.004, days)))
        out[name] = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "dollar": np.exp(rng.normal(18, 0.3, days))}, ix)
    return out


def market(fr, **kw):
    mk = ff.tradfi_market("stock", fr)
    mk.start, mk.disc_end = "2017-01-02", "2017-12-31"
    return mk


def bars_of(fr) -> Bars:
    return ff.yahoo_bars(fr, "SPY", "2014-01-01")


def test_factors_do_not_see_the_future():
    fr = frames()
    full = price_factors(bars_of(fr))
    cut = 900
    bad = {s: d.copy() for s, d in fr.items()}
    for d in bad.values():
        d.iloc[cut + 1:] = d.iloc[cut + 1:].to_numpy()[::-1] * 3
    part = price_factors(bars_of(bad))
    assert len(full) >= 90
    for k in full:
        np.testing.assert_allclose(full[k][1].iloc[:cut + 1], part[k][1].iloc[:cut + 1], rtol=1e-6, atol=1e-9, err_msg=k)


def test_every_factor_has_values_and_no_inf():
    for k, (cat, d) in price_factors(bars_of(frames())).items():
        v = d.iloc[400:].to_numpy()
        assert np.isfinite(v).mean() > (0.3 if cat == "WQ101" else 0.95), k      # 名次整段沒動時相關沒有定義
        assert not np.isinf(v).any(), k


def test_stock_scores_stop_at_friday_and_trade_on_monday():
    fr = frames()
    mk = market(fr)
    assert set(mk.weeks.dayofweek) == {0}
    k = 100
    fri = mk.weeks[k].tz_localize(None) - pd.Timedelta(days=3)
    want = fr["S03"]["close"].loc[:fri]
    j = mk.p.syms.index("S03")
    assert mk.x["ret_5"][1][k, j] == pytest.approx(want.iloc[-1] / want.iloc[-6] - 1)
    a = mk.reb[k]
    assert mk.p.close[a, j] == pytest.approx(fr["S03"]["close"].loc[mk.weeks[k].tz_localize(None)])


def test_bh_matches_hand_example():
    p = np.array([0.001, 0.02, 0.03, 0.5, np.nan, 0.9])
    assert ff.bh(p, 0.10).tolist() == [True, True, True, False, False, False]      # 門檻 .02 .04 .06 .08 .10
    assert ff.bh(np.array([0.03, 0.9, 0.9, 0.9]), 0.10).sum() == 0
    assert not ff.bh(np.array([np.nan]), 0.1).any()


def test_walk_forward_ignores_future_and_leak_is_detected():
    mk = market(frames())
    y, ranks, ics = ff.prep(mk)
    s1, _ = ff.walk_forward(mk, ranks, ics, "all")
    k0 = int(np.flatnonzero(mk.weeks >= pd.Timestamp("2018-01-01", tz="UTC"))[0])
    ics2, ranks2 = ics.copy(), ranks.copy()
    ics2[:, k0 - 1:] = -ics2[:, k0 - 1:] * 5                                       # k0-1 週的結果在 k0 才知道，多保守一週不用
    s2, _ = ff.walk_forward(mk, ranks2, ics2, "all")
    yr = mk.weeks.year == 2018
    np.testing.assert_allclose(s1[:k0], s2[:k0])
    np.testing.assert_allclose(s1[yr], s2[yr])
    s3, _ = ff.walk_forward(mk, ranks2, ics2, "all", leak=5)
    s4, _ = ff.walk_forward(mk, ranks, ics, "all", leak=5)
    assert not np.allclose(np.nan_to_num(s3[yr]), np.nan_to_num(s4[yr]))


def test_planted_momentum_found_noise_mostly_not():
    real, noise = market(frames(1, drift_from_skill=0.002)), market(frames(2))
    out = []
    for mk in (real, noise):
        _, ranks, ics = ff.prep(mk)
        out.append(ff.finish(mk, ff.screen(mk, ics, ranks), ranks).set_index("factor"))
    assert out[0].loc["ret_60", "confirmed"] and out[0].loc["ret_60", "sign"] == 1
    assert out[1]["confirmed"].sum() <= 2
    assert out[0]["distinct"].sum() <= out[0]["confirmed"].sum()


def test_dedupe_keeps_strongest_of_twins():
    c = np.array([[1, 0.9, 0.1], [0.9, 1, 0.1], [0.1, 0.1, 1]])
    assert ff.dedupe(np.array([0, 1, 2]), np.array([2.0, -3.0, 2.5]), c) == [1, 2]


def test_combine_needs_half_the_weight():
    r = np.array([[[0.5, -0.5]], [[np.nan, 0.5]], [[np.nan, 0.5]]])
    s = ff.combine(r, np.array([1.0, 1.0, -1.0]))
    assert np.isnan(s[0, 0])
    assert s[0, 1] == pytest.approx(-0.5 / 3)
    assert np.isnan(ff.combine(r, np.zeros(3))).all()


def test_oracle_wins_and_holding_cost_is_exact():
    mk = market(frames())
    y, _, _ = ff.prep(mk)
    s = ff.sanity(mk, y)
    assert s["oracle"]["net_r"] > 0.5 and s["flipped"]["net_r"] < -0.5
    # 單一多頭、beta 設 0：每天持有成本 = 多單費率 x 當天名目；空頭 = 空單費率
    mk.p.beta = np.zeros_like(mk.p.beta)
    j, b = mk.p.syms.index("S01"), mk.p.syms.index("SPY")
    mk.p.beta[:, b] = 1.0
    for sg, bp in ((1, COST["long"]), (-1, COST["short"])):
        w = np.zeros(len(mk.p.syms))
        w[j] = sg * 0.01
        rows, _ = px.simulate(mk.p, mk.reb[200:202], lambda k, a, w=w: w, start="2014-01-01", **mk.sim)
        a = mk.reb[200]
        c = mk.p.close_ff[a:a + 7, j] / mk.p.close_ff[a, j]
        assert rows["funding_r"].iloc[0] * mf.RISK == pytest.approx(-0.01 * c.sum() * bp / 1e4)
        slip = 0.01 * COST["slip"] / 1e4
        assert rows["slip_r"].iloc[0] * mf.RISK == pytest.approx(-slip, rel=0.1)


def test_hedge_holding_cost_is_on_the_net_position():
    """一多一空、beta 相同 = 對沖淨部位 0，就不該付對沖的持有成本。"""
    mk = market(frames())
    mk.p.beta = np.ones_like(mk.p.beta)
    mk.p.fund = np.zeros_like(mk.p.fund)
    w = np.zeros(len(mk.p.syms))
    i, j = mk.p.syms.index("S01"), mk.p.syms.index("S02")
    w[i], w[j] = 0.01, -0.01
    rows, _ = px.simulate(mk.p, mk.reb[200:202], lambda k, a: w, start="2014-01-01", **mk.sim)
    a = mk.reb[200]
    c = mk.p.close_ff[a:a + 7][:, [i, j]] / mk.p.close_ff[a, [i, j]]
    assert rows["funding_r"].iloc[:2].sum() * mf.RISK == pytest.approx(-0.01 * c.sum() * 2.5e-4)


def crypto_like(seed=0, days=500, n=12):
    rng = np.random.default_rng(seed)
    hrs = pd.date_range("2020-01-01", periods=days * 24, freq="h", tz="UTC")
    syms, hours, ohlc, flow = [f"C{j}" for j in range(n)], {}, {}, {}
    for s in syms:
        c = 10 * np.exp(np.cumsum(rng.normal(0, 0.006, len(hrs))))
        o = np.r_[10, c[:-1]]
        hours[s] = pd.DataFrame({"time": hrs, "open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999, "close": c,
                                 "volume": rng.uniform(1, 9, len(hrs)) * 1e4})
        d = hours[s].set_index("time")
        g = d.groupby(d.index.floor("D"))
        ohlc[s] = pd.DataFrame({"o": g["open"].first(), "h": g["high"].max(), "l": g["low"].min(), "c": g["close"].last(), "v": g["volume"].sum()})
        q = ohlc[s]["v"] * ohlc[s]["c"]
        flow[s] = pd.DataFrame({"quote_volume": q, "trades": q / rng.uniform(50, 90, days), "taker_buy_quote": q * rng.uniform(0.4, 0.6, days)})
    return syms, hours, ohlc, flow, rng


def lib2_factors(data, cut=None):
    """cut：那天之後的所有輸入都弄亂。"""
    syms, hours, ohlc, flow, _ = data
    days = ohlc[syms[0]].index
    rng = np.random.default_rng(9)
    junk = (lambda d: d) if cut is None else (lambda d: d.mul(np.where(d.index <= days[cut], 1.0, 2.5), axis=0))
    w = lambda src, k: junk(pd.DataFrame({s: src[s][k] for s in syms}))  # noqa: E731
    hs = {}
    for s in syms:
        h = hours[s].copy()
        if cut is not None:
            late = h["time"] >= days[cut] + pd.Timedelta(days=1)
            h.loc[late, ["open", "high", "low", "close", "volume"]] = h.loc[late, ["open", "high", "low", "close", "volume"]].to_numpy()[::-1]
        hs[s] = lib2.daily_from_hours(h)
    hh = {k: pd.DataFrame({s: hs[s][k] for s in syms}) for k in hs[syms[0]].columns}
    c = w(ohlc, "c")
    fund = junk(pd.DataFrame(rng.normal(0, 1e-4, c.shape), c.index, c.columns))
    oi = junk(pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.02, c.shape), axis=0)), c.index, c.columns))
    rank = pd.DataFrame(np.tile(np.arange(len(syms)) + 1.0, (len(c), 1)), c.index, c.columns)
    b = Bars(w(ohlc, "o"), w(ohlc, "h"), w(ohlc, "l"), c, w(ohlc, "v"), c["C0"].pct_change())
    return lib2.factors(b, hh, {k: w(flow, k) for k in ("quote_volume", "trades", "taker_buy_quote")}, fund, oi, rank)


def test_second_library_no_lookahead_and_has_values():
    data = crypto_like()
    a, z = lib2_factors(data), lib2_factors(data, cut=300)
    assert len(a) >= 55
    for k in a:
        np.testing.assert_allclose(a[k][1].iloc[:301], z[k][1].iloc[:301], rtol=1e-6, atol=1e-9, err_msg=k)
        assert np.isfinite(a[k][1].iloc[150:].to_numpy()).mean() > 0.95, k


def test_hours_to_day_by_hand():
    t = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    c = np.full(48, 100.0)
    c[24 + 3:] = 110.0                                   # 第二天 03:00 那根漲 10%（亞洲時段）
    h = pd.DataFrame({"time": t, "open": c, "high": c, "low": c, "close": c, "volume": 1.0}).drop(index=range(5, 24))
    d = lib2.daily_from_hours(h)
    assert d.iloc[0].isna().all()                        # 第一天只剩 5 根，不用
    assert d["asia"].iloc[1] == pytest.approx(np.log(1.1))
    assert d["us"].iloc[1] == 0 and d["rv"].iloc[1] == pytest.approx(np.log(1.1) ** 2)


def test_cross_rank_ignores_coins_not_in_the_pool_yet():
    """以後才進池的幣，不能影響現在池內的名次。"""
    b = bars_of(frames())
    b.member = pd.DataFrame(True, b.c.index, b.c.columns)
    b.member[["S18", "S19"]] = False
    a = price_factors(b)
    for d in (b.o, b.h, b.l, b.c, b.v):
        d[["S18", "S19"]] = d[["S18", "S19"]].to_numpy()[::-1] * 7
    z = price_factors(b)
    inside = [s for s in b.c if s not in ("S18", "S19")]
    for k in (k for k in a if k.startswith("wq_")):
        np.testing.assert_allclose(a[k][1][inside], z[k][1][inside], err_msg=k)


def test_monday_holiday_trades_next_open_day():
    fr = {s: d.drop(pd.Timestamp("2016-07-04")) for s, d in frames().items()}
    mk = market(fr)
    wk = mk.weeks.tz_localize(None)
    k = int(np.flatnonzero(wk == pd.Timestamp("2016-07-05"))[0])
    assert pd.Timestamp("2016-07-04") not in wk
    j = mk.p.syms.index("S03")
    c = fr["S03"]["close"].loc[:"2016-07-01"]
    assert mk.x["ret_5"][1][k, j] == pytest.approx(c.iloc[-1] / c.iloc[-6] - 1)


def test_hedge_pays_holding_cost_when_not_netted():
    """單邊部位、beta 1：對沖和部位各付一份持有成本。"""
    mk = market(frames())
    mk.p.beta, mk.p.fund = np.ones_like(mk.p.beta), np.zeros_like(mk.p.fund)
    w = np.zeros(len(mk.p.syms))
    j, b = mk.p.syms.index("S01"), mk.p.syms.index("SPY")
    w[j] = 0.01
    rows, _ = px.simulate(mk.p, mk.reb[200:202], lambda k, a: w, start="2014-01-01", **mk.sim)
    a = mk.reb[200]
    c = mk.p.close_ff[a:a + 7][:, [j, b]] / mk.p.close_ff[a, [j, b]]
    want = -0.01 * (c * mk.sim["borrow"][[j, b]]).sum()
    assert rows["funding_r"].iloc[0] * mf.RISK == pytest.approx(want)


def planted_ics(mk, disc, conf):
    """一個因子的 IC：探索期平均 disc、確認期平均 conf，其餘因子純雜訊。"""
    rng = np.random.default_rng(3)
    ics = rng.normal(0, 0.1, (len(mk.x), len(mk.reb)))
    late = mk.weeks > pd.Timestamp(mk.disc_end, tz="UTC")
    ics[0] = np.where(late, conf, disc) + rng.normal(0, 0.1, len(mk.reb))
    return ics


@pytest.mark.parametrize("disc, conf, ok", [(0.1, 0.1, True), (-0.1, -0.1, True), (0.1, -0.1, False), (0.1, 0.0, False)])
def test_confirmation_needs_same_sign_and_only_uses_later_weeks(disc, conf, ok):
    mk = market(frames())
    ranks = np.random.default_rng(0).random((len(mk.x), *mk.elig.shape)).astype(np.float32)
    t = ff.screen(mk, planted_ics(mk, disc, conf), ranks)
    assert t["found"][0] and t["pass2"][0] == ok
    late = mk.weeks > pd.Timestamp(mk.disc_end, tz="UTC")
    assert t["weeks_c"][0] == late.sum() and t["weeks_d"][0] < (~late).sum()


@pytest.mark.parametrize("t_other, weeks, ok", [(3.0, 200, True), (1.0, 200, False), (-3.0, 200, False), (np.nan, 0, False)])
def test_crypto_needs_the_third_gate(t_other, weeks, ok):
    mk = market(frames())
    mk.name = "crypto"
    ranks = np.random.default_rng(0).random((len(mk.x), *mk.elig.shape)).astype(np.float32)
    t = ff.screen(mk, planted_ics(mk, 0.1, 0.1), ranks).assign(t_other=t_other, weeks_other=weeks)
    assert ff.finish(mk, t, ranks)["confirmed"][0] == ok


def test_crypto_market_scores_stop_at_the_rebalance_close(monkeypatch):
    """第 k 週的分數用到再平衡那天收盤，不多也不少。"""
    from tests.test_papers_xsec import make_inputs

    inp = make_inputs()
    syms, hours, *_ = crypto_like(days=400, n=3)
    monkeypatch.setattr(ff, "hour_paths", lambda s: {})
    monkeypatch.setattr(ff.lib2, "load_hours", lambda p, days, s: {k: pd.DataFrame(1.0, days, s) for k in ff.lib2.daily_from_hours(hours[syms[0]]).columns})
    mk, m = ff.crypto_market(inp, extras=False)
    k = 60
    j = next(i for i in range(len(mk.p.syms)) if mk.elig[k, i])
    a, c = mk.reb[k], m.p.close[:, j]
    assert mk.weeks[k].dayofweek == 6
    assert mk.x["ret_5"][1][k, j] == pytest.approx(c[a] / c[a - 5] - 1)
    assert not mk.elig[:, mk.p.syms.index(px.HEDGE)].any()
