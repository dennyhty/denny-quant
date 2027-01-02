"""天馬行空 12 組：停損帳務、月相、LPPLS、代號配對、不偷看未來、演化只用已知結果的週。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("bottleneck")
import research.wild_evolve as we
import research.wild_ideas as wi


def market(c, o=None, h=None, lo=None):
    """假的 Crypto：第 0 欄是 BTC。"""
    c = np.asarray(c, float)
    n = c.shape[1]
    g = object.__new__(wi.Crypto)
    g.days = pd.date_range("2021-01-01", periods=len(c), freq="D", tz="UTC")
    g.syms, g.b = ["BTCUSDT", *(f"C{i}USDT" for i in range(1, n))], 0
    g.c, g.cff, g.o = c, c, c if o is None else np.asarray(o, float)
    g.h, g.l = (c if h is None else np.asarray(h, float)), (c if lo is None else np.asarray(lo, float))
    g.atr, g.fund, g.cf = np.full(c.shape, 5.0), np.zeros(c.shape), np.zeros(c.shape)
    g.pool = g.elig = np.ones(c.shape, bool)
    g.slip, g.last = np.zeros(c.shape), np.full(n, len(c) - 1)
    return g


def test_stop_gap_fill_and_time_exit():
    c = np.column_stack([np.full(6, 100.0), [100, 104, 125, 90, 90, 90]])
    o = c.copy()
    o[2, 1] = 120                                   # 跳空越過 115 的停損，要用 120 成交
    g = market(c, o, h=c + 1, lo=c - 1)
    t = wi.ev(g, 1, 0, 4, -1)
    assert t["k"] == 2 and t["r"] == pytest.approx(-20 / 15)
    assert t["r_net"] == pytest.approx(t["r"] - 2 * 5e-4 / 0.15)
    t = wi.ev(g, 1, 3, 2, -1)
    assert t["k"] == 5 and t["r"] == 0
    assert wi.ev(g, 1, 5, 2, -1) is None            # 最後一天沒有隔天，不能進場


def test_stop_is_not_checked_on_entry_day():
    c = np.full((4, 2), 100.0)
    h = c.copy()
    h[0, 1] = 999
    assert wi.ev(market(c, h=h), 1, 0, 2, -1)["r"] == 0


def test_new_moons_match_solar_eclipses():
    nm = wi.new_moons()
    for t in ("2020-06-21 06:41", "2024-04-08 18:21", "2026-08-12 17:37"):
        assert np.abs(nm - pd.Timestamp(t, tz="UTC")).min() < pd.Timedelta(minutes=15)


def test_lppls_recovers_bubble_and_ignores_noise():
    n, tau = 90, 89 + 10 - np.arange(90.0)
    y = 5 - 0.5 * tau ** 0.5 + 0.01 * tau ** 0.5 * np.cos(9 * np.log(tau))
    r2, tc, m, w, B, C = wi.lppls_fit(np.vstack([y, np.random.default_rng(0).normal(size=n)]))
    assert r2[0] > 0.9999 and (tc[0], m[0], w[0]) == (10, 0.5, 9)
    assert B[0] == pytest.approx(-0.5) and C[0] == pytest.approx(0.01)
    assert r2[1] < 0.5


def test_twin_names():
    assert wi.coin_name("1000PEPEUSDT") == ("PEPE", 1000) and wi.coin_name("1INCHUSDT") == ("1INCH", 1)
    assert wi.coin_name("1000000MOGUSDT") == ("MOG", 1e6) and wi.coin_name("1MBABYDOGEUSDT") == ("BABYDOGE", 1e6)
    p = wi.twin_pairs(["BAKEUSDT", "CAKEUSDT", "HYPEUSDT", "HYPERUSDT", "LUNAUSDT", "1000LUNCUSDT", "ADAUSDT", "AVAUSDT"])
    assert p == {("BAKEUSDT", "CAKEUSDT"), ("HYPERUSDT", "HYPEUSDT")}


def test_twin_signal_needs_smaller_follow_through():
    c = np.array([[100, 100, 100, 100], [100, 130, 110, 104.0]])
    g = market(c)
    g.syms = ["BTCUSDT", "BAKEUSDT", "CAKEUSDT", "TAKEUSDT"]
    side, other = wi.twin_signal(g, {("BAKEUSDT", "CAKEUSDT"), ("BAKEUSDT", "TAKEUSDT")})
    assert side[1].tolist() == [0, 0, -1, 0] and other[1].tolist() == [False, True, False, False]


def test_entropy_order_vs_noise_and_no_future():
    days = pd.date_range("2021-01-01", periods=30, freq="D", tz="UTC")
    ix = pd.date_range(days[0], periods=720, freq="h")
    noise = pd.Series(np.random.default_rng(1).normal(size=720), ix)
    p = SimpleNamespace(days=days, syms=["A", "B"])
    pats = {"A": wi.daily_patterns(pd.Series(np.arange(720.0), ix), days), "B": wi.daily_patterns(noise, days)}
    e = wi.entropy(None, p, 14, pats)
    assert e[-1, 0] == pytest.approx(0) and e[-1, 1] > 0.95
    cut = noise.copy()
    cut[ix >= days[20]] = 7.0
    e2 = wi.entropy(None, p, 14, pats | {"B": wi.daily_patterns(cut, days)})
    assert np.array_equal(e[:20], e2[:20], equal_nan=True) and e2[-1, 1] != e[-1, 1]


def test_rank_signals_by_hand_and_no_future():
    rng = np.random.default_rng(3)
    c = np.full((200, 40), 100.0)
    g, qv = market(c), rng.lognormal(size=(200, 40))
    qv[:100, 5], qv[100:, 5] = 1e6, 1e-6
    f = wi.fallen(g, qv)
    day = np.flatnonzero(f[:, 5])
    assert len(day) == 1 and 100 <= day[0] <= 107
    hist = np.arange(200)[:, None] * np.ones((1, 40))
    qv2 = qv.copy()
    qv2[150:] = rng.lognormal(size=(50, 40))
    for a, b in ((wi.fallen(g, qv), wi.fallen(g, qv2)), (wi.crowned(g, qv, hist), wi.crowned(g, qv2, hist))):
        assert np.array_equal(a[:150], b[:150])


def fake_panel(T=900, n=25, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-01-06", periods=T, freq="D", tz="UTC")
    reb = np.flatnonzero(days.dayofweek == 6)
    f = {k: rng.normal(size=(T, n)) for k in ("a", "b", "c")}
    return SimpleNamespace(p=SimpleNamespace(days=days), reb=reb, elig=np.ones((len(reb), n), bool)), f, rng


def test_evolution_finds_planted_signal_and_rejects_noise():
    m, f, rng = fake_panel()
    planted = we.evaluate(("mean", 5, "a"), f, {})[m.reb]
    y = np.nan_to_num(planted) + 0.3 * rng.normal(size=planted.shape)
    tr = np.arange(20, 120)
    best = we.evolve(m, f, y, tr, np.random.default_rng(1), pop=60, gens=4)
    assert best[0][2] > 10
    noise = we.evolve(m, f, rng.normal(size=y.shape), tr, np.random.default_rng(1), pop=60, gens=4)
    assert max(b[2] for b in noise) < 6


def test_train_weeks_end_before_year_and_ops_are_causal():
    m, f, _ = fake_panel()
    k = we.train_weeks(m, 2022)
    assert m.p.days[m.reb[k[-1]] + 7] < pd.Timestamp("2022-01-01", tz="UTC") <= m.p.days[m.reb[k[-1] + 1] + 7]
    g = {n: np.where(np.arange(900)[:, None] >= 500, 99.0, v) for n, v in f.items()}
    for e in [(op, 10, "a") for op in we.UNARY] + [("corr", 20, "a", "b"), ("add", "a", "b"), ("sub", "a", "c"), ("mul", "a", "b")]:
        assert np.array_equal(we.evaluate(e, f, {})[:500], we.evaluate(e, g, {})[:500], equal_nan=True), e


def test_gate_rejects_noise():
    rng = np.random.default_rng(5)
    t = pd.date_range("2021-01-01", periods=900, freq="D", tz="UTC")
    d = pd.DataFrame({"symbol": rng.choice(list("ABCDEFGHIJ"), 900), "side": 1, "time": t, "exit_t": t, "r": 0.0, "r_net": rng.normal(-0.02, 1, 900)})
    d["r_slip2"] = d["r_net"] - 0.01
    base = pd.DataFrame({"symbol": "V", "side": 1, "time": t, "exit_t": t, "r_net": rng.normal(size=900)})
    row, _ = wi.summary({"name": "C1", "main": d, "ctl": [d], "nb": [d]}, base)
    assert row["gate"] == "FAIL" and "family_p" in row["failed"]


def test_fitness_ignores_leading_weeks_without_enough_coins():
    """2020 年初幣太少沒有 IC：不能因此讓第一個訓練年度全部公式作廢。"""
    v = np.random.default_rng(2).normal(0.3, 1, 90)
    assert we.fitness(np.r_[np.full(40, np.nan), v]) == we.fitness(v) and we.fitness(v)[0] > 0
    assert we.fitness(-v) == (we.fitness(v)[0], -1)
    assert we.fitness(v[:30])[0] == -9
