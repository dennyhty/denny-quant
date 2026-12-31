import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from research import shortterm_1r as m  # noqa: E402

T0 = m.ms("2025-01-01")
NOFUND = (np.array([0]), np.array([0.0]))


def flat(o, h, l, c=None):
    o, h, l = (np.array(x, float) for x in (o, h, l))
    c = o if c is None else np.array(c, float)
    n = len(o)
    return m.Bars(T0 + np.arange(n) * m.STEP, o, h, l, c, np.ones(n), np.ones(n), np.zeros(n))


def one(b, side=1, d=0.01, i=1, x=4, sym="XXXUSDT", slip=3e-4, fund=NOFUND, **kw):
    cols = {k: v for k, v in kw.items() if k not in ("tp_on", "maker_entry")}
    opts = {k: v for k, v in kw.items() if k in ("tp_on", "maker_entry")}
    c = pd.DataFrame({"i": [i], "x": [x], "side": [side], "d": [d], **{k: [v] for k, v in cols.items()}})
    return m.simulate(b, sym, c, fund, slip, **opts).iloc[0]


def quiet(n=6, **change):
    o, h, l = [100.0] * n, [100.0] * n, [100.0] * n
    for k, v in change.items():
        {"o": o, "h": h, "l": l}[k[0]][int(k[1:])] = v
    return flat(o, h, l)


# ---------------------------------------------------------------- 出場

def test_same_bar_both_sides_is_stop():
    r = one(quiet(h2=102, l2=98))
    assert r["kind"] == 1 and r["amb"] and r["gross_bp"] == pytest.approx(-100)
    r = one(quiet(h2=102, l2=98), side=-1)
    assert r["kind"] == 1 and r["amb"] and r["gross_bp"] == pytest.approx(-100)


def test_touching_take_profit_is_not_a_fill():
    tp_long, tp_short = 100.0 * (1 + 0.01), 100.0 * (1 - 0.01)
    assert one(quiet(h2=tp_long))["kind"] == 0
    assert one(quiet(h2=tp_long + 0.01))["kind"] == 2
    assert one(quiet(l2=tp_short), side=-1)["kind"] == 0
    r = one(quiet(l2=tp_short - 0.01), side=-1)
    assert r["kind"] == 2 and r["gross_bp"] == pytest.approx(100)


def test_touching_stop_is_a_fill():
    assert one(quiet(l2=100.0 * (1 - 0.01)))["kind"] == 1


def test_gap_through_stop_fills_at_open():
    r = one(quiet(o2=95, h2=95, l2=95))
    assert r["kind"] == 1 and r["gross_bp"] == pytest.approx(-500)
    r = one(quiet(o2=105, h2=105, l2=105), side=-1)
    assert r["kind"] == 1 and r["gross_bp"] == pytest.approx(-500)


def test_time_exit_at_open_of_cap_bar_and_exit_times():
    b = quiet(o4=100.5, h4=100.5)
    r = one(b)
    assert r["kind"] == 0 and r["gross_bp"] == pytest.approx(50) and r["hold"] == 3 and r["t_exit"] == b.t[4]
    r = one(quiet(h2=103))
    assert r["kind"] == 2 and r["t_exit"] == b.t[3] and r["free_t"] == b.t[3] and r["hold"] == 2


def test_data_ends_before_cap_exits_at_last_close():
    r = one(flat([100, 100, 100], [100, 100, 101], [100, 100, 100], c=[100, 100, 100.4]), x=10, d=0.02)
    assert r["kind"] == 0 and r["gross_bp"] == pytest.approx(40)


def test_no_take_profit_variant():
    assert one(quiet(h2=103), tp_on=False)["kind"] == 0


def test_resting_order_fill_bar_rules():
    """W：成交那根碰到止損算止損；止盈從下一根才看。"""
    b = quiet(h1=103)
    assert one(b, entry=100.0, maker_entry=True)["kind"] == 0
    assert one(quiet(h2=103), entry=100.0, maker_entry=True)["kind"] == 2
    r = one(quiet(h1=103, l1=98), entry=100.0, maker_entry=True)
    assert r["kind"] == 1 and r["amb"]


def test_double_fill_is_minus_one_r():
    r = one(quiet(h1=110, l1=90), entry=97.0, maker_entry=True, double=True)
    assert r["r_net"] == pytest.approx(-1) and r["r_slip2"] == pytest.approx(-1) and r["kind"] == 1
    assert r["hold"] == 1 and r["t_exit"] == T0 + 2 * m.STEP


@pytest.mark.parametrize("d,want", [(0.01, 0.569), (0.015, 0.547), (0.02, 0.535), (0.03, 0.524)])
def test_costs_give_break_even_of_spec_table(d, want):
    win = one(quiet(h2=100 * (1 + d) + 0.01), d=d)
    loss = one(quiet(l2=100 * (1 - d)), d=d)
    p = -loss["r_net"] / (win["r_net"] - loss["r_net"])
    assert round(p, 3) == want
    assert p == pytest.approx(win["be"])
    assert m.breakeven(d, 3e-4) == pytest.approx(p)


def test_cost_components():
    assert one(quiet(h2=103))["net_bp"] == pytest.approx(100 - 5 - 2 - 3)
    assert one(quiet(l2=98))["net_bp"] == pytest.approx(-100 - 10 - 3 - 6)
    assert one(quiet())["net_bp"] == pytest.approx(-10 - 6)
    r = one(quiet(l2=98))
    assert r["r_slip2"] == pytest.approx((r["net_bp"] - 9) / 100)
    assert one(quiet(h2=103), entry=100.0, maker_entry=True)["net_bp"] == pytest.approx(100 - 4)
    assert m.slip_of("W1", "BTCUSDT") == 1e-4 and m.slip_of("W1", "SOLUSDT") == 3e-4 and m.slip_of("P1", "SOLUSDT") == 10e-4


def test_funding_only_when_settlement_crossed_while_held():
    at = lambda k: (np.array([T0 + k * m.STEP]), np.array([0.001]))
    assert one(quiet(), fund=at(2))["fund_bp"] == pytest.approx(-10)
    assert one(quiet(), side=-1, fund=at(2))["fund_bp"] == pytest.approx(10)
    assert one(quiet(), fund=at(1))["fund_bp"] == 0           # 進場那一刻的結算不算
    assert one(quiet(h2=103), fund=at(3))["fund_bp"] == 0     # 第 2 根盤中已出場
    assert one(quiet(h2=103), fund=at(2))["fund_bp"] == pytest.approx(-10)


def test_one_position_per_coin():
    tr = pd.DataFrame({"symbol": ["a", "a", "a", "b"], "t_in": [0, 5, 10, 5], "free_t": [10, 20, 30, 40]})
    assert m.one_at_a_time(tr)[["symbol", "t_in"]].values.tolist() == [["a", 0], ["a", 10], ["b", 5]]


def test_l1_picks_three_most_lagging():
    tr = pd.DataFrame({"symbol": list("abcde"), "shock_t": 0, "score": [1, 5, 3, 4, 2], "t_in": 1, "free_t": 9})
    assert sorted(m.pick_l1(tr)["symbol"]) == ["b", "c", "d"]


def test_segments_split_on_long_gaps_only():
    t = np.r_[np.arange(10), np.arange(20, 30), np.arange(1000, 1010)] * m.STEP + T0
    a = np.ones(len(t))
    assert [len(x.t) for x in m.segments(t, a, a, a, a, a, a, a)] == [30, 10]


# ---------------------------------------------------------------- 偷看

N = 288 * 60
CUT_LO, CUT_HI = 288 * 25, 288 * 55


def noise(rng, n=N, jumps=True):
    vol = 0.002 * np.where(rng.random(n) < (0.01 if jumps else 0), 8, 1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1, n) * vol))
    o = np.r_[100, c[:-1]]
    q = rng.lognormal(10, 1, n) * np.where(rng.random(n) < 0.05, 30, 1)
    p = rng.normal(0, 3e-3, n)
    return [o, np.maximum(o, c) * 1.0005, np.minimum(o, c) * 0.9995, c, q, q * rng.random(n), p]


def world(seed=1, cut=None):
    """5 分 K、每小時掛單深度。cut（毫秒）之後（含那根）的所有資料換成另一條隨機序列。"""
    a, alt = noise(np.random.default_rng(seed)), noise(np.random.default_rng(seed + 100))
    t = T0 + np.arange(N) * m.STEP
    if cut is not None:
        a = [np.where(t >= cut, y, x) for x, y in zip(a, alt)]
    b = m.Bars(t, *a)
    hours = T0 + np.arange(N // 12) * m.HOUR_MS
    dep = lambda s: np.random.default_rng(s).lognormal(10, .3, (len(hours), 4))
    x = dep(seed + 1)
    if cut is not None:
        x = np.where((hours >= cut)[:, None], dep(seed + 101), x)
    return b, pd.DataFrame(x, index=hours, columns=["p-5", "p-1", "p1", "p5"])


def signals(name, w, btc):
    b, depth = w
    if name == "P":
        r = m.p_signals(b, 0.005)
    elif name == "P2dev":
        i = np.arange(1, len(b.t))
        r = pd.DataFrame({"i": i, "side": 1, "d": m.p_dev(b)[i - 1]})
    elif name == "W":
        r = m.w_orders(b, 3.0).rename(columns={"buy": "side", "sell": "score"})
    elif name == "N":
        r = m.n_signals(b, 2, True)
    elif name == "L":
        r = m.l_scores(b, [btc[0]], m.btc_shocks([btc[0]], 4))
    else:
        r = m.d_signals(b, depth, 2.0)
    cols = [c for c in ("i", "side", "d", "score") if c in r]
    return r[cols].astype(float).sort_values("i").reset_index(drop=True)


def leaky(w):
    """故意改壞：資料往前挪，等於每個時刻都看到未來（5 分 K 挪一根、每小時檔用標 T 的那列）。"""
    b, depth = w
    n = len(b.t)
    nxt = lambda x: np.r_[x[1:], x[-1]]
    bad = m.Bars(b.t, nxt(b.o), nxt(b.h), nxt(b.l), nxt(b.c), nxt(b.q), nxt(b.b), nxt(b.p))
    assert len(bad.t) == n
    return bad, depth.set_axis(depth.index - m.HOUR_MS)


def check_same_up_to_cut(name, make):
    """逐筆：把該筆進場時間起的全部資料換掉，到它為止的訊號列必須一模一樣。回傳檢查了幾筆。"""
    base, btc = make(world(1)), make(world(7))
    full = signals(name, base, btc)
    at = full["i"].astype(int)
    at = at[(at > CUT_LO) & (at < CUT_HI)]
    assert len(at) >= 5, f"{name} 樣本太少"
    picks = at.iloc[:: max(1, len(at) // 12)]
    for i in picks:
        cut = T0 + i * m.STEP
        got = signals(name, make(world(1, cut)), make(world(7, cut)))
        pd.testing.assert_frame_equal(full[full["i"] <= i].reset_index(drop=True), got[got["i"] <= i].reset_index(drop=True))
    return len(picks)


NAMES = ["P", "P2dev", "W", "N", "L", "D"]


@pytest.mark.parametrize("name", NAMES)
def test_no_lookahead(name):
    assert check_same_up_to_cut(name, lambda w: w) >= 5


@pytest.mark.parametrize("name", NAMES)
def test_lookahead_check_catches_a_broken_version(name):
    with pytest.raises(AssertionError):
        check_same_up_to_cut(name, leaky)


# ---------------------------------------------------------------- 機器學習

def ml_world(cut=None, shift=False):
    syms = ["BTCUSDT", "AAAUSDT", "BBBUSDT"]
    coins = {}
    for k, s in enumerate(syms):
        b, depth = world(11 + k, cut)
        rng, alt = np.random.default_rng(50 + k), np.random.default_rng(150 + k)
        hours = depth.index.to_numpy()

        def hourly(cols):
            x = rng.lognormal(3, .2, (len(hours), len(cols)))
            y = alt.lognormal(3, .2, (len(hours), len(cols)))
            if cut is not None:
                x = np.where((hours >= cut)[:, None], y, x)
            return pd.DataFrame(x, index=hours, columns=cols)
        met, spot = hourly(["oi", "account_ratio", "top_position_ratio"]), hourly(["q", "b"])
        ft = hours[::8]
        rate = rng.normal(0, 1e-4, len(ft))
        if cut is not None:
            rate = np.where(ft >= cut, alt.normal(0, 1e-3, len(ft)), rate)
        if shift:
            b, depth = leaky((b, depth))
            met, spot = (x.set_axis(x.index - m.HOUR_MS) for x in (met, spot))
        coins[s] = {"bars": [b], "metrics": met, "depth": depth, "spot": spot, "fund": (ft, rate)}
    months = set(m.month_of(T0 + np.arange(0, N, 288) * m.STEP))
    return coins, {s: months for s in syms}


def test_ml_features_no_lookahead_and_broken_version_fails():
    ml = pytest.importorskip("research.shortterm_1r_ml")
    full = ml.feature_frame(*ml_world())
    assert len(ml.FEATURES) == len([c for c in full.columns if c in ml.FEATURES])
    assert full[ml.FEATURES].notna().mean().min() > 0.3
    times = np.sort(full["t"].unique())
    picks = times[(times > T0 + CUT_LO * m.STEP) & (times < T0 + CUT_HI * m.STEP)][::97][:8]
    for shift in (False, True):
        base = full if not shift else ml.feature_frame(*ml_world(shift=True))
        bad = 0
        for T in picks:
            got = ml.feature_frame(*ml_world(cut=int(T), shift=shift))
            a, b = (x[x["t"] == T].sort_values("symbol")[["symbol"] + ml.FEATURES].reset_index(drop=True) for x in (base, got))
            assert len(a) == 3
            bad += not a.equals(b)
        assert bad == (len(picks) if shift else 0)


def test_training_rows_exit_before_test_quarter():
    ml = pytest.importorskip("research.shortterm_1r_ml")
    q = m.ms("2023-01-01")
    t_exit = np.array([q - 1, q, q + 1, q - 10])
    assert ml.train_mask(t_exit, q).tolist() == [True, False, False, True]


def test_ml_walk_forward_smoke():
    pytest.importorskip("lightgbm")
    ml = pytest.importorskip("research.shortterm_1r_ml")
    rng = np.random.default_rng(0)
    t = np.sort(rng.integers(m.ms("2022-01-01"), m.ms("2023-07-01"), 20_000))
    f = pd.DataFrame(rng.normal(size=(len(t), len(ml.FEATURES))), columns=ml.FEATURES).assign(t=t, symbol="X")
    lab = {s: (rng.random(len(t)) < .5, t + 12 * m.HOUR_MS) for s in (1, -1)}
    pred = ml.walk_forward(f, lab, quarters=["2023Q1", "2023Q2"], rounds=5, min_leaf=200)
    early = f["t"] < m.ms("2023-01-01")
    assert np.isnan(pred[1][early]).all() and np.isfinite(pred[1][~early]).all()


def test_choose_side_takes_larger_excess():
    ml = pytest.importorskip("research.shortterm_1r_ml")
    side = ml.choose(np.array([.60, .70, .50, np.nan]), np.array([.65, .60, .50, np.nan]), np.full(4, .55), 3)
    assert side.tolist() == [-1, 1, 0, 0]


def test_w_fill_needs_trade_through():
    od = pd.DataFrame({"i": [1], "buy": [97.0], "sell": [103.0], "d": [0.01]})
    assert len(m.w_fills(quiet(20, l3=97.0, h4=103.0), od, 96)) == 0  # 只碰到不算
    r = m.w_fills(quiet(20, l3=96.9), od, 96).iloc[0]
    assert (r["i"], r["side"], r["entry"], r["double"]) == (3, 1, 97.0, False)
    assert m.w_fills(quiet(20, l5=96, h5=104), od, 96).iloc[0]["double"]
    assert len(m.w_fills(quiet(20, l13=90), od, 96)) == 0  # 只掛 1 小時（第 1～12 根）


def test_p2_exits_next_bar_after_premium_returns():
    dev = np.array([-1, -1, -1, 0.1, -1, -1, -1, -1.0])
    assert m.p2_exit(dev, np.array([1]), 6).tolist() == [4]
    assert m.p2_exit(dev, np.array([4]), 2).tolist() == [6]


def test_minute_entry_uses_only_minutes_after_entry():
    b = quiet()
    t = b.t[1] + np.arange(5) * 60_000
    m1 = {"t": t, "o": np.array([99, 100.5, 100, 100, 100.0]), "h": np.array([200, 101, 100.2, 100, 100.0]), "l": np.array([1, 100, 99.5, 100, 100.0])}
    r = m.minute_entry(b, np.array([1, 2]), m1)
    assert r.iloc[0].tolist() == [100.5, 100.5, 101, 99.5]
    assert np.isnan(r.iloc[1]["entry"])
