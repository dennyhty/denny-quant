"""research/multifactor.py 的測試：權重路徑和原引擎一致、不偷看、F3/F4 的限制、對照與留出幣池。全部用合成資料。"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

import research.candidates_xsec as cx
import research.multifactor as mf
import research.papers_xsec as px
from research import multifactor_holdout as mh
from research.candidates_common import RISK
from tests.test_papers_xsec import make_inputs


@pytest.fixture(scope="module")
def setup():
    inp = make_inputs()
    m = px.prepare(inp)
    rng = np.random.default_rng(0)
    oi = np.exp(np.cumsum(rng.normal(0, 0.03, m.p.close.shape), axis=0)) * 1e6
    return inp, m, oi


def test_weight_path_equals_tail_engine(setup):
    """同樣的部位改用「直接給名目」要得到一模一樣的損益（BTC 不在多空腿裡時）。"""
    _, m, _ = setup
    b = m.p.syms.index(px.HEDGE)
    score = mf.past_return(m, 28)
    score[:, b] = np.nan
    tail = px.ls_picker(score, m.elig, 0.2)

    def weights(k, a):
        lo, sh = tail(k, a)
        w = np.zeros(len(m.p.syms))
        w[lo], w[sh] = mf.unit(m.p, a)[lo], -mf.unit(m.p, a)[sh]
        return w
    r1, d1 = px.simulate(m.p, m.reb, tail)
    r2, d2 = px.simulate(m.p, m.reb, weights)
    assert len(r1) > 100
    pd.testing.assert_frame_equal(r1, r2)
    np.testing.assert_allclose(d1["net"], d2["net"])
    np.testing.assert_allclose(r2["r_net"].sum() * RISK, d2["net"].sum())


def test_weights_with_btc_rejected(setup):
    _, m, _ = setup
    w = np.zeros(len(m.p.syms))
    w[m.p.syms.index(px.HEDGE)] = 0.1
    with pytest.raises(ValueError):
        px.simulate(m.p, m.reb, lambda k, a: w)


def test_scores_do_not_see_the_future(setup):
    """改掉第 T 天之後的全部資料，T 以前的分數不能變（含 F2 的 IC 權重）。"""
    inp, m, oi = setup
    cut = m.reb[60]
    day = m.p.days[cut]
    inp2 = copy.deepcopy(inp)
    rng = np.random.default_rng(9)
    for d in (*inp2.data.values(), *inp2.flow.values()):
        late = (d["time"] > day).to_numpy()
        for c in d.columns.difference(["time", "n"]):
            d[c] = d[c].astype(float)
            d.loc[late, c] *= rng.lognormal(0, 0.5, late.sum())
    for d in inp2.funding.values():
        late = (d["time"] > day + pd.Timedelta(days=1)).to_numpy()
        d.loc[late, "rate"] = rng.normal(0, 0.01, late.sum())
    oi2 = oi.copy()
    oi2[cut + 1:] *= 3
    m2 = px.prepare(inp2)
    s1, s2 = mf.build_scores(m, inp.supply, oi)[0], mf.build_scores(m2, inp2.supply, oi2)[0]
    for k in s1:
        np.testing.assert_allclose(s1[k][:61], s2[k][:61], err_msg=k)
    assert np.isfinite(s1["eq"][:61]).any() and np.isfinite(s1["ic26"][:61]).any()
    assert not np.allclose(np.nan_to_num(s1["eq"][62:]), np.nan_to_num(s2["eq"][62:]))


def test_ic_weights_leak_is_detectable():
    ics = np.full((1, 60), -0.1)
    ics[0, 40] = 50.0
    w = mf.ic_weights(ics, 52, 26)
    assert w[40, 0] == 0 and w[41, 0] > 0          # 第 40 週的結果到第 41 週才能用
    assert mf.ic_weights(ics, 52, 26, leak=1)[40, 0] > 0
    assert (w[:26] == 0).all()


def test_composite_equal_vote_and_min_groups():
    elig = np.ones((1, 4), bool)
    g = np.full((3, 1, 4), np.nan)
    g[0, 0] = [0.3, 0.1, -0.1, -0.3]
    g[1, 0] = [0.3, 0.1, -0.1, -0.3]
    g[2, 0] = [-0.3, -0.1, 0.1, np.nan]
    s = mf.composite(g, elig)[0]
    assert np.isnan(s[3]) and s[0] > s[1] > s[2]
    assert np.isnan(mf.composite(g, elig, np.zeros((1, 3)))).all()
    only3 = mf.composite(g, elig, np.array([[0.0, 0.0, 1.0]]))[0]
    assert only3[2] > only3[1] > only3[0]


def test_band_keeps_small_moves_and_exits_ineligible(setup):
    _, m, _ = setup
    n = len(m.p.syms)
    b = m.p.syms.index(px.HEDGE)
    k0 = np.flatnonzero(m.elig.sum(axis=1) >= 15)[0]
    base = np.linspace(-0.5, 0.5, n)
    score = np.tile(base, (len(m.reb), 1))
    pick = mf.band_picker(m, score, 0.5)
    w0 = pick(k0, m.reb[k0])
    assert w0[b] == 0
    a1 = m.reb[k0 + 1]
    drift = w0 / m.p.close[m.reb[k0]] * m.p.close[a1]
    w1 = pick(k0 + 1, a1)
    u, target = mf.unit(m.p, a1), 2 * base * mf.unit(m.p, a1)
    for j in range(n):
        if j != b and m.elig[k0 + 1, j]:
            keep = abs(target[j] - drift[j]) < 0.5 * u[j]
            assert w1[j] == pytest.approx(drift[j] if keep else target[j])
    m2 = copy.copy(m)
    m2.elig = m.elig.copy()
    gone = np.flatnonzero(w0)[0]
    m2.elig[k0 + 1, gone] = False
    p2 = mf.band_picker(m2, score, 0.5)
    p2(k0, m.reb[k0])
    assert p2(k0 + 1, a1)[gone] == 0


def test_optimizer_constraints_and_cap(setup):
    _, m, _ = setup
    rng = np.random.default_rng(3)
    score = np.where(m.elig, rng.uniform(-0.5, 0.5, m.elig.shape), np.nan)
    k = np.flatnonzero(m.elig.sum(axis=1) >= 15)[5]
    a = m.reb[k]
    w = mf.optimizer_picker(m, score, cap=1e9)(k, a)
    beta = np.nan_to_num(m.p.beta[a])
    gross = np.abs(w).sum()
    assert gross > 0 and abs(w.sum()) < 1e-9 * gross and abs((w * beta).sum()) < 1e-9 * gross
    assert np.corrcoef(w[w != 0], score[k][w != 0])[0, 1] > 0
    c = mf.optimizer_picker(m, score, cap=0.4)(k, a)
    assert (np.abs(c) <= 0.4 * np.nan_to_num(mf.unit(m.p, a)) + 1e-15).all()


def test_optimizer_matches_closed_form():
    """沒有相關、沒有限制方向時 = alpha / 變異數 去掉曝險。"""
    rng = np.random.default_rng(1)
    ret = rng.normal(0, [0.01, 0.02, 0.03], (60, 3))
    alpha, ones = np.array([1.0, 0.0, -1.0]), np.ones((3, 1))
    w = mf.optimal_weights(alpha, ret, ones, 1.0)
    v = ret.var(axis=0, ddof=1)
    nu = (alpha / v).sum() / (1 / v).sum()
    np.testing.assert_allclose(w, (alpha - nu) / v)


def test_shuffle_keeps_values(setup):
    _, m, _ = setup
    s = mf.rank_weeks(mf.past_return(m, 28), m.elig)
    z = mf.shuffled(s, m.elig, np.random.default_rng(1))
    np.testing.assert_allclose(np.sort(np.nan_to_num(s, nan=9), axis=1), np.sort(np.nan_to_num(z, nan=9), axis=1))
    assert not np.allclose(np.nan_to_num(s), np.nan_to_num(z))


def test_oracle_factor_wins(setup):
    """拿下週答案當分數，四種做法都要大賺；反過來要賠。"""
    _, m, _ = setup
    y = mf.rank_weeks(mf.adjusted_next(m), m.elig)
    for kind, par in (("tail", 0.2), ("band", 0.5), ("opt", 0.5)):
        up, dn = (px.simulate(m.p, m.reb, mf.make_picker(m, z, kind, par))[0]["r_net"].mean() for z in (y, -y))
        assert up > 0.1 > 0 > dn


def test_vegas_daily_matches_site_total():
    d = mf.vegas_daily()
    import json
    total = json.loads(mf.VEGAS.read_text(encoding="utf-8"))["books"]["4H+2H"]["metrics"]["total_r"]
    assert d.sum() == pytest.approx(total, abs=1.0)


def test_holdout_pool_excludes_used_and_uses_past_snapshot():
    t = pd.date_range("2024-01-01", "2024-03-31", freq="D", tz="UTC")
    data = {s: pd.DataFrame({"time": t, "qv": q}) for s, q in (("AUSDT", 2e7), ("BUSDT", 2e7), ("CUSDT", 1e6), ("DUSDT", 2e7))}
    sup = pd.DataFrame([(d, s, r) for d, rb in (("2024-02-25", 150), ("2024-03-03", 50))
                        for s, r in (("A", 200), ("B", rb), ("C", 200), ("D", 200))], columns=["date", "symbol", "rank"])
    sup["date"] = pd.to_datetime(sup["date"], utc=True)
    pool = mh.holdout_pool(data, sup, {("DUSDT", "2024-03")}, ["2024-03"])
    assert pool == {("AUSDT", "2024-03"), ("BUSDT", "2024-03")}   # C 成交額太小、D 用過、B 用月初前的名次
