"""research/papers_xsec.py 的測試：分列加總 = 整個組合、和 cx.run 帳務一致、不偷看、完美預知檢查。全部用合成資料。"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

import research.candidates_xsec as cx
import research.papers_xsec as px
from research.papers_xsec_data import Inputs

N_DAYS = 560
SYMS = ["BTCUSDT"] + [f"C{i:02d}USDT" for i in range(15)]


def make_inputs(seed: int = 1) -> Inputs:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2020-01-01", periods=N_DAYS, freq="D", tz="UTC")
    hours = pd.date_range("2020-01-01", periods=N_DAYS * 24, freq="h", tz="UTC")
    mkt = rng.normal(0, 0.006, len(hours))
    data, funding, flow, hourly, metrics, sup = {}, {}, {}, {}, {}, []
    for j, s in enumerate(SYMS):
        start = 24 * 200 if j >= 11 else 0                    # 五個「新上架」的幣
        r = mkt + (0 if j == 0 else rng.normal(0, 0.008, len(hours)))
        r = r + (j % 5 - 2) * 0.0003 * (j > 0)                  # 固定的橫斷面趨勢，讓 M1 有東西可選
        close = 100 * np.exp(np.cumsum(r))
        h = pd.Series(close[start:], index=hours[start:])
        hourly[s] = h
        g = h.resample("1D")
        d = pd.DataFrame({"open": g.first(), "high": g.max(), "low": g.min(), "close": g.last()})
        d["volume"] = rng.lognormal(8, 0.5, len(d))
        d["qv"] = d["volume"] * d["close"]
        d["n"] = 6
        data[s] = d.rename_axis("time").reset_index()
        ft = pd.date_range(h.index[0], h.index[-1], freq="8h")
        funding[s] = pd.DataFrame({"time": ft, "rate": rng.normal(0.0001, 0.0003, len(ft))})
        q = rng.lognormal(18, 0.4, len(d))
        flow[s] = pd.DataFrame({"time": d.index, "quote_volume": q, "trades": rng.lognormal(11, 0.3, len(d)),
                                "taker_buy_quote": q * rng.uniform(0.4, 0.6, len(d))})
        metrics[s] = pd.DataFrame({"top_position_ratio": rng.lognormal(0, 0.2, len(h)),
                                   "account_ratio": rng.lognormal(0, 0.2, len(h))}, index=h.index)
    sundays = pd.date_range("2019-06-02", days[-1].tz_localize(None), freq="W-SUN").tz_localize("UTC")
    level = {s: 1e9 for s in SYMS}
    for d in sundays:
        for j, s in enumerate(SYMS):
            level[s] *= float(np.exp(rng.normal(0.002 * (j % 4), 0.004)))
            sup.append((d, s[:-4], s[:-4].lower(), j + 1, level[s]))
    supply = pd.DataFrame(sup, columns=["date", "symbol", "slug", "rank", "supply"])
    months = sorted(set(days.strftime("%Y-%m")) | {"2021-08"})
    ranks = pd.DataFrame([(m, s[:-4], j + 1) for m in months for j, s in enumerate(SYMS)],
                         columns=["month", "symbol", "rank"])
    pool = {(s, m) for s in SYMS for m in months}
    return Inputs(data, funding, flow, hourly, metrics, supply, ranks, pool)


def corrupt(inp: Inputs, T: pd.Timestamp, seed: int = 99) -> Inputs:
    """把時間 T 之後才知道的資料全部換成垃圾。流通量快照要延後 7 天，所以 D > T - 8 天的都算未來。"""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(inp)

    def junk(df, cols, mask):
        for c in cols:
            v = df[c].to_numpy(float).copy()
            v[mask] = rng.lognormal(3, 2, int(mask.sum()))
            df[c] = v

    for s in out.data:
        d = out.data[s]
        junk(d, ["open", "high", "low", "close", "volume", "qv"], np.asarray(d["time"] >= T))
        f = out.funding[s]
        junk(f, ["rate"], np.asarray(f["time"] > T))
        junk(out.flow[s], ["quote_volume", "trades", "taker_buy_quote"], np.asarray(out.flow[s]["time"] >= T))
        h = out.hourly[s].copy()
        late = np.asarray(h.index >= T)
        h[late] = rng.lognormal(3, 2, int(late.sum()))
        out.hourly[s] = h
        junk(out.metrics[s], ["top_position_ratio", "account_ratio"], np.asarray(out.metrics[s].index >= T))
    junk(out.supply, ["supply"], np.asarray(out.supply["date"] > T - pd.Timedelta(days=8)))
    late = (out.ranks["month"] > T.strftime("%Y-%m")).to_numpy()
    out.ranks.loc[late, "rank"] = rng.permutation(out.ranks.loc[late, "rank"].to_numpy())
    out.pool = {(s, m) for s, m in out.pool if m <= T.strftime("%Y-%m") or rng.random() < 0.5}
    return out


KW = {"m1_window": (20, 26), "m2_min": 30}       # 合成資料短，訓練窗口縮小


@pytest.fixture(scope="module")
def world():
    inp = make_inputs()
    m = px.prepare(inp)
    return inp, m, px.build_scores(inp, m, **KW)


def changed(a: np.ndarray, b: np.ndarray, k: int) -> bool:
    return not np.allclose(np.nan_to_num(a[k].astype(float), nan=-12345.0),
                           np.nan_to_num(b[k].astype(float), nan=-12345.0), rtol=1e-9, atol=1e-12)


def test_every_score_ignores_data_after_rebalance(world):
    inp, m, s = world
    for k in (60, 70):
        T = m.p.days[m.reb[k]] + pd.Timedelta(days=1)
        bad = corrupt(inp, T)
        s2 = px.build_scores(bad, **KW)
        for name, v in s.items():
            for j in range(k + 1):
                assert not changed(v, s2[name], j), f"{name} 在第 {j} 週用到 T={T:%F} 之後的資料"
        # 同一個檢查要抓得到故意偷看的版本（拿下一週的分數當本週用）
        for name, v in s.items():
            if name.startswith("l"):
                continue
            assert np.isfinite(v[k + 1]).any(), name
            leaky, leaky2 = np.roll(v, -1, axis=0), np.roll(s2[name], -1, axis=0)
            assert changed(leaky, leaky2, k), f"{name} 的偷看版本沒被抓到"


def test_training_leak_is_caught(world):
    """M1、M2 把結果還不知道的週拿去訓練時，上面的檢查會抓到。"""
    inp, m, _ = world
    k = 65                    # M2 每 13 週重訓，這週剛好重訓（首次訓練在第 30+ 週）
    T = m.p.days[m.reb[k]] + pd.Timedelta(days=1)
    bad = corrupt(inp, T)
    m2 = px.prepare(bad)

    def both(leak):
        out = []
        for mm, ii in ((m, inp), (m2, bad)):
            cube = px.indicator_cube(mm, ii.data)
            feats = px.m2_features(mm, [px.x2_score(mm), px.x4_score(mm)])
            out.append((px.m1_score(mm, cube, 20, leak=leak), px.m2_score(mm, feats, min_weeks=30, every=1, leak=leak)))
        return [changed(out[0][i], out[1][i], k) for i in range(2)]

    assert both(0) == [False, False]
    assert both(1) == [True, True]


def test_rows_add_up_to_portfolio_and_match_engine(world, monkeypatch):
    """各列加總 = 組合日損益 = 現有引擎 cx.run 的日損益（含 BTC 對沖、資金費率、成本）。"""
    inp, m, s = world
    score = s["x2_7"]
    b = SYMS.index("BTCUSDT")
    picked_btc = sum(b in np.concatenate(cx.select(score[k], m.elig[k], 0.3)) for k in range(len(m.reb)))
    assert picked_btc > 0, "測試要涵蓋 BTC 自己被選進多空的情況"
    rows, day = px.simulate(m.p, m.reb, px.ls_picker(score, m.elig, 0.3))
    assert "BTCUSDT" not in set(rows["symbol"])
    assert rows["r_net"].sum() * px.RISK == pytest.approx(day["net"].sum(), rel=1e-9)
    assert rows["r_slip2"].sum() * px.RISK == pytest.approx(day["slip2"].sum(), rel=1e-9)
    assert not rows.duplicated(["symbol", "week"]).any()

    by_a = {a: k for k, a in enumerate(m.reb)}
    monkeypatch.setattr(cx, "scores", lambda p, a, sig: score[by_a[a]])
    months = {(sym, mm) for sym, mm in inp.pool}
    engine = cx.run(m.p, months, {"signal": "x", "q": 0.3})
    want = cx.daily(engine)
    got = day["net"].reindex(want.index).fillna(0.0)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=1e-12)
    assert day["net"].sum() == pytest.approx(want.sum(), rel=1e-9)


def test_short_only_identity_and_slippage_doubles(world):
    _, m, s = world
    for key in ("l1_30_180", "l2_third"):
        pick = px.picker_for(m, s, key, None)
        rows, day = px.simulate(m.p, m.reb, pick)
        assert len(rows) and (rows["side"] == -1).all()
        assert rows["r_net"].sum() * px.RISK == pytest.approx(day["net"].sum(), rel=1e-9)
        twice, _ = px.simulate(m.p, m.reb, pick, slip_mult=2.0)
        assert twice["r_net"].sum() == pytest.approx(rows["r_slip2"].sum(), rel=1e-9)
        assert (rows["r_slip2"] <= rows["r_net"] + 1e-12).all()


def test_oracle_wins_and_flipped_loses(world):
    _, m, _ = world
    res = px.sanity(m)
    assert res["oracle"]["net_r"] > 0.3
    assert res["flipped"]["net_r"] < -0.3


def test_supply_rules(world):
    inp, m, s = world
    base = s["x1_90"]
    k, j = 40, 3
    assert np.isfinite(base[k, j])
    d = m.p.days[m.reb[k]] - pd.Timedelta(days=7)
    for change in ("jump", "slug"):
        sup = inp.supply.copy()
        sel = (sup["symbol"] == SYMS[j][:-4]) & (sup["date"] == d - pd.Timedelta(days=28))
        if change == "jump":
            sup.loc[sel, "supply"] *= 3
        else:
            sup.loc[sel, "slug"] = "other-coin"
        assert np.isnan(px.x1_score(m, sup)[k, j]), change


def test_l1_excludes_unknown_listing_date(world):
    _, m, s = world
    assert not s["l1_30_180"][:, :11].any()          # 資料第一天就有的幣，上架日不明
    assert s["l1_30_180"][:, 11:].any()
