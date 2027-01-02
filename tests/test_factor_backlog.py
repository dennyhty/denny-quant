"""research/factor_backlog.py 的公式：和逐筆慢算一致、不偷看未來、缺資料不給分。全部合成資料。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import research.factor_backlog as fb
from research.factor_library import Bars, price_factors

SYMS = ["AAAUSDT", "1000AAAUSDT", "BTCUSDT", *(f"C{i}USDT" for i in range(9))]
B = SYMS.index("BTCUSDT")


def prices(seed=0, days=420):
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0, 0.03, days)
    grp = rng.normal(0, 0.03, (days, 3))
    r = np.column_stack([mkt if s == "BTCUSDT" else mkt * rng.uniform(0.5, 1.5) + grp[:, j % 3] + rng.normal(0, 0.02, days) for j, s in enumerate(SYMS)])
    c = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), pd.date_range("2020-01-01", periods=days, tz="UTC"), SYMS)
    c.iloc[:150, 4] = np.nan                     # 中途才上架
    c.iloc[300:303, 5] = np.nan                  # 中間缺幾天
    return c


def resid(c):
    return tuple(x.to_numpy(float) for x in fb.residual(c, c["BTCUSDT"].pct_change(fill_method=None)))


def test_residual_matches_factor_library():
    c = prices()
    v = pd.DataFrame(1e6, c.index, c.columns)
    lib = price_factors(Bars(c, c * 1.01, c * 0.99, c, v, c["BTCUSDT"].pct_change(fill_method=None)))["resid_ret_5"][1]
    e = pd.DataFrame(resid(c)[0], c.index, c.columns)
    np.testing.assert_allclose(e.rolling(5, min_periods=4).sum().drop(columns="BTCUSDT"), lib.drop(columns="BTCUSDT"), atol=1e-10)


@pytest.mark.parametrize("peers,hold", [(5, 7), (3, 7), (2, 14)])
def test_peer_mom_matches_slow_version(peers, hold):
    c = prices()
    e = pd.DataFrame(resid(c)[0], columns=SYMS)
    member = np.ones(c.shape, bool)
    member[:, 6] = False                         # 不在池內不能當同儕，但自己可以有分數
    reb = np.array([60, 250, 301, 305, 419])
    got = fb.peer_mom(e.to_numpy(), member, reb, SYMS, peers, hold)
    hits = 0
    for k, a in enumerate(reb):
        for i, s in enumerate(SYMS):
            w = e.iloc[max(0, a - hold - 89):a - hold + 1]
            pool = []
            for j, z in enumerate(SYMS):
                last = e[z].iloc[a - hold + 1:a + 1]
                if j in (i, B, 6) or {s, z} == {"AAAUSDT", "1000AAAUSDT"} or last.isna().any():
                    continue
                both = w[[s, z]].dropna()
                if len(both) >= 72:
                    pool.append((np.corrcoef(both[s], both[z])[0, 1], last.sum()))
            pool = sorted((p for p in pool if p[0] > 0), reverse=True)[:peers]
            want = np.mean([x for _, x in pool]) if len(pool) == peers and i != B else np.nan
            hits += np.isfinite(want)
            np.testing.assert_allclose(got[k, i], want, atol=1e-12, err_msg=f"{a} {s}")
    assert hits > 10


def test_coskew_matches_slow_version():
    c = prices()
    e, m = resid(c)
    got = fb.coskew(e, m, np.array([100, 250, 419]), 120)
    assert np.isnan(got[0]).all()                # 窗口不夠
    for k, a in ((1, 250), (2, 419)):
        for i in range(len(SYMS)):
            d = pd.DataFrame({"e": e[a - 119:a + 1, i], "m": m[a - 119:a + 1, i]}).dropna()
            if i == B or len(d) < 96:
                if i != B:
                    assert np.isnan(got[k, i])
                continue
            u, v = d["e"] - d["e"].mean(), d["m"] - d["m"].mean()
            assert got[k, i] == pytest.approx((u * v ** 2).mean() / (np.sqrt((u ** 2).mean()) * (v ** 2).mean()))


def test_spot_share_uses_only_days_with_both_sides():
    spot, perp = np.full((40, 4), 1.0), np.full((40, 4), 3.0)
    spot[39, 1], perp[38, 1] = np.nan, 0.0       # 兩天不能用，剩下照算
    spot[38, 1] = 1e9
    spot[:, 2] = np.nan                          # 沒有現貨：不給分，不是 0
    spot[:17, 3] = np.nan                        # 30 天裡只有 23 天，不到八成
    got = fb.spot_share(spot, perp, np.array([20, 39]), 30)
    assert np.isnan(got[0]).all()
    np.testing.assert_allclose(got[1], [0.25, 0.25, np.nan, np.nan])


def test_formulas_do_not_see_the_future():
    c = prices()
    cut, reb = 400, np.array([300, 393, 400])
    bad = c.copy()
    bad.iloc[cut + 1:] *= np.random.default_rng(1).uniform(0.2, 5, bad.iloc[cut + 1:].shape)
    member = np.ones(c.shape, bool)
    for x, z in zip(*(((fb.peer_mom(e, member, reb, SYMS), fb.coskew(e, m, reb))) for e, m in (resid(c), resid(bad)))):
        assert np.isfinite(x).any()
        np.testing.assert_allclose(x, z)
    s = np.random.default_rng(2).uniform(1, 2, c.shape)
    s2 = s.copy()
    s2[cut + 1:] = 99
    np.testing.assert_allclose(fb.spot_share(s, s, reb), fb.spot_share(s2, s2, reb))
