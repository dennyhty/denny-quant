"""research/coin_fit.py：檢驗本身要抓得到真的配對，沒有配對時不能亂說有。"""

import numpy as np
import pytest

from research import coin_fit as cf


def _fake(fit: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    ns, nc, n = 60, 30, 400_000
    d = {"s": rng.integers(0, ns, n).astype(np.int16), "c": rng.integers(0, nc, n).astype(np.int16),
         "m": rng.integers(0, 83, n).astype(np.int16), "side": rng.choice([-1, 1], n).astype(np.int8)}
    d["xm"] = d["m"]
    likes = rng.random((ns, nc)) < 0.2
    market = rng.normal(0, 0.5, 84)          # 每月行情：所有幣一起好壞，不能被當成配對
    d["r"] = (rng.normal(0, 1.5, n) + market[d["m"]] + fit * likes[d["s"], d["c"]]).astype(np.float32)
    e = cf.demean(d)
    return d, e, [cf.cube(d, e, d[k], nc, ns) for k in ("m", "xm")]


def test_finds_real_fit():
    _, _, (te, tr) = _fake(0.3)
    q = cf.persistence(te, tr, np.random.default_rng(0), 100, "match")
    assert q["p"] < 0.02 and q["corr"] > q["null_hi"]
    assert 0.08 < q["sd_true"] < 0.16       # 理論值 0.3 * sqrt(0.2*0.8) = 0.12


def test_silent_without_fit():
    _, _, (te, tr) = _fake(0.0)
    q = cf.persistence(te, tr, np.random.default_rng(0), 100, "match")
    assert abs(q["corr"]) < 0.03 and q["sd_true"] < 0.04


def test_demean_removes_market():
    d, e, _ = _fake(0.0)
    monthly = np.bincount(d["m"], e) / np.bincount(d["m"])
    assert np.abs(monthly).max() < 1e-4


def test_matched_uses_only_past():
    """測試年才出現的優勢，不可以影響那一年的挑選。"""
    d, _, _ = _fake(0.0)
    d["r"] = d["r"] + np.where((d["m"] // 12 == 3) & (d["c"] == 7), 5.0, 0.0).astype(np.float32)
    te, tr = (cf.cube(d, d["r"], d[k], 30, 60) for k in ("m", "xm"))
    cfg = np.array([f"c{i}" for i in range(30)])
    _, picks = cf.matched(te, tr, np.random.default_rng(0), cfg, np.array([f"s{i}" for i in range(60)]))
    share = picks.assign(hit=picks.config == "c7").groupby("year").hit.mean()
    assert share[2023] < 0.2 and share[2024] > 0.9


def test_no_coins_raises_instead_of_passing():
    """幣數不夠時以前會算出 NaN 相關配上 p = 0.002，看起來像過關。"""
    _, _, (te, tr) = _fake(0.0)
    with pytest.raises(ValueError):
        cf.persistence([a[:, :5] for a in te], [a[:, :5] for a in tr], np.random.default_rng(0), 20, "raw")
