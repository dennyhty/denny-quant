"""門檻檢討用的統計工具（research/gate_review.py）。用合成資料，不需要 output/ 的交易檔。"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from research import gate_review as g


def test_small_sample_adjustment_shrinks_t():
    assert g.adj(3.0, 25) == pytest.approx(3.0 * np.sqrt(24 / 25))


def test_z_equiv_takes_worst_clustering():
    big, small = (np.array([4.0]), np.array([80])), (np.array([1.0]), np.array([80]))
    z = g.z_equiv({"day": big, "exit": big, "week": big, "month": small})
    assert 0.9 < z[0] < 1.0      # 由最差的那種決定，而且 t 分配比常態保守


def test_boot_p_is_uniform_under_null_and_small_with_edge():
    rng = np.random.default_rng(0)
    S = rng.standard_normal((400, 60))
    N = np.ones_like(S)
    p = g.boot_p(S, N, rng, 300)
    assert 0.02 < (p <= 0.05).mean() < 0.09
    assert np.median(g.boot_p(S[:50] + 1.0, N[:50], rng, 300)) < 0.01


def _prog(rows):
    return pd.DataFrame([dict(rule=r, pi=pi, false_pass=fp, missed=0, good=gd, bad=0, dud_share=d)
                         for r, fp, gd, d10, d05 in rows for pi, d in ((0.05, d05), (0.10, d10))])


def test_pick_follows_preregistered_criterion():
    # 寬的規則沒用的占比太高 → 不能選；合格的裡面選找到最多的
    assert g.pick(_prog([("寬", .03, 5, .30, .50), ("中", .01, 3, .15, .28), ("嚴", .001, 1, .02, .05)])) == "中"
    # 差不到 0.1 個時選較嚴的
    assert g.pick(_prog([("中", .01, 3.0, .15, .28), ("嚴", .001, 2.95, .02, .05)])) == "嚴"
    # π=5% 的上限也要守
    assert g.pick(_prog([("中", .01, 3.0, .15, .40), ("嚴", .001, 1, .02, .05)])) == "嚴"
