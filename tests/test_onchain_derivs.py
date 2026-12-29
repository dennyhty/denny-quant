"""research/onchain_derivs.py 的判斷函式測試（合成資料）。"""
import numpy as np
import pandas as pd
import pytest

from research import onchain_derivs as od


def test_allowed_missing_signal_keeps_trade():
    cfg = od.CFGS["XF7"]
    side = np.array([1, 1, -1, -1])
    v = np.array([-0.1, 0.1, 0.1, np.nan])
    assert od.allowed(cfg, side, v).tolist() == [True, False, True, True]   # 多單要 NF≤0、空單要 NF≥0、沒資料照做


def test_tb_s_only_blocks_shorts_when_basis_negative():
    cfg = od.CFGS["TB_S"]
    side = np.array([1, -1, -1])
    v = np.array([-0.05, -0.05, 0.05])
    assert od.allowed(cfg, side, v).tolist() == [True, False, True]
    assert od.pop_mask(cfg, side).tolist() == [False, True, True]


def test_diff_adj_removes_side_confounding():
    n = 400
    rng = np.random.default_rng(0)
    side = np.where(np.arange(n) % 2 == 0, 1, -1)
    flag = np.where(side > 0, rng.random(n) < 0.8, rng.random(n) < 0.2)    # 多單多半留下、空單多半擋掉
    r = np.where(side > 0, 1.0, -1.0) + rng.normal(0, 0.1, n)               # 多單賺、空單賠；訊號本身沒有資訊
    sub = pd.DataFrame({"r_net": r, "side": side, "symbol": [f"S{i}" for i in range(n)],
                        "time": pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC"), "interval": "4H"})
    assert od.mean_diff(r, flag) > 0.5            # 沒調整：被方向混淆，看起來很有效
    beta, t = od.diff_adj(sub, flag)
    assert abs(beta) < 0.1 and abs(t) < 3         # 調整後沒有效果


def test_mean_diff_needs_enough_trades():
    assert np.isnan(od.mean_diff(np.arange(6.0), np.array([1, 0, 0, 0, 0, 0], bool)))
