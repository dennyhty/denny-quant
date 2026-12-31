"""逐筆訂單流研究：解析、偷看未來、多空鏡像、手算案例。"""
import numpy as np
import pandas as pd
import pytest

from research import orderflow_smc as os_
from research import tick_flow_data as tf
from research.crypto_st import Bars
from research.crypto_st_data import STEP

T0 = int(pd.Timestamp("2024-03-01", tz="UTC").timestamp() * 1000)


def test_parse_sci_notation_and_split_chunks():
    raw = (b"agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
           b"1,2.0,1.5E3,1,1,%d,false\n2,2.002,500,2,2,%d,false\n3,2.0,1000,3,3,%d,true\n4,2.0,1000,4,4,%d,true"
           % (T0 + 1, T0 + 1, T0 + 1, T0 + STEP))
    for cut in (len(raw), 7):  # 切成小塊結果要一樣
        z = tf.parse([raw[i:i + cut] for i in range(0, len(raw), cut)], T0, 10)
        assert z["n"] == 4
        assert z["hist"][0, 1, 3] == pytest.approx(3000 + 1001)       # 同毫秒同方向 = 一張 4001 美元的單
        assert z["hist"][0, 1].sum() == pytest.approx(4001)
        assert z["hist"][0, 0].sum() == pytest.approx(2000) and z["hist"][1, 0].sum() == pytest.approx(2000)
        assert z["fp_buy"].sum() == pytest.approx(4001) and set(z["fp_bar"]) == {0, 1}


def test_parse_skips_repeated_rows():
    row = b"%d,2.0,100,1,1,%d,false\n"
    one = tf.parse([row % (1, T0) + row % (2, T0 + 5)], T0, 10)
    two = tf.parse([(row % (1, T0)) * 2 + (row % (2, T0 + 5)) * 2], T0, 10)
    assert one["n"] == two["n"] == 2 and np.array_equal(one["hist"], two["hist"])


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        tf.parse([b"1,2.0,abc,1,1,%d,false\n" % T0], T0, 10)


def test_size_weights_use_only_past_days():
    d = np.random.default_rng(0).random((20, 16)) + 0.1
    big, small = os_.size_weights(d)
    f = d[3:10].sum(axis=0) / d[3:10].sum()
    assert (f * big[10]).sum() == pytest.approx(0.2) and (f * small[10]).sum() == pytest.approx(0.2)
    d2 = d.copy()
    d2[10:] = 99.0
    assert np.array_equal(os_.size_weights(d2)[0][10], big[10])
    assert np.isnan(big[6]).all() and np.isfinite(big[7]).all()


def synth(seed=1, days=61, scale=1.0):
    """隨機走勢＋隨機訂單流，波動夠大讓各規則都會觸發。"""
    rng = np.random.default_rng(seed)
    n = days * 288
    vol = scale * 0.003 * (1 + (rng.random(n) < 0.03) * 3)
    ret = rng.standard_normal(n) * vol
    c = np.cumsum(ret - 0.0005 * np.cumsum(ret).clip(-1, 1))
    o = np.r_[0.0, c[:-1]]
    h, l = np.maximum(o, c) + rng.random(n) * 0.002 * scale, np.minimum(o, c) - rng.random(n) * 0.002 * scale
    side = rng.random((n, 2, 16)) ** 4 * np.geomspace(1, 30, 16)
    side *= np.exp(rng.standard_normal((n, 2, 16)))
    lo, hi = np.floor(l / 5e-4), np.floor(h / 5e-4)
    cnt = (hi - lo + 1).astype(int)
    bar = np.repeat(np.arange(n), cnt)
    bn = np.concatenate([np.arange(a, b + 1) for a, b in zip(lo, hi)])
    w = rng.random((2, len(bar))) ** 6
    fp = np.stack([w[k] / np.bincount(bar, w[k])[bar] * side[:, k].sum(axis=1)[bar] for k in (0, 1)])
    oi = 1e4 * np.exp(np.cumsum(rng.standard_normal(n) * 0.004))
    return {"o": o, "h": h, "l": l, "c": c, "hist": side, "bar": bar, "bin": bn, "fp": fp, "oi": oi}


def build(d, tmp, monkeypatch, sym="XUSDT"):
    monkeypatch.setattr(os_, "TICK", tmp)
    (tmp / "ticks").mkdir(exist_ok=True)
    (tmp / "oi").mkdir(exist_ok=True)
    n = len(d["o"])
    t = T0 + np.arange(n) * STEP
    mo = pd.to_datetime(t, unit="ms").to_period("M")
    for m in mo.unique():
        a, e = np.flatnonzero(mo == m)[[0, -1]]
        k = (d["bar"] >= a) & (d["bar"] <= e)
        np.savez(tmp / "ticks" / f"{sym}_{m}.npz", hist=d["hist"][a:e + 1].astype(np.float32), fp_bar=(d["bar"][k] - a).astype(np.int32),
                 fp_bin=d["bin"][k].astype(np.int32), fp_sell=d["fp"][0][k].astype(np.float32), fp_buy=d["fp"][1][k].astype(np.float32))
    np.savez(tmp / "oi" / f"{sym}.npz", t=t + STEP, oi=d["oi"])
    tot = d["hist"].sum(axis=(1, 2))
    b = Bars(t, *(np.exp(d[x]) for x in "ohlc"), tot, d["hist"][:, 1].sum(axis=1), np.zeros(n))
    return b, os_.Flow(sym, b)


def splice(d, e, cut):
    """cut 根（含）以後換成另一條路。"""
    out = {k: np.concatenate([d[k][:cut], e[k][cut:] + (d["c"][cut - 1] - e["c"][cut - 1] if k in "ohlc" else 0)]) for k in ("o", "h", "l", "c", "hist", "oi")}
    a, b = d["bar"] < cut, e["bar"] >= cut
    for k in ("bar", "bin"):
        out[k] = np.concatenate([d[k][a], e[k][b]])
    out["fp"] = np.concatenate([d["fp"][:, a], e["fp"][:, b]], axis=1)
    return out


def test_no_lookahead(tmp_path, monkeypatch):
    d, e = synth(1), synth(2)
    base = os_.signals("XUSDT", *build(d, tmp_path, monkeypatch))
    fired = {k.split("|")[0] for k, s in base.items() if len(s)}
    assert fired >= set(os_.P) - {"SM"}, set(os_.P) - fired
    checked = {}
    for rule in sorted(fired):  # 每種規則挑一個進場點，從那根開始換掉未來
        k = max((k for k in base if k.startswith(rule + "|")), key=lambda k: len(base[k]))
        t = base[k]["t_in"].iloc[len(base[k]) * 2 // 3]
        cut = int((t - T0) // STEP)
        new = os_.signals("XUSDT", *build(splice(d, e, cut), tmp_path, monkeypatch))
        for q in base:
            cols = [c for c in base[q] if c != "t_out"]
            x, y = (s[q][s[q]["t_in"] <= t][cols].reset_index(drop=True) for s in (base, new))
            pd.testing.assert_frame_equal(x, y, obj=f"{q} 換掉 {rule} 進場後的未來")
            checked[q] = max(checked.get(q, 0), len(x))
    assert sum(v > 0 for v in checked.values()) >= 80


@pytest.mark.parametrize("scale, rules", [(1.0, ("LS", "LV", "LB", "SF", "AB", "SI", "KZ", "KF", "SB", "FV", "HR")),
                                          (0.4, ("LS", "CD", "VA", "VB", "KZ", "HM", "HC"))])
def test_mirror(tmp_path, monkeypatch, scale, rules):
    """價格取倒數、買賣對調，多空訊號應該對調。

    對數與線性價格的 ATR、分格取整、爆倉距離 1/(1+d) ≠ 1−d 都不完全對稱，所以比「大多一致」；方向寫反會是 0。
    """
    d = synth(3, scale=scale)
    x = dict(d, o=-d["o"], c=-d["c"], h=-d["l"], l=-d["h"], hist=d["hist"][:, ::-1], bin=-d["bin"] - 1, fp=d["fp"][::-1])
    a = os_.signals("XUSDT", *build(d, tmp_path, monkeypatch))
    b = os_.signals("XUSDT", *build(x, tmp_path, monkeypatch))
    for rule in rules:
        u = {(k, t, s) for k in a if k.startswith(rule + "|") for t, s in zip(a[k]["t_in"], a[k]["side"])}
        v = {(k, t, -s) for k in b if k.startswith(rule + "|") for t, s in zip(b[k]["t_in"], b[k]["side"])}
        assert len(u & v) / max(len(u | v), 1) > (0.5 if rule[0] == "H" else 0.7), (rule, len(u), len(v), len(u & v))


def test_value_area():
    seg = np.zeros(2, np.int64)
    bn, vol = np.arange(10) * 1, np.array([1, 1, 2, 5, 10, 8, 2, 1, 0, 0], float)  # 列寬 1；總量 30，70% = 21
    p = os_.profiles(np.array([0, 5, 10]), bn, vol, seg, 1, 1)[0]
    assert np.log(p) / 5e-4 == pytest.approx([4.5, 3, 6])  # POC 在第 4 列，10+8+5=23


def test_heat_places_and_sweeps():
    n = 40
    c = np.full(n, 100.0)
    h, l = c + 0.01, c - 0.01
    oi = np.full(n, 1000.0)
    oi[5:] = 1100.0                                   # 第 5 根加倉 100 個，全是主動買
    l[20] = 98.4                                      # 掃到 50 倍（98.5）與 100 倍（99.5）
    ask = np.zeros(n, bool)
    ask[10] = True
    out = os_.heat(h, l, c, np.ones(n), oi, np.full(n, 1.0), os_.LEV, ask, 1e9)
    assert out[20, 0] == pytest.approx(100 * 0.40 / 1100, rel=1e-3) and out[20, 1] == 0
    assert out[10, 3] == pytest.approx(100 * 0.75 / 1100, rel=1e-3) and out[10, 2] == 0  # 4 ATR 內：25、50、100 倍
    assert out[10, 5] == pytest.approx(96.5, rel=1e-3)
    assert np.nansum(out[21:, 0]) == 0


def test_heat_wide_window_and_gap():
    """ATR 很大也不能讀到圖外；缺未平倉量的期間照樣掃格子。"""
    n = 40
    c = np.full(n, 100.0)
    h, l = c + 0.01, c - 0.01
    oi = np.r_[np.full(5, 1000.0), np.full(35, 1100.0)]
    oi[18:23] = np.nan
    l[20] = 98.4
    ask = np.zeros(n, bool)
    ask[[10, 30]] = True
    out = os_.heat(h, l, c, np.ones(n), oi, np.full(n, 40.0), os_.LEV, ask, 1e9)
    assert out[10, 3] == pytest.approx(100 / 1100, rel=1e-3) and out[30, 3] == pytest.approx(100 * 0.6 / 1100, rel=1e-3)
    assert np.isfinite(out[[10, 30], 2]).all()


def test_kill_zone_hand_case():
    """倫敦時段刺穿亞洲低點，之後收盤突破擺動高點 → 做多；過濾版要求大單買、小單賣。"""
    mn = (np.arange(60) * 15 + 1185) % 1440           # 從紐約 19:45 開始
    c = np.full(60, 100.0)
    h, l = c + 0.5, c - 0.5
    l[26], c[26] = 99.0, 99.4                         # 02:15 刺穿 99.5
    c[29], h[29] = 101.0, 101.2                       # 突破 100.5
    sh, sl = np.full(60, 100.5), np.full(60, 98.0)
    L, S = np.ones(60), -np.ones(60)
    z = os_.KZ["london"]
    a = (h, l, c, np.ones(60), mn, *z[0], *z[1], sh, sl)
    r = os_.kz_sig(*a, L, S, True)
    assert [x[:2] for x in r] == [(29.0, 1.0)] and r[0][2] == pytest.approx(98.9)
    assert os_.kz_sig(*a, -L, S, True) == [] and len(os_.kz_sig(*a, -L, S, False)) == 1
