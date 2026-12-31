"""回踩均線回測的驗收：不偷看未來、多空鏡像、出場與止損、對照的環境。"""
import numpy as np
import pandas as pd
import pytest

from research import ema_pullback as e

BPD = 8  # 每天幾根日內 K


def make(seed, days=420, cut=None, drift=0.002):
    """隨機走勢；cut（日內根）以後換成另一條路徑。"""
    r = np.random.default_rng(seed)
    n = days * BPD
    ret = r.normal(drift / BPD, 0.012, n)
    wick = np.abs(r.normal(0, 0.004, (2, n)))
    if cut is not None:
        z = np.random.default_rng(seed + 999)
        ret[cut:] = z.normal(0, 0.03, n - cut)
        wick[:, cut:] = np.abs(z.normal(0, 0.02, (2, n - cut)))
    c = 100 * np.exp(np.cumsum(ret))
    o = np.r_[100.0, c[:-1]]
    h, l = np.maximum(o, c) * (1 + wick[0]), np.minimum(o, c) * (1 - wick[1])
    key = np.repeat(np.arange(days), BPD) + 1000
    g = lambda x, f: getattr(x.reshape(days, BPD), f)(axis=1)
    d = e.Daily(np.arange(days) + 1000, o[::BPD], g(h, "max"), g(l, "min"), c[BPD - 1::BPD])
    f = e.Intra(np.arange(n) * 10_800_000 + 1000 * e.DMS, o, h, l, c, key, d)
    return f, d


CFGS = sorted({c for v in e.GROUPS.values() for c in v}, key=str)


@pytest.mark.parametrize("cfg", CFGS, ids=str)
def test_no_lookahead(cfg):
    """換掉訊號根之後的所有資料（含當天日 K 剩下的部分、大盤），到訊號根為止的訊號要完全一樣。"""
    checked = 0
    for seed in range(1, 40):
        dr = 0.002 if seed % 2 else -0.002
        mk = make(500, drift=dr)
        s = e.signals(*make(seed, drift=dr), cfg, 0.5, False, mk)
        if s.empty:
            continue
        at = int(s["at"].iloc[len(s) // 2])
        s2 = e.signals(*make(seed, cut=at + 1, drift=dr), cfg, 0.5, False, make(500, cut=at + 1, drift=dr))
        pd.testing.assert_frame_equal(s[s["at"] <= at], s2[s2["at"] <= at])
        checked += 1
        if checked == 4:
            return
    assert checked, "這組設定沒有任何訊號可驗"


def test_scan_rules_long():
    f, d = make(3)
    s = e.signals(f, d, (21, None, None), 0.5, False)
    assert len(s) > 5 and (s["side"] == 1).any()
    for at, side, stop in s.itertuples(index=False):
        k = f.k[at]
        lv = d.ema[21][k - 1]
        assert d.env[k - 1] == side
        first = np.flatnonzero(f.k == k)[0]
        if side > 0:
            assert stop == f.l[first:at + 1].min() <= lv < f.c[at] and f.c[at] > f.h[at - 1]
        else:
            assert stop == f.h[first:at + 1].max() >= lv > f.c[at] and f.c[at] < f.l[at - 1]
    assert not pd.Series(f.k[s["at"]]).duplicated().any()


def test_exit_day_by_hand():
    d = make(5)[1]
    for k in (200, 250, 300):
        for side in (1, -1):
            want = k + e.MAXDAYS - 1
            for j in range(k, k + e.MAXDAYS):
                if side * (d.c[j] - d.ema[21][j]) < 0:
                    want = j
                    break
            assert d.exit_day([k], [side])[0] == want


def test_us_exec_trail_and_stop():
    f, d = make(7)
    i = np.arange(200 * BPD + 3, 380 * BPD, 97)
    r = e.us_exec("X", f, d, i, np.ones(len(i), int), np.full(len(i), 0.03), seq=False)
    assert set(r["kind"]) == {0, 1} and (r["r_net"] < r["gross_bp"] / 1e4 / r["risk"]).all()
    for z in r.itertuples():
        a = int((z.t_in - f.t[0]) // 10_800_000)
        k = d.exit_day([f.k[a]], [1])[0]
        if z.kind == 0:  # 出場日的下一天第一根開盤
            assert z.gross_bp == pytest.approx((f.o[(k + 1) * BPD] / f.o[a] - 1) * 1e4)
            assert f.l[a:(k + 1) * BPD].min() > f.o[a] * 0.97
        else:
            assert z.gross_bp <= -300 + 1e-6


def test_controls_keep_env():
    env = {"A": {k: 1 for k in range(100, 140)}, "B": {k: 1 for k in range(110, 120)}, "Z": {k: -1 for k in range(100, 140)}}
    pool = pd.DataFrame({"month": "1970-04", "symbol": ["A", "B", "Z"], "rank": [1, 2, 3]}).pipe(
        lambda x: pd.concat([x, x.assign(month="1970-05")]))
    tr = pd.DataFrame({"symbol": "A", "side": 1, "risk": 0.02, "t_in": [115 * e.DMS + 3_600_000]})
    a, b = e.controls(tr, env, pool, False, 0)
    day = a["t_in"] // e.DMS
    assert len(a) == 5 and (day != 115).all() and day.between(100, 139).all() and (a["t_in"] % e.DMS == 3_600_000).all()
    assert set(b["symbol"]) == {"B"} and (b["t_in"] == tr["t_in"][0]).all()


def test_market_sync_blocks():
    """大盤沒回踩就不准做。"""
    f, d = make(3)
    n = e.signals(f, d, (21, None, 20), 0.5, False, make(500))
    base = e.signals(f, d, (21, None, None), 0.5, False)
    assert len(n) < len(base)
    mf, md = make(500)
    for at, side, _ in n.itertuples(index=False):
        k = f.k[at]
        lim = md.ema[21][k - 1] + side * 0.5 * md.atr[k - 1]
        assert (mf.lo[at] <= lim) if side > 0 else (mf.hi[at] >= lim)
        assert side * (d.c[k - 1] / d.c[k - 21] - md.c[k - 1] / md.c[k - 21]) > 0 and side * (md.c[k - 1] - md.ema[50][k - 1]) > 0
