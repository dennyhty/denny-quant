"""現貨主動買量、平倉／爆倉瀑布：當維加斯過濾（A 組）和 1H 獨立策略（B 組）。2026-12-22，只做研究。

事先登記：reports/signals/prereg_spot_liq_20261222.md（跑績效數字前 commit）。
python -m research.spot_liq_data liq|flow   # 下載
python -m research.vegas_extras run         # 維加斯基準交易 → output/vx_trades.csv.gz
python -m research.spot_liq feat            # 每幣 1H 特徵 → output/sl_feat/{代號}.pkl
python -m research.spot_liq proxy           # 代理指標 vs 幣本位真實爆倉
python -m research.spot_liq real_events     # 事後補充：真實爆倉極端小時之後的報酬
python -m research.spot_liq filters         # A 組
python -m research.spot_liq random_drop     # 對照：隨機擋掉同比例的單
python -m research.spot_liq trades          # B 組逐筆＋隨機基準＋事件研究 → output/sl_*.pkl
python -m research.spot_liq report [--log]  # B 組驗證；--log 連 A 組一起寫帳本
報告：reports/signals/report_spot_liq_20261222.md
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("output")
FEAT = OUT / "sl_feat"
H = pd.Timedelta(hours=1)
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
OI_START = pd.Timestamp("2022-01-01", tz="UTC")
START = pd.Timestamp("2020-01-01", tz="UTC")
T_NEED = 2.77
N_NEW = 21
ADV_MIN = 30e6
CROWD = 0.0001          # 0.01%/8h
REPORT = "signals/report_spot_liq_20261222.md"
A_CFG = ("SP_D6", "SP_D24", "SP_L6", "SP_L24", "SP_V24", "LQ_A6", "LQ_A24", "LQ_O24", "ALL4")
B_MAIN = {"B1": "B1n", "B2": "B2n", "B3": "B3n", "B4": "B4n", "B5": "B5n", "B6": "B6n"}
B_CFG = [c for p in B_MAIN.items() for c in p]
NEED_OI = {"B1", "B2", "B3", "B5"}
HYP = {"SP_D6": "現貨近 6h 主動買賣差同向才做", "SP_D24": "現貨近 24h 主動買賣差同向才做", "SP_L6": "現貨比合約強（6h）才做",
       "SP_L24": "現貨比合約強（24h）才做", "SP_V24": "現貨主動買量／賣量高於 30 天平均才做", "LQ_A6": "近 6h 同向瀑布後不追",
       "LQ_A24": "近 24h 同向瀑布後不追", "LQ_O24": "近 24h 有同向瀑布才做", "ALL4": "現貨＋瀑布＋24h 平均費率合用",
       "B1": "1H 接瀑布", "B2": "1H 接瀑布＋現貨承接", "B3": "1H 追瀑布", "B4": "1H 現貨帶頭突破", "B5": "1H 四合一突破", "B6": "1H 現貨吸籌背離"}


# ---------------------------------------------------------------- 特徵

def zscore(x: pd.Series, n: int = 720) -> pd.Series:
    r = x.shift(1).rolling(n, min_periods=360)
    return (x - r.mean()) / r.std()


def build(sym: str) -> pd.DataFrame | None:
    """index＝1H K 棒開盤時間；所有欄位在該根收盤（index+1h）時已知。"""
    from denny_quant.costs import fetch_funding
    from research.candidates_common import wilder_atr
    from research.spot_liq_data import load_flow
    from research.vegas_extras import load_sym_metrics
    um = load_flow(sym, "um")
    if len(um) < 1000:
        return None
    ix = pd.date_range(um["time"].iloc[0], um["time"].iloc[-1], freq="1h")
    f = um.set_index("time").reindex(ix)
    f["atr"] = np.nan
    ok = f["close"].notna()
    f.loc[ok, "atr"] = wilder_atr(f.loc[ok, "high"], f.loc[ok, "low"], f.loc[ok, "close"], 14)
    f["adv"] = f["q"].rolling(720, min_periods=24).sum() / 30
    sp = load_flow(sym, "spot")
    if len(sp):
        s = sp.set_index("time").reindex(ix)
        bad = (s["close"].pct_change(fill_method=None) - f["close"].pct_change(fill_method=None)).abs().rolling(24, min_periods=1).median() > 0.02
        s.loc[bad] = np.nan  # 同名不同幣或停牌
        s.loc[s["q"] <= 0, ["q", "b"]] = np.nan
    else:
        s = pd.DataFrame(np.nan, index=ix, columns=["q", "b"])
    for n in (1, 6, 24):
        mp = max(1, int(n * 0.8))
        r = lambda x: x.rolling(n, min_periods=mp).sum()  # noqa: B023
        ds = r(2 * s["b"] - s["q"]) / r(s["q"])
        dp = r(2 * f["b"] - f["q"]) / r(f["q"]).replace(0, np.nan)
        f[f"zD{n}"], f[f"zL{n}"] = zscore(ds), zscore(ds - dp)
    b24, a24 = s["b"].rolling(24, min_periods=20).sum(), (s["q"] - s["b"]).rolling(24, min_periods=20).sum()
    f["vb"] = b24 / b24.shift(1).rolling(720, min_periods=360).mean()
    f["va"] = a24 / a24.shift(1).rolling(720, min_periods=360).mean()
    m = load_sym_metrics(sym)
    oi = m.set_index("time")["oi"].where(lambda x: x > 0).reindex(ix) if len(m) else pd.Series(np.nan, index=ix)
    d = oi.pct_change(fill_method=None)
    f["doi"] = d.where(d.abs() <= 0.5)
    f["ret"] = f["close"].pct_change(fill_method=None)
    f["zOI"], f["zR"] = zscore(f["doi"]), zscore(f["ret"])
    f["doi24"] = oi / oi.shift(24) - 1
    for k in (2, 3):
        c = f["zOI"] <= -k
        f[f"lf{k}"], f[f"sf{k}"] = c & (f["zR"] <= -2), c & (f["zR"] >= 2)   # 多頭／空頭瀑布
    fu = fetch_funding(sym)
    if len(fu):  # 近 24h 已結算費率加總 ÷ 3 ＝ 每 8 小時平均（不受 4h/1h 結算影響）
        t = fu["time"].dt.floor("s")
        cum = np.concatenate([[0.0], fu["rate"].cumsum()])
        c1, c0 = np.searchsorted(t, ix + H, side="right"), np.searchsorted(t, ix + H - 24 * H, side="right")
        f["fund24"] = np.where(c1 > c0, (cum[c1] - cum[c0]) / 3, np.nan)
    else:
        f["fund24"] = np.nan
    return f


def _feat(sym: str) -> tuple:
    f = build(sym)
    if f is None:
        return sym, 0, 0, 0
    f.astype({c: "float32" for c in f if c.startswith(("z", "v")) or c in ("doi", "doi24", "ret")}).to_pickle(FEAT / f"{sym}.pkl")
    return sym, len(f), int(f["zD24"].notna().sum()), int(f["zOI"].notna().sum())


def feat() -> None:
    from research.vegas_divergence import symbols
    FEAT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        r = pd.DataFrame(ex.map(_feat, symbols(), chunksize=4), columns=["symbol", "bars", "spot", "oi"])
    print(r[["bars", "spot", "oi"]].sum(), (r["spot"] > 0).sum(), "幣有現貨", (r["oi"] > 0).sum(), "幣有 OI", len(r), "幣")


# ---------------------------------------------------------------- 代理指標 vs 真實爆倉

def proxy() -> None:
    from research.spot_liq_data import DIR
    q = pd.read_csv(DIR / "liq_cm_1h.csv.gz")
    q["time"] = pd.to_datetime(q["time"], unit="ms", utc=True)
    rows = []
    for sym, g in q.groupby("symbol"):
        p = FEAT / f"{sym}.pkl"
        if not p.exists():
            continue
        f = pd.read_pickle(p)
        g = g.set_index("time")[["long_liq", "short_liq"]]
        f = f.loc[pd.Timestamp("2023-06-25", tz="UTC"):pd.Timestamp("2024-10-14", tz="UTC")].join(g).fillna({"long_liq": 0, "short_liq": 0})
        f = f[f["zOI"].notna()]
        if len(f) < 3000 or (f["long_liq"] > 0).mean() < 0.02:
            continue
        for side, col, sg in (("long", "long_liq", -1), ("short", "short_liq", 1)):
            v = f[col]
            top = v >= max(v.quantile(0.99), 1e-9)
            for k in (2, 3):
                fl = f[f"lf{k}"] if side == "long" else f[f"sf{k}"]
                rows.append({"symbol": sym, "side": side, "k": k, "flags": int(fl.sum()), "liq_share_in_flags": v[fl].sum() / v.sum(),
                             "flag_share": fl.mean(), "median_pct": v.rank(pct=True)[fl].median(), "prec_top1pct": top[fl].mean(),
                             "recall_top1pct": fl[top].mean(),
                             "spearman": pd.Series(np.where(np.sign(f["ret"]) == sg, -f["doi"].clip(upper=0), 0), index=f.index).rank().corr(v.rank())})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "sl_proxy.csv", index=False)
    print(r["symbol"].nunique(), "幣")
    print(r.groupby(["side", "k"]).agg({"flags": "sum", "flag_share": "mean", "liq_share_in_flags": "median", "median_pct": "median",
                                        "prec_top1pct": "mean", "recall_top1pct": "mean", "spearman": "median"}).round(3).to_string())
    print(r[r["symbol"].isin(["BTCUSDT", "ETHUSDT", "SOLUSDT"])].round(3).to_string())


def real_events() -> pd.DataFrame:
    """事後補充（沒有事先登記）：直接用幣本位真實爆倉找極端小時（>= 前 30 天 99 百分位），看接刀方向之後的報酬（扣 BTC，bp）。"""
    from research.spot_liq_data import DIR
    from research.stop_research import cluster_key, cluster_stats
    q = pd.read_csv(DIR / "liq_cm_1h.csv.gz")
    q["time"] = pd.to_datetime(q["time"], unit="ms", utc=True)
    b = pd.read_pickle(FEAT / "BTCUSDT.pkl")["close"]
    lb = np.log(b).ffill()
    parts = []
    for sym, g in q.groupby("symbol"):
        if not (FEAT / f"{sym}.pkl").exists() or len(g) < 300:
            continue
        lc = np.log(pd.read_pickle(FEAT / f"{sym}.pkl")["close"]).ffill()
        ix = pd.date_range("2023-06-25", "2024-10-14 23:00", freq="1h", tz="UTC")
        g = g.set_index("time")[["long_liq", "short_liq"]].reindex(ix, fill_value=0)
        for col, side in (("long_liq", 1), ("short_liq", -1)):
            v = g[col]
            th = v.shift(1).rolling(720, min_periods=360).quantile(0.99)
            t = ix[(v > 0) & (v >= th)]
            e = pd.DataFrame({"symbol": sym, "time": t + H, "side": side})
            for h in (4, 12, 24, 72):
                raw = lc.reindex(t + h * H).to_numpy() - lc.reindex(t).to_numpy()
                mk = lb.reindex(t + h * H).to_numpy() - lb.reindex(t).to_numpy()
                e[f"raw{h}"], e[f"adj{h}"] = raw * side * 1e4, (raw - mk) * side * 1e4
            parts.append(e)
    e = pd.concat(parts, ignore_index=True)
    rows = []
    for side in (1, -1):
        g = e[e["side"] == side]
        row = {"side": side, "n": len(g), "symbols": g["symbol"].nunique()}
        for c in [f"{a}{h}" for h in (4, 12, 24, 72) for a in ("raw", "adj")]:
            k = g[c].notna()
            m, se, *_ = cluster_stats(g.loc[k, c].to_numpy(), cluster_key(g[k]))
            row[c], row["t_" + c] = m, m / se
        rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "sl_real_events.csv", index=False)
    print(r.round(1).T.to_string())
    return r


# ---------------------------------------------------------------- A 組：維加斯過濾

def attach(tr: pd.DataFrame) -> pd.DataFrame:
    """進場時間 T → 用 T−1h 開盤（T 收盤）那根的特徵。"""
    cols = ["zD6", "zD24", "zL6", "zL24", "vb", "va", "fund24", "lf6", "lf24", "sf6", "sf24", "has_oi"]
    parts = []
    for sym, g in tr.groupby("symbol"):
        p = FEAT / f"{sym}.pkl"
        if not p.exists():
            parts.append(pd.DataFrame(np.nan, index=g.index, columns=cols))
            continue
        f = pd.read_pickle(p)
        for n in (6, 24):
            f[f"lf{n}"] = f["lf3"].astype(float).rolling(n, min_periods=1).max()
            f[f"sf{n}"] = f["sf3"].astype(float).rolling(n, min_periods=1).max()
        f["has_oi"] = f["zOI"].notna().astype(float).rolling(24, min_periods=1).mean() >= 0.8
        x = f[cols].reindex(pd.DatetimeIndex(g["time"]) - H).astype(float)
        x.index = g.index
        parts.append(x)
    return tr.join(pd.concat(parts))


def flags(tr: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(blocked, has_data)；沒資料＝照做。"""
    lg = (tr["side"] > 0).to_numpy()
    out = {}
    for tag, c in (("SP_D6", "zD6"), ("SP_D24", "zD24"), ("SP_L6", "zL6"), ("SP_L24", "zL24")):
        hd = tr[c].notna().to_numpy()
        out[tag] = (hd & ~np.where(lg, tr[c] > 0, tr[c] < 0), hd)
    hd = (tr["vb"].notna() & tr["va"].notna()).to_numpy()
    out["SP_V24"] = (hd & ~np.where(lg, tr["vb"] > 1, tr["va"] > 1), hd)
    hd = (tr["has_oi"] == 1).to_numpy()
    for n in (6, 24):
        same = np.where(lg, tr[f"sf{n}"] == 1, tr[f"lf{n}"] == 1)
        out[f"LQ_A{n}"] = (hd & same, hd)
    out["LQ_O24"] = (hd & ~out["LQ_A24"][0], hd)
    crowd = np.where(lg, tr["fund24"] > CROWD, tr["fund24"] < 0)
    hd = out["SP_D24"][1] & out["LQ_A24"][1] & tr["fund24"].notna().to_numpy()
    out["ALL4"] = (hd & (out["SP_D24"][0] | out["LQ_A24"][0] | crowd), hd)
    return out


def side_adj(sub: pd.DataFrame, f: np.ndarray) -> tuple[float, float]:
    """被擋−留下的 R 差，多空各自去均值（控制多空比例），同日同向一群的群集 t。"""
    from research.stop_research import cluster_key
    r, s = sub["r_net"].to_numpy(), sub["side"].to_numpy()
    y, x = r.astype(float).copy(), f.astype(float)
    for d in (1, -1):
        m = s == d
        y[m] -= y[m].mean()
        x[m] -= x[m].mean()
    b = (x * y).sum() / (x ** 2).sum()
    g = pd.Series(x * (y - b * x)).groupby(cluster_key(sub)).sum().to_numpy()
    return b, b / (np.sqrt((g ** 2).sum()) / (x ** 2).sum())


def filters() -> pd.DataFrame:
    from research.pit_backtest import book
    from research.vegas_combos import time_cv
    from research.vegas_divergence_report import daily, diff, perf
    from research.vegas_extras import boot_z
    tr = pd.read_csv(OUT / "vx_trades.csv.gz", parse_dates=["time", "exit_t"])
    tr = tr[~((tr["side"] < 0) & ((tr["fund_last"] < 0) | (tr["B"] >= 0.30)))].reset_index(drop=True)
    tr = attach(tr)
    tr["all"] = True
    base = book(tr, "all")
    fb, ft = flags(base), flags(tr)
    print(f"基準 {len(base)} 筆 {base['r_net'].mean():+.3f}R")
    rows = []
    for tag in A_CFG:
        blk, hd = fb[tag]
        lo = OI_START if tag[:2] in ("LQ", "AL") else START
        m = hd & (base["time"] >= lo).to_numpy()
        sub, f = base[m], blk[m]
        is_ = (sub["time"] < SPLIT).to_numpy()
        dif, t = diff(sub, f)
        ba, ta = side_adj(sub, f)
        di, do = diff(sub[is_], f[is_])[0], diff(sub[~is_], f[~is_])[0]
        b1 = book(tr.assign(_m=~ft[tag][0]), "_m")
        days = pd.date_range(max(lo, base["time"].min()).floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
        d0, d1 = daily(base, days), daily(b1, days)
        p0, p1, cv = perf(d0), perf(d1), time_cv(d0, d1)
        ck = {"t": dif < 0 and t <= -T_NEED, "t_side": ta <= -T_NEED, "is": di < 0, "oos": do < 0, "sharpe": p1["sharpe"] > p0["sharpe"],
              "years": cv["years_frac"] >= 0.6, "cpcv": cv["cpcv_frac"] >= 0.8}
        s = sub["side"].to_numpy()
        rows.append({"cfg": tag, "n": len(sub), "blocked": f.mean(), "r_blk": sub.loc[f, "r_net"].mean(), "r_keep": sub.loc[~f, "r_net"].mean(),
                     "diff": dif, "t": t, "diff_side": ba, "t_side": ta, "diff_is": di, "diff_oos": do,
                     "long_diff": diff(sub[s > 0], f[s > 0])[0], "short_diff": diff(sub[s < 0], f[s < 0])[0], "trades": len(b1),
                     "sh0": p0["sharpe"], "sh1": p1["sharpe"], "z": boot_z(d0, d1, 1000), "yr0": p0["yr_pct"], "yr1": p1["yr_pct"],
                     "dd0": p0["dd_pct"], "dd1": p1["dd_pct"], "years": cv["years_better"], "cpcv": cv["cpcv_frac"],
                     "fails": ",".join(k for k, v in ck.items() if not v), "verdict": "pass" if all(ck.values()) else "fail"})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "sl_filters.csv", index=False)
    print(r.round(3).to_string())
    return r


def random_drop(n: int = 200) -> None:
    """對照：隨機擋掉同比例（多空各自同比例）的單，夏普／回撤會落在哪，看 SP_D6、SP_L6 的改善是不是只是少做單。"""
    from research.pit_backtest import book
    from research.vegas_divergence_report import daily, perf
    tr = pd.read_csv(OUT / "vx_trades.csv.gz", parse_dates=["time", "exit_t"])
    tr = tr[~((tr["side"] < 0) & ((tr["fund_last"] < 0) | (tr["B"] >= 0.30)))].reset_index(drop=True)
    tr = attach(tr)
    base = book(tr.assign(all=True), "all")
    days = pd.date_range(base["time"].min().floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    ft, lg, rng = flags(tr), (tr["side"] > 0).to_numpy(), np.random.default_rng(1)
    for tag in ("SP_D6", "SP_L6"):
        blk = ft[tag][0]
        real = perf(daily(book(tr.assign(_m=~blk), "_m"), days))
        pr = np.where(lg, blk[lg].mean(), blk[~lg].mean())
        sim = pd.DataFrame([perf(daily(book(tr.assign(_m=rng.random(len(tr)) >= pr), "_m"), days)) for _ in range(n)])
        print(tag, {k: round(v, 2) for k, v in real.items()}, "隨機中位", sim.median().round(2).to_dict(),
              "贏過隨機比例", round((sim["sharpe"] < real["sharpe"]).mean(), 3), "回撤", round((sim["dd_pct"] < real["dd_pct"]).mean(), 3))


# ---------------------------------------------------------------- B 組：1H 獨立策略

def b_signals(f: pd.DataFrame) -> dict[str, np.ndarray]:
    """每組 → 每根的方向（+1/−1/0），收盤時已知。"""
    c, n = f["close"], len(f)
    mk = lambda a, b: np.where(a.to_numpy(bool), 1, np.where(b.to_numpy(bool), -1, 0))
    out = {}
    for sfx, k in (("", 3), ("n", 2)):
        lf, sf = f[f"lf{k}"], f[f"sf{k}"]
        out["B1" + sfx] = mk(lf, sf)
        out["B2" + sfx] = mk(lf & (f["zL1"] > 0), sf & (f["zL1"] < 0))
        out["B3" + sfx] = mk(sf, lf)
    sf24 = f["sf3"].astype(float).rolling(24, min_periods=1).max() > 0
    lf24 = f["lf3"].astype(float).rolling(24, min_periods=1).max() > 0
    for sfx, w in (("", 24), ("n", 48)):
        up = c > f["high"].shift(1).rolling(w, min_periods=w - 2).max()
        dn = c < f["low"].shift(1).rolling(w, min_periods=w - 2).min()
        up, dn = up & ~up.shift(1, fill_value=False), dn & ~dn.shift(1, fill_value=False)
        out["B4" + sfx] = mk(up & (f["zD6"] >= 1) & (f["zL6"] >= 1), dn & (f["zD6"] <= -1) & (f["zL6"] <= -1))
        oi = f["doi24"] > 0
        out["B5" + sfx] = mk(up & oi & (f["zD24"] > 0) & (f["fund24"] <= CROWD) & ~sf24, dn & oi & (f["zD24"] < 0) & (f["fund24"] >= 0) & ~lf24)
    r24, z = c / c.shift(24) - 1, f["zD24"]
    for sfx, k in (("", 2.0), ("n", 1.5)):
        out["B6" + sfx] = mk((r24 < 0) & (z >= k) & (z.shift(1) < k), (r24 > 0) & (z <= -k) & (z.shift(1) > -k))
    assert all(len(v) == n for v in out.values())
    return out


def _b_work(args) -> tuple:
    sym, elig_months, draws = args
    from denny_quant.pit_universe import coin_of
    from research.candidates_common import LADDER, ExitPlan, simulate
    p = FEAT / f"{sym}.pkl"
    if not p.exists():
        return [], [], []
    f = pd.read_pickle(p)
    plan = ExitPlan(stop_atr=2.0, max_bars=72, **LADDER)
    sig = b_signals(f)
    ent = f.index + H
    month = ent.strftime("%Y-%m").to_numpy()
    ok = np.isin(month, elig_months) & (f["adv"] >= ADV_MIN).to_numpy() & f["atr"].notna().to_numpy() & f["close"].notna().to_numpy()
    ok[-73:] = False
    ok[:400] = False
    has_oi = (f["zOI"].notna() & (ent >= OI_START)).to_numpy()
    # 模擬用去掉缺漏的陣列
    good = np.flatnonzero(f["close"].notna().to_numpy())
    pos = np.full(len(f), -1)
    pos[good] = np.arange(len(good))
    arr = {k: f[k].to_numpy(float)[good] for k in ("open", "high", "low", "close", "atr")}
    t = f.index[good]
    adv = f["adv"].to_numpy()[good]
    logc = np.log(f["close"]).ffill().to_numpy()
    rng = np.random.default_rng(abs(hash_(sym)))

    def frame(cfg, bars, ds, draw):
        i = pos[bars]
        s = simulate(arr, i, ds, plan)
        j = np.minimum(s["j"], len(t) - 1)
        return pd.DataFrame({"cfg": cfg, "draw": draw, "symbol": sym, "coin": coin_of(sym), "i": i, "side": ds, "time": t[i] + H,
                             "exit_t": t[j] + H, "r": s["r"], "hit": s["hit"], "kind": s["kind"], "j": s["j"], "risk_pct": s["risk_pct"], "adv_usdt": adv[i]})

    tr, rn, ev = [], [], []
    for cfg, d in sig.items():
        el = ok & has_oi if cfg[:2] in NEED_OI else ok & f["zD24"].notna().to_numpy()
        bars = np.flatnonzero(el & (d != 0))
        if not len(bars):
            continue
        tr.append(frame(cfg, bars, d[bars], -1))
        e = pd.DataFrame({"cfg": cfg, "symbol": sym, "time": ent[bars], "side": d[bars]})
        for h in (4, 12, 24, 72):
            e[f"f{h}"] = logc[np.minimum(bars + h, len(logc) - 1)] - logc[bars]
        ev.append(e)
        by = {m: np.flatnonzero(el & (month == m)) for m in np.unique(month[bars])}
        for k in range(draws):
            rb = np.array([rng.choice(by[month[b]]) for b in bars])
            o = np.argsort(rb, kind="stable")
            rn.append(frame(cfg, rb[o], d[bars][o], k))
    return tr, rn, ev


def hash_(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode())


def trades(draws: int = 5) -> None:
    from denny_quant.costs import apply_costs
    from research.candidates_common import one_at_a_time
    from research.universe_buckets import attach_rank
    from research.vegas_divergence import symbols
    from research.vegas_params import _funding
    syms = [s for s in symbols() if (FEAT / f"{s}.pkl").exists()]
    mon = [str(m) for m in pd.period_range("2020-01", "2026-11", freq="M")]
    g = pd.DataFrame([(s, pd.Timestamp(m + "-15", tz="UTC"), m) for s in syms for m in mon], columns=["symbol", "time", "m"])
    g = attach_rank(g)
    el = g[g["mcap_rank"] <= 100].groupby("symbol")["m"].apply(list).to_dict()
    T, R, E = [], [], []
    with ProcessPoolExecutor(4) as ex:
        for a, b, c in ex.map(_b_work, [(s, el[s], draws) for s in syms if s in el], chunksize=2):
            T += a
            R += b
            E += c
    fund = _funding(sorted({x["symbol"].iloc[0] for x in T}))
    fin = lambda parts, keys: pd.concat([apply_costs(one_at_a_time(x), funding=fund).assign(**dict(zip(keys, k if isinstance(k, tuple) else (k,))))
                                         for k, x in pd.concat(parts, ignore_index=True).groupby(keys)], ignore_index=True)
    tr, rn = fin(T, ["cfg"]), fin(R, ["cfg", "draw"])
    tr.to_pickle(OUT / "sl_trades.pkl")
    rn.to_pickle(OUT / "sl_random.pkl")
    pd.concat(E, ignore_index=True).to_pickle(OUT / "sl_events.pkl")
    print(tr.groupby("cfg")["r_net"].agg(["size", "mean"]), rn.groupby("cfg")["r_net"].agg(["size", "mean"]))


def events() -> pd.DataFrame:
    """事件後 BTC 調整報酬（bp，順著訊號方向），同日同向一群的 t。"""
    from research.stop_research import cluster_key, cluster_stats
    e = pd.read_pickle(OUT / "sl_events.pkl")
    b = pd.read_pickle(FEAT / "BTCUSDT.pkl")
    lb = np.log(b["close"]).ffill()
    lb.index = lb.index + H
    rows = []
    for cfg in B_CFG:
        g = e[e["cfg"] == cfg]
        row = {"cfg": cfg, "n": len(g)}
        for h in (4, 12, 24, 72):
            mk = lb.reindex(g["time"] + h * H).to_numpy() - lb.reindex(g["time"]).to_numpy()
            for nm, x in (("raw", g[f"f{h}"].to_numpy()), ("adj", g[f"f{h}"].to_numpy() - mk)):
                x = x * g["side"].to_numpy() * 1e4
                k = np.isfinite(x)
                mean, se, *_ = cluster_stats(x[k], cluster_key(g[k]))
                row[f"{nm}{h}"], row[f"t_{nm}{h}"] = mean, mean / se
        rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "sl_events.csv", index=False)
    return r


def report(log: bool = False) -> None:
    from research.candidates_common import split, stats
    from research.experiments import log_experiment, required_t, trials
    from research.pit_backtest import book
    from research.validation_gate import GateConfig, cluster_t_values, evaluate
    vx = pd.read_csv(OUT / "vx_trades.csv.gz", parse_dates=["time", "exit_t"])
    vx = vx[~((vx["side"] < 0) & ((vx["fund_last"] < 0) | (vx["B"] >= 0.30)))].assign(all=True)
    base = book(vx, "all")
    tr, rn = pd.read_pickle(OUT / "sl_trades.pkl"), pd.read_pickle(OUT / "sl_random.pkl")
    n_tr = trials(count_configs=True) + N_NEW
    rows, yr = [], {}
    for cfg in B_CFG:
        t, r = tr[tr["cfg"] == cfg], rn[rn["cfg"] == cfg]
        other = B_MAIN.get(cfg) or next(k for k, v in B_MAIN.items() if v == cfg)
        res = evaluate(t, baseline=base, random_baseline=r, cfg=GateConfig(n_trials=n_tr), rcol="r_net", neighbors=[tr[tr["cfg"] == other]])
        a, b = split(t)
        st = stats(t)
        ts = cluster_t_values(t, "r_net")
        rows.append({"cfg": cfg, "n": len(t), "win": st["win_rate"], "gross": t["r"].mean(), "net": st["exp_r"], "is": a["r_net"].mean(), "oos": b["r_net"].mean(),
                     "t_strict": min(ts.values()), "long": st["long_r"], "short": st["short_r"], "sharpe": st["sharpe"], "rnd": r["r_net"].mean(),
                     "z_rnd": res["checks"]["beats_random"]["value"], "corr": res["checks"]["baseline_corr"]["value"], "risk_pct": t["risk_pct"].median(),
                     "verdict": res["ledger_verdict"], "fails": ",".join(res["failed"] + res["skipped"])})
        yr[cfg] = t.groupby(t["time"].dt.year)["r_net"].mean()
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "sl_b_summary.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_colwidth", 120):
        print(s.round(3).to_string())
        print(pd.DataFrame(yr).T.round(3).to_string())
        print(events().round(1).to_string())
    print(f"n_trials {n_tr}, required t {required_t(n_tr):.2f}")
    if log:
        for _, x in pd.read_csv(OUT / "sl_filters.csv").iterrows():
            log_experiment(family="spot_liq", hypothesis="維加斯過濾：" + HYP[x["cfg"]], params={"cfg": x["cfg"]}, data_source="binance spot+um 1h, metrics",
                           period="2022-2026" if x["cfg"][:2] in ("LQ", "AL") else "2020-2026", trades=int(x["trades"]), exp_r="", t_stat=round(x["t_side"], 2),
                           sharpe=round(x["sh1"], 2), verdict=x["verdict"], report=REPORT, notes=f"configs=1; t=多空調整後 被擋−留下; fails={x['fails']}")
        for _, x in s.iterrows():
            log_experiment(family="spot_liq", hypothesis=HYP[x["cfg"][:2]] + ("（鄰居）" if x["cfg"].endswith("n") else ""), params={"cfg": x["cfg"]},
                           data_source="binance spot+um 1h, metrics", period="2022-2026" if x["cfg"][:2] in NEED_OI else "2020-2026", trades=int(x["n"]),
                           exp_r=round(x["net"], 3), t_stat=round(x["t_strict"], 2), sharpe=round(x["sharpe"], 2), verdict=x["verdict"], report=REPORT,
                           notes=f"configs=1; fails={x['fails']}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "report":
        report("--log" in sys.argv)
    else:
        {"feat": feat, "proxy": proxy, "filters": filters, "trades": trades, "events": events, "real_events": real_events,
     "random_drop": random_drop}[cmd]()
