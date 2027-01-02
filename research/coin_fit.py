"""某些幣是不是就適合某些策略？（2027-01-02，只做研究；登記：docs/prereg/prereg_coin_fit_20270102.md）

先產生逐筆帳本（524 組舊策略 x 每個幣，約 15 分鐘），再分析：
    python -m research.coin_fit export    → data/cv_cache/{classic,alt,outside}/{幣}.pkl
    python -m research.coin_fit collect   → output/coin_fit/trades.npz（壓成陣列）
    python -m research.coin_fit run       → output/coin_fit/results.json、reports/signals/coin_fit_*_20270102.csv
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from research import cv_export_old_indicators as ex

OUT = Path("output/coin_fit")
REP = Path("reports/signals")
GROUPS = ("classic", "alt", "outside")
YEARS = range(2021, 2027)
TRAITS = ["adv", "vol90", "age", "eff90", "btc_corr", "funding30"]
CLASSES = ["trend", "vegas", "reversal", "divergence", "pullback"]
N_PERM = 500
# 2026 年混進時點幣池的美股、ETF 合約（幣安 exchangeInfo 的 underlyingType 不是 COIN，2027-01-02 查）。
# ANT、MDT、NU 是代號重複：以前是幣，2026 年起是股票，所以只丟 2026 年起的單。
STOCKS_2026 = {f"{s}USDT" for s in """ANT AVGO BE BMNR CBRS COHR CRWV CSOPSKHYNIX2L DELL GLW INTW IREN MDT MUU MVLL NU ORCL RKLB
SQQQ TQQQ TSM UNITREE UVXY WDC ZHIPU ZHONGJI""".split()}


# ---------------------------------------------------------------- 資料

def _export(sym: str) -> str:
    for g in GROUPS:
        ex.cached(g, sym, False, lambda: ex.UNITS[g](sym))
    return sym


def export(workers: int = 4) -> None:
    with Pool(workers) as p:
        for _ in p.imap_unordered(_export, sorted(ex.pool())):
            pass


def class_of(config: str, group: str) -> str:
    if group != "classic":
        return "pullback" if config.startswith("vwapPull") else "reversal"
    return ex.RULE_BY[config.split("|")[0]]["family"]


def traits_of(sym: str, btc: pd.Series | None) -> pd.DataFrame:
    """每個月月初的特性，只用月初以前的日線與資金費率。"""
    df = ex.load(sym, "4H")
    if df is None:
        return pd.DataFrame()
    d = df.set_index("time")
    close = d["close"].resample("1D").last().ffill()
    qv = (d["close"] * d["volume"]).resample("1D").sum()
    lr = np.log(close).diff()
    out = pd.DataFrame({
        "adv": qv.rolling(30, min_periods=20).mean(),
        "vol90": lr.rolling(90, min_periods=45).std(),
        "age": pd.Series(np.arange(len(close), dtype=float), close.index),
        "eff90": lr.rolling(90, min_periods=45).sum().abs() / lr.abs().rolling(90, min_periods=45).sum(),
    })
    out["btc_corr"] = lr.rolling(90, min_periods=45).corr(btc.reindex(lr.index)) if btc is not None else np.nan
    f = ex_funding(sym)
    out["funding30"] = f.reindex(out.index).rolling(30, min_periods=15).mean() if len(f) else np.nan
    out.index = out.index + pd.Timedelta(days=1)  # 日線收完才知道
    m = out[out.index.day == 1].copy()
    m["month"] = (m.index.year - 2020) * 12 + m.index.month - 1
    return m[m["month"] >= 0].reset_index(drop=True)


def ex_funding(sym: str) -> pd.Series:
    from denny_quant.costs import fetch_funding
    f = fetch_funding(sym)
    return f.set_index("time")["rate"].resample("1D").sum() if len(f) else pd.Series(dtype=float)


def collect() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_id: dict[str, int] = {}
    cfg_cls: list[str] = []
    syms = sorted(ex.pool())
    cols = {k: [] for k in ("c", "s", "m", "xm", "side", "r")}
    for k, s in enumerate(syms):
        for g in GROUPS:
            for led in pd.read_pickle(ex.CACHE / g / f"{s}.pkl").values():
                if not len(led):
                    continue
                if s in STOCKS_2026:
                    led = led[pd.to_datetime(led["time"], utc=True) < pd.Timestamp("2026-01-01", tz="UTC")]
                    if not len(led):
                        continue
                codes, names = pd.factorize(led["config"])
                for n in names:
                    if n not in cfg_id:
                        cfg_id[n] = len(cfg_id)
                        cfg_cls.append(class_of(n, g))
                t, x = (pd.DatetimeIndex(pd.to_datetime(led[q], utc=True)) for q in ("time", "exit_t"))
                cols["c"].append(np.array([cfg_id[n] for n in names], np.int16)[codes])
                cols["s"].append(np.full(len(led), k, np.int16))
                cols["m"].append(((t.year - 2020) * 12 + t.month - 1).to_numpy(np.int16))
                cols["xm"].append(((x.year - 2020) * 12 + x.month - 1).to_numpy(np.int16))
                cols["side"].append(led["side"].to_numpy(np.int8))
                cols["r"].append(led["r_net"].to_numpy(np.float32))
    a = {k: np.concatenate(v) for k, v in cols.items()}
    ok = np.isfinite(a["r"])
    print(f"{len(ok):,} 筆、{len(cfg_id)} 組、{len(syms)} 幣；r_net 空值丟掉 {(~ok).sum()} 筆", flush=True)
    a = {k: v[ok] for k, v in a.items()}
    btc = np.log(ex.load("BTCUSDT", "4H").set_index("time")["close"].resample("1D").last().ffill()).diff()
    tr = np.full((len(syms), 84, len(TRAITS)), np.nan)
    for k, s in enumerate(syms):
        q = traits_of(s, btc)
        if len(q):
            q = q[q["month"] < 84]
            tr[k, q["month"].to_numpy()] = q[TRAITS].to_numpy()
    inpool = np.zeros((len(syms), 84), bool)
    for k, s in enumerate(syms):
        for mo in ex.pool()[s]:
            i = (int(mo[:4]) - 2020) * 12 + int(mo[5:]) - 1
            if 0 <= i < (72 if s in STOCKS_2026 else 84):
                inpool[k, i] = True
    tr[~inpool] = np.nan
    ter = np.full(tr.shape, -1, np.int8)   # 當月池內三等分：0 低、1 中、2 高
    for j in range(len(TRAITS)):
        rk = pd.DataFrame(tr[:, :, j]).rank(pct=True).to_numpy()
        ter[:, :, j] = np.where(np.isfinite(rk), np.minimum((np.nan_to_num(rk) * 3 - 1e-9).astype(int), 2), -1)
    np.savez(OUT / "trades.npz", **a, ter=ter, configs=np.array(list(cfg_id)), classes=np.array(cfg_cls), syms=np.array(syms))


# ---------------------------------------------------------------- 統計

def demean(d: dict) -> np.ndarray:
    """每筆 R 減掉同策略、同月、同方向所有幣的平均。"""
    key = (d["c"].astype(np.int64) * 84 + d["m"]) * 2 + (d["side"] > 0)
    n = np.bincount(key)
    mu = np.bincount(key, d["r"]) / np.maximum(n, 1)
    return d["r"] - mu[key]


def cube(d: dict, val: np.ndarray, month: np.ndarray, nc: int, ns: int):
    """(年, 幣, 策略) 的筆數、總和、平方和。"""
    key = ((month // 12).astype(np.int64) * ns + d["s"]) * nc + d["c"]
    L = 8 * ns * nc
    return [np.bincount(key, w, L).reshape(8, ns, nc) for w in (None, val, val.astype(float) ** 2)]


def _ranks(x: np.ndarray) -> np.ndarray:
    """每一欄（策略）內排名，置中；缺的補 0。"""
    r = pd.DataFrame(x).rank().to_numpy()
    return np.nan_to_num(r - np.nanmean(np.where(np.isfinite(r).any(0), r, 0), axis=0))


def mean_corr(rx, mx, ry, my, min_coins: int = 20) -> float:
    """各策略的相關（跨幣），再對策略平均。"""
    both = mx * my
    ok = both.sum(0) >= min_coins
    num = (rx * ry).sum(0)
    den = np.sqrt((rx ** 2 * my).sum(0) * (ry ** 2 * mx).sum(0))
    return float(np.mean(num[ok] / den[ok])) if ok.any() else np.nan


def persistence(te, tr, rng, n_perm: int = N_PERM, mode: str = "raw", act_min=(100, 50), train_min: int = 20) -> dict:
    """te／tr：測試用（進場年）、訓練用（出場年）的 (n, sum, ss)。"""
    real, null, cov, sdy, w = [], [], [], [], []
    for y in YEARS:
        k = y - 2020
        n1, s1 = tr[0][:k].sum(0), tr[1][:k].sum(0)
        n2, s2 = te[0][k], te[1][k]
        act = (n1.sum(1) >= act_min[0]) & (n2.sum(1) >= act_min[1])
        n1, s1, n2, s2 = n1[act], s1[act], n2[act], s2[act]
        with np.errstate(all="ignore"):
            x = np.where(n1 >= train_min, s1 / n1, np.nan)
            z = np.where(n2 >= 5, s2 / n2, np.nan)
            cx, cz = s1.sum(1) / n1.sum(1), s2.sum(1) / n2.sum(1)
        if mode == "coin":
            x, z = cx[:, None], cz[:, None]
        elif mode == "match":
            x, z = x - cx[:, None], z - cz[:, None]
        mx, mz = np.isfinite(x).astype(float), np.isfinite(z).astype(float)
        rx, rz = _ranks(x), _ranks(z)
        real.append(mean_corr(rx, mx, rz, mz))
        nl = []
        for _ in range(n_perm):
            p = rng.permutation(len(rz))
            nl.append(mean_corr(rx, mx, rz[p], mz[p]))
        null.append(nl)
        b = (mx * mz).astype(bool)
        cov.append(np.mean((x - np.nanmean(x, 0))[b] * (z - np.nanmean(z, 0))[b]))
        sdy.append(np.std((z - np.nanmean(z, 0))[b]))
        w.append(b.sum())
    # 有的年份幣數不夠（算不出相關）就略過那一年；不可以讓空值混進 p
    ok = np.isfinite(real)
    if not ok.any():
        raise ValueError("沒有任何一年的幣數足夠，不能下結論")
    null = np.array(null)[ok].mean(0)
    m = float(np.mean(np.array(real)[ok]))
    cov, sdy, w = (np.array(v, float)[ok] for v in (cov, sdy, w))
    c = float(np.average(cov, weights=w))
    return {"corr": m, "by_year": dict(zip(map(str, YEARS), np.round(real, 3).tolist())), "null_lo": float(np.quantile(null, .025)),
            "null_hi": float(np.quantile(null, .975)), "p": float((1 + (null >= m).sum()) / (1 + len(null))),
            "cov": c, "sd_true": float(np.sqrt(max(c, 0))), "sd_year": float(np.average(sdy, weights=w))}


def tstat(n, s, ss, nmin):
    with np.errstate(all="ignore"):
        mu = s / n
        t = mu / np.sqrt(np.maximum(ss / n - mu ** 2, 1e-9) / n)
    return np.where(n >= nmin, t, -np.inf)


def matched(te, tr, rng, configs, syms) -> tuple[dict, pd.DataFrame]:
    """每年替每個幣挑過去最好的一組，當年照做（原始淨 R）。"""
    rows, picks, null = [], [], np.zeros((N_PERM, 2))
    for y in YEARS:
        k = y - 2020
        n1, s1, q1 = (a[:k].sum(0) for a in tr)
        n2, s2 = te[0][k], te[1][k]
        t = tstat(n1, s1, q1, 30)
        act = np.flatnonzero(np.isfinite(t).any(1) & (n2.sum(1) > 0))
        best = t[act].argmax(1)
        pool_c = int(tstat(n1.sum(0), s1.sum(0), q1.sum(0), 1000).argmax())
        train_mu = s1[act, best].sum() / n1[act, best].sum()
        rows.append({"year": y, "coins": len(act), "train_r": train_mu, "n": n2[act, best].sum(), "sum": s2[act, best].sum(),
                     "pool_cfg": configs[pool_c], "pool_n": n2[act, pool_c].sum(), "pool_sum": s2[act, pool_c].sum(),
                     "all_n": n2[act].sum(), "all_sum": s2[act].sum()})
        for i, b in zip(act, best):
            picks.append({"year": y, "symbol": syms[i], "config": configs[b], "train_n": int(n1[i, b]), "train_r": s1[i, b] / n1[i, b],
                          "train_t": t[i, b], "test_n": int(n2[i, b]), "test_r": s2[i, b] / n2[i, b] if n2[i, b] else np.nan})
        for p in range(N_PERM):
            b = best[rng.permutation(len(best))]
            null[p] += s2[act, b].sum(), n2[act, b].sum()
    d = pd.DataFrame(rows)
    nm = null[:, 0] / null[:, 1]
    r = d["sum"].sum() / d["n"].sum()
    return {"r": r, "n": int(d["n"].sum()), "train_r": float(np.average(d["train_r"], weights=d["n"])), "pool_r": d["pool_sum"].sum() / d["pool_n"].sum(),
            "avg_all_r": d["all_sum"].sum() / d["all_n"].sum(), "null_mean": nm.mean(), "null_lo": np.quantile(nm, .025),
            "null_hi": np.quantile(nm, .975), "p": (1 + (nm >= r).sum()) / (1 + N_PERM),
            "by_year": {str(a.year): [round(a["sum"] / a["n"], 3), round(a.pool_sum / a.pool_n, 3)] for _, a in d.iterrows()}}, pd.DataFrame(picks)


def top_third(te_r, tr_e, te_e, rng, configs, classes) -> tuple[dict, pd.DataFrame]:
    """每組策略只留過去分數前三分之一的幣：淨 R 比不挑幣好多少。"""
    nc = te_r[0].shape[2]
    acc = {k: np.zeros(nc) for k in ("tn", "ts", "an", "as", "te", "bn", "be")}
    null = np.zeros((N_PERM, 2))
    yr = []
    for y in YEARS:
        k = y - 2020
        n1, s1 = tr_e[0][:k].sum(0), tr_e[1][:k].sum(0)
        n2, s2, e2 = te_r[0][k], te_r[1][k], te_e[1][k]
        with np.errstate(all="ignore"):
            x = np.where((n1 >= 20) & (n2 > 0), s1 / n1, np.nan)
        rk = pd.DataFrame(x).rank(pct=True).to_numpy()
        ok, top = np.isfinite(rk), np.nan_to_num(rk) > 2 / 3
        bot = ok & (np.nan_to_num(rk, nan=1) <= 1 / 3)
        for key, v, mk in (("tn", n2, top), ("ts", s2, top), ("an", n2, ok), ("as", s2, ok), ("te", e2, top), ("bn", n2, bot), ("be", e2, bot)):
            acc[key] += (v * mk).sum(0)
        yr.append([y, (e2 * top).sum() / (n2 * top).sum(), (e2 * bot).sum() / (n2 * bot).sum()])
        act = np.flatnonzero(ok.any(1))
        for p in range(N_PERM):
            q = act[rng.permutation(len(act))]
            tp = top[q]
            null[p] += (e2[act] * tp).sum(), (n2[act] * tp).sum()
    nm = null[:, 0] / null[:, 1]
    g = pd.DataFrame({"config": configs, "class": classes, "n_all": acc["an"], "r_all": acc["as"] / acc["an"], "n_top": acc["tn"], "r_top": acc["ts"] / acc["tn"]})
    v = acc["te"].sum() / acc["tn"].sum()
    pos = (g.r_all <= 0) & (g.r_top > 0)
    return {"edge_top": v, "edge_bottom": acc["be"].sum() / acc["bn"].sum(), "null_lo": np.quantile(nm, .025), "null_hi": np.quantile(nm, .975),
            "p": (1 + (nm >= v).sum()) / (1 + N_PERM), "by_year": [[a, round(b, 4), round(c, 4)] for a, b, c in yr],
            "losing_configs": int((g.r_all <= 0).sum()), "turned_positive": int(pos.sum()),
            "turned_up_0.05": int((pos & (g.r_top > .05)).sum()), "best_turned": g[pos].nlargest(5, "r_top").round(3).to_dict("records")}, g


def trait_cells(d, e, classes) -> pd.DataFrame:
    """策略類 x 特性：每月「高組減低組」的平均，按月算 t，前後兩段。"""
    ci = np.array([CLASSES.index(c) for c in classes], np.int8)[d["c"]]
    rows = []
    for j, tn in enumerate(TRAITS):
        g = d["ter"][d["s"], d["m"], j]
        ok = g >= 0
        key = (ci[ok].astype(np.int64) * 84 + d["m"][ok]) * 3 + g[ok]
        L = len(CLASSES) * 84 * 3
        with np.errstate(all="ignore"):
            n = np.bincount(key, minlength=L).reshape(-1, 84, 3)
            mu = np.bincount(key, e[ok], L).reshape(-1, 84, 3) / n
            raw = np.bincount(key, d["r"][ok], L).reshape(-1, 84, 3)
        for k, cl in enumerate(CLASSES):
            diff = mu[k, :, 2] - mu[k, :, 0]
            row = {"class": cl, "trait": tn}
            for nm, sl in (("h1", slice(0, 48)), ("h2", slice(48, 84))):
                v = diff[sl][np.isfinite(diff[sl])]
                row |= {f"{nm}_diff": v.mean(), f"{nm}_t": v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))}
                for q, lab in enumerate(("low", "mid", "high")):
                    row[f"{nm}_net_{lab}"] = raw[k, sl, q].sum() / n[k, sl, q].sum()
            row["pass"] = row["h1_diff"] * row["h2_diff"] > 0 and min(abs(row["h1_t"]), abs(row["h2_t"])) >= 2
            rows.append(row)
    return pd.DataFrame(rows)


def trait_pick(d, configs, nc) -> dict:
    """每年挑過去 t 最高的「策略 x 特性組」，看下一年；和整池最好的一組比。"""
    ncell = len(TRAITS) * 3
    st = {}
    for w, mon in (("tr", d["xm"]), ("te", d["m"])):
        a = np.zeros((3, 8, nc, ncell))
        for j in range(len(TRAITS)):
            g = d["ter"][d["s"], d["m"], j]
            ok = g >= 0
            key = ((mon[ok] // 12).astype(np.int64) * nc + d["c"][ok]) * 3 + g[ok]
            for q, v in enumerate((None, d["r"][ok], d["r"][ok].astype(float) ** 2)):
                a[q, :, :, j * 3:j * 3 + 3] = np.bincount(key, v, 8 * nc * 3).reshape(8, nc, 3)
        st[w] = a
    rows = []
    for y in YEARS:
        k = y - 2020
        n, s, q = st["tr"][:, :k].sum(1)
        i, c = np.unravel_index(tstat(n, s, q, 300).argmax(), n.shape)
        n2, s2 = st["te"][0, k, i, c], st["te"][1, k, i, c]
        rows.append({"year": y, "config": str(configs[i]), "cell": f"{TRAITS[c // 3]}:{('low', 'mid', 'high')[c % 3]}", "train_r": s[i, c] / n[i, c],
                     "test_n": int(n2), "test_r": s2 / n2})
    g = pd.DataFrame(rows)
    return {"r": float(np.average(g.test_r, weights=g.test_n)), "train_r": float(g.train_r.mean()), "rows": g.round(3).to_dict("records")}


def rescue(d, e, classes, nc, ns) -> dict:
    """補充（看過主結果後加的）：整池在 2020～2023 賠錢的策略，有沒有只在某些幣／某類幣有效？

    只用 2020～2023 挑「t ≥ 2、淨賺」的配對，看 2024 以後的淨 R。"""
    h1, h2 = d["xm"] < 48, d["m"] >= 48
    def agg(key, L):
        return [[np.bincount(key[h], w, L) for w in (None, d["r"][h], d["r"][h].astype(float) ** 2)] for h in (h1, h2)]
    (n, s, _), _ = agg(d["c"].astype(np.int64), nc)
    lose = s / np.maximum(n, 1) < 0
    out = {"losing_configs_h1": int(lose.sum())}
    def line(a, b, cfg_of, nmin):
        t = tstat(*a, nmin)
        cand = (a[0] >= nmin) & lose[cfg_of]
        p = cand & (t >= 2)
        return {"tested": int(cand.sum()), "picked": int(p.sum()),
                "before_r": a[1][p].sum() / a[0][p].sum(), "after_n": int(b[0][p].sum()), "after_r": b[1][p].sum() / b[0][p].sum(),
                "after_r_not_picked": b[1][cand & ~p].sum() / b[0][cand & ~p].sum()}
    L = nc * ns
    a, b = agg(d["c"].astype(np.int64) * ns + d["s"], L)
    out["by_coin"] = line(a, b, np.arange(L) // ns, 30)
    pa, pb = [], []
    for j in range(len(TRAITS)):
        g = d["ter"][d["s"], d["m"], j].astype(np.int64)
        a, b = agg(d["c"].astype(np.int64) * 4 + g + 1, nc * 4)
        pa.append(a), pb.append(b)
    a, b = ([np.concatenate([x[q].reshape(nc, 4)[:, 1:].ravel() for x in P]) for q in range(3)] for P in (pa, pb))
    out["by_trait"] = line(a, b, np.tile(np.repeat(np.arange(nc), 3), len(TRAITS)), 300)
    return out


def live_traits(d, e, cfgs) -> pd.DataFrame:
    """補充：實盤維加斯（2H+4H）在各特性組的淨 R，前後兩段；t 按月分群。"""
    ix = np.isin(d["c"], np.flatnonzero(np.char.startswith(cfgs, "vegas_live|live")))
    q = pd.DataFrame({"m": d["m"][ix], "r": d["r"][ix], "e": e[ix]})
    ter = d["ter"][d["s"][ix], d["m"][ix]]
    rows = []
    for j, tn in enumerate(TRAITS):
        for h, mk in (("2020-23", q.m < 48), ("2024+", q.m >= 48)):
            x = q[mk].assign(g=ter[mk.to_numpy(), j])
            p = x.pivot_table(index="m", columns="g", values="e")
            v = (p[2] - p[0]).dropna()
            rows.append({"trait": tn, "period": h, **{k: x[x.g == i].r.mean() for i, k in enumerate(("low", "mid", "high"))},
                         "n_low": int((x.g == 0).sum()), "n_high": int((x.g == 2).sum()), "diff_t": v.mean() / (v.std() / np.sqrt(len(v)))})
    return pd.DataFrame(rows)


def within_trait(d, j: int, nc: int, ns: int, rng) -> dict:
    """補充：只和同一個特性組的幣比（同策略、同月、同方向），配對還剩多少。"""
    ter = d["ter"][d["s"], d["m"], j].astype(np.int64) + 1
    key = ((d["c"].astype(np.int64) * 84 + d["m"]) * 2 + (d["side"] > 0)) * 4 + ter
    mu = np.bincount(key, d["r"]) / np.maximum(np.bincount(key), 1)
    e = d["r"] - mu[key]
    q = persistence(cube(d, e, d["m"], nc, ns), cube(d, e, d["xm"], nc, ns), rng, 100, "match")
    return {k: q[k] for k in ("corr", "null_hi", "sd_true")}


def load() -> dict:
    z = np.load(OUT / "trades.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def run() -> dict:
    d = load()
    cfgs, cls, syms = d["configs"], d["classes"], d["syms"]
    nc, ns = len(cfgs), len(syms)
    rng = np.random.default_rng(20270102)
    e = demean(d)
    te_e, tr_e = cube(d, e, d["m"], nc, ns), cube(d, e, d["xm"], nc, ns)
    te_r, tr_r = cube(d, d["r"], d["m"], nc, ns), cube(d, d["r"], d["xm"], nc, ns)
    res = {"trades": len(e), "configs": nc, "coins": ns}
    for mode in ("raw", "coin", "match"):
        res[f"T1_{mode}"] = persistence(te_e, tr_e, rng, mode=mode)
    for c in CLASSES:
        ix = np.flatnonzero(cls == c)
        res[f"T1_class_{c}"] = persistence([a[:, :, ix] for a in te_e], [a[:, :, ix] for a in tr_e], rng)
    live = np.flatnonzero(np.char.startswith(cfgs, "vegas_live|live"))
    res["T1_vegas_live"] = persistence([a[:, :, live] for a in te_e], [a[:, :, live] for a in tr_e], rng, act_min=(20, 5))
    res["T2_matched"], picks = matched(te_r, tr_r, rng, cfgs, syms)
    res["T2_top_third"], tt = top_third(te_r, tr_e, te_e, rng, cfgs, cls)
    tc = trait_cells(d, e, cls)
    res["T4_pass"] = int(tc["pass"].sum())
    res["T4_half_corr"] = float(np.corrcoef(tc.h1_diff, tc.h2_diff)[0, 1])
    res["T4_same_sign"] = int((tc.h1_diff * tc.h2_diff > 0).sum())
    res["T4_pick"] = trait_pick(d, cfgs, nc)
    # T5：先把測試年的幣名打亂（一定沒有配對）→ 檢驗必須說沒有；再塞假的配對 → 必須抓得到
    sc = [a.copy() for a in te_e]
    for k in range(1, 7):
        act = np.flatnonzero(sc[0][k].sum(1) >= 50)
        p = rng.permutation(act)
        for a in sc:
            a[k][act] = a[k][p]
    keys = ("corr", "null_hi", "p", "sd_true")
    q = persistence(sc, tr_e, rng, 200, "match")
    res["T5_scrambled"] = {k: q[k] for k in keys}
    for size in (0.05, 0.1, 0.2):
        fake = size * (rng.random((ns, nc)) < 0.10)
        fake = fake - fake.mean(0)
        b_te = [sc[0], sc[1] + sc[0] * fake]
        b_tr = [tr_e[0], tr_e[1] + tr_e[0] * fake]
        q = persistence(b_te, b_tr, rng, 200, "match")
        res[f"T5_inject_{size}"] = {k: q[k] for k in keys}
    res["S_rescue"] = rescue(d, e, cls, nc, ns)
    for t in ("adv", "vol90"):
        res[f"S_within_{t}"] = within_trait(d, TRAITS.index(t), nc, ns, rng)
    lt = live_traits(d, e, cfgs)
    lt.round(4).to_csv(REP / "coin_fit_live_vegas_20270102.csv", index=False)
    REP.mkdir(parents=True, exist_ok=True)
    tc.round(4).to_csv(REP / "coin_fit_traits_20270102.csv", index=False)
    tt.round(4).to_csv(REP / "coin_fit_top_third_20270102.csv", index=False)
    picks.round(4).to_csv(OUT / "picks.csv", index=False)
    res = json.loads(json.dumps(res, default=float))
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    out = {"export": export, "collect": collect, "run": run}[cmd]()
    if out:
        print(json.dumps(out, ensure_ascii=False, indent=1))
