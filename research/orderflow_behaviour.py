"""大單與小單實際在做什麼：描述性統計，不是策略（2026-12-31）。

CRYPTO_ST_LOCAL=/tmp/cst TICK_LOCAL=/tmp/tick python -m research.orderflow_behaviour [SYM ...]
輸出 reports/signals/orderflow_behaviour_20261231.csv（表、列、欄、值、t、樣本數）。t 用 UTC 日分群。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir
from research import chart_patterns as m
from research import orderflow_smc as x
from research.crypto_st import DAY, HOUR, load

SESS = {"亞洲": (1200, 1440), "倫敦": (120, 300), "紐約早盤": (420, 600), "紐約其他": (600, 960)}
QUAD = {(1, -1): "大單買、小單賣", (-1, 1): "大單賣、小單買", (1, 1): "大小單都買", (-1, -1): "大小單都賣"}


def fwd(c, i, k):
    """第 i 根收盤之後 k 根 5 分的報酬（bp）。"""
    j = np.minimum(i + k, len(c) - 1)
    return np.where(i + k < len(c), (c[j] / c[i] - 1) * 1e4, np.nan)


def coin(arg):
    sym, pool = arg
    b = load(sym)
    fl = x.Flow(sym, b)
    mo = set(pool.loc[pool["symbol"] == sym, "month"])
    use = lambda t: pd.DatetimeIndex(pd.to_datetime(np.asarray(t), unit="ms")).to_period("M").astype(str).isin(mo)
    out = {}
    h1 = x.FF(b, fl, HOUR)
    f = h1.f
    i = f.end - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        d = pd.DataFrame({"t": f.t, "ret": (f.c / f.o - 1) * 1e4, "Ls": h1.L / h1.tot, "Ss": h1.S / h1.tot, "zL": h1.zL, "zS": h1.zS,
                          "tot": h1.tot, "mn": b.ny[0][f.end - HOUR]})
    for k, n in ((HOUR, "f1"), (4 * HOUR, "f4"), (DAY, "f24")):
        d[n] = fwd(b.c, i, k)
    ht = x.heat_of(sym, b, fl)
    U, D, pu, pd_ = ht[i, 2:].T
    d["aL"], d["aS"] = (ht[f.off:f.off + len(f.c) * HOUR, j].reshape(-1, HOUR).sum(axis=1) * f.c for j in (0, 1))
    # 最密價位和對稱另一邊，24 小時內誰先被碰到
    hi, lo = (pd.Series(v[::-1]).rolling(DAY, min_periods=DAY).agg(w).to_numpy()[::-1] for v, w in ((b.h, "max"), (b.l, "min")))
    nx = np.minimum(i + 1, len(hi) - 1)
    H, L = hi[nx], lo[nx]
    for nm, px, amt, oth in (("up", pu, U, D), ("dn", pd_, D, U)):
        mir = f.c ** 2 / px
        up = px > f.c
        d[f"hit_{nm}"] = np.where(np.isfinite(px + H), np.where(up, H >= px, L <= px), np.nan)
        d[f"mir_{nm}"] = np.where(np.isfinite(px + H), np.where(up, L <= mir, H >= mir), np.nan)
        d[f"big_{nm}"] = amt >= h1.quant(amt, 0.9)
        d[f"dom_{nm}"] = amt >= 3 * oth
    out["h"] = d[use(d["t"])].assign(symbol=sym)
    # 刺穿前一日高低點那根 15 分
    q = x.FF(b, fl, 3)
    g = q.f
    ph, pl = x.prev_hl(g, q.day)
    pc = np.r_[np.nan, g.c[:-1]]
    rows = []
    for s, hit in ((1, (g.l < pl) & (pc >= pl)), (-1, (g.h > ph) & (pc <= ph))):
        k = np.flatnonzero(hit)
        _, first = np.unique(q.day[k], return_index=True)
        k = k[first]
        lv = pl if s > 0 else ph
        rows.append(pd.DataFrame({"t": g.t[k], "s": s, "back": s * g.c[k] > s * lv[k], "L": s * q.L[k] / q.tot[k], "S": s * q.S[k] / q.tot[k],
                                  "mn": b.ny[0][g.end[k] - 3], **{n: s * fwd(b.c, g.end[k] - 1, w) for w, n in ((HOUR, "f1"), (4 * HOUR, "f4"), (DAY, "f24"))}}))
    sw = pd.concat(rows)
    out["sw"] = sw[use(sw["t"])].assign(symbol=sym)
    # 倫敦、紐約時段有沒有掃前一個區間，掃了之後 4 小時往哪走
    rows = []
    mn = b.ny[0][g.end - 3]
    for nm, ((r0, r1), (w0, w1)) in x.KZ.items():
        rh = rl = np.nan
        hi_, lo_ = np.nan, np.nan
        for t in range(1, len(mn)):
            if r0 <= mn[t] < r1:
                if not r0 <= mn[t - 1] < r1:
                    rh, rl = -np.inf, np.inf
                rh, rl = max(rh, g.h[t]), min(rl, g.l[t])
            if mn[t] == w0 and np.isfinite(rh):
                e = t + (w1 - w0) // 15
                if e < len(mn):
                    a, z = np.flatnonzero(g.h[t:e] > rh), np.flatnonzero(g.l[t:e] < rl)
                    first = 0 if not len(a) and not len(z) else (1 if not len(z) or (len(a) and a[0] < z[0]) else -1)
                    r = np.nan
                    if first:
                        j = t + (a[0] if first > 0 else z[0])
                        r = first * fwd(b.c, np.array([g.end[j] - 1]), 4 * HOUR)[0]
                    rows.append((g.t[t], nm, first, r))
    out["kz"] = pd.DataFrame(rows, columns=["t", "sess", "first", "f4"])
    out["kz"] = out["kz"][use(out["kz"]["t"])].assign(symbol=sym)
    return out


def mt(v: pd.Series, t: pd.Series) -> tuple[float, float, int]:
    """平均、日分群 t、筆數。"""
    ok = v.notna()
    v, day = v[ok].astype(float), t[ok] // x.DAY_MS
    if len(v) < 30:
        return np.nan, np.nan, len(v)
    g = (v - v.mean()).groupby(day).sum()
    return v.mean(), v.mean() / (np.sqrt((g ** 2).sum()) / len(v)), len(v)


def main(argv):
    pool, syms = m.universe()
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(coin, [(s, pool) for s in argv or syms], chunksize=1))
    h, sw, kz = (pd.concat([r[k] for r in res], ignore_index=True) for k in ("h", "sw", "kz"))
    lo = int(m.FULL[0].timestamp() * 1000)
    h, sw, kz = (d[d["t"] >= lo].reset_index(drop=True) for d in (h, sw, kz))
    rows = []

    def add(tab, row, col, v, t):
        a = mt(v, t)
        rows.append((tab, row, col, *a))

    z = h.dropna(subset=["zL", "zS"]).copy()
    for n in ("f1", "f4", "f24"):  # 扣掉同時間所有幣的平均，看幣和幣之間的差別
        z[n + "x"] = z[n] - z.groupby("t")[n].transform("mean")
    by = z.groupby("symbol")
    for a, c in (("Ls", "ret"), ("Ss", "ret"), ("Ls", "Ss")):
        r = by.apply(lambda d: d[a].corr(d[c]) if len(d) > 500 else np.nan)
        rows.append(("同一小時相關", a, c, r.median(), np.nan, int(r.notna().sum())))
    for w in ("zL", "zS"):
        cut = pd.cut(z[w], [-np.inf, -2, -1, 1, 2, np.inf], labels=["<-2", "-2~-1", "-1~1", "1~2", ">2"])
        for g, d in z.groupby(cut, observed=True):
            for n in ("f1", "f4", "f24", "f1x", "f4x", "f24x"):
                add(w + " 之後報酬bp", g, n, d[n], d["t"])
    for (a, s), nm in QUAD.items():
        d = z[(a * z["zL"] >= 1) & (s * z["zS"] >= 1)]
        for n in ("f1", "f4", "f24", "f1x", "f4x", "f24x"):
            add("大小單組合之後報酬bp", nm, n, d[n], d["t"])
    for nm, (a, e) in SESS.items():
        d = z[(z["mn"] >= a) & (z["mn"] < e)]
        add("時段", nm, "每小時波動bp", d["ret"].abs(), d["t"])
        add("時段", nm, "這小時漲跌延續到下一小時bp", np.sign(d["ret"]) * d["f1"], d["t"])
        for w in ("zL", "zS"):
            q = d[d[w].abs() >= 2]
            add("時段", nm, w + "極端後4小時同向bp", np.sign(q[w]) * q["f4"], q["t"])
    for s, nm in ((1, "跌破昨低"), (-1, "突破昨高")):
        d = sw[sw["s"] == s]  # 數字都轉成「反轉方向為正」
        for n, v in (("當根收回比例", d["back"]), ("大單站在反轉方向的比例", (d["L"] > 0).where(d["L"].notna())), ("小單站在反轉方向的比例", (d["S"] > 0).where(d["S"].notna())),
                     ("大單淨額佔比", d["L"]), ("小單淨額佔比", d["S"]), ("之後4小時反轉bp", d["f4"]), ("之後24小時反轉bp", d["f24"])):
            add("掃昨日高低", nm, n, v.astype(float), d["t"])
        for (a, e), q in (((1, -1), "大單反轉、小單順勢"), ((-1, 1), "大單順勢、小單反轉"), ((-1, -1), "都順勢"), ((1, 1), "都反轉")):
            k = d[(a * d["L"] > 0) & (e * d["S"] > 0)]
            for n in ("f1", "f4", "f24"):
                add("掃昨日高低：" + nm, q, n, k[n], k["t"])
    for nm, d in kz.groupby("sess"):
        add("時段掃區間", nm, "有掃的比例", (d["first"] != 0).astype(float), d["t"])
        add("時段掃區間", nm, "先掃高點後4小時延續bp", d.loc[d["first"] > 0, "f4"], d.loc[d["first"] > 0, "t"])
        add("時段掃區間", nm, "先掃低點後4小時延續bp", d.loc[d["first"] < 0, "f4"], d.loc[d["first"] < 0, "t"])
    for sd, nm in (("up", "上方空單爆倉區"), ("dn", "下方多單爆倉區")):
        for lab, k in (("全部", h[f"hit_{sd}"].notna()), ("最大10%", h[f"big_{sd}"]), ("最大10%且3倍於另一邊", h[f"big_{sd}"] & h[f"dom_{sd}"])):
            d = h[k]
            add("爆倉圖 24h 碰到率", nm + "：" + lab, "爆倉區", d[f"hit_{sd}"], d["t"])
            add("爆倉圖 24h 碰到率", nm + "：" + lab, "對稱另一邊", d[f"mir_{sd}"], d["t"])
            add("爆倉圖 24h 碰到率", nm + "：" + lab, "差", d[f"hit_{sd}"] - d[f"mir_{sd}"], d["t"])
    real = pd.read_csv(data_dir("binance_flow") / "liq_cm_1h.csv.gz")
    real_check(h, real, rows)
    pd.DataFrame(rows, columns=["table", "row", "col", "value", "t", "n"]).to_csv(
        "reports/signals/orderflow_behaviour_20261231.csv" if not argv else "/tmp/beh_try.csv", index=False, float_format="%.5g")


def real_check(h, real, rows):
    """自估爆倉量 vs 幣本位真實爆倉（小時，Spearman；另列扣掉波動後）。"""
    rng = real.groupby("symbol")["time"].agg(["min", "max"])
    h = h[h["symbol"].isin(rng.index)]
    h = h[(h["t"] >= h["symbol"].map(rng["min"])) & (h["t"] <= h["symbol"].map(rng["max"]))]
    h = h.merge(real.rename(columns={"time": "t"})[["t", "symbol", "long_liq", "short_liq"]], on=["t", "symbol"], how="left")
    h[["long_liq", "short_liq"]] = h[["long_liq", "short_liq"]].fillna(0)  # 檔案只列有爆倉的小時
    for est, col in (("aL", "long_liq"), ("aS", "short_liq")):
        r1, r2 = [], []
        for s, d in h.dropna(subset=[est]).groupby("symbol"):
            if len(d) < 500:
                continue
            k = d[[est, col]].rank().assign(v=d["ret"].abs().rank(), r=d["ret"].rank())
            c = k.corr().to_numpy()
            r1.append(c[0, 1])
            p = -np.linalg.pinv(c)
            r2.append(p[0, 1] / np.sqrt(p[0, 0] * p[1, 1]))
        rows.append(("自估爆倉 vs 真實", est, "等級相關中位數", np.median(r1) if r1 else np.nan, np.nan, len(r1)))
        rows.append(("自估爆倉 vs 真實", est, "扣掉漲跌和波動後", np.median(r2) if r2 else np.nan, np.nan, len(r2)))


if __name__ == "__main__":
    main(sys.argv[1:])
