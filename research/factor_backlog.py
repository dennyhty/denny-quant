"""待測清單（reports/factor_factory/backlog.md）的因子：公式、資料、三道閘門、描述用組合。只做研究。

    python -m research.papers_xsec_data             # 加密幣資料（/tmp/papers/inputs.pkl）
    python -m research.multifactor_holdout data     # 第三關：沒用過的幣×月
    python -m research.factor_backlog data          # 現貨 1 小時成交額（只補快取裡沒有的）
    python -m research.factor_backlog               # 跑這一批

公式輸出都是 週 x 幣（第 k 列 = 再平衡日 reb[k] 收盤），只用當天（含）以前的資料。篩選、模擬、判定全部沿用 factor_factory。
"""

from __future__ import annotations

import dataclasses
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import research.candidates_xsec as cx
import research.factor_factory as ff
import research.multifactor as mf
import research.papers_xsec as px
from research.factor_library import roll
from research.universe_buckets import base_coin

BATCH = "20270102"
REPORTS = mf.ROOT / "reports" / "factor_factory"
OUT = mf.ROOT / "output" / "factor_backlog"
CONFIRM = "2024-01-01"
# 主設定 -> (類別, 家族合計組數, 鄰近)。組數在 backlog.md 事先登記，看到結果後不能改小
IDEAS = {"peer_mom_7": ("領先落後", 147, ("peer_mom_7_n3", "peer_mom_7_n10", "peer_mom_14")),
         "coskew_120": ("風險", 166, ("coskew_60", "coskew_180")),
         "spot_share_30": ("現貨", 172, ("spot_share_14", "spot_share_60"))}


# ---------------------------------------------------------------- 公式

def residual(c: pd.DataFrame, bench: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(殘差報酬 e, 大盤報酬 m)，算法同 factor_library.price_factors 的 res（測試會比對）。"""
    r = c / c.shift(1) - 1
    m = pd.DataFrame({s: bench for s in c.columns}).where(r.notna())
    beta = roll(r * m, 60).mean().sub(roll(r, 60).mean() * roll(m, 60).mean()) / roll(m, 60).var()
    return r - beta.shift(1) * m, m


def same_coin(syms: list[str]) -> np.ndarray:
    """幣 x 幣：是不是同一個幣（去掉 1000 等倍數後）。"""
    b = [set(base_coin(s)) for s in syms]
    return np.array([[bool(x & y) for y in b] for x in b])


def pair_corr(x: np.ndarray, minn: int) -> np.ndarray:
    """欄 x 欄的相關，每一對只用兩邊都有值的列；不到 minn 列是 NaN。"""
    w = np.isfinite(x).astype(float)
    z = np.nan_to_num(x)
    n = w.T @ w
    with np.errstate(divide="ignore", invalid="ignore"):
        mi, mj = (z.T @ w) / n, (w.T @ z) / n
        cov = (z.T @ z) / n - mi * mj
        vi, vj = ((z * z).T @ w) / n - mi * mi, (w.T @ (z * z)) / n - mj * mj
        rho = cov / np.sqrt(vi * vj)
    return np.where((n >= minn) & (vi > 1e-12) & (vj > 1e-12), rho, np.nan)


def peer_mom(e: np.ndarray, member: np.ndarray, reb: np.ndarray, syms: list[str], peers: int = 5, hold: int = 7, look: int = 90) -> np.ndarray:
    """最像的 peers 個同儕，最近 hold 天殘差報酬合計的平均。選同儕的 look 天窗口不含最近 hold 天。"""
    b, same = syms.index(px.HEDGE), same_coin(syms)
    out = np.full((len(reb), len(syms)), np.nan)
    for k, a in enumerate(reb):
        if a - hold - look + 1 < 0:
            continue
        recent = e[a - hold + 1:a + 1].sum(axis=0)                   # 有一天缺就是 NaN
        cand = member[a] & np.isfinite(recent)
        cand[b] = False
        rho = pair_corr(e[a - hold - look + 1:a - hold + 1], math.ceil(0.8 * look))
        rho = np.where(cand[None, :] & ~same & (rho > 0), rho, -np.inf)
        if len(syms) < peers:
            continue
        top = np.argsort(-rho, axis=1, kind="stable")[:, :peers]
        ok = np.isfinite(np.take_along_axis(rho, top, axis=1)).all(axis=1)
        out[k, ok] = recent[top[ok]].mean(axis=1)
    out[:, b] = np.nan
    return out


def coskew(e: np.ndarray, m: np.ndarray, reb: np.ndarray, n: int = 120) -> np.ndarray:
    """殘差和大盤波動平方的標準化共偏態。"""
    def f(a):
        x, y = px._win(e, a, n), px._win(m, a, n)
        ok = np.isfinite(x) & np.isfinite(y)
        cnt = ok.sum(axis=0)
        mean = lambda z: np.where(ok, z, 0).sum(axis=0) / np.maximum(cnt, 1)  # noqa: E731
        u, d = x - mean(x), y - mean(y)
        den = np.sqrt(mean(u * u)) * mean(d * d)
        return np.where((cnt >= math.ceil(0.8 * n)) & (den > 0), mean(u * d * d) / np.where(den > 0, den, 1), np.nan)
    return np.array([f(a) for a in reb])


def spot_share(spot: np.ndarray, perp: np.ndarray, reb: np.ndarray, n: int = 30) -> np.ndarray:
    """最近 n 天現貨成交額 ÷（現貨 ＋ 永續），只用兩邊都有值而且永續 > 0 的日子。"""
    ok = np.isfinite(spot) & np.isfinite(perp) & (perp > 0)
    s, p = np.where(ok, spot, np.nan), np.where(ok, perp, np.nan)

    def f(a):
        x, y = px._win(s, a, n), px._win(p, a, n)
        sx, sy = np.nansum(x, axis=0), np.nansum(y, axis=0)
        return np.where(np.isfinite(x).sum(axis=0) >= math.ceil(0.8 * n), sx / np.where(sy > 0, sx + sy, 1), np.nan)
    return np.array([f(a) for a in reb])


def scores(m: px.Mat, spot: np.ndarray) -> dict[str, np.ndarray]:
    c = pd.DataFrame(m.p.close, m.p.days, m.p.syms)
    e, mkt = (x.to_numpy(float) for x in residual(c, c[px.HEDGE].pct_change(fill_method=None)))
    peer = lambda **kw: peer_mom(e, m.pool_day, m.reb, m.p.syms, **kw)  # noqa: E731
    f = {"peer_mom_7": peer(), "peer_mom_7_n3": peer(peers=3), "peer_mom_7_n10": peer(peers=10), "peer_mom_14": peer(hold=14),
         **{f"coskew_{n}": coskew(e, mkt, m.reb, n) for n in (120, 60, 180)},
         **{f"spot_share_{n}": spot_share(spot, m.flow["quote_volume"], m.reb, n) for n in (30, 14, 60)}}
    b = m.p.syms.index(px.HEDGE)
    for x in f.values():
        x[:, b] = np.nan
    return f


# ---------------------------------------------------------------- 現貨資料

def fetch_spot(syms: list[str]) -> None:
    """把快取裡沒有的現貨 1 小時月檔補下來（公開檔，不用金鑰）。格式同 spot_liq_data。"""
    from denny_quant.pit_universe import _list_prefixes, _session
    from denny_quant.spot_history import _keys
    from research import spot_liq_data as sl

    s = _session(24)
    pre = "data/spot/monthly/klines/"
    listed = {p[len(pre):].strip("/") for p in _list_prefixes(pre, s)}
    code = {x: sl.spot_symbol(x, listed) for x in syms}
    none = [x for x, c in code.items() if c is None]
    todo = [x for x, c in code.items() if c is not None and not sl.path_of(x, "spot").exists()]
    print("合約", len(syms), "沒有現貨", len(none), "要下載", len(todo), flush=True)
    with ThreadPoolExecutor(24) as ex:
        for i, x in enumerate(todo):
            keys = [k for k in _keys(f"{pre}{code[x]}/1h/", s) if k[-11:-7] >= "2019"]
            if keys:
                d = pd.concat(ex.map(lambda k: sl._read(k, s), keys)).drop_duplicates("time").sort_values("time")
                sl._save(d, sl.path_of(x, "spot"))
            else:
                print("2019 年後沒有現貨月檔", x)
            if i % 25 == 0:
                print(i, x, len(keys), flush=True)
    print("沒有現貨：", " ".join(none))


def load_spot(m: px.Mat) -> np.ndarray:
    """日 x 幣的現貨成交額（USDT）；當天一根小時 K 都沒有就是 NaN。"""
    from research import spot_liq_data as sl

    def one(s):
        p = sl.path_of(s, "spot")
        if not p.exists():
            return s, None
        d = pd.read_csv(p, usecols=["time", "q"])
        return s, d["q"].groupby(pd.to_datetime(d["time"], unit="ms", utc=True).dt.floor("D")).sum()
    with ThreadPoolExecutor(8) as ex:
        got = {s: x for s, x in ex.map(one, m.p.syms) if x is not None}
    return pd.DataFrame(got, columns=m.p.syms).reindex(m.p.days).to_numpy(float)


def holdout_inputs():
    from research.multifactor_holdout import INPUTS

    with Path(INPUTS).open("rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- 執行

def only(mk: ff.Market, f: dict, names, name: str = "crypto") -> ff.Market:
    return dataclasses.replace(mk, name=name, batch1=None, x={k: (next((v[0] for i, v in IDEAS.items() if k == i or k in v[2]), ""), f[k]) for k in names})


def size_neutral(rank_size: np.ndarray, r: np.ndarray) -> np.ndarray:
    """每週把分數名次對市值名次做迴歸，留下殘差（只描述）。"""
    out = np.full(r.shape, np.nan)
    for k in range(len(r)):
        ok = np.isfinite(r[k]) & np.isfinite(rank_size[k])
        if ok.sum() >= cx.MIN_ELIG:
            a = np.column_stack([np.ones(ok.sum()), rank_size[k, ok]])
            out[k, ok] = r[k, ok] - a @ np.linalg.lstsq(a, r[k, ok], rcond=None)[0]
    return out


def main() -> None:
    from research.papers_xsec_data import load_inputs

    for d in (OUT, REPORTS):
        d.mkdir(parents=True, exist_ok=True)
    ff.OUT = OUT
    full, m = ff.crypto_market(load_inputs())
    f = scores(m, load_spot(m))
    other, mo = ff.crypto_market(holdout_inputs(), extras=False)
    fo = scores(mo, load_spot(mo))
    everything = [n for k, v in IDEAS.items() for n in (k, *v[2])]
    mk, near = only(full, f, IDEAS), only(full, f, everything)
    y, ranks, ics = ff.prep(mk)
    print("幣", len(m.p.syms) - 1, "每週檔數中位", int(np.median(mk.elig.sum(axis=1))), "sanity", ff.sanity(mk, y), flush=True)

    def add_other(t, names):
        _, _, io = ff.prep(only(other, fo, names))
        return t.merge(pd.DataFrame({"factor": list(names), "ic_other": np.nanmean(io, axis=1), "t_other": [ff.nw_t(v) for v in io],
                                     "weeks_other": np.isfinite(io).sum(axis=1)}), on="factor", how="left")
    t = ff.finish(mk, add_other(ff.screen(mk, ics, ranks), IDEAS), ranks)
    _, rn, icn = ff.prep(near)                                     # 鄰近：只描述，不參加 BH
    tn = add_other(ff.screen(near, icn, rn), everything)[["factor", "ic_d", "t_d", "ic_c", "t_c", "ic_other", "t_other"]]

    # 和既有 203 個因子像不像
    _, old, _ = ff.prep(full)
    names = list(full.x)
    conf = mk.weeks > pd.Timestamp(mk.disc_end, tz="UTC")
    desc = []
    for i, k in enumerate(IDEAS):
        c = pd.Series(ff.factor_corr(np.concatenate([ranks[[i]], old]))[0, 1:], names)
        c = c[c.abs().sort_values(ascending=False).index]
        desc += [{"factor": k, "item": f"corr:{n}", "value": v} for n, v in c.head(8).items()]
        ic = ff.ic_series(size_neutral(old[names.index("size_rank")], ranks[i]), y, mk.elig)
        desc += [{"factor": k, "item": "ic_after_size", "value": np.nanmean(ic)}, {"factor": k, "item": "t_after_size", "value": ff.nw_t(ic)},
                 {"factor": k, "item": "t_after_size_confirm", "value": ff.nw_t(ic[conf])}]
        for label, mm, ff_ in (("main", mk, f), ("other", other, fo)):
            for yr in sorted(set(mm.weeks.year)):
                w = mm.weeks.year == yr
                e = mm.elig[w]
                desc.append({"factor": k, "item": f"no_score_{label}:{yr}", "value": float((e & ~np.isfinite(ff_[k][w])).sum()), "of": float(e.sum())})

    # 組合：不論過不過三關都算，沒過三關的只描述
    jobs, mks, sc = [], {}, {}
    sign = dict(zip(t["factor"], t["sign"]))
    for k, (_, fam, nb) in IDEAS.items():
        if not np.isfinite(sign[k]) or sign[k] == 0:
            print(k, "探索期週數不足，沒有方向，不做組合")
            continue
        mks[k] = dataclasses.replace(mk, name=k)
        ff.FAMILY[k], ff.CONFIGS[k] = fam, (k, 0.2, [*((n, 0.2) for n in nb), (k, 0.3)])
        for n in (k, *nb):
            sc[(k, n)] = sign[k] * rn[everything.index(n)].astype(float)      # 鄰近用主設定的方向
        st = mk.start
        jobs += [(k, k, 0.2, "main", 0, st), (k, k, 0.2, "main", 0, CONFIRM), *((k, n, q, "main", 0, st) for n, q in ff.CONFIGS[k][2]),
                 *((k, k, 0.2, "shuffle", d, st) for d in range(5)), (k, k, 0.2, "stale", ff.STALE, st)]
    ff._G.update(mk=mks, s=sc)
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        res = {j: (r, d) for j, r, d in ex.map(ff._sim, jobs)}
    summ, vegas = [], mf.vegas_daily()
    for k in mks:
        d, rows, _ = ff.summarise(mks[k], k, res, vegas)
        d["clusters"] = rows["time"].dt.strftime("%Y-%m").nunique()
        d["net_r_confirm"] = px._mean(res[(k, k, 0.2, "main", 0, CONFIRM)][0])
        d["three_gates"] = bool(t.set_index("factor")["confirmed"][k])
        if not d["three_gates"]:
            d["verdict"] = "不過（三關沒過，組合只描述）"
        summ.append(d)
    for name, x in (("screen", t), ("neighbors", tn), ("portfolio", pd.DataFrame(summ)), ("describe", pd.DataFrame(desc))):
        x.to_csv(REPORTS / f"backlog_batch_{BATCH}_{name}.csv", index=False, float_format="%.5g")
        print(f"\n== {name}\n", (x.T if name in ("screen", "portfolio") else x).to_string())


def data() -> None:
    from research.papers_xsec_data import load_inputs

    fetch_spot(sorted(set(load_inputs().data) | set(holdout_inputs().data)))


if __name__ == "__main__":
    data() if "data" in sys.argv[1:] else main()
