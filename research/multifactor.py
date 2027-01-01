"""多因子綜合評分，每週做多高分、做空低分（reports/signals/prereg_multifactor_20270101.md，只做研究，規格已凍結）。

    python -m research.papers_xsec_data     # 先準備資料（/tmp/papers/inputs.pkl）
    python -m research.multifactor          # 4 組＋鄰近＋對照＋關卡＋因子描述＋維加斯風險拆解

組合帳務、成本、BTC 對沖都用 research/papers_xsec.py 的 simulate。
時間：第 a 天（週日）收盤 = 週一 00:00 = T；分數只用 T 之前知道的資料。第 s 週的結果要到第 s+1 次再平衡才知道。
"""

from __future__ import annotations

import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import research.candidates_xsec as cx
import research.papers_xsec as px
from research.candidates_common import RISK
from research.validation_gate import GateConfig, evaluate, report_md

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "multifactor"
REPORTS = ROOT / "reports" / "signals"
VEGAS = ROOT / "web" / "perf" / "vegas_backtest.json"
SEED = 20270101
FAMILY_TRIALS = 128
MIN_GROUPS = 3
GROUPS = ("動能", "低風險", "持有成本", "供給", "擁擠度", "訂單流")


# ---------------------------------------------------------------- 因子

def rank_row(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """一週的橫向名次 [-0.5, 0.5]；缺值保持 NaN（不補中位數）。"""
    out = np.full(x.shape, np.nan)
    use = ok & np.isfinite(x)
    if use.sum() >= 2:
        r = pd.Series(x[use]).rank().to_numpy()
        out[use] = (r - 0.5) / use.sum() - 0.5
    return out


def rank_weeks(x: np.ndarray, elig: np.ndarray) -> np.ndarray:
    return np.array([rank_row(x[k], elig[k]) for k in range(len(x))])


def nanmean0(stack: np.ndarray) -> np.ndarray:
    cnt = np.isfinite(stack).sum(axis=0)
    return np.where(cnt > 0, np.nansum(stack, axis=0) / np.maximum(cnt, 1), np.nan)


def past_return(m: px.Mat, n: int) -> np.ndarray:
    c = m.p.close
    return px._weekly(m, lambda k, a: c[a] / c[a - n] - 1 if a >= n else np.full(c.shape[1], np.nan))


def max_day(m: px.Mat, n: int = 30) -> np.ndarray:
    c = m.p.close
    ret = np.full_like(c, np.nan)
    ret[1:] = c[1:] / c[:-1] - 1

    def f(k, a):
        w = px._win(ret, a, n)
        return np.where(np.isfinite(w).sum(axis=0) >= 0.8 * n, np.nanmax(np.where(np.isfinite(w), w, -np.inf), axis=0), np.nan)
    return px._weekly(m, f)


def funding_sum(m: px.Mat, n: int) -> np.ndarray:
    """近 n 天資金費率合計（費率歸在結算前一刻所屬的日 K，所以只含 T 以前已結算的）。上市不滿 n 天不給分。"""
    return px._weekly(m, lambda k, a: np.where(m.p.hist[a] >= n, np.nansum(px._win(m.p.fund, a, n), axis=0), np.nan))


def oi_growth(m: px.Mat, oi: np.ndarray, n: int = 28) -> np.ndarray:
    """未平倉量（顆數）最近 7 天平均 ÷ n 天前的 7 天平均 - 1。"""
    def f(k, a):
        if a - n - 6 < 0:
            return np.full(oi.shape[1], np.nan)
        return px._mean_min(px._win(oi, a, 7), 5) / px._mean_min(px._win(oi, a - n, 7), 5) - 1
    return px._weekly(m, f)


def raw_factors(m: px.Mat, supply: pd.DataFrame, oi: np.ndarray, mom: tuple[int, int] = (28, 84)) -> dict[str, list]:
    """每類的成分（週 x 幣，越大越想做多）。"""
    return {
        "動能": [past_return(m, mom[0]), past_return(m, mom[1])],
        "低風險": [-m.p.vol[m.reb], -max_day(m), -m.p.beta[m.reb]],
        "持有成本": [-funding_sum(m, 7), -funding_sum(m, 30)],
        "供給": [px.x1_score(m, supply, 90)],
        "擁擠度": [px.x6_score(m, 7), -oi_growth(m, oi)],
        "訂單流": [px.x3_score(m, 7), px.x4_score(m, 7)],
    }


def group_scores(raw: dict[str, list], elig: np.ndarray) -> np.ndarray:
    """類 x 週 x 幣：成分轉名次、同類平均、再排名次。"""
    return np.array([rank_weeks(nanmean0(np.array([rank_weeks(x, elig) for x in raw[g]])), elig) for g in raw])


def composite(groups: np.ndarray, elig: np.ndarray, weights: np.ndarray | None = None,
              min_groups: int = MIN_GROUPS) -> np.ndarray:
    """類別加權平均後再排名次。weights：週 x 類（>=0）；整週全 0 就不給分。至少 min_groups 類有資料才給分。"""
    G, K, _ = groups.shape
    w = np.ones((K, G)) if weights is None else weights
    have = np.isfinite(groups)
    ww = w.T[:, :, None] * have
    tot = ww.sum(axis=0)
    s = np.where(tot > 0, (np.nan_to_num(groups) * ww).sum(axis=0) / np.where(tot > 0, tot, 1), np.nan)
    s[have.sum(axis=0) < min_groups] = np.nan
    return rank_weeks(s, elig)


def adjusted_next(m: px.Mat) -> np.ndarray:
    """下週報酬 - beta x BTC 下週報酬（週 x 幣）。"""
    y = px.next_week_returns(m)
    b = m.p.syms.index(px.HEDGE)
    return y - m.p.beta[m.reb] * y[:, [b]]


def weekly_ic(score: np.ndarray, y: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """每週分數和下週報酬的名次相關。"""
    out = np.full(len(score), np.nan)
    for k in range(len(score)):
        ok = elig[k] & np.isfinite(score[k]) & np.isfinite(y[k])
        if ok.sum() >= cx.MIN_ELIG:
            a, b = rank_row(score[k], ok)[ok], rank_row(y[k], ok)[ok]
            if a.std() > 0 and b.std() > 0:
                out[k] = np.corrcoef(a, b)[0, 1]
    return out


def ic_weights(ics: np.ndarray, window: int = 52, min_weeks: int = 26, leak: int = 0) -> np.ndarray:
    """週 x 類：第 k 週只用第 k-1 週以前的 IC（那些結果在 T 都已知道）。leak 只給測試用。"""
    G, K = ics.shape
    w = np.zeros((K, G))
    for k in range(K):
        past = ics[:, max(0, k - window + leak):k + leak]
        for g in range(G):
            v = past[g][np.isfinite(past[g])]
            if len(v) >= min_weeks:
                w[k, g] = max(0.0, v.mean())
    return w


# ---------------------------------------------------------------- 部位（回傳每個幣的名目，不含 BTC）

def unit(p: cx.Panel, a: int) -> np.ndarray:
    """一個標準單位的名目：一週一個標準差 = 帳戶 0.25%。"""
    return RISK / (p.vol[a] * math.sqrt(7))


def tradable(m: px.Mat, k: int, score: np.ndarray) -> np.ndarray:
    ok = m.elig[k] & np.isfinite(score)
    ok[m.p.syms.index(px.HEDGE)] = False
    return ok


def band_picker(m: px.Mat, score: np.ndarray, band: float = 0.5, stale: int = 0):
    """F3：目標 = 2 x 分數 x 單位；和漂移後的現有名目差不到 band 個單位就不動。有狀態，每次模擬要新建一個。"""
    n = len(m.p.syms)
    state = {"qty": np.zeros(n)}

    def pick(k, a):
        s = score[k - stale] if k >= stale else np.full(n, np.nan)
        ok = tradable(m, k, s)
        w = np.zeros(n)
        if ok.sum() >= cx.MIN_ELIG:
            u = unit(m.p, a)
            old = np.nan_to_num(state["qty"] * m.p.close_ff[a])
            target = np.where(ok, 2 * np.nan_to_num(s) * u, 0.0)
            w = np.where(ok & (np.abs(target - old) < band * u), old, target)
            w[~ok] = 0.0
        state["qty"] = np.where(w != 0, w / m.p.close_ff[a], 0.0)
        return w
    return pick


def optimal_weights(alpha: np.ndarray, ret: np.ndarray, expo: np.ndarray, diag: float) -> np.ndarray:
    """最大化 alpha'w - w'Σw/2，限制 expo'w = 0。Σ = (1-diag) x 樣本 + diag x 對角線。未縮放。"""
    x = ret - ret.mean(axis=0)
    cov = x.T @ x / max(len(x) - 1, 1)
    sig = (1 - diag) * cov + diag * np.diag(np.diag(cov))
    si_a, si_c = np.linalg.solve(sig, alpha), np.linalg.solve(sig, expo)
    nu = np.linalg.lstsq(expo.T @ si_c, expo.T @ si_a, rcond=None)[0]
    return si_a - si_c @ nu


def optimizer_picker(m: px.Mat, score: np.ndarray, diag: float = 0.5, cap: float = 2.0, stale: int = 0):
    """F4：風險模型最佳化。上限截斷後殘留的 beta 由引擎的 BTC 對沖補掉。"""
    c = m.p.close
    ret = np.zeros_like(c)
    ret[1:] = np.nan_to_num(np.log(c[1:] / c[:-1]))

    def pick(k, a):
        n = c.shape[1]
        s = score[k - stale] if k >= stale else np.full(n, np.nan)
        ok = np.flatnonzero(tradable(m, k, s))
        w = np.zeros(n)
        if len(ok) < cx.MIN_ELIG:
            return w
        u = unit(m.p, a)[ok]
        size = np.nan_to_num(rank_row(m.rank[k], tradable(m, k, s))[ok])
        expo = np.column_stack([np.ones(len(ok)), m.p.beta[a][ok], size])
        x = optimal_weights(s[ok] * m.p.vol[a][ok], px._win(ret, a, 60)[:, ok], expo, diag)
        x *= 0.5 * len(ok) / (np.abs(x) / u).sum()
        w[ok] = np.clip(x, -cap * u, cap * u)
        return w
    return pick


def shuffled(score: np.ndarray, elig: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """每週把分數在有分數的合格幣之間隨機打散。"""
    out = np.full_like(score, np.nan)
    for k in range(len(score)):
        i = np.flatnonzero(elig[k] & np.isfinite(score[k]))
        out[k, i] = score[k, rng.permutation(i)]
    return out


# ---------------------------------------------------------------- 設定

CONFIGS = {
    "F1": (("eq", "tail", 0.2), [("eq", "tail", 0.3), ("eq_mom14_56", "tail", 0.2)]),
    "F2": (("ic52", "tail", 0.2), [("ic26", "tail", 0.2), ("ic104", "tail", 0.2), ("ic52", "tail", 0.3)]),
    "F3": (("eq", "band", 0.5), [("eq", "band", 0.25), ("eq", "band", 0.75)]),
    "F4": (("eq", "opt", 0.5), [("eq", "opt", 0.3), ("eq", "opt", 0.7)]),
}


def make_picker(m: px.Mat, score: np.ndarray, kind: str, par: float, stale: int = 0):
    if kind == "tail":
        return px.ls_picker(score, m.elig, par, None, stale)
    return (band_picker if kind == "band" else optimizer_picker)(m, score, par, stale=stale)


def build_scores(m: px.Mat, supply: pd.DataFrame, oi: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """回傳 (各種總分, 類別分數, 每類週 IC, 下週調整後報酬)。"""
    raw = raw_factors(m, supply, oi)
    groups = group_scores(raw, m.elig)
    alt = groups.copy()
    alt[0] = group_scores({"動能": [past_return(m, 14), past_return(m, 56)]}, m.elig)[0]
    y = adjusted_next(m)
    ics = np.array([weekly_ic(g, y, m.elig) for g in groups])
    s = {"eq": composite(groups, m.elig), "eq_mom14_56": composite(alt, m.elig)}
    s |= {f"ic{w}": composite(groups, m.elig, ic_weights(ics, w)) for w in (26, 52, 104)}
    for g, name in enumerate(GROUPS):
        s[f"only_{name}"] = groups[g]
        s[f"no_{name}"] = composite(np.delete(groups, g, axis=0), m.elig)
    return s, groups, ics, y


def load_oi(p: cx.Panel) -> np.ndarray:
    """每日平均未平倉量（顆數）。檔案由 papers_xsec_data 複製到本機。"""
    from research.papers_xsec_data import LOCAL

    out = np.full((len(p.days), len(p.syms)), np.nan)
    for j, s in enumerate(p.syms):
        f = LOCAL / "binance_metrics" / f"{s}_1h.csv.gz"
        if f.exists():
            d = pd.read_csv(f, usecols=["time", "oi"])
            t = pd.to_datetime(d["time"].astype("int64"), unit="ms", utc=True).dt.floor("D")
            out[:, j] = d["oi"].where(d["oi"] > 0).groupby(t).mean().reindex(p.days).to_numpy()
    return out


def vegas_daily(path: Path = VEGAS) -> pd.Series:
    """實盤規則維加斯的每日 R（單利曲線逐日差，1R = 0.3%）。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    eq = pd.Series(d["books"]["4H+2H"]["curve"]["simple_pct"], index=pd.DatetimeIndex(pd.to_datetime(d["dates"], utc=True)))
    r = eq.diff() / 100 / d["risk"]
    r.iloc[0] = eq.iloc[0] / 100 / d["risk"]
    return r


def vegas_rows(r: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"symbol": "VEGAS", "side": 1, "time": r.index, "exit_t": r.index + pd.Timedelta(seconds=86_399),
                         "r_net": r.to_numpy()})


# ---------------------------------------------------------------- 執行

_G: dict = {}


def _job(job):
    key, kind, par, mode, arg = job
    m, s = _G["m"], _G["s"][key]
    if mode == "shuffle":
        s = shuffled(s, m.elig, np.random.default_rng(SEED + arg))
    rows, day = px.simulate(m.p, m.reb, make_picker(m, s, kind, par, stale=arg if mode == "stale" else 0))
    return job, rows, day


def jobs_for(name: str) -> list[tuple]:
    main, nb = CONFIGS[name]
    return [(*main, "main", 0), *((*n, "main", 0) for n in nb), *((*main, "shuffle", d) for d in range(5)),
            (*main, "stale", px.STALE_WEEKS)]


def weekly_corr(day: pd.Series, vegas: pd.Series) -> float:
    a, b = day.resample("W").sum(), vegas.resample("W").sum()
    return float(a.corr(b.reindex(a.index)))


def summarise(name: str, res: dict, vegas: pd.Series) -> dict:
    main, nb = CONFIGS[name]
    rows, day = res[(*main, "main", 0)]
    nbs = [res[(*n, "main", 0)][0] for n in nb]
    rand = [res[(*main, "shuffle", d)][0] for d in range(5)]
    stale = res[(*main, "stale", px.STALE_WEEKS)][0]
    g = evaluate(rows, baseline=vegas_rows(vegas), random_baseline=[*rand, stale], neighbors=nbs,
                 cfg=GateConfig(family_trials=FAMILY_TRIALS))
    rows.to_csv(OUT / f"{name}_trades.csv.gz", index=False)
    (OUT / f"{name}_gate.md").write_text(report_md(g, name), encoding="utf-8")
    c, yr = g["checks"], rows.groupby(rows["time"].dt.year)["r_net"].mean()
    dy = day["net"].groupby(day.index.year).sum() * 100
    return {"config": name, "period": f"{rows['time'].min():%Y-%m-%d}~{rows['exit_t'].max():%Y-%m-%d}", "rows": len(rows),
            "gross_r": rows["r"].mean(), "funding_r": rows["funding_r"].mean(), "fee_r": rows["fee_r"].mean(),
            "slip_r": rows["slip_r"].mean(), "net_r": rows["r_net"].mean(), "r_slip2": rows["r_slip2"].mean(),
            "long_r": px._mean(rows[rows["side"] > 0]), "short_r": px._mean(rows[rows["side"] < 0]),
            "first_half_r": c["halves"]["value"][0], "second_half_r": c["halves"]["value"][1],
            **{f"r_{y}": yr.get(y, np.nan) for y in range(2020, 2027)}, **{f"pct_{y}": dy.get(y, np.nan) for y in range(2020, 2027)},
            "ctrl_random_r": np.mean([px._mean(x) for x in rand]), "ctrl_random_max_r": max(px._mean(x) for x in rand),
            "ctrl_stale_r": px._mean(stale),
            "neighbors": "；".join(f"{n[0]}|{n[1]}{n[2]:g}:{px._mean(x):+.4f}" for n, x in zip(nb, nbs)),
            "worst_t": min(c["cluster_t"]["per_clustering"].values()), "single_p": c["family_p"]["p"],
            "family_trials": FAMILY_TRIALS, "family_p": c["family_p"]["value"],
            "gross_sharpe": px.portfolio_stats(day["gross"])["sharpe"], **px.portfolio_stats(day["net"]),
            "corr_vegas_gate": c["baseline_corr"]["value"], "corr_vegas_weekly": weekly_corr(day["net"], vegas),
            "failed": ",".join(g["failed"]), "skipped": ",".join(g["skipped"]),
            "verdict": "過" if not g["failed"] and not g["skipped"] else "不過"}


def factor_table(ics: np.ndarray, groups: np.ndarray, res: dict, weeks: pd.DatetimeIndex, s: dict, y, elig) -> pd.DataFrame:
    rows = []
    for name, ic in [*zip(GROUPS, ics), ("等權總分", weekly_ic(s["eq"], y, elig))]:
        v = pd.Series(ic, index=weeks).dropna()
        h = len(v) // 2
        d = {"factor": name, "weeks": len(v), "ic": v.mean(), "ic_t": v.mean() / v.std() * math.sqrt(len(v)),
             "ic_first_half": v.iloc[:h].mean(), "ic_second_half": v.iloc[h:].mean(),
             **{f"ic_{a}": b for a, b in v.groupby(v.index.year).mean().items()}}
        if name in GROUPS:
            r, day = res[(f"only_{name}", "tail", 0.2, "main", 0)]
            r2, day2 = res[(f"no_{name}", "tail", 0.2, "main", 0)]
            d |= {"alone_net_r": px._mean(r), "alone_gross_sharpe": px.portfolio_stats(day["gross"])["sharpe"],
                  "alone_net_sharpe": px.portfolio_stats(day["net"])["sharpe"],
                  "without_net_r": px._mean(r2), "without_net_sharpe": px.portfolio_stats(day2["net"])["sharpe"]}
        rows.append(d)
    out = pd.DataFrame(rows)
    flat = groups.reshape(len(GROUPS), -1).T
    corr = pd.DataFrame(flat, columns=GROUPS).corr()
    for g in GROUPS:
        out[f"corr_{g}"] = [corr.loc[f, g] if f in GROUPS else np.nan for f in out["factor"]]
    return out


def ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """回傳 (係數, White 穩健 t, R²)，含常數項（第 0 個）。"""
    x = np.column_stack([np.ones(len(y)), x])
    xi = np.linalg.pinv(x.T @ x)
    b = xi @ x.T @ y
    e = y - x @ b
    v = xi @ (x.T * e ** 2) @ x @ xi
    return b, b / np.sqrt(np.diag(v)), 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))


def market_daily(m: px.Mat) -> pd.Series:
    """當月幣池等權平均日報酬。"""
    c = m.p.close
    r = np.full_like(c, np.nan)
    r[1:] = c[1:] / c[:-1] - 1
    r = np.where(m.pool_day, r, np.nan)
    return pd.Series(np.nansum(r, axis=1) / np.maximum(np.isfinite(r).sum(axis=1), 1), index=m.p.days)


def vegas_exposure(m: px.Mat, vegas: pd.Series, res: dict) -> dict:
    """維加斯每週報酬（%）對市場、|市場|、六類因子毛報酬（%）的迴歸。"""
    f = {"市場": market_daily(m) * 100}
    f |= {g: res[(f"only_{g}", "tail", 0.2, "main", 0)][1]["gross"] * 100 for g in GROUPS}
    d = pd.DataFrame(f).resample("W").sum()
    d.insert(1, "市場大動（絕對值）", d["市場"].abs())
    d["y"] = (vegas * 0.3).resample("W").sum()
    lo = max(vegas.index.min(), res[("only_動能", "tail", 0.2, "main", 0)][1].index.min()).ceil("D")
    d = d[d.index >= lo + pd.Timedelta(days=7)].fillna({g: 0.0 for g in GROUPS}).dropna()
    out = {"weeks": len(d)}
    for tag, cols in (("market", ["市場"]), ("market_abs", ["市場", "市場大動（絕對值）"]), ("all", [c for c in d if c != "y"])):
        b, t, r2 = ols(d["y"].to_numpy(), d[cols].to_numpy())
        out[tag] = {"r2": r2, **{c: {"beta": float(bb), "t": float(tt)} for c, bb, tt in zip(["常數", *cols], b, t)}}
    worst = d.nsmallest(10, "y")
    out["worst_weeks"] = [{"week_end": str(i.date()), "vegas_pct": float(r["y"]), "market_pct": float(r["市場"])} for i, r in worst.iterrows()]
    return out


def order_sizes(rows: pd.DataFrame, m: px.Mat, name: str, equity: float = 500.0) -> dict:
    """最近一年每張單的名目（U）：低於 5 U 下不了單。只看多空腿。"""
    main = CONFIGS[name][0]
    pick = make_picker(m, _G["s"][main[0]], *main[1:])
    w = [pick(k, a) for k, a in enumerate(m.reb)][-52:]
    notion, gross = [], []
    for k, x in zip(range(len(m.reb) - 52, len(m.reb)), w):
        a = m.reb[k]
        v = np.abs(x[x != 0]) if isinstance(x, np.ndarray) else unit(m.p, a)[np.concatenate(x).astype(int)]
        notion.append(v)
        gross.append(v.sum())
    v = np.concatenate(notion) * equity
    return {"median_u": float(np.median(v)), "below_5u": float((v < 5).mean()), "positions": float(np.mean([len(z) for z in notion])),
            "gross_x": float(np.mean(gross))}


def main() -> None:
    from research import papers_xsec_data as pd_

    OUT.mkdir(parents=True, exist_ok=True)
    inp = pd_.load_inputs()
    m = px.prepare(inp)
    print("sanity", px.sanity(m), flush=True)
    s, groups, ics, y = build_scores(m, inp.supply, load_oi(m.p))
    _G.update(m=m, s=s)
    weeks = m.p.days[m.reb] + pd.Timedelta(days=1)
    for g, name in enumerate(GROUPS):
        n = np.isfinite(groups[g]).sum(axis=1)
        on = np.flatnonzero(n >= cx.MIN_ELIG)
        print(f"{name}: {weeks[on[0]]:%Y-%m-%d} 起，中位數 {int(np.median(n[on]))} 檔")
    jobs = list(dict.fromkeys([j for c in CONFIGS for j in jobs_for(c)]
                              + [(f"{p}_{g}", "tail", 0.2, "main", 0) for g in GROUPS for p in ("only", "no")]))
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        res = {j: (r, d) for j, r, d in ex.map(_job, jobs)}
    vegas = vegas_daily()
    table = pd.DataFrame([summarise(c, res, vegas) for c in CONFIGS])
    for c in CONFIGS:
        for k, v in order_sizes(res[(*CONFIGS[c][0], "main", 0)][0], m, c).items():
            table.loc[table["config"] == c, k] = v
    table.to_csv(REPORTS / "multifactor_20270101.csv", index=False, float_format="%.6g")
    ft = factor_table(ics, groups, res, weeks, s, y, m.elig)
    ft.to_csv(REPORTS / "multifactor_factors_20270101.csv", index=False, float_format="%.5g")
    ex = vegas_exposure(m, vegas, res)
    (OUT / "vegas_exposure.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 99, "display.max_rows", 99)
    print(table.T.to_string(), "\n", ft.T.to_string(), "\n", json.dumps(ex, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
