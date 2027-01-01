"""大量找因子＋多因子擴大到所有資產（只做研究，規格：docs/prereg/prereg_factor_factory_20270102.md）。

    python -m research.papers_xsec_data          # 加密幣資料（/tmp/papers/inputs.pkl）
    python -m research.multifactor_holdout data  # 沒用過的幣×月
    python -m research.factor_factory            # 三個市場：篩因子（加密幣兩批）、11 組組合、關卡、逐標的結果

時間：第 k 週在 reb[k] 那天收盤成交。加密幣分數看到當天收盤；其他市場週一收盤成交、分數只看到上週五收盤。
"""

from __future__ import annotations

import json
import math
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

import research.candidates_xsec as cx
import research.multifactor as mf
import research.papers_xsec as px
from research import factor_library2 as lib2
from research.factor_library import Bars, crypto_factors, price_factors
from research.validation_gate import GateConfig, evaluate, report_md

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

OUT = mf.ROOT / "output" / "factor_factory"
REPORTS = mf.REPORTS
SEED = 20270102
FDR, MAX_CORR, MIN_WEEKS, NW_LAG, STALE = 0.10, 0.7, 52, 4, 4
MACRO = {"QQQ": "指數", "IWM": "指數", "EWY": "指數", "EWT": "指數", "EWH": "指數", "FXI": "指數", "EWZ": "指數", "EWJ": "指數",
         "SOXX": "指數", "XLE": "指數", "GDX": "指數", "TLT": "債券", "GLD": "商品", "SLV": "商品", "PPLT": "商品", "HG=F": "商品",
         "USO": "商品", "BNO": "商品", "UNG": "商品", "EURUSD=X": "外匯", "GBPUSD=X": "外匯", "JPY=X": "外匯", "BRL=X": "外匯"}
FAMILY = {"crypto": 137, "stock": 11, "macro": 20}
W3 = {"動能": [("ret_250_skip20", 1), ("ret_120", 1)], "低風險": [("vol_60", -1), ("max_day_20", -1), ("beta_60", -1)],
      "反轉": [("ret_5", -1), ("ret_20", -1)], "量": [("illiquidity_20", 1), ("volume_change_20_120", -1)],
      "趨勢": [("ma_gap_200", 1), ("from_high_250", 1)]}
W3_ALT = {**W3, "動能": [("ret_60", 1), ("ret_120", 1)]}


@dataclass
class Market:
    name: str
    p: cx.Panel
    reb: np.ndarray
    elig: np.ndarray               # 週 x 標的（不含對沖標的）
    x: dict                        # 因子 -> (類別, 週 x 標的 的原始值)
    hedge: str
    disc_end: str                  # 探索期最後一天
    start: str                     # 組合開始交易
    sim: dict = field(default_factory=dict)
    category: dict = field(default_factory=dict)
    batch1: int | None = None      # 前幾個因子是第一批（None = 全部）

    @property
    def weeks(self) -> pd.DatetimeIndex:
        return self.p.days[self.reb]


# ---------------------------------------------------------------- 統計

def rank_rows(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """每列名次 [-0.5, 0.5]，缺值保持 NaN。"""
    r = pd.DataFrame(np.where(ok & np.isfinite(x), x, np.nan)).rank(axis=1)
    return ((r - 0.5).div(r.count(axis=1), axis=0) - 0.5).to_numpy()


def ic_series(score: np.ndarray, y: np.ndarray, elig: np.ndarray) -> np.ndarray:
    ok = elig & np.isfinite(score) & np.isfinite(y)
    a, b = rank_rows(score, ok), rank_rows(y, ok)
    a, b = np.nan_to_num(a), np.nan_to_num(b)           # 名次平均為 0，缺值補 0 不影響
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.where((ok.sum(axis=1) >= cx.MIN_ELIG) & (den > 0), (a * b).sum(axis=1) / np.where(den > 0, den, 1), np.nan)


def nw_t(v: np.ndarray, lag: int = NW_LAG) -> float:
    """平均數的 Newey-West t；週數不夠回傳 NaN。"""
    v = v[np.isfinite(v)]
    n = len(v)
    if n < MIN_WEEKS:
        return np.nan
    e = v - v.mean()
    s = e @ e / n + 2 * sum((1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, lag + 1))
    return float(v.mean() / math.sqrt(s / n)) if s > 0 else np.nan


def two_sided(t: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(t), 2 * tdist.sf(np.abs(t), np.maximum(n - 1, 1)), np.nan)


def bh(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg：哪些通過。NaN 不算在檢定個數裡。"""
    out = np.zeros(len(p), bool)
    i = np.flatnonzero(np.isfinite(p))
    if len(i):
        o = i[np.argsort(p[i], kind="stable")]
        hit = np.flatnonzero(p[o] <= q * np.arange(1, len(o) + 1) / len(o))
        if len(hit):
            out[o[:hit[-1] + 1]] = True
    return out


def factor_corr(ranks: np.ndarray) -> np.ndarray:
    """因子 x 因子：名次的混合相關（兩邊都有值的格子）。ranks：因子 x 週 x 標的。"""
    z = ranks.reshape(len(ranks), -1)
    have = np.isfinite(z).astype(np.float32)
    z = np.nan_to_num(z).astype(np.float32)
    cov, sq = z @ z.T, (z * z) @ have.T
    den = np.sqrt(sq * sq.T)
    return np.where(den > 0, cov / np.where(den > 0, den, 1), 0.0)


def dedupe(idx: np.ndarray, t: np.ndarray, c: np.ndarray) -> list[int]:
    """依 |t| 由強到弱，和已選的相關都 <= 0.7 才留。"""
    keep: list[int] = []
    for i in sorted(idx, key=lambda j: -abs(t[j])):
        if all(abs(c[i, j]) <= MAX_CORR for j in keep):
            keep.append(int(i))
    return keep


# ---------------------------------------------------------------- 組合

def combine(ranks: np.ndarray, w: np.ndarray) -> np.ndarray:
    """週 x 標的 的加權平均名次；有資料的因子權重不到一半就不給分。ranks：因子 x 週 x 標的。"""
    aw = np.abs(w).astype(float)
    if aw.sum() == 0:
        return np.full(ranks.shape[1:], np.nan)
    use = np.flatnonzero(aw)
    r = ranks[use]
    have = np.isfinite(r)
    tot = np.tensordot(aw[use], have, axes=1)
    s = np.tensordot(w[use], np.nan_to_num(r), axes=1)
    return np.where(tot >= 0.5 * aw.sum(), s / np.where(tot > 0, tot, 1), np.nan)


def train_weights(ranks: np.ndarray, ics: np.ndarray, kind: str, q: float) -> np.ndarray:
    """只吃訓練期的名次與 IC，回傳每個因子的帶方向權重。"""
    t = np.array([nw_t(v) for v in ics])
    n = np.isfinite(ics).sum(axis=1)
    c = factor_corr(ranks)
    w = np.zeros(len(t))
    if kind == "select":
        for i in dedupe(np.flatnonzero(bh(two_sided(t, n), q)), t, c):
            w[i] = np.sign(t[i])
    else:
        ok = np.isfinite(t)
        mates = (np.abs(c[np.ix_(ok, ok)]) > MAX_CORR).sum(axis=1)
        w[ok] = t[ok] / np.maximum(mates, 1)
    return w


def walk_forward(mk: Market, ranks: np.ndarray, ics: np.ndarray, kind: str, q: float = FDR,
                 window: int | None = None, leak: int = 0) -> tuple[np.ndarray, dict]:
    """每年第一次再平衡重算權重。第 k 週只用到第 k-2 週的結果（再保守一週）。leak 只給測試用。"""
    wk = mk.weeks
    score, log = np.full(ranks.shape[1:], np.nan), {}
    for yr in sorted({d.year for d in wk if d >= pd.Timestamp(mk.start, tz="UTC")}):
        ks = np.flatnonzero((wk.year == yr) & (wk >= pd.Timestamp(mk.start, tz="UTC")))
        hi = ks[0] - 1 + leak
        lo = 0 if window is None else max(0, hi - window)
        w = train_weights(ranks[:, lo:hi], ics[:, lo:hi], kind, q)
        log[yr] = w
        score[ks] = combine(ranks[:, ks], w)
    return score, log


def prior_score(mk: Market, groups: dict) -> np.ndarray:
    """W3：方向寫死，每類一票，至少 3 類有資料。"""
    g = np.array([rank_rows(mf.nanmean0(np.array([s * rank_rows(mk.x[f][1], mk.elig) for f, s in fs])), mk.elig) for fs in groups.values()])
    return mf.composite(g, mk.elig)


# ---------------------------------------------------------------- 三個市場

def target(p: cx.Panel, reb: np.ndarray, hedge: str) -> np.ndarray:
    b = p.syms.index(hedge)
    y = np.full((len(reb), len(p.syms)), np.nan)
    for k, a in enumerate(reb):
        if a + 7 < len(p.days):
            y[k] = p.close_ff[a + 7] / p.close[a] - 1
    return (y - p.beta[reb] * y[:, [b]]) / p.vol[reb]


def hour_paths(syms: list[str]) -> dict[str, str]:
    from research import papers_xsec_data as pd_

    pd_._copy_many([f"binance_sym/{s}_1h.csv.gz" for s in syms])
    return {s: str(f) for s in syms if (f := pd_.LOCAL / "binance_sym" / f"{s}_1h.csv.gz").exists()}


def crypto_market(inp, extras: bool = True) -> tuple[Market, px.Mat]:
    m = px.prepare(inp)
    days, syms = m.p.days, m.p.syms

    def mat(col):
        return pd.DataFrame({s: inp.data[s].set_index("time")[col] for s in syms}, columns=syms).reindex(days)
    c = mat("close")
    bars = Bars(mat("open"), mat("high"), mat("low"), c, mat("qv"), c[px.HEDGE].pct_change(fill_method=None),
                pd.DataFrame(m.pool_day, days, syms))
    x = {k: (cat, d.to_numpy()[m.reb]) for k, (cat, d) in price_factors(bars).items()}
    oi = mf.load_oi(m.p) if extras else np.full(m.p.close.shape, np.nan)
    x |= crypto_factors(m, inp.supply, oi)
    batch1 = len(x)
    flow = {k: pd.DataFrame(v, days, syms) for k, v in m.flow.items()}
    rank = pd.DataFrame(m.rank, days[m.reb], syms).reindex(days)          # 名次只在再平衡日用
    more = lib2.factors(bars, lib2.load_hours(hour_paths(syms), days, syms), flow, pd.DataFrame(m.p.fund, days, syms).where(c.notna()),
                        pd.DataFrame(oi, days, syms) if extras else None, rank)
    assert not set(more) & set(x)
    x |= {k: (cat, d.to_numpy(float)[m.reb]) for k, (cat, d) in more.items()}
    elig = m.elig.copy()
    elig[:, syms.index(px.HEDGE)] = False
    return Market("crypto", m.p, m.reb, elig, x, px.HEDGE, "2023-12-31", "2022-01-01", batch1=batch1), m


def panel_from_bars(bars: Bars, hedge: str, start: str, stock_cost: dict) -> tuple[cx.Panel, np.ndarray, np.ndarray, dict]:
    """交易日的寬表轉成日曆日面板（假日補前值），再平衡日 = 週一。回傳 (面板, 再平衡日, 上週五的列, 成本參數)。"""
    c = bars.c
    lr = np.log(c / c.shift(1))
    vol = lr.rolling(30, min_periods=20).std() * math.sqrt(5 / 7)      # 引擎用 sqrt(7) 換成一週
    beta = cx.rolling_beta(lr, lr[hedge])
    days = pd.date_range(pd.Timestamp(start), c.index[-1], freq="D")

    def cal(d, limit=7):
        return d.reindex(days.union(d.index)).ffill(limit=limit).reindex(days).to_numpy(float)
    hist = c.notna().cumsum()
    syms = list(c.columns)
    f = np.array([(stock_cost[s]["long"] - stock_cost[s]["short"]) / 2 for s in syms]) / 1e4
    b = np.array([(stock_cost[s]["long"] + stock_cost[s]["short"]) / 2 for s in syms]) / 1e4
    p = cx.Panel(days.tz_localize("UTC"), syms, cal(c), cal(c, None), np.full((len(days), len(syms)), np.nan), cal(vol), cal(beta),
                 cal(hist), np.broadcast_to(f, (len(days), len(syms))).copy())
    mon = np.flatnonzero(days.dayofweek == 0)
    mon = mon[mon >= 3]
    nxt = c.index.searchsorted(days[mon])                                # 週一休市就等下一個交易日收盤成交
    mon, nxt = mon[nxt < len(c.index)], nxt[nxt < len(c.index)]
    reb = days.searchsorted(c.index[nxt])
    ok = (reb < len(days) - 1) & np.r_[True, np.diff(reb) > 0]           # 最後一天不開新倉（沒有持有期）
    mon, reb = mon[ok], reb[ok]
    fri = c.index.searchsorted(days[mon - 3], side="right") - 1          # 上週五（含）以前最後一個交易日
    return p, reb, fri, {"hedge": hedge, "slip_by_sym": np.array([stock_cost[s]["slip"] for s in syms], float), "borrow": b}


def yahoo_bars(frames: dict[str, pd.DataFrame], hedge: str, first: str) -> Bars:
    """frames：每個標的 open/high/low/close（已還原）和 dollar（成交額）。以對沖標的的交易日為準。"""
    cal = frames[hedge].index
    cal = cal[cal >= pd.Timestamp(first)]

    def mat(col):
        return pd.DataFrame({s: d[col] for s, d in frames.items()}).reindex(cal)
    c = mat("close")
    return Bars(mat("open"), mat("high"), mat("low"), c, mat("dollar"), c[hedge].pct_change(fill_method=None))


def tradfi_frames(names: list[str]) -> dict[str, pd.DataFrame]:
    from research import tradfi_swing_data as td

    out = {}
    for s in names:
        raw = td.raw(s)
        raw = raw[~raw.index.duplicated(keep="last")]
        d = td.clean(raw)
        d["dollar"] = (raw["close"] * raw["volume"]).reindex(d.index)
        out[s] = d
    return out


def tradfi_market(kind: str, frames: dict | None = None, min_adv: float = 0.0) -> Market:
    from research import tradfi_swing as ts
    from research.tradfi_swing_data import STOCKS, _path

    first, start, disc = {"stock": ("2014-01-01", "2018-01-01", "2020-12-31"), "macro": ("2007-01-01", "2014-01-01", "2016-12-31")}[kind]
    if frames is None:
        frames = tradfi_frames([s for s in ["SPY", *(STOCKS if kind == "stock" else MACRO)] if _path(s).exists()])
    bars = yahoo_bars(frames, "SPY", first)
    key = {"GLD": "GC=F", "SLV": "SI=F", "PPLT": "PL=F"}                 # 成本表用期貨代號
    cost = {s: {"long": ts.funding_bps(k, 1), "short": ts.funding_bps(k, -1), "slip": ts.SLIP.get(k, 5)}
            for s in bars.c for k in [key.get(s, s)]}
    p, reb, fri, sim = panel_from_bars(bars, "SPY", "2015-01-01" if kind == "stock" else "2008-01-01", cost)
    x = {k: (cat, d.to_numpy()[fri]) for k, (cat, d) in price_factors(bars).items()}
    elig = np.isfinite(p.close[reb]) & (p.vol[reb] > 0) & np.isfinite(p.beta[reb]) & (p.hist[reb] >= cx.MIN_HIST)
    if min_adv:
        elig &= np.nan_to_num(x["dollar_volume_20"][1]) >= min_adv
    elig[:, p.syms.index("SPY")] = False
    cat = {s: "美股" for s in p.syms} if kind == "stock" else MACRO
    return Market(kind, p, reb, elig, x, "SPY", disc, start, sim, cat)


# ---------------------------------------------------------------- 第一關

def screen(mk: Market, ics: np.ndarray, ranks: np.ndarray) -> pd.DataFrame:
    names = list(mk.x)
    disc = (mk.weeks + pd.Timedelta(days=7)) <= pd.Timestamp(mk.disc_end, tz="UTC")     # 結果也要落在探索期內
    conf = mk.weeks > pd.Timestamp(mk.disc_end, tz="UTC")
    rows = []
    for i, f in enumerate(names):
        d, c = ics[i][disc], ics[i][conf]
        rows.append({"factor": f, "category": mk.x[f][0], "weeks_d": np.isfinite(d).sum(), "ic_d": np.nanmean(d) if np.isfinite(d).any() else np.nan,
                     "t_d": nw_t(d), "weeks_c": np.isfinite(c).sum(), "ic_c": np.nanmean(c) if np.isfinite(c).any() else np.nan, "t_c": nw_t(c)})
    t = pd.DataFrame(rows)
    t["p_d"] = two_sided(t["t_d"].to_numpy(), t["weeks_d"].to_numpy())
    n1 = len(t) if mk.batch1 is None else mk.batch1
    t["batch"] = np.where(np.arange(len(t)) < n1, 1, 2)
    t["found"] = np.concatenate([bh(t["p_d"].to_numpy()[i], FDR) for i in (slice(0, n1), slice(n1, None))])
    sign = np.sign(t["t_d"])
    pc = tdist.sf(sign * t["t_c"], np.maximum(t["weeks_c"] - 1, 1))
    t["p_c"] = np.where(t["found"] & np.isfinite(t["t_c"]), pc, np.nan)
    t["pass2"] = np.concatenate([bh(t["p_c"].to_numpy()[i], FDR) for i in (slice(0, n1), slice(n1, None))])
    t["sign"] = sign
    t["tainted"] = (t["batch"] == 2) & t["factor"].str.startswith(lib2.TAINTED)
    return t


def finish(mk: Market, t: pd.DataFrame, ranks: np.ndarray) -> pd.DataFrame:
    """第三關（加密幣）：沒用過的幣，方向相同、單尾 p <= 5%。其他市場維持兩關。再把相關 > 0.7 的併成一個。"""
    t["confirmed"] = t["pass2"]
    if "t_other" in t and mk.name == "crypto":
        t["p_other"] = tdist.sf(t["sign"] * t["t_other"], np.maximum(t["weeks_other"] - 1, 1))
        t["no_other"] = t["weeks_other"] < MIN_WEEKS                       # 第三關無法驗，不算確認
        t["confirmed"] &= t["p_other"] <= 0.05
    disc = (mk.weeks + pd.Timedelta(days=7)) <= pd.Timestamp(mk.disc_end, tz="UTC")
    keep = dedupe(np.flatnonzero(t["confirmed"]), t["t_d"].to_numpy(), factor_corr(ranks[:, disc]))
    t["distinct"] = np.isin(np.arange(len(t)), keep)
    return t


# ---------------------------------------------------------------- 執行

_G: dict = {}


def _sim(job):
    mkt, key, q, mode, arg, start = job
    mk, s = _G["mk"][mkt], _G["s"][(mkt, key)]
    if mode == "shuffle":
        s = mf.shuffled(s, mk.elig, np.random.default_rng(SEED + arg))
    return job, *px.simulate(mk.p, mk.reb, px.ls_picker(s, mk.elig, q, None, arg if mode == "stale" else 0), start=start, **mk.sim)


CONFIGS = {"W1": ("w1", 0.2, [("w1_5", 0.2), ("w1_20", 0.2), ("w1", 0.3)]),
           "W2": ("w2", 0.2, [("w2_3y", 0.2), ("w2", 0.3)]),
           "W3": ("w3", 0.2, [("w3", 0.3), ("w3_alt", 0.2)]),
           "W4": ("w4", 0.2, [("w4_5", 0.2), ("w4_20", 0.2), ("w4", 0.3)]),
           "W5": ("w5", 0.2, [("w5_3y", 0.2), ("w5", 0.3)]),
           "T1": ("taker30", 0.2, [("taker14", 0.2), ("taker60", 0.2), ("taker30", 0.3)])}


def scores_for(mk: Market, ranks: np.ndarray, ics: np.ndarray) -> tuple[dict, dict]:
    s, logs = {}, {}
    n1 = mk.batch1 or len(ranks)
    for sel, every, n in (("w1", "w2", n1), *([("w4", "w5", len(ranks))] if mk.batch1 else [])):
        for key, kw in {sel: {"kind": "select"}, f"{sel}_5": {"kind": "select", "q": 0.05}, f"{sel}_20": {"kind": "select", "q": 0.2},
                        every: {"kind": "all"}, f"{every}_3y": {"kind": "all", "window": 156}}.items():
            s[key], logs[key] = walk_forward(mk, ranks[:n], ics[:n], **kw)
    if mk.batch1:
        for n in (14, 30, 60):
            s[f"taker{n}"] = ranks[list(mk.x).index(f"taker_share_{n}")].astype(float)
    if mk.name != "crypto":
        s["w3"], s["w3_alt"] = prior_score(mk, W3), prior_score(mk, W3_ALT)
    return s, logs


def summarise(mk: Market, cfg: str, res: dict, vegas: pd.Series) -> tuple[dict, pd.DataFrame, pd.Series]:
    key, q, nb = CONFIGS[cfg]
    g = lambda k, qq, mode="main", arg=0: res[(mk.name, k, qq, mode, arg, mk.start)]  # noqa: E731
    rows, day = g(key, q)
    head = {"market": mk.name, "config": cfg, "family_trials": FAMILY[mk.name], "rows": len(rows)}
    if not len(rows):
        return {**head, "verdict": "不過", "failed": "沒有因子通過，全程空手"}, rows, day.get("net", pd.Series(dtype=float))
    rand, stale = [g(key, q, "shuffle", d)[0] for d in range(5)], g(key, q, "stale", STALE)[0]
    nbs = [g(*n)[0] for n in nb]
    r = evaluate(rows, baseline=mf.vegas_rows(vegas), random_baseline=[*rand, stale], neighbors=[n for n in nbs if len(n)],
                 cfg=GateConfig(family_trials=FAMILY[mk.name]))
    (OUT / f"{mk.name}_{cfg}_gate.md").write_text(report_md(r, f"{mk.name} {cfg}"), encoding="utf-8")
    rows.to_csv(OUT / f"{mk.name}_{cfg}_trades.csv.gz", index=False)
    c, failed = r["checks"], list(r["failed"])
    if any(not len(n) for n in nbs) and "plateau" not in failed:      # 鄰近完全沒交易 = 不是高原
        failed.append("plateau")
    return {**head, "period": f"{rows['time'].min():%Y-%m-%d}~{rows['exit_t'].max():%Y-%m-%d}",
            "gross_r": rows["r"].mean(), "hold_r": rows["funding_r"].mean(), "fee_r": rows["fee_r"].mean(), "slip_r": rows["slip_r"].mean(),
            "net_r": rows["r_net"].mean(), "r_slip2": rows["r_slip2"].mean(),
            "long_r": px._mean(rows[rows["side"] > 0]), "short_r": px._mean(rows[rows["side"] < 0]),
            "first_half_r": c["halves"]["value"][0], "second_half_r": c["halves"]["value"][1],
            "ctrl_random_r": np.mean([px._mean(z) for z in rand]), "ctrl_random_max_r": max(px._mean(z) for z in rand), "ctrl_stale_r": px._mean(stale),
            "neighbors": "；".join(f"{k}|q{qq:g}:{px._mean(z):+.4f}" for (k, qq), z in zip(nb, nbs)),
            "single_p": c["family_p"]["p"], "family_p": c["family_p"]["value"], "gross_sharpe": px.portfolio_stats(day["gross"])["sharpe"],
            **px.portfolio_stats(day["net"]), "corr_vegas": c["baseline_corr"]["value"],
            **{f"r_{y}": v for y, v in rows.groupby(rows["time"].dt.year)["r_net"].mean().items()},
            "failed": ",".join(failed), "skipped": ",".join(r["skipped"]),
            "verdict": "過" if not failed and not r["skipped"] else "不過"}, rows, day["net"]


def sanity(mk: Market, y: np.ndarray) -> dict:
    out = {}
    for name, s in (("oracle", y), ("flipped", -y)):
        rows, day = px.simulate(mk.p, mk.reb, px.ls_picker(s, mk.elig, 0.2), start=mk.start, **mk.sim)
        out[name] = {"net_r": round(px._mean(rows), 3), "sharpe": round(px.portfolio_stats(day["net"])["sharpe"], 1)}
    return out


def prep(mk: Market) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.where(mk.elig, target(mk.p, mk.reb, mk.hedge), np.nan)
    ranks = np.array([rank_rows(v, mk.elig) for _, v in mk.x.values()], dtype=np.float32)
    ics = np.array([ic_series(r, y, mk.elig) for r in ranks])
    return y, ranks, ics


def load_markets() -> dict[str, Market]:
    from research.papers_xsec_data import load_inputs

    return {"crypto": crypto_market(load_inputs())[0], "stock": tradfi_market("stock"), "macro": tradfi_market("macro")}


def other_samples(tables: dict) -> None:
    """只描述：沒用過的幣×月、名單外的美股，整段期間的 IC（方向照探索期）。"""
    from denny_quant.data_cache import data_dir
    from research.multifactor_holdout import INPUTS
    from research.tradfi_swing_data import END, STOCKS

    with Path(INPUTS).open("rb") as f:
        crypto = crypto_market(pickle.load(f), extras=False)[0]
    frames = tradfi_frames(["SPY"])
    known = set(STOCKS) | set(MACRO) | {"SPY"}
    for path in sorted(data_dir("yahoo_us").glob("*_1d.csv.gz")):
        s = path.name[:-len("_1d.csv.gz")]
        if s in known:
            continue
        try:
            d = pd.read_csv(path)
        except pd.errors.EmptyDataError:            # 快取裡抓不到資料的代號是空檔
            continue
        d.index = pd.to_datetime(d["time"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        d = d[~d.index.duplicated(keep="last") & (d.index <= END)]
        d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
        if len(d) > 300:
            frames[s] = d.assign(dollar=d["close"] * d["volume"])[["open", "high", "low", "close", "dollar"]]
    for name, mk in (("crypto", crypto), ("stock", tradfi_market("stock", frames, 2e7))):
        y, ranks, ics = prep(mk)
        o = pd.DataFrame({"factor": list(mk.x), "ic_other": np.nanmean(ics, axis=1), "t_other": [nw_t(v) for v in ics],
                          "weeks_other": np.isfinite(ics).sum(axis=1)})
        print(name, "其他樣本：每週檔數中位", int(np.median(mk.elig.sum(axis=1))))
        tables[name] = tables[name].merge(o, on="factor", how="left")


def by_asset(rows: pd.DataFrame) -> dict:
    out = {}
    for s, d in rows.groupby("symbol"):
        yr = d.groupby(d["time"].dt.year)["r_net"].sum()
        out[s] = {"weeks": int(len(d)), "net_r": d["r_net"].mean(), "total_r": d["r_net"].sum(),
                  "long_r": px._mean(d[d["side"] > 0]), "short_r": px._mean(d[d["side"] < 0]),
                  "by_year": {str(k): v for k, v in yr.items()}}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mks = load_markets()
    _G.update(mk=mks, s={})
    tables, logs, jobs = {}, {}, []
    for name, mk in mks.items():
        y, ranks, ics = prep(mk)
        print(name, "標的", len(mk.p.syms) - 1, "因子", len(mk.x), "每週檔數中位", int(np.median(mk.elig.sum(axis=1))),
              f"{mk.weeks[0]:%Y-%m-%d}~{mk.weeks[-1]:%Y-%m-%d}", "sanity", sanity(mk, y), flush=True)
        t = tables[name] = screen(mk, ics, ranks)
        s, logs[name] = scores_for(mk, ranks, ics)
        _G["s"] |= {(name, k): v for k, v in s.items()}
        for cfg, (key, q, nb) in CONFIGS.items():
            if key in s:
                jobs += [(name, key, q, "main", 0, mk.start), *((name, k, qq, "main", 0, mk.start) for k, qq in nb),
                         *((name, key, q, "shuffle", d, mk.start) for d in range(5)), (name, key, q, "stale", STALE, mk.start)]
        conf_start = str((pd.Timestamp(mk.disc_end) + pd.Timedelta(days=1)).date())
        for i, (f, sg) in enumerate(zip(t["factor"], t["sign"])):
            if np.isfinite(sg) and sg != 0:
                _G["s"][(name, f"f:{f}")] = sg * ranks[i].astype(float)
                jobs.append((name, f"f:{f}", 0.2, "main", 0, conf_start))
    other_samples(tables)
    for name, mk in mks.items():
        finish(mk, tables[name], np.array([rank_rows(v, mk.elig) for _, v in mk.x.values()], dtype=np.float32))
    jobs = list(dict.fromkeys(jobs))
    print("模擬", len(jobs), flush=True)
    with ProcessPoolExecutor(4, mp_context=get_context("fork")) as ex:
        res = {j: (r, d) for j, r, d in ex.map(_sim, jobs, chunksize=4)}
    for (name, key, *_), (r, _d) in res.items():
        if key.startswith("f:"):
            t = tables[name]
            t.loc[t["factor"] == key[2:], ["gross_r_c", "net_r_c"]] = [px._mean(r, "r"), px._mean(r)]
    vegas = mf.vegas_daily()
    summ, strategies, assets = [], [], {}
    for name, mk in mks.items():
        for cfg, (key, _, _) in CONFIGS.items():
            if (name, key) not in _G["s"]:
                continue
            d, rows, day = summarise(mk, cfg, res, vegas)
            summ.append(d)
            wk = day.resample("W").sum() / mf.RISK if len(day) else pd.Series(dtype=float)
            strategies.append({"id": f"{name}_{cfg}", "market": name, "name": cfg, "period": d.get("period"), "net_r": d.get("net_r"),
                               "ann_pct": d.get("ann_return_pct"), "sharpe": d.get("sharpe"), "max_dd_pct": d.get("max_dd_pct"),
                               "positions": d["rows"], "passed": d["verdict"] == "過", "fail_reasons": [z for z in d["failed"].split(",") if z],
                               "curve": {"dates": [f"{i:%Y-%m-%d}" for i in wk.index], "cum_r": wk.cumsum().round(2).tolist()}})
            for s, v in by_asset(rows).items() if len(rows) else ():
                assets.setdefault((name, s), {"symbol": s, "name": s, "market": name, "category": mk.category.get(s, "加密幣"), "strategies": {}})[
                    "strategies"][f"{name}_{cfg}"] = v
    table = pd.DataFrame(summ)
    table.to_csv(REPORTS / "factor_factory_20270102.csv", index=False, float_format="%.5g")
    fac = pd.concat([t.assign(market=n) for n, t in tables.items()])
    fac.to_csv(REPORTS / "factor_factory_factors_20270102.csv", index=False, float_format="%.5g")
    picks = {n: {y: {list(mks[n].x)[i]: round(float(w[i]), 2) for i in np.flatnonzero(w)} for y, w in lg[k].items()} for n, lg in logs.items()
             for k in ("w4" if "w4" in lg else "w1",)}
    (OUT / "w1_picks.json").write_text(json.dumps(picks, ensure_ascii=False, indent=1), encoding="utf-8")
    with (OUT / "raw.pkl").open("wb") as f:
        pickle.dump({"strategies": strategies, "assets": list(assets.values()), "factors": fac}, f)
    pd.set_option("display.width", 250, "display.max_columns", 99, "display.max_rows", 200)
    print(table.T.to_string())
    for n, t in tables.items():
        print(n, t.groupby("batch")[["found", "pass2", "confirmed", "distinct"]].sum().astype(int).to_dict("index"))
        print(t[t["found"]].sort_values("p_d").drop(columns=["weeks_d", "weeks_c"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


NAMES = {"W1": "每年挑有效因子", "W2": "全部因子一起用", "W3": "教科書五類因子", "W4": "每年挑有效因子（兩批）", "W5": "全部因子一起用（兩批）",
         "T1": "主動買單占比（單一因子）", "F1": "六類等權", "F2": "六類依近期表現調權重", "F3": "六類全部持有", "F4": "六類最佳化組合"}
ZH = {"HG=F": "銅", "EURUSD=X": "歐元／美元", "GBPUSD=X": "英鎊／美元", "JPY=X": "美元／日圓", "BRL=X": "美元／巴西幣", "GLD": "黃金", "SLV": "白銀",
      "PPLT": "白金", "USO": "西德州原油", "BNO": "布蘭特原油", "UNG": "天然氣", "TLT": "美國長債", "QQQ": "那斯達克 100", "IWM": "羅素 2000",
      "EWY": "南韓", "EWT": "台灣", "EWH": "香港", "FXI": "中國大型股", "EWZ": "巴西", "EWJ": "日本", "SOXX": "半導體", "XLE": "能源股", "GDX": "金礦股"}
FAIL = {"family_p": "可能只是運氣", "halves": "前後兩半不都賺", "beats_control": "沒贏過隨機", "double_slippage": "成本加倍就虧", "plateau": "換個參數就不行",
        "robust_drop_coins": "靠少數標的", "robust_drop_year": "靠某一年", "robust_drop_days": "靠少數幾天", "baseline_corr": "和維加斯太像"}


def clean_json(x):
    if isinstance(x, dict):
        return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4) if np.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def export() -> None:
    """給網站研究頁的結果檔。加上 PR #165 的 F1~F4（逐筆在 output/multifactor，要先跑過 research.multifactor）。"""
    with (OUT / "raw.pkl").open("rb") as f:
        raw = pickle.load(f)
    strategies, assets = raw["strategies"], {(a["market"], a["symbol"]): a for a in raw["assets"]}
    old = pd.read_csv(REPORTS / "multifactor_20270101.csv").set_index("config")
    for cfg, o in old.iterrows():
        rows = pd.read_csv(mf.OUT / f"{cfg}_trades.csv.gz", parse_dates=["time", "exit_t"])
        assert len(rows) == o["rows"] and abs(rows["r_net"].mean() - o["net_r"]) < 1e-5
        wk = rows.groupby("exit_t")["r_net"].sum().resample("W").sum()
        strategies.append({"id": f"crypto_{cfg}", "market": "crypto", "name": cfg, "period": o["period"], "net_r": o["net_r"], "ann_pct": o["ann_return_pct"],
                           "sharpe": o["sharpe"], "max_dd_pct": o["max_dd_pct"], "positions": int(o["rows"]), "passed": o["verdict"] == "過",
                           "fail_reasons": str(o["failed"]).split(","),
                           "curve": {"dates": [f"{i:%Y-%m-%d}" for i in wk.index], "cum_r": wk.cumsum().round(2).tolist()}})
        for s, v in by_asset(rows).items():
            assets.setdefault(("crypto", s), {"symbol": s, "name": s, "market": "crypto", "category": "加密幣", "strategies": {}})["strategies"][f"crypto_{cfg}"] = v
    for s in strategies:
        s["name"], s["fail_reasons"] = NAMES[s["name"]], [FAIL.get(z, z) for z in s["fail_reasons"]]
    for a in assets.values():
        a["name"] = ZH.get(a["symbol"], a["symbol"])
    fac = raw["factors"]
    factors = [{"id": r["factor"], "name": r["factor"], "category": r["category"], "market": r["market"], "ic_discovery": r["ic_d"], "ic_confirm": r["ic_c"],
                "ic_other": r.get("ic_other"), "confirmed": bool(r["distinct"]),
                "same_as_confirmed": bool(r["confirmed"] and not r["distinct"]), "net_r": r["net_r_c"]} for r in fac.to_dict("records")]
    out = clean_json({"asof": "2026-11-30", "risk_pct": 0.25, "strategies": strategies, "assets": sorted(assets.values(), key=lambda a: (a["market"], a["symbol"])),
                      "factors": factors})
    path = REPORTS / "factor_results_20270102.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(path, path.stat().st_size, len(strategies), len(assets), len(factors))


def t1_holdout() -> None:
    """T1 原封不動換沒用過的幣×月；再描述它和其他因子像不像。"""
    from research.multifactor_holdout import INPUTS, weekly_p
    from research.papers_xsec_data import load_inputs

    main_inp = load_inputs()
    with Path(INPUTS).open("rb") as f:
        inp = pickle.load(f)
    assert not (inp.pool & main_inp.pool)
    mk = crypto_market(inp, extras=False)[0]
    s = rank_rows(mk.x["taker_share_30"][1], mk.elig)

    def run(score, stale=0):
        return px.simulate(mk.p, mk.reb, px.ls_picker(score, mk.elig, 0.2, None, stale))
    rows, day = run(s)
    ctrl = [px._mean(run(mf.shuffled(s, mk.elig, np.random.default_rng(SEED + d)))[0]) for d in range(5)] + [px._mean(run(s, STALE)[0])]
    t, p, n = weekly_p(rows)
    net = px._mean(rows)
    out = {"config": "T1_holdout", "weeks": n, "rows": len(rows), "coins": rows["symbol"].nunique(), "gross_r": rows["r"].mean(),
           "funding_r": rows["funding_r"].mean(), "cost_r": (rows["fee_r"] + rows["slip_r"]).mean(), "net_r": net,
           "long_r": px._mean(rows[rows["side"] > 0]), "short_r": px._mean(rows[rows["side"] < 0]),
           **{f"r_{y}": v for y, v in rows.groupby(rows["time"].dt.year)["r_net"].mean().items()},
           "ctrl": "、".join(f"{x:+.4f}" for x in ctrl), "weekly_t": t, "weekly_p": p, **px.portfolio_stats(day["net"]),
           "verdict": "支持" if net > 0 and net > max(ctrl) and p <= 0.05 else "不支持"}
    for a in ("2022", "2024"):                                            # 只描述
        z = rows[rows["time"] >= a]
        out |= {f"net_r_from_{a}": px._mean(z), f"weekly_p_from_{a}": weekly_p(z)[1]}
    w = rows.groupby("week")["r_net"].sum().to_numpy()
    out["weekly_t_newey_west"] = nw_t(w)
    pd.DataFrame([out]).to_csv(REPORTS / "factor_factory_t1_holdout_20270102.csv", index=False, float_format="%.5g")
    print(pd.Series(out).to_string())
    mk = crypto_market(main_inp)[0]
    y, ranks, _ = prep(mk)
    names = list(mk.x)
    i = names.index("taker_share_30")
    c = pd.Series(factor_corr(ranks)[i], names).drop("taker_share_30")
    print("最像的因子\n", c[c.abs().sort_values(ascending=False).index[:14]].round(2).to_string())
    print(c[["size_rank", "vol_60", "age", "funding_30", "ret_60", "dollar_volume_20", "beta_60"]].round(2).to_string())
    desc = [{"item": f"corr_{k}", "value": v} for k, v in c.items()]
    for ctl in (["size_rank"], ["size_rank", "vol_60", "age"]):
        res = np.full(ranks[i].shape, np.nan)
        for k in range(len(res)):
            z = np.array([ranks[names.index(g)][k] for g in ctl] + [ranks[i][k]]).T
            ok = np.isfinite(z).all(axis=1)
            if ok.sum() >= cx.MIN_ELIG:
                a = np.column_stack([np.ones(ok.sum()), z[ok, :-1]])
                res[k, ok] = z[ok, -1] - a @ np.linalg.lstsq(a, z[ok, -1], rcond=None)[0]
        ic = ic_series(res, y, mk.elig)
        conf = mk.weeks > pd.Timestamp(mk.disc_end, tz="UTC")
        print("扣掉", ctl, "後 IC", round(np.nanmean(ic), 4), "t", round(nw_t(ic), 2), "確認期 t", round(nw_t(ic[conf]), 2))
        desc += [{"item": f"ic_after_{'+'.join(ctl)}", "value": np.nanmean(ic)}, {"item": f"t_after_{'+'.join(ctl)}", "value": nw_t(ic)}]
    pd.DataFrame(desc).to_csv(REPORTS / "factor_factory_t1_similarity_20270102.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    sys.exit({"t1": t1_holdout, "export": export}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)())
