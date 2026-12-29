"""鏈上與衍生品數據策略回測（19 組）：交易所儲備、交易所穩定幣、掛單深度、季度基差、隱含波動率。2026-12-29，只做研究。

事先登記：reports/signals/prereg_onchain_derivs_20261229.md（跑數字之前 commit；規則與過關條件不能看結果再改）。
基準＝現行實盤維加斯 2H+4H 規則（含兩個資金費率過濾；全市場負費率門檻用實盤的 40%），交易來自 research.vegas_extras。

python -m research.vegas_extras run           # → output/vx_trades.csv.gz（基準交易）
python -m research.onchain_derivs_data cex|quarterly|bvol|depth
python -m research.onchain_derivs filters     # 12 組過濾 → output/od_filters.csv, od_signals.csv.gz
python -m research.onchain_derivs strategies  # X1×3、X2×2、X3×2 獨立策略 → output/od_strategies.csv
python -m research.onchain_derivs describe    # 純描述的事件研究（不計入）
報告：reports/signals/report_onchain_derivs_20261229.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research import onchain_derivs_data as dd
from research import onchain_signals as sg
from research.pit_backtest import book
from research.stop_research import cluster_key
from research.vegas_divergence_report import daily, perf

OUT = Path("output")
LIVE_B = 0.40            # 實盤：全市場負費率比例 ≥ 40% 不做空（PR #96）
S_SHORT = pd.Timestamp("2025-01-01", tz="UTC")   # D1、D2、D4 歷史短：樣本外 2025-01-01 起
S_LONG = pd.Timestamp("2024-01-01", tz="UTC")    # D3（2021-03 起）、D5（2017 起）：樣本外 2024 起
T_NEED = 2.87            # 12 組 Bonferroni
N_SHUFFLE = 200
MIN_BLOCKED, MIN_BLOCKED_OOS = 100, 30
SEED = 20261229


# ---------------------------------------------------------------- 基準交易與訊號

def load_base() -> pd.DataFrame:
    tr = pd.read_csv(OUT / "vx_trades.csv.gz", parse_dates=["time", "exit_t", "exit_t246", "t_back6", "t_back12"])
    live = ~((tr["side"] < 0) & ((tr["fund_last"] < 0) | (tr["B"] >= LIVE_B)))
    return tr[live].reset_index(drop=True)


def cex_flows() -> dict:
    """D1 → 合計流量（已套壞資料規則）。回傳 clean_flows 的結果。"""
    raw = dd.load_cex()
    raw["token"] = raw["token"].map(sg.token_name)
    raw = raw.dropna(subset=["token"])
    raw["date"] = pd.to_datetime(raw["date"], utc=True)
    qty, usd = {}, {}
    for ex, g in raw.groupby("ex"):
        qty[ex] = g.pivot_table(index="date", columns="token", values="qty", aggfunc="sum")
        usd[ex] = g.pivot_table(index="date", columns="token", values="usd", aggfunc="sum")
    return sg.clean_flows(qty, usd)


def spot_series(sym: str) -> pd.Series:
    from denny_quant.pit_universe import fetch_symbol
    d = fetch_symbol(sym, "1h")
    t = pd.to_datetime(d["time"], utc=True)
    return pd.Series(d["close"].to_numpy(float), index=pd.DatetimeIndex(t))


def market_series() -> dict[str, pd.Series]:
    """市場層級訊號（日或小時）。索引＝日期（日資料）或小時標籤（小時資料）。"""
    fl = cex_flows()
    out = {"g7": sg.stable_growth(fl, 7), "g30": sg.stable_growth(fl, 30)}
    tot = pd.read_csv(dd.data_dir("defillama_stable") / "total.csv.gz")
    tot["date"] = pd.to_datetime(tot["date"], utc=True)
    out["gt30"] = sg.total_growth(tot.set_index("date")["usd"].astype(float), 30)
    bs = []
    for base in ("BTC", "ETH"):
        bs.append(sg.quarterly_basis(dd.load_quarterly(base), spot_series(f"{base}USDT"), roll_jump=1e9))  # 真實曲線換月有 >5pp 的斜率差，見報告
    b = pd.concat(bs, axis=1).dropna()
    b = b.mean(axis=1)
    out["b_mkt"] = b
    out["bq90"] = b - sg.rolling_quantile_past(b, 0.90, 8760, 4320)
    out["bq80"] = b - sg.rolling_quantile_past(b, 0.80, 8760, 4320)
    iv = dd.load_bvol("BTC")
    out["iv7"] = sg.iv_above_mean(iv, 7)
    out["iv30"] = sg.iv_above_mean(iv, 30)
    return out, fl


DAILY_SRC = {"g7", "g30", "gt30"}


def lookup_market(ms: dict, name: str, times) -> np.ndarray:
    s = ms[name]
    return sg.lookup_daily(s, times) if name in DAILY_SRC else sg.at_hour(s, times)


def attach_signals(tr: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    ms, fl = market_series()
    nf = {"nf7": sg.net_flow(fl, 7), "nf3": sg.net_flow(fl, 3)}
    tr = tr.copy()
    for name in ms:
        tr[name] = lookup_market(ms, name, tr["time"])
    toks = set(nf["nf7"].columns)
    for c in nf:
        tr[c] = np.nan
    for sym, g in tr.groupby("symbol"):
        tok = sg.symbol_tokens(sym, toks)
        if tok is None:
            continue
        for c in nf:
            tr.loc[g.index, c] = sg.lookup_daily(nf[c], g["time"], tok)
    # D2：每個合約的小時掛單深度
    for c in ("di1", "di5"):
        tr[c] = np.nan
    for sym, g in tr[tr["time"] >= "2023-01-01"].groupby("symbol"):
        d = dd.load_depth(sym)
        if d is None or d.empty:
            continue
        for k, c in ((1, "di1"), (5, "di5")):
            di = sg.depth_signal(sg.depth_imbalance(d, k))
            tr.loc[g.index, c] = sg.at_hour(di, g["time"])
    return tr, ms, fl


# ---------------------------------------------------------------- 12 組過濾

def _ls(pos_ok, neg_ok):
    """多單看 pos_ok(v)、空單看 neg_ok(v) 的規則（True＝照做）。"""
    return lambda side, v: np.where(side > 0, pos_ok(v), neg_ok(v))


CFGS = {
    "XF7": dict(col="nf7", kind="coin", pop="all", split=S_SHORT, rule=_ls(lambda v: v <= 0, lambda v: v >= 0)),
    "XF3": dict(col="nf3", kind="coin", pop="all", split=S_SHORT, rule=_ls(lambda v: v <= 0, lambda v: v >= 0)),
    "SF7": dict(col="g7", kind="market", pop="all", split=S_SHORT, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "SF30": dict(col="g30", kind="market", pop="all", split=S_SHORT, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "ST30": dict(col="gt30", kind="market", pop="all", split=S_LONG, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "DF1": dict(col="di1", kind="coin", pop="all", split=S_SHORT, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "DF5": dict(col="di5", kind="coin", pop="all", split=S_SHORT, rule=_ls(lambda v: v > 0, lambda v: v < 0)),
    "TB_S": dict(col="b_mkt", kind="market", pop="short", split=S_LONG, rule=lambda side, v: ~((side < 0) & (v < 0))),
    "TB_L": dict(col="bq90", kind="market", pop="long", split=S_LONG, rule=lambda side, v: ~((side > 0) & (v > 0))),
    "TB_L80": dict(col="bq80", kind="market", pop="long", split=S_LONG, rule=lambda side, v: ~((side > 0) & (v > 0))),
    "TV7": dict(col="iv7", kind="market", pop="all", split=S_SHORT, rule=lambda side, v: v == 1),
    "TV30": dict(col="iv30", kind="market", pop="all", split=S_SHORT, rule=lambda side, v: v == 1),
}


def allowed(cfg: dict, side: np.ndarray, v: np.ndarray) -> np.ndarray:
    """沒資料（NaN）的單照做。"""
    ok = np.asarray(cfg["rule"](side, v), bool)
    return ok | ~np.isfinite(v)


def pop_mask(cfg: dict, side: np.ndarray) -> np.ndarray:
    return {"all": np.ones(len(side), bool), "short": side < 0, "long": side > 0}[cfg["pop"]]


def diff_adj(sub: pd.DataFrame, flag: np.ndarray) -> tuple[float, float]:
    """多空分開調整：r 和 flag 各自扣掉同方向的平均再迴歸；同日同向一群的群集標準誤。回傳 (係數, t)。"""
    r = sub["r_net"].to_numpy(float)
    side = sub["side"].to_numpy()
    x = flag.astype(float)
    xr, rr = x.copy(), r.copy()
    for s in (-1, 1):
        m = side == s
        if m.any():
            xr[m] -= x[m].mean()
            rr[m] -= r[m].mean()
    den = (xr ** 2).sum()
    if den == 0:
        return np.nan, np.nan
    beta = (xr * rr).sum() / den
    e = rr - beta * xr
    g = pd.Series(xr * e).groupby(cluster_key(sub)).sum().to_numpy()
    return beta, beta / (np.sqrt((g ** 2).sum()) / den)


def mean_diff(r: np.ndarray, flag: np.ndarray) -> float:
    if flag.sum() < 5 or (~flag).sum() < 5:
        return np.nan
    return r[flag].mean() - r[~flag].mean()


def sharpe(d: pd.Series) -> float:
    return float(d.mean() / d.std() * np.sqrt(365)) if d.std() > 0 else np.nan


def eval_filter(name: str, cfg: dict, tr: pd.DataFrame, base: pd.DataFrame, ms: dict, rng, t_need: float = T_NEED,
                lookup=None, min_segments: int = 0) -> dict:
    """lookup(name, times)：市場層級訊號在進場時間的值（預設日資料 D+1、小時資料 t−1h）。min_segments>0：另加「被擋時段分散成幾個不相連區間」。"""
    lookup = lookup or (lambda n, t: lookup_market(ms, n, t))
    col = cfg["col"]
    v_all = tr[col].to_numpy(float)
    ok_all = allowed(cfg, tr["side"].to_numpy(), v_all)
    fb = book(tr.assign(_m=ok_all), "_m")
    # 1~2 逐筆差（用基準帳本裡有資料、屬於這組母體的單）
    bv = base[col].to_numpy(float)
    cov = np.isfinite(bv) & pop_mask(cfg, base["side"].to_numpy())
    sub = base[cov]
    keep = allowed(cfg, sub["side"].to_numpy(), bv[cov])
    from research.vegas_divergence_report import diff
    dif, t = diff(sub, keep)
    dif_adj, t_adj = diff_adj(sub, keep)
    is_ = (sub["time"] < cfg["split"]).to_numpy()
    d_is, _ = diff(sub[is_], keep[is_]) if is_.sum() > 10 else (np.nan, np.nan)
    d_oos, _ = diff(sub[~is_], keep[~is_]) if (~is_).sum() > 10 else (np.nan, np.nan)
    n_blk, n_blk_oos = int((~keep).sum()), int((~keep & ~is_).sum())
    # 4 Sharpe、逐年、時間切法（涵蓋期間內）
    w0 = sub["time"].min().floor("D")
    days = pd.date_range(w0, base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    d0, d1 = daily(base, days), daily(fb, days)
    s0, s1 = sharpe(d0), sharpe(d1)
    yrs = [y for y in sorted(set(days.year)) if (days.year == y).sum() >= 90]
    ywin = [sharpe(d1[days.year == y]) > sharpe(d0[days.year == y]) for y in yrs]
    blocks = np.array_split(np.arange(len(days)), 10)
    cuts = []
    for i in range(10):
        for j in range(i + 1, 10):
            ix = np.concatenate([blocks[i], blocks[j]])
            cuts.append(sharpe(d1.iloc[ix]) > sharpe(d0.iloc[ix]))
    # 6 安慰劑
    pl = placebo(cfg, sub, tr, lookup, keep, rng)
    real = mean_diff(sub["r_net"].to_numpy(float), keep)
    p_val = float((np.sum(pl >= real) + 1) / (len(pl) + 1))
    checks = {
        "c1_diff_t": bool(dif > 0 and t >= t_need),
        "c2_side_t": bool(dif_adj > 0 and t_adj >= t_need),
        "c3_is_oos": bool(d_is > 0 and d_oos > 0),
        "c4_sharpe": bool(s1 > s0),
        "c4_years": bool(len(ywin) > 0 and np.mean(ywin) >= 0.6),
        "c4_cuts": bool(np.mean(cuts) >= 0.8),
        "c5_blocked": bool(n_blk >= MIN_BLOCKED and n_blk_oos >= MIN_BLOCKED_OOS),
        "c6_placebo": bool(p_val <= 0.05),
    }
    if min_segments:
        seg = blocked_segments(cfg, lookup, sub["time"].min(), base["exit_t"].max())
        checks["c7_segments"] = bool(seg >= min_segments)
    return {"cfg": name, "blocked_segments": seg if min_segments else np.nan, "pop_trades": len(sub), "from": str(sub["time"].min().date()), "blocked": n_blk,
            "blocked_oos": n_blk_oos, "kept_r": sub.loc[keep, "r_net"].mean(), "blocked_r": sub.loc[~keep, "r_net"].mean(),
            "diff": dif, "t": t, "diff_adj": dif_adj, "t_adj": t_adj, "diff_is": d_is, "diff_oos": d_oos,
            "base_sharpe": s0, "filt_sharpe": s1, "years": len(yrs), "year_wins": int(sum(ywin)),
            "cut_wins": int(sum(cuts)), "placebo_p": p_val, "placebo_mean": float(np.nanmean(pl)),
            "filt_trades": len(fb), "filt_exp_r": fb["r_net"].mean(), "base_trades": len(base),
            "base_exp_r": base["r_net"].mean(), **checks, "pass": all(checks.values())}


def placebo(cfg, sub, tr, lookup, keep, rng) -> np.ndarray:
    """安慰劑 200 次的「留下 − 擋掉」每筆 R 差。
    幣層級訊號：同一天進場的單之間隨機打亂訊號值；市場層級：訊號時間隨機平移 30-180 天（涵蓋期間內環狀）。"""
    r = sub["r_net"].to_numpy(float)
    side = sub["side"].to_numpy()
    out = np.full(N_SHUFFLE, np.nan)
    if cfg["kind"] == "coin":
        v = sub[cfg["col"]].to_numpy(float)
        grp = sub["time"].dt.floor("D").to_numpy()
        order = np.argsort(grp, kind="stable")
        bounds = np.flatnonzero(np.r_[True, grp[order][1:] != grp[order][:-1], True])
        for k in range(N_SHUFFLE):
            vs = v.copy()
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b - a > 1:
                    ix = order[a:b]
                    vs[ix] = v[rng.permutation(ix)]
            out[k] = mean_diff(r, allowed(cfg, side, vs))
        return out
    t = sub["time"]
    lo, hi = t.min(), t.max() + pd.Timedelta(days=1)
    span = (hi - lo).total_seconds()
    for k in range(N_SHUFFLE):
        sh = rng.integers(30, 181) * (1 if rng.random() < 0.5 else -1)
        tt = lo + pd.to_timedelta(((t - lo).dt.total_seconds().to_numpy() + sh * 86400) % span, unit="s")
        vs = lookup(cfg["col"], tt)
        out[k] = mean_diff(r, allowed(cfg, side, vs))
    return out


def blocked_segments(cfg: dict, lookup, lo, hi, gap_days: int = 7) -> int:
    """全市場訊號：每天 12:00 看有沒有（對多單或空單）擋單；相隔不到 gap_days 天的擋單日併成同一段，回傳段數。"""
    days = pd.date_range(lo.floor("D"), hi.floor("D"), freq="D", tz="UTC") + pd.Timedelta(hours=12)
    v = lookup(cfg["col"], days)
    blocked = np.isfinite(v) & (~allowed(cfg, np.ones(len(v), int), v) | ~allowed(cfg, -np.ones(len(v), int), v))
    pos = np.flatnonzero(blocked)
    if not len(pos):
        return 0
    return int(1 + (np.diff(pos) > gap_days).sum())


def run_filters() -> None:
    OUT.mkdir(exist_ok=True)
    tr = load_base()
    tr, ms, fl = attach_signals(tr)
    tr["all"] = True
    base = book(tr, "all")
    tr.drop(columns=["all"]).to_csv(OUT / "od_signals.csv.gz", index=False)
    rng = np.random.default_rng(SEED)
    rows = [eval_filter(n, c, tr, base, ms, rng) for n, c in CFGS.items()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "od_filters.csv", index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 60):
        print(df.round(3).T.to_string())
    print("基準", len(base), "筆", base["r_net"].mean())


def positive_control() -> None:
    """流程自我檢查：用事後結果當「訊號」（作弊）應該判過；純隨機訊號應該判不過。"""
    tr = pd.read_csv(OUT / "od_signals.csv.gz", parse_dates=["time", "exit_t", "exit_t246", "t_back6", "t_back12"])
    tr["all"] = True
    base = book(tr, "all")
    rng = np.random.default_rng(1)
    for name, f in (("作弊（應判過）", lambda d: np.where(d["r_net"] > 0, 1.0, -1.0)),
                    ("隨機（應判不過）", lambda d: np.random.default_rng(5).normal(size=len(d)))):
        tr["ctl"], base["ctl"] = f(tr), f(base)
        cfg = dict(col="ctl", kind="coin", pop="all", split=S_SHORT, rule=lambda s, v: v > 0)
        r = eval_filter("CTL", cfg, tr, base, {}, rng)
        print(name, {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
                     for k, v in r.items() if k in ("diff", "t", "placebo_p", "pass") or k.startswith("c")})


def log() -> None:
    """19 組寫進實驗帳本（n_trials 累加）。"""
    from research.experiments import log_experiment
    rep = "signals/report_onchain_derivs_20261229.md"
    f = pd.read_csv(OUT / "od_filters.csv")
    hyp = {"XF7": "維加斯 × 交易所 7 日淨流入（流入不做多、流出不做空）", "XF3": "維加斯 × 交易所 3 日淨流入",
           "SF7": "維加斯 × 交易所穩定幣 7 日變化", "SF30": "維加斯 × 交易所穩定幣 30 日變化",
           "ST30": "維加斯 × 全市場穩定幣 30 日變化", "DF1": "維加斯 × 掛單深度失衡 ±1%", "DF5": "維加斯 × 掛單深度失衡 ±5%",
           "TB_S": "季度基差 < 0 不做空", "TB_L": "基差高於 365 天 90 百分位不做多", "TB_L80": "基差高於 365 天 80 百分位不做多",
           "TV7": "BVOL 高於 7 日平均才進場", "TV30": "BVOL 高於 30 日平均才進場"}
    for _, r in f.iterrows():
        log_experiment(family="onchain_derivs", hypothesis=hyp[r["cfg"]], params={"cfg": r["cfg"]}, data_source="llama/binance.vision",
                       period=f"{r['from']}~2026-10", trades=int(r["filt_trades"]), exp_r=round(float(r["filt_exp_r"]), 3),
                       t_stat=round(float(r["t"]), 2), sharpe=round(float(r["filt_sharpe"]), 2), verdict="pass" if r["pass"] else "fail",
                       report=rep, notes="configs=1; t_stat = kept minus blocked R (day-side clusters)")
    s = pd.read_csv(OUT / "od_strategies.csv", index_col=0)
    hs = {"X1": "每週依 NF(7) 多空（BTC 中性，20% 分位）", "X1_nf14_q0.2": "每週 NF(14) 多空", "X1_nf7_q0.3": "每週 NF(7) 多空 30% 分位",
          "X2": "大額流入放空（z≥3 且 ≥2%）", "X2_z2": "大額流入放空（z≥2）", "X3": "大額流出做多（z≤-3 且 ≤-2%）",
          "X3_z2": "大額流出做多（z≤-2）"}
    for k, r in s.iterrows():
        log_experiment(family="onchain_derivs", hypothesis=hs[k], params={"cfg": k}, data_source="llama/binance",
                       period="2023-2026", trades=int(r["trades"]), exp_r=round(float(r["exp_r"]), 3),
                       t_stat=round(float(r["t"]), 2), sharpe=round(float(r["sharpe"]), 2),
                       verdict="pass" if str(r.get("pass")) == "True" else "fail", report=rep,
                       notes="configs=1; " + ("main config decides" if k in ("X1", "X2", "X3") else "neighbour (plateau check)"))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "filters"
    if cmd == "filters":
        run_filters()
    elif cmd == "control":
        positive_control()
    elif cmd == "log":
        log()
    elif cmd == "strategies":
        from research.onchain_strategies import run_all
        run_all()
    elif cmd == "describe":
        from research.onchain_strategies import describe
        describe()


if __name__ == "__main__":
    main()
