"""維加斯四個新想法（2026-12-02，只做研究）：止盈 2/4/6R、持倉量（OI）過濾、多空比反向過濾、依市場波動調整倉位。

事先登記：reports/signals/prereg_vegas_extras_20261202.md（跑數字之前 commit）。
基準＝現在的實盤規則：維加斯 2H+4H、時點 CMC 前 100 且近 30 天日均成交額 >= 3,000 萬 U、TP 1/3/5R、
空單在單幣最近結算資金費率 < 0 或全市場負費率比例 >= 30% 時不做（PR #90）。

python -m research.vegas_extras metrics   # data.binance.vision 每日 metrics → data_cache/binance_metrics/{代號}_1h.csv.gz
python -m research.vegas_extras run       # 訊號＋兩種止盈＋特徵 → output/vx_trades.csv.gz
python -m research.vegas_extras report [--log]
報告：reports/signals/report_vegas_extras_20261202.md
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from grid_trading.binance_metrics import FIELDS, _first_day, _read_day
from grid_trading.data_cache import data_dir

OUT = Path("output")
MCACHE = data_dir("binance_metrics")
START = pd.Timestamp("2020-01-01", tz="UTC")
END_DAY = "2026-11-30"


# ---------------------------------------------------------------- metrics 下載

def metrics_path(sym: str) -> Path:
    return MCACHE / f"{sym}_1h.csv.gz"


def fetch_sym_metrics(sym: str, workers: int = 24) -> int:
    """一個合約的每日 metrics，取每小時最後一筆（time = 該小時開盤，毫秒）。已存在就跳過。"""
    path = metrics_path(sym)
    if path.exists():
        return -1
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers))
    first = None
    for k in range(4):
        try:
            first = _first_day(sym, s)
            break
        except requests.RequestException:
            time.sleep(3 * (k + 1))
    if first is None:
        MCACHE.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["time", *FIELDS.values()]).to_csv(path, index=False)
        return 0
    days = pd.date_range(first, pd.Timestamp(END_DAY), freq="D")
    with ThreadPoolExecutor(workers) as ex:
        parts = [d for d in ex.map(lambda d: _read_day(sym, d, s), days) if d is not None]
    MCACHE.mkdir(parents=True, exist_ok=True)
    if not parts:
        pd.DataFrame(columns=["time", *FIELDS.values()]).to_csv(path, index=False)
        return 0
    df = pd.concat(parts).drop_duplicates("time", keep="last").sort_values("time")
    for c in FIELDS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    h = df.set_index("time").resample("1h", label="left", closed="left").last().dropna(how="all").reset_index()
    h["time"] = (h["time"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.gz")
    h.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return len(h)


def load_sym_metrics(sym: str) -> pd.DataFrame:
    path = metrics_path(sym)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df


def metrics_all() -> None:
    from research.vegas_divergence import symbols
    syms = symbols()
    print(f"{len(syms)} 個合約", file=sys.stderr)
    for k, s in enumerate(syms):
        t0 = time.time()
        n = fetch_sym_metrics(s)
        print(f"  {k + 1}/{len(syms)} {s}: {n} 小時 {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- 訊號＋兩種止盈

PLAN246 = ((2.0, 4.0, 6.0), (0.25, 0.25, 0.25), 3.0)


def vol_ratio_daily(df: pd.DataFrame) -> pd.DataFrame:
    """K 線 → 日線：vol30 = 近 30 天日報酬標準差；w = min(1, 近 365 天 vol30 中位數 / vol30)，下限 0.25。
    回傳 index = 該日收盤時間（隔天 00:00），只用已收盤的日線。"""
    t = pd.to_datetime(df["time"], utc=True) if not np.issubdtype(np.asarray(df["time"]).dtype, np.number) \
        else pd.to_datetime(df["time"], unit="ms", utc=True)
    c = pd.Series(df["close"].to_numpy(float), index=t).resample("1D").last().dropna()
    lr = np.log(c).diff()
    v = lr.rolling(30, min_periods=25).std()
    med = v.rolling(365, min_periods=180).median()
    w = (med / v).clip(lower=0.25, upper=1.0)
    out = pd.DataFrame({"vol30": v, "w": w})
    out.index = out.index + pd.Timedelta(days=1)
    return out


def attach_daily(times: pd.Series, d: pd.DataFrame, col: str) -> np.ndarray:
    k = d.index.searchsorted(pd.to_datetime(times, utc=True), side="right") - 1
    vals = d[col].to_numpy()
    return np.where(k >= 0, vals[np.maximum(k, 0)], np.nan)


def _work(args):
    import research.entry_research as er
    from grid_trading.pit_universe import coin_of, fetch_symbol
    from grid_trading.signals.strategy import LONG
    from grid_trading.signals.vegas_trend import VegasTrend
    from research.pit_backtest import KLINE, PLAN
    sym, interval, fee = args
    er.MAX_BARS = 10 ** 9
    for k in range(6):
        try:
            df = fetch_symbol(sym, KLINE[interval])
            break
        except requests.RequestException:
            time.sleep(5 * (k + 1))
    else:
        return None
    strat = VegasTrend()
    if len(df) < strat.min_bars + 50:
        return None
    p = strat.prepare(df).reset_index(drop=True)
    idx, ds = [], []
    for i in np.flatnonzero(strat.candidates(p)):
        if i < strat.min_bars or i + 1 >= len(p):
            continue
        hit = strat.check(p, int(i))
        if hit is None or not strat.accept(p, int(i), interval):
            continue
        idx.append(int(i))
        ds.append(1 if hit[0] == LONG else -1)
    if not idx:
        return None
    idx, ds = np.array(idx), np.array(ds)
    arr = {k: p[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr")}
    t = pd.to_datetime(p["time"], utc=True)
    er.PLANS = {interval: PLAN}
    s = er.simulate(arr, idx, ds, interval, fee, 0.0)
    er.PLANS = {interval: PLAN246}
    s2 = er.simulate(arr, idx, ds, interval, fee, 0.0)
    bpd = 6 if interval == "4H" else 12
    adv = (p["volume"] * p["close"]).rolling(30 * bpd, min_periods=bpd).sum() / 30
    cl = arr["close"]
    entry_t = t.iloc[idx + 1].reset_index(drop=True)
    vd = vol_ratio_daily(p)
    out = {"symbol": sym, "coin": coin_of(sym), "interval": interval, "i": idx, "side": ds,
           "time": entry_t.to_numpy(), "exit_t": t.iloc[np.minimum(s["j"], len(t) - 1)].to_numpy(),
           "r": s["r"], "kind": s["kind"], "j": s["j"], "j246": s2["j"], "risk_pct": s["risk_pct"],
           "exit_t246": t.iloc[np.minimum(s2["j"], len(t) - 1)].to_numpy(), "r246": s2["r"], "kind246": s2["kind"],
           "adv_usdt": adv.iloc[idx].to_numpy(), "w_coin": attach_daily(entry_t, vd, "w"),
           "vol30_coin": attach_daily(entry_t, vd, "vol30")}
    for n in (6, 12):
        prev = np.where(idx - n >= 0, cl[np.maximum(idx - n, 0)], np.nan)
        out[f"ret{n}"] = cl[idx] / prev - 1
        out[f"t_back{n}"] = t.iloc[np.maximum(idx + 1 - n, 0)].to_numpy()  # 回看起點的收盤時間
    return pd.DataFrame(out)


def run(fee: float = 0.0005, workers: int = 4) -> pd.DataFrame:
    from grid_trading.costs import apply_costs
    from research.funding_breadth import attach_b
    from research.funding_rs_filter import funding_features
    from research.universe_buckets import attach_rank
    from research.vegas_divergence import ADV_FLOOR, symbols
    from research.vegas_params import _funding
    syms = symbols()
    jobs = [(s, iv, fee) for iv in ("4H", "2H") for s in syms]
    parts = []
    with ProcessPoolExecutor(workers) as ex:
        for k, got in enumerate(ex.map(_work, jobs, chunksize=2)):
            if got is not None:
                parts.append(got)
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)}", file=sys.stderr, flush=True)
    tr = pd.concat(parts, ignore_index=True)
    for c in ("time", "exit_t", "exit_t246", "t_back6", "t_back12"):
        tr[c] = pd.to_datetime(tr[c], utc=True)
    tr = tr[tr["time"] >= START]
    tr = attach_rank(tr)
    tr = tr[(tr["mcap_rank"] <= 100) & (tr["adv_usdt"] >= ADV_FLOOR)].reset_index(drop=True)
    fund = _funding(sorted(tr["symbol"].unique()))
    a = apply_costs(tr, funding=fund)
    b = apply_costs(tr.assign(r=tr["r246"], exit_t=tr["exit_t246"]), funding=fund)
    tr["r_net"] = a["r_net"].to_numpy()
    tr["r_net246"] = b["r_net"].to_numpy()
    fparts = []
    for sym, g in tr.groupby("symbol"):
        f = funding_features(sym, g["time"])
        f.index = g.index
        fparts.append(f)
    tr = tr.join(pd.concat(fparts))
    br = pd.read_csv(OUT / "fb_breadth.csv.gz", parse_dates=["t"]) if (OUT / "fb_breadth.csv.gz").exists() else None
    if br is None:
        from research.funding_breadth import breadth
        br = breadth()
        br.to_csv(OUT / "fb_breadth.csv.gz", index=False)
    tr["B"] = attach_b(tr, br)
    return tr


# ---------------------------------------------------------------- 持倉量、多空比特徵

M_START = pd.Timestamp("2022-01-01", tz="UTC")
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
T_NEED = 2.77
N_NEW = 9
REPORT = "signals/report_vegas_extras_20261202.md"


def metric_features(sym: str, g: pd.DataFrame) -> pd.DataFrame:
    """g 的每筆進場：T 以前最後一小時的 OI、多空比，回看起點的 OI，多空比近 30 天的 30/50/70 百分位。"""
    cols = ["oi_now", "oi_b6", "oi_b12", "acc", "acc_q30", "acc_q50", "acc_q70", "top", "top_q50"]
    m = load_sym_metrics(sym)
    if m.empty:
        return pd.DataFrame(np.nan, index=g.index, columns=cols)
    m = m.set_index("time").sort_index()
    acc, top = m["account_ratio"].where(m["account_ratio"] > 0), m["top_position_ratio"].where(m["top_position_ratio"] > 0)
    roll = acc.rolling("30D", min_periods=360)
    q = pd.DataFrame({"acc_q30": roll.quantile(0.3), "acc_q50": roll.quantile(0.5), "acc_q70": roll.quantile(0.7),
                      "top_q50": top.rolling("30D", min_periods=360).quantile(0.5)})
    mt = m.index.to_numpy("datetime64[ns]").astype("int64")
    oi = m["oi"].where(m["oi"] > 0).to_numpy()

    def at(times: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        x = (pd.to_datetime(times, utc=True) - pd.Timedelta(hours=1)).dt.tz_localize(None).to_numpy("datetime64[ns]").astype("int64")
        k = np.searchsorted(mt, x, side="right") - 1
        ok = (k >= 0) & ((x - mt[np.maximum(k, 0)]) <= 3 * 3600 * 10 ** 9)
        return np.maximum(k, 0), ok

    k, ok = at(g["time"])
    out = {"oi_now": np.where(ok, oi[k], np.nan),
           "acc": np.where(ok, acc.to_numpy()[k], np.nan), "top": np.where(ok, top.to_numpy()[k], np.nan)}
    for c in q:
        out[c] = np.where(ok, q[c].to_numpy()[k], np.nan)
    for n in (6, 12):
        kb, okb = at(g[f"t_back{n}"])
        out[f"oi_b{n}"] = np.where(okb, oi[kb], np.nan)
    return pd.DataFrame(out, index=g.index)[cols]


def add_metrics(tr: pd.DataFrame) -> pd.DataFrame:
    parts = [metric_features(sym, g) for sym, g in tr.groupby("symbol")]
    tr = tr.join(pd.concat(parts))
    for n in (6, 12):
        tr[f"doi{n}"] = tr["oi_now"] / tr[f"oi_b{n}"] - 1
    return tr


def filter_flags(tr: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """每組：(blocked, has_data)。沒資料的單照做。"""
    sh, lg = tr["side"] < 0, tr["side"] > 0
    out = {}
    for n in (6, 12):
        hd = tr[f"doi{n}"].notna() & tr[f"ret{n}"].notna()
        ok_s = (tr[f"doi{n}"] > 0) & (tr[f"ret{n}"] < 0)
        out[f"OI_S{n}"] = (sh & hd & ~ok_s, sh & hd)
    hd = tr["doi12"].notna() & tr["ret12"].notna()
    out["OI_L12"] = (lg & hd & ~((tr["doi12"] > 0) & (tr["ret12"] > 0)), lg & hd)
    hd = tr["acc"].notna() & tr["acc_q50"].notna()
    out["LS_R50"] = (hd & ((sh & ~(tr["acc"] > tr["acc_q50"])) | (lg & ~(tr["acc"] < tr["acc_q50"]))), hd)
    hd = tr["acc"].notna() & tr["acc_q70"].notna()
    out["LS_R70"] = (hd & ((sh & ~(tr["acc"] >= tr["acc_q70"])) | (lg & ~(tr["acc"] <= tr["acc_q30"]))), hd)
    hd = tr["top"].notna() & tr["top_q50"].notna()
    out["LS_T50"] = (hd & ((sh & ~(tr["top"] < tr["top_q50"])) | (lg & ~(tr["top"] > tr["top_q50"]))), hd)
    return out


# ---------------------------------------------------------------- 報告

def _btc_w() -> pd.DataFrame:
    from grid_trading.pit_universe import fetch_symbol
    return vol_ratio_daily(fetch_symbol("BTCUSDT", "4h"))


def sharpe(d: pd.Series) -> float:
    return d.mean() / d.std() * np.sqrt(365)


def boot_z(d0: pd.Series, d1: pd.Series, n: int = 2000, seed: int = 20261202) -> float:
    """按月區塊自助抽樣的夏普差 z（觀察到的差 ÷ 抽樣標準差）。"""
    m = d0.index.strftime("%Y-%m")
    groups = [np.flatnonzero(m == u) for u in pd.unique(m)]
    a, b = d0.to_numpy(), d1.to_numpy()
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for k in range(n):
        ix = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out[k] = sharpe(pd.Series(b[ix])) - sharpe(pd.Series(a[ix]))
    return (sharpe(d1) - sharpe(d0)) / out.std()


def report():
    from research.experiments import required_t, trials
    from research.pit_backtest import book
    from research.stop_research import cluster_key, cluster_stats
    from research.validation_gate import GateConfig, evaluate
    from research.vegas_divergence_report import daily, diff, perf
    tr = pd.read_csv(OUT / "vx_trades.csv.gz", parse_dates=["time", "exit_t", "exit_t246", "t_back6", "t_back12"])
    live = ~((tr["side"] < 0) & ((tr["fund_last"] < 0) | (tr["B"] >= 0.30)))
    tr = tr[live].reset_index(drop=True)
    tr = add_metrics(tr)
    bw = _btc_w()
    tr["w_btc"] = attach_daily(tr["time"], bw, "w")
    tr["all"] = True
    base = book(tr, "all")
    days = pd.date_range(base["time"].min().floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    d0 = daily(base, days)
    p0 = perf(d0)
    n_before = trials(count_configs=True)
    gcfg = GateConfig(n_trials=n_before + N_NEW)
    print(f"基準（現行實盤）：{len(base)} 筆 {base['r_net'].mean():+.3f}R，空 {base.loc[base.side < 0, 'r_net'].mean():+.3f}R，"
          f"多 {base.loc[base.side > 0, 'r_net'].mean():+.3f}R，{ {k: round(v, 3) for k, v in p0.items()} }")
    cov = base[base["time"] >= M_START]
    print(f"2022 起 {len(cov)} 筆；OI 有資料 {cov['doi12'].notna().mean():.1%}，多空比有資料 {cov['acc_q50'].notna().mean():.1%}")
    rows, verdicts, gates = [], {}, []
    is20 = (base["time"] < SPLIT).to_numpy()

    # 1. TP 2/4/6R
    dlt = base.assign(r_net=base["r_net246"] - base["r_net"])
    mean, se, *_ = cluster_stats(dlt["r_net"].to_numpy(), cluster_key(dlt))
    t = mean / se
    d_is, d_oos = dlt.loc[is20, "r_net"].mean(), dlt.loc[~is20, "r_net"].mean()
    tr246 = tr.assign(r_net=tr["r_net246"], exit_t=tr["exit_t246"], r=tr["r246"], kind=tr["kind246"], j=tr["j246"])
    b246 = book(tr246, "all")
    p1 = perf(daily(b246, days))
    ok = t >= T_NEED and d_is > 0 and d_oos > 0 and p1["sharpe"] > p0["sharpe"]
    verdicts["TP246"] = "pass" if ok else "fail"
    rows.append({"cfg": "TP246", "trades": len(b246), "exp_r": b246["r_net"].mean(), "diff": mean, "t": t,
                 "diff_is": d_is, "diff_oos": d_oos, "win": (b246["r_net"] > 0).mean(), **p1})
    print("TP 每年（逐筆差）", dlt.groupby(dlt["exit_t"].dt.year)["r_net"].mean().round(3).to_dict())
    res = evaluate(b246, baseline=base, cfg=gcfg, rcol="r_net")
    gates.append({"cfg": "TP246", "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})

    # 2/3. 過濾
    fl = filter_flags(base)
    fl_tr = filter_flags(tr)
    dm = pd.date_range(M_START, days[-1], freq="D", tz="UTC")
    p0m = perf(daily(base, dm))
    print("基準 2022 起", {k: round(v, 3) for k, v in p0m.items()})
    fam = {"OI_S6": "OI", "OI_S12": "OI", "OI_L12": "OI", "LS_R50": "LS", "LS_R70": "LS", "LS_T50": "LS"}
    books = {}
    for tag, (blk, hd) in fl.items():
        sub = base[hd.to_numpy()]
        f = blk[hd].to_numpy()
        is_ = (sub["time"] < SPLIT).to_numpy()
        dif, tt = diff(sub, f)
        di, _ = diff(sub[is_], f[is_])
        do, _ = diff(sub[~is_], f[~is_])
        keep = ~fl_tr[tag][0]
        fb = book(tr.assign(_m=keep.to_numpy()), "_m")
        books[tag] = fb
        pf = perf(daily(fb, dm))
        ok = dif < 0 and abs(tt) >= T_NEED and di < 0 and do < 0 and pf["sharpe"] > p0m["sharpe"]
        verdicts[tag] = "pass" if ok else "fail"
        rows.append({"cfg": tag, "with_data": len(sub), "blocked_share": f.mean(), "r_blocked": sub.loc[f, "r_net"].mean(),
                     "r_kept": sub.loc[~f, "r_net"].mean(), "diff": dif, "t": tt, "diff_is": di, "diff_oos": do,
                     "trades": len(fb[fb["time"] >= M_START]), "exp_r": fb.loc[fb["time"] >= M_START, "r_net"].mean(),
                     "sharpe_base22": p0m["sharpe"], **pf})
    for tag, fb in books.items():
        nb = [books[o] for o in books if o != tag and fam[o] == fam[tag]]
        res = evaluate(fb, baseline=base, cfg=gcfg, rcol="r_net", neighbors=nb)
        gates.append({"cfg": tag, "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})

    # 4. 波動倉位
    for tag, col in (("VOL_BTC", "w_btc"), ("VOL_COIN", "w_coin")):
        w = base[col].fillna(1.0).to_numpy()
        d1 = daily(base, days, w)
        p1 = perf(d1)
        isd = days < SPLIT
        s_is0, s_is1 = sharpe(d0[isd]), sharpe(d1[isd])
        s_o0, s_o1 = sharpe(d0[~isd]), sharpe(d1[~isd])
        z = boot_z(d0, d1)
        ok = s_is1 > s_is0 and s_o1 > s_o0 and p1["dd_pct"] > p0["dd_pct"] and z >= T_NEED
        verdicts[tag] = "pass" if ok else "fail"
        hi = w < 1
        rows.append({"cfg": tag, "trades": len(base), "mean_w": w.mean(), "reduced_share": hi.mean(),
                     "r_reduced": base.loc[hi, "r_net"].mean(), "r_full": base.loc[~hi, "r_net"].mean(),
                     "sharpe_is": s_is1, "sharpe_is_base": s_is0, "sharpe_oos": s_o1, "sharpe_oos_base": s_o0, "t": z,
                     "exp_r": (base["r_net"] * w).mean(), **p1})
        res = evaluate(base.assign(r_net=base["r_net"] * w), baseline=None, cfg=gcfg, rcol="r_net")
        gates.append({"cfg": tag, "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})

    s, g = pd.DataFrame(rows), pd.DataFrame(gates)
    s.to_csv(OUT / "vx_summary.csv", index=False)
    g.to_csv(OUT / "vx_gate.csv", index=False)
    with pd.option_context("display.width", 400, "display.max_columns", 40):
        print(s.round(3).to_string())
        print(g.to_string())
    print("verdicts", verdicts, f"trials {n_before}+{N_NEW} → required t {required_t(n_before + N_NEW):.2f}")
    return s, verdicts


HYP = {"TP246": "維加斯止盈改 2/4/6R（現行實盤規則上）", "OI_S6": "維加斯空單只在近 6 根 OI 升、價跌時做",
       "OI_S12": "維加斯空單只在近 12 根 OI 升、價跌時做", "OI_L12": "維加斯多單只在近 12 根 OI 升、價漲時做",
       "LS_R50": "全體多空比高於 30 天中位數才做空、低於才做多", "LS_R70": "全體多空比 >=P70 才做空、<=P30 才做多",
       "LS_T50": "跟大戶持倉比：低於 30 天中位數才做空、高於才做多", "VOL_BTC": "依 BTC 30 日波動縮小倉位",
       "VOL_COIN": "依該幣 30 日波動縮小倉位"}


def log(s: pd.DataFrame, verdicts: dict) -> None:
    from research.experiments import log_experiment
    for k, v in verdicts.items():
        r = s[s["cfg"] == k].iloc[0]
        log_experiment(family="vegas_extras", hypothesis=HYP[k], params={"cfg": k}, data_source="binance",
                       period="2022-2026" if k[:2] in ("OI", "LS") else "2020-2026", trades=int(r["trades"]),
                       exp_r=round(float(r["exp_r"]), 3), t_stat=round(float(r["t"]), 2),
                       sharpe=round(float(r["sharpe"]), 2), verdict=v, report=REPORT,
                       notes="configs=1" + ("; prereg literal pass but confounded by long/short mix: side-adjusted t -2.38 < 2.77, "
                                            "within-side t long/short ~-1/-2; not recommended live" if k in ("LS_R50", "LS_R70") else ""))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    OUT.mkdir(exist_ok=True)
    if cmd == "metrics":
        metrics_all()
    elif cmd == "run":
        tr = run()
        tr.to_csv(OUT / "vx_trades.csv.gz", index=False)
    elif cmd == "report":
        s, v = report()
        if "--log" in sys.argv:
            log(s, v)


if __name__ == "__main__":
    main()
