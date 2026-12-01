"""全市場負資金費率比例（監測整體反彈）：拿來擋維加斯空單（S30/S50）或當做多訊號（L30/L50）。2026-12-01，只做研究。

事先登記：reports/signals/prereg_funding_breadth_20261201.md（跑數字之前 commit）。

python -m research.vegas_divergence run        # 基準交易 output/vd_trades.csv.gz
python -m research.funding_rs_filter run       # 加上單幣資金費率 → output/frs_trades.csv.gz
python -m research.funding_breadth run         # 每 8 小時的 B(t)、做多事件交易 → output/fb_*.csv.gz
python -m research.funding_breadth report [--log]
報告：reports/signals/report_funding_breadth_20261201.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from grid_trading.costs import FUNDING_CACHE_DIR, _load_funding, apply_costs
from grid_trading.pit_universe import fetch_symbol
from research.experiments import log_experiment, required_t, trials
from research.pit_backtest import book
from research.stop_research import cluster_key
from research.universe_buckets import base_coin, cmc_ranks
from research.validation_gate import GateConfig, cluster_t_values, evaluate
from research.vegas_divergence_report import daily, diff, perf

OUT = Path("output")
START = pd.Timestamp("2020-01-01", tz="UTC")
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
T_NEED = 2.50
N_NEW = 4
TH = {"30": 0.30, "50": 0.50}
HOLD = pd.Timedelta(days=3)
ADV_FLOOR = 30e6
FEE = 0.0005
REPORT = "signals/report_funding_breadth_20261201.md"


def _secs(t) -> np.ndarray:
    return ((pd.to_datetime(pd.Series(t), utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy("int64")


def pool_symbols() -> dict[str, set[str]]:
    """月份 → 該月 CMC 前 100 的幣安永續代號（資金費率快取裡有的）。"""
    rk = cmc_ranks()
    top = rk[rk["rank"] <= 100]
    by_m = top.groupby("month")["symbol"].apply(set).to_dict()
    syms = [p.name[:-7] for p in FUNDING_CACHE_DIR.glob("*USDT.csv.gz")]
    out = {}
    for m, coins in by_m.items():
        out[m] = {s for s in syms if any(c in coins for c in base_coin(s))}
    return out


def breadth() -> pd.DataFrame:
    """每次 8 小時結算 t：B = 幣池內最近一次結算費率 < 0 的比例（(t-8h, t] 內有結算的幣），n = 幣數。"""
    pools = pool_symbols()
    allsyms = sorted(set().union(*pools.values()))
    grid = pd.date_range(START, pd.Timestamp("2026-12-01", tz="UTC"), freq="8h")
    g = _secs(grid)
    neg = pd.DataFrame(np.nan, index=grid, columns=allsyms)
    for s in allsyms:
        f = _load_funding(FUNDING_CACHE_DIR / f"{s}.csv.gz").sort_values("time")
        if f.empty:
            continue
        ft = _secs(f["time"])
        k = np.searchsorted(ft, g + 60, side="right") - 1  # 結算時間戳常常多幾毫秒：容許 60 秒
        ok = (k >= 0) & ((g + 60 - ft[np.maximum(k, 0)]) <= 8 * 3600)
        neg[s] = np.where(ok, (f["rate"].to_numpy()[np.maximum(k, 0)] < 0).astype(float), np.nan)
    months = grid.strftime("%Y-%m")
    b, n = [], []
    for i, m in enumerate(months):
        cols = [c for c in pools.get(m, ()) if c in neg.columns]
        row = neg.iloc[i][cols].dropna()
        n.append(len(row))
        b.append(row.mean() if len(row) >= 20 else np.nan)
    return pd.DataFrame({"t": grid, "B": b, "n": n})


def attach_b(tr: pd.DataFrame, br: pd.DataFrame) -> pd.Series:
    """進場時間以前最近一次的 B。"""
    bt = _secs(br["t"])
    k = np.searchsorted(bt, _secs(tr["time"]), side="right") - 1
    return pd.Series(np.where(k >= 0, br["B"].to_numpy()[np.maximum(k, 0)], np.nan), index=tr.index)


# ---------------------------------------------------------------- 做多事件

def events(br: pd.DataFrame, th: float) -> pd.Series:
    b = br["B"]
    up = (b >= th) & (b.shift(1) < th)
    return br.loc[up.fillna(False), "t"].reset_index(drop=True)


_K: dict[str, pd.DataFrame] = {}


def _k4(sym: str) -> pd.DataFrame | None:
    if sym not in _K:
        try:
            df = fetch_symbol(sym, "4h")
        except Exception:
            df = None
        if df is not None and len(df):
            df = df.copy()
            df["t"] = pd.to_datetime(df["time"], unit="ms", utc=True) if not pd.api.types.is_datetime64_any_dtype(df["time"]) \
                else pd.to_datetime(df["time"], utc=True)
            df = df.set_index("t").sort_index()
            d = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
            tr_ = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                             (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
            d["atr"] = tr_.rolling(14).mean()
            df.attrs["daily"] = d
            df["adv"] = (df["volume"] * df["close"]).rolling(180, min_periods=6).sum() / 30
        _K[sym] = df
    return _K[sym]


def long_trades(ev: pd.Series, pools: dict[str, set[str]], tag: str) -> pd.DataFrame:
    rows = []
    for k, t in enumerate(ev):
        for sym in sorted(pools.get(t.strftime("%Y-%m"), ())):
            df = _k4(sym)
            if df is None:
                continue
            bar = df.index.searchsorted(t - pd.Timedelta(hours=4))  # 收盤時間 = t 的那根
            if bar >= len(df) or df.index[bar] != t - pd.Timedelta(hours=4):
                continue
            entry, adv = float(df["close"].iloc[bar]), float(df["adv"].iloc[bar])
            if not np.isfinite(adv) or adv < ADV_FLOOR:
                continue
            d = df.attrs["daily"]
            dk = d.index.searchsorted(t.floor("D")) - 1  # t 以前已收盤的日線
            if dk < 14 or not np.isfinite(d["atr"].iloc[dk]):
                continue
            stop = entry - 1.5 * float(d["atr"].iloc[dk])
            if stop <= 0:
                continue
            fut = df.iloc[bar + 1:]
            fut = fut[fut.index + pd.Timedelta(hours=4) <= t + HOLD]
            if len(fut) < int(HOLD / pd.Timedelta(hours=4)):
                continue
            hit = np.flatnonzero(fut["low"].to_numpy() <= stop)
            if len(hit):
                px, ex_t, kind = stop, fut.index[hit[0]] + pd.Timedelta(hours=4), "stop"
            else:
                px, ex_t, kind = float(fut["close"].iloc[-1]), fut.index[-1] + pd.Timedelta(hours=4), "time"
            risk = entry - stop
            r = (px - entry) / risk - FEE * (entry + px) / risk
            rows.append({"cfg": tag, "event": k, "symbol": sym, "coin": base_coin(sym)[-1], "interval": "8h", "side": 1,
                         "time": t, "exit_t": ex_t, "r": r, "kind": kind, "risk_pct": risk / entry, "adv_usdt": adv})
    return pd.DataFrame(rows)


def run() -> None:
    br = breadth()
    br.to_csv(OUT / "fb_breadth.csv.gz", index=False)
    print(br["B"].describe().round(3).to_string())
    pools = pool_symbols()
    rng = np.random.default_rng(20261201)
    parts = []
    for k, th in TH.items():
        ev = events(br, th)
        parts.append(long_trades(ev, pools, f"L{k}"))
        ok = br.dropna(subset=["B"])["t"]
        ok = ok[ok < pd.Timestamp("2026-11-27", tz="UTC")]
        rnd = pd.Series(np.sort(rng.choice(ok.to_numpy(), size=len(ev), replace=False)))
        parts.append(long_trades(pd.to_datetime(rnd, utc=True), pools, f"L{k}_random"))
        print(f"L{k}: {len(ev)} 次事件")
    lt = pd.concat(parts, ignore_index=True)
    lt = apply_costs(lt)
    lt.to_csv(OUT / "fb_longs.csv.gz", index=False)
    print(lt.groupby("cfg")["r_net"].agg(["size", "mean"]).round(3))


# ---------------------------------------------------------------- 報告

def report():
    br = pd.read_csv(OUT / "fb_breadth.csv.gz", parse_dates=["t"])
    tr = pd.read_csv(OUT / "frs_trades.csv.gz", parse_dates=["time", "exit_t"])
    tr = tr[~((tr["side"] < 0) & (tr["fund_last"] < 0))].reset_index(drop=True)  # 新實盤規則（PR #90）
    tr["B"] = attach_b(tr, br)
    tr["all"] = True
    base = book(tr, "all")
    days = pd.date_range(base["time"].min().floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    d0 = daily(base, days)
    p0 = perf(d0)
    n_before = trials(count_configs=True)
    cfg_gate = GateConfig(n_trials=n_before + N_NEW)
    print(f"新實盤基準：{len(base)} 筆 {base['r_net'].mean():+.3f}R，空單 {base.loc[base.side < 0, 'r_net'].mean():+.3f}R，"
          f"多單 {base.loc[base.side > 0, 'r_net'].mean():+.3f}R，{ {k: round(v, 3) for k, v in p0.items()} }")
    print("B 分布：", br["B"].describe().round(3).to_dict())
    # B 分組（參考）
    sh = base[base["side"] < 0]
    lg = base[base["side"] > 0]
    bins = [-0.01, 0.1, 0.2, 0.3, 0.5, 1.01]
    for name, x in (("空單", sh), ("多單", lg)):
        g = x.groupby(pd.cut(x["B"], bins))["r_net"].agg(["size", "mean"])
        print(name, g.round(3).to_dict("index"))
    rows, verdicts, gates = [], {}, []
    is_ = (sh["time"] < SPLIT).to_numpy()
    for k, th in TH.items():
        tag = f"S{k}"
        f = (sh["B"] >= th).to_numpy()
        dif, t = diff(sh, f)
        dif_is, _ = diff(sh[is_], f[is_])
        dif_oos, _ = diff(sh[~is_], f[~is_])
        keep = ~((tr["side"] < 0) & (tr["B"] >= th))
        fb = book(tr.assign(_m=keep.to_numpy()), "_m")
        pf = perf(daily(fb, days))
        ok = (t <= -T_NEED) and dif_is < 0 and dif_oos < 0 and pf["sharpe"] > p0["sharpe"]
        verdicts[tag] = "pass" if ok else "fail"
        rows.append({"cfg": tag, "blocked_share": f.mean(), "blocked_n": int(f.sum()), "r_blocked": sh.loc[f, "r_net"].mean(),
                     "r_kept": sh.loc[~f, "r_net"].mean(), "diff": dif, "t": t, "diff_is": dif_is, "diff_oos": dif_oos,
                     "trades": len(fb), "exp_r": fb["r_net"].mean(), **pf})
        other = [book(tr.assign(_m=(~((tr["side"] < 0) & (tr["B"] >= x))).to_numpy()), "_m") for x in TH.values() if x != th]
        res = evaluate(fb, baseline=base, cfg=cfg_gate, rcol="r_net", neighbors=other)
        gates.append({"cfg": tag, "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})
    lt = pd.read_csv(OUT / "fb_longs.csv.gz", parse_dates=["time", "exit_t"])
    for k in TH:
        tag = f"L{k}"
        x, rnd = lt[lt["cfg"] == tag], lt[lt["cfg"] == f"{tag}_random"]
        ts = cluster_t_values(x, "r_net") if len(x) > 30 else {"x": np.nan}
        m_is, m_oos = x.loc[x["time"] < SPLIT, "r_net"].mean(), x.loc[x["time"] >= SPLIT, "r_net"].mean()
        tmin = min(ts.values())
        ok = x["r_net"].mean() > 0 and tmin >= T_NEED and m_is > 0 and m_oos > 0 and x["r_net"].mean() > rnd["r_net"].mean()
        verdicts[tag] = "pass" if ok else "fail"
        pf = perf(daily(x, days)) if len(x) else {}
        rows.append({"cfg": tag, "events": x["event"].nunique(), "trades": len(x), "exp_r": x["r_net"].mean(),
                     "win": (x["r_net"] > 0).mean(), "t": tmin, "is_r": m_is, "oos_r": m_oos,
                     "random_r": rnd["r_net"].mean(), "random_n": len(rnd), "stop_share": (x["kind"] == "stop").mean(),
                     "corr_base": daily(x, days).corr(d0), **pf})
        nb = [lt[lt["cfg"] == f"L{o}"] for o in TH if o != k]
        res = evaluate(x, baseline=base, random_baseline=rnd, cfg=cfg_gate, rcol="r_net", neighbors=nb)
        gates.append({"cfg": tag, "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})
        print(tag, "每年", x.groupby(x["exit_t"].dt.year)["r_net"].agg(["size", "mean"]).round(3).to_dict("index"))
    s, g = pd.DataFrame(rows), pd.DataFrame(gates)
    s.to_csv(OUT / "fb_summary.csv", index=False)
    g.to_csv(OUT / "fb_gate.csv", index=False)
    with pd.option_context("display.width", 320, "display.max_columns", 40):
        print(s.round(3).to_string())
        print(g.to_string())
    print("verdicts", verdicts, f"trials {n_before}+{N_NEW} → required t {required_t(n_before + N_NEW):.2f}")
    return s, verdicts


def log(s: pd.DataFrame, verdicts: dict) -> None:
    for k, v in verdicts.items():
        r = s[s["cfg"] == k].iloc[0]
        th = k[1:]
        hyp = (f"全市場負費率比例 ≥ {th}% 時不做維加斯空單" if k.startswith("S")
               else f"全市場負費率比例升破 {th}% 時做多幣池 3 天")
        log_experiment(family="funding_breadth", hypothesis=hyp, params={"cfg": k}, data_source="binance",
                       period="2020-2026", trades=int(r["trades"]), exp_r=round(float(r["exp_r"]), 3),
                       t_stat=round(float(r["t"]), 2), sharpe=round(float(r["sharpe"]), 2) if pd.notna(r.get("sharpe")) else "",
                       verdict=v, report=REPORT, notes="configs=1")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    OUT.mkdir(exist_ok=True)
    if cmd == "run":
        run()
    elif cmd == "report":
        s, v = report()
        if "--log" in sys.argv:
            log(s, v)


if __name__ == "__main__":
    main()
