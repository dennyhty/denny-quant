"""維加斯空單＋資金費率分級（H1）、維加斯＋相對 BTC 強弱（H2）。2026-12-01，只做研究。

事先登記：reports/signals/prereg_funding_rs_20261201.md（跑數字之前寫好、先 commit）。
交易明細沿用 research.vegas_divergence 的時點帳（同幣池、同出場、同成本），這裡只在進場時間加上兩種條件：

  fund_last / fund_24h / fund_72h   進場前已結算的資金費率（換算成每 8 小時），最近一次／近 24 小時平均／近 72 小時平均
  rs_7 / rs_14 / rs_30              幣近 N 天漲跌幅 − BTC 同期漲跌幅（訊號 K 棒收盤價 vs N 天前同一時間的收盤價）

python -m research.vegas_divergence run      # → output/vd_trades.csv.gz（基準交易）
python -m research.funding_rs_filter run     # → output/frs_trades.csv.gz（加上條件）
python -m research.funding_rs_filter report [--log]
報告：reports/signals/report_funding_rs_20261201.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from grid_trading.costs import FUNDING_CACHE_DIR, _load_funding
from grid_trading.pit_universe import fetch_symbol
from research.experiments import log_experiment, required_t, trials
from research.pit_backtest import KLINE, book
from research.validation_gate import GateConfig, cluster_t_values, evaluate
from research.vegas_divergence_report import daily, diff, perf

OUT = Path("output")
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
T_NEED = 2.64  # 6 組 Bonferroni（雙尾 5%）
HIGH, LOW = 0.0001, 0.0
FUND = {"F1": "fund_last", "F2": "fund_24h", "F3": "fund_72h"}
RS = {"R7": 7, "R14": 14, "R30": 30}
N_NEW = 6
REPORT = "signals/report_funding_rs_20261201.md"


# ---------------------------------------------------------------- 條件

def _secs(t: pd.Series) -> np.ndarray:
    """UTC 時間 → 秒（不管 pandas 存成 ns 還是 us）。"""
    return ((pd.to_datetime(t, utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy("int64")


def funding_features(sym: str, t: pd.Series) -> pd.DataFrame:
    """每個進場時間 t：進場前已結算（time <= t）的資金費率，換算每 8 小時。資料缺口超過 24 小時記 NaN。"""
    path = FUNDING_CACHE_DIR / f"{sym}.csv.gz"
    n = len(t)
    empty = pd.DataFrame({"fund_last": np.full(n, np.nan), "fund_24h": np.full(n, np.nan), "fund_72h": np.full(n, np.nan)})
    if not path.exists():
        return empty
    f = _load_funding(path).sort_values("time").reset_index(drop=True)
    if len(f) < 2:
        return empty
    ft = _secs(f["time"])
    gap_h = np.diff(ft, prepend=ft[0] - 8 * 3600) / 3600
    gap_h = np.clip(np.round(gap_h), 1, 8)  # 結算間隔（1/2/4/8 小時）；資料缺口當 8 小時
    r8 = f["rate"].to_numpy() * 8 / gap_h
    cs = np.concatenate([[0.0], np.cumsum(r8)])
    tt = _secs(t)
    hi = np.searchsorted(ft, tt, side="right")  # ft[:hi] <= t
    out = {}
    last_t = np.where(hi > 0, ft[np.maximum(hi - 1, 0)], -10 ** 12)
    stale = (tt - last_t) > 24 * 3600
    out["fund_last"] = np.where((hi > 0) & ~stale, r8[np.maximum(hi - 1, 0)], np.nan)
    for name, hrs in (("fund_24h", 24), ("fund_72h", 72)):
        lo = np.searchsorted(ft, tt - hrs * 3600, side="right")  # (t-hrs, t]
        cnt = hi - lo
        out[name] = np.where((cnt > 0) & ~stale, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan)
    return pd.DataFrame(out)


def _closes(sym: str, interval: str) -> pd.Series:
    """收盤時間 → 收盤價。"""
    df = fetch_symbol(sym, KLINE[interval])
    step = pd.Timedelta(hours=4 if interval == "4H" else 2)
    t = pd.to_datetime(df["time"], unit="ms", utc=True) if not pd.api.types.is_datetime64_any_dtype(df["time"]) \
        else pd.to_datetime(df["time"], utc=True)
    return pd.Series(df["close"].to_numpy(float), index=t + step).sort_index()


def _price_at(cl: pd.Series, when: pd.Series) -> np.ndarray:
    """when 當下（含）最後一根已收盤的收盤價；比 when 早超過 1 天記 NaN。"""
    idx = _secs(pd.Series(cl.index))
    w = _secs(when)
    k = np.searchsorted(idx, w, side="right") - 1
    ok = (k >= 0)
    k = np.maximum(k, 0)
    ok &= (w - idx[k]) <= 86_400
    return np.where(ok, cl.to_numpy()[k], np.nan)


def rs_features(tr: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=tr.index, columns=[f"rs_{n}" for n in RS.values()], dtype=float)
    btc = {iv: _closes("BTCUSDT", iv) for iv in ("4H", "2H")}
    for (sym, iv), g in tr.groupby(["symbol", "interval"]):
        cl = _closes(sym, iv)
        p0 = _price_at(cl, g["time"])
        b0 = _price_at(btc[iv], g["time"])
        for n in RS.values():
            back = g["time"] - pd.Timedelta(days=n)
            p1, b1 = _price_at(cl, back), _price_at(btc[iv], back)
            out.loc[g.index, f"rs_{n}"] = (p0 / p1 - 1) - (b0 / b1 - 1)
    return out


def run() -> pd.DataFrame:
    tr = pd.read_csv(OUT / "vd_trades.csv.gz", parse_dates=["time", "exit_t"])
    keep = [c for c in tr.columns if not any(c.startswith(p) for p in
            ("rsi_", "macd_", "any_div", "bb_", "no_opp"))]
    tr = tr[keep].copy()
    parts = []
    for sym, g in tr.groupby("symbol"):
        f = funding_features(sym, g["time"])
        f.index = g.index
        parts.append(f)
    tr = tr.join(pd.concat(parts))
    tr = tr.join(rs_features(tr))
    return tr


# ---------------------------------------------------------------- 旗標

def flags(tr: pd.DataFrame) -> dict[str, pd.Series]:
    """每組設定：留下來的單（True＝做）。H1 只動空單；H2 多空都動，BTC 自己照做。"""
    short = tr["side"] < 0
    is_btc = tr["symbol"] == "BTCUSDT"
    out = {}
    for k, c in FUND.items():
        out[k] = ~short | (tr[c] > HIGH)
    for k, n in RS.items():
        rs = tr[f"rs_{n}"]
        out[k] = is_btc | ((tr["side"] > 0) & (rs > 0)) | (short & (rs < 0))
    return out


def tier(x: pd.Series) -> pd.Series:
    return pd.Series(np.select([x.isna(), x < LOW, x <= HIGH], ["缺", "低", "中"], "高"), index=x.index)


# ---------------------------------------------------------------- 報告

def report():
    tr = pd.read_csv(OUT / "frs_trades.csv.gz", parse_dates=["time", "exit_t"])
    tr["all"] = True
    base = book(tr, "all")
    days = pd.date_range(base["time"].min().floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    d0 = daily(base, days)
    p0 = perf(d0)
    ts0 = cluster_t_values(base, "r_net")
    print(f"基準：{len(base)} 筆，{base['r_net'].mean():+.3f}R，勝率 {(base['r_net'] > 0).mean():.1%}，"
          f"IS {base.loc[base['time'] < SPLIT, 'r_net'].mean():+.3f} OOS {base.loc[base['time'] >= SPLIT, 'r_net'].mean():+.3f}，"
          f"t_min {min(ts0.values()):.2f}，{p0}")
    print("基準多空：", base.groupby("side")["r_net"].agg(["size", "mean"]).round(3).to_dict())

    # 分級表（參考，不算新試驗）
    sh = base[base["side"] < 0]
    tiers = []
    for k, c in FUND.items():
        g = sh.groupby(tier(sh[c]))
        for name, x in g:
            tiers.append({"cfg": k, "tier": name, "trades": len(x), "exp_r": x["r_net"].mean(), "win": (x["r_net"] > 0).mean(),
                          "is_r": x.loc[x["time"] < SPLIT, "r_net"].mean(), "oos_r": x.loc[x["time"] >= SPLIT, "r_net"].mean()})
    lg = base[base["side"] > 0]
    for k, c in FUND.items():  # 多單也附上（只當參考）
        for name, x in lg.groupby(tier(lg[c])):
            tiers.append({"cfg": f"{k}多單", "tier": name, "trades": len(x), "exp_r": x["r_net"].mean(),
                          "win": (x["r_net"] > 0).mean(), "is_r": x.loc[x["time"] < SPLIT, "r_net"].mean(),
                          "oos_r": x.loc[x["time"] >= SPLIT, "r_net"].mean()})
    for k, n in RS.items():
        for side, x in base[base["symbol"] != "BTCUSDT"].groupby("side"):
            for name, y in x.groupby(np.where(x[f"rs_{n}"].isna(), "缺", np.where(x[f"rs_{n}"] > 0, "領先", "落後"))):
                tiers.append({"cfg": f"{k}{'多' if side > 0 else '空'}單", "tier": name, "trades": len(y),
                              "exp_r": y["r_net"].mean(), "win": (y["r_net"] > 0).mean(),
                              "is_r": y.loc[y["time"] < SPLIT, "r_net"].mean(), "oos_r": y.loc[y["time"] >= SPLIT, "r_net"].mean()})
    tiers = pd.DataFrame(tiers)

    fl_all = flags(tr)
    fl_base = flags(base)
    n_before = trials(count_configs=True)
    cfg_gate = GateConfig(n_trials=n_before + N_NEW)
    rows, yrows, gates, verdicts = [], [], [], {}
    for y, g in base.groupby(base["exit_t"].dt.year):
        yrows.append({"cfg": "base", "year": y, "trades": len(g), "exp_r": g["r_net"].mean()})
    is_ = (base["time"] < SPLIT).to_numpy()
    for k in list(FUND) + list(RS):
        # 比較的母體：H1 只比空單；H2 比非 BTC 的全部單
        if k in FUND:
            pop = (base["side"] < 0).to_numpy()
        else:
            pop = (base["symbol"] != "BTCUSDT").to_numpy()
        flag = fl_base[k].to_numpy()
        sub = base[pop]
        f_, i_ = flag[pop], is_[pop]
        dif, t = diff(sub, f_)
        dif_is, t_is = diff(sub[i_], f_[i_])
        dif_oos, t_oos = diff(sub[~i_], f_[~i_])
        by_iv = {}
        for iv in ("4H", "2H"):
            m = (sub["interval"] == iv).to_numpy()
            by_iv[f"diff_{iv}"], by_iv[f"t_{iv}"] = diff(sub[m], f_[m])
        fb = book(tr.assign(_m=fl_all[k].to_numpy()), "_m")
        dfb = daily(fb, days)
        pf = perf(dfb)
        tsf = cluster_t_values(fb, "r_net")
        rows.append({"cfg": k, "pop": int(pop.sum()), "flag_share": f_.mean(), "r_flag": sub.loc[f_, "r_net"].mean(),
                     "r_noflag": sub.loc[~f_, "r_net"].mean(), "diff": dif, "t_diff": t, "diff_is": dif_is, "t_is": t_is,
                     "diff_oos": dif_oos, "t_oos": t_oos, **by_iv, "trades": len(fb), "exp_r": fb["r_net"].mean(),
                     "win": (fb["r_net"] > 0).mean(), "t_min": min(tsf.values()),
                     "is_r": fb.loc[fb["time"] < SPLIT, "r_net"].mean(), "oos_r": fb.loc[fb["time"] >= SPLIT, "r_net"].mean(),
                     "corr_base": dfb.corr(d0), **pf})
        ok = (t >= T_NEED) and dif_is > 0 and dif_oos > 0 and pf["sharpe"] > p0["sharpe"]
        verdicts[k] = "pass" if ok else "fail"
        for y, g in fb.groupby(fb["exit_t"].dt.year):
            yrows.append({"cfg": k, "year": y, "trades": len(g), "exp_r": g["r_net"].mean()})
        fam = FUND if k in FUND else RS
        nb = [book(tr.assign(_m=fl_all[x].to_numpy()), "_m") for x in fam if x != k]
        res = evaluate(fb, baseline=base, cfg=cfg_gate, rcol="r_net", neighbors=nb)
        gates.append({"cfg": k, "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})
    s = pd.DataFrame(rows)
    y = pd.DataFrame(yrows).pivot(index="cfg", columns="year", values="exp_r")
    g = pd.DataFrame(gates)
    s.to_csv(OUT / "frs_summary.csv", index=False)
    y.to_csv(OUT / "frs_yearly.csv")
    g.to_csv(OUT / "frs_gate.csv", index=False)
    tiers.to_csv(OUT / "frs_tiers.csv", index=False)
    with pd.option_context("display.width", 320, "display.max_columns", 40, "display.max_rows", 200):
        print(tiers.round(3).to_string())
        print(s.round(3).to_string())
        print(y.round(3).to_string())
        print(g.to_string())
    print("verdicts", verdicts, "p0", {k: round(v, 3) for k, v in p0.items()})
    print(f"ledger trials before {n_before}, +{N_NEW} → {n_before + N_NEW}, required t {required_t(n_before + N_NEW):.2f}")
    return s, verdicts


def log(s: pd.DataFrame, verdicts: dict) -> None:
    for k, v in verdicts.items():
        r = s[s["cfg"] == k].iloc[0]
        hyp = (f"維加斯空單只做資金費率高級（{FUND[k]} > 0.01%/8h）" if k in FUND
               else f"維加斯相對 BTC 強弱過濾（{RS[k]} 天：多單領先、空單落後）")
        log_experiment(family="vegas_funding_rs", hypothesis=hyp, params={"cfg": k}, data_source="binance",
                       period="2020-2026", trades=int(r["trades"]), exp_r=round(float(r["exp_r"]), 3),
                       t_stat=round(float(r["t_diff"]), 2), sharpe=round(float(r["sharpe"]), 2), verdict=v,
                       report=REPORT, notes="configs=1; t_stat = flagged minus unflagged R (day-side clusters)")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    OUT.mkdir(exist_ok=True)
    if cmd == "run":
        tr = run()
        tr.to_csv(OUT / "frs_trades.csv.gz", index=False)
        print(tr[["fund_last", "fund_24h", "fund_72h", "rs_7", "rs_14", "rs_30"]].describe().round(5).to_string())
    elif cmd == "report":
        s, verdicts = report()
        if "--log" in sys.argv:
            log(s, verdicts)


if __name__ == "__main__":
    main()
