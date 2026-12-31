"""第二輪 M3：模型只做「很有把握」的單（打平勝率 +10 點），只做研究。
規格：reports/signals/prereg_shortterm_1r_m3_20261230.md（延續 research/shortterm_1r*.py）。

python -m research.shortterm_1r_data b_side   # 樣本 B 缺的資料
python -m research.shortterm_1r_data dec      # 樣本 C（2026-12）的資料
python -m research.shortterm_1r_m3            # 輸出 reports/signals/st1rm3_*_20261230.csv 與 output/st1r/m3_*

樣本 A = 前 30 名；B = 31～100 名（模型只用前 30 名訓練、沒有掛單深度特徵、滑價每邊 5bp）；C = 2026-12-01～28 前 30 名。
B 的同時刻全池特徵以「前 30 名」為參考：上漲比例直接用前 30 名的；漲跌排名是把這個幣放進前 30 名的分布裡排
（和訓練時一樣「含自己」的百分位），所以意思和訓練時相同。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research import shortterm_1r as m
from research import shortterm_1r_ml as ml
from research.crypto_st import tday, within
from research.crypto_st_data import STEP

MARGIN, NEIGHBORS, FAMILY = 10, (8, 12), 26
SLIP_B = 5e-4
LOW, DEC = "crypto_st_31_100", "crypto_st_202612"
SUB = {"A": "crypto_st", "B": LOW, "C": DEC}
C_START, C_END = m.ms("2026-12-01"), m.ms("2026-12-29")
DEPTH = ["imb1", "imb5"]
B_FEATURES = [x for x in ml.FEATURES if x not in DEPTH]
GROUPS = {"premium": ["prem", "prem_dev"], "funding": ["fund_last", "fund_3d"],
          "positioning": ["oi1", "oi4", "oi24", "acct", "acct_d24", "top", "top_d24"],
          "taker_imbalance": ["tk1", "tk4", "tk24", "stk4", "stk24"],
          "btc_and_pool": [x for x in ml.FEATURES if x.startswith(("btc", "x", "rank", "up"))]}
SEEDS = (2, 3, 4, 5, 6)
FROZEN = (m.ms("2025-04-16"), m.ms("2025-05-20"))  # 掛單深度凍住的幾週
NO_FUND = (np.array([np.iinfo(np.int64).max]), np.array([0.0]))  # 完全沒有資金費率：fund_last = NaN、不扣費
EMPTY_DEPTH = pd.DataFrame(columns=["p-5", "p-1", "p1", "p5"], index=pd.Index([], dtype="int64"), dtype=float)


def slip_for(sample: str, sym: str) -> float:
    return SLIP_B if sample == "B" else m.slip_of("M1", sym)


# ---------------------------------------------------------------- 資料

def funding(sample: str, sym: str) -> tuple[np.ndarray, np.ndarray]:
    if sample != "C":
        try:
            return m.funding(sym)
        except FileNotFoundError:
            return NO_FUND
    parts = [d for d in (m.read_csv(m.ROOT / x / f"{sym}.csv.gz") for x in (f"{DEC}/funding", "binance_funding", "st1r_side/funding")) if d is not None]
    if not parts:
        return NO_FUND
    d = pd.concat(parts)
    d = d.assign(time=d["time"].astype("int64") // 60_000 * 60_000).drop_duplicates("time").sort_values("time")
    return d["time"].to_numpy(np.int64), d["rate"].to_numpy(float)


def hour_frame(sample: str, sym: str, kind: str) -> pd.DataFrame:
    base = m.hour_frame(sym, kind)
    if sample != "C":
        return base
    d = m.read_csv(m.ROOT / DEC / kind / f"{sym}.csv.gz")
    if d is None:
        return base
    d = d.set_index(d["time"].astype("int64"))[list(base.columns)].astype(float)
    d = pd.concat([base, d]) if len(base) else d
    return d[~d.index.duplicated()].sort_index()


def load_coin(sample: str, sym: str) -> dict:
    d = {"bars": m.load(sym, SUB[sample]), "fund": funding(sample, sym)}
    d |= {k: hour_frame(sample, sym, k) for k in ("metrics", "spot")}
    d["depth"] = EMPTY_DEPTH if sample == "B" else hour_frame(sample, sym, "depth")
    return d


def assert_outside_top30(rows: pd.DataFrame, top: dict[str, set]) -> None:
    """B 的每一列，幣在那個月不可在前 30 名。"""
    mo = m.month_of(rows["t"].to_numpy())
    bad = [(s, x) for s, x in zip(rows["symbol"], mo) if x in top.get(s, ())]
    assert not bad, f"B 有 {len(bad)} 列在前 30 名：{bad[:3]}"


# ---------------------------------------------------------------- 特徵

def cross_against(f: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """同時刻全池特徵改以 ref（前 30 名，已做過 add_cross）為參考。
    上漲比例 = ref 的；排名 = 自己放進 ref 分布的百分位（本來就在 ref 裡的列直接用 ref 的值）。"""
    f = f.reset_index(drop=True).copy()
    by_t = ref.groupby("t")
    up = by_t[["up1", "up24"]].first()
    own = ref.set_index(["t", "symbol"])[["rank1", "rank24"]]
    member = own.reindex(pd.MultiIndex.from_frame(f[["t", "symbol"]]))
    is_member = pd.MultiIndex.from_frame(f[["t", "symbol"]]).isin(own.index)
    t = f["t"].to_numpy()
    order = np.argsort(t, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(t[order])) + 1, len(t)]
    for name, col in (("1", "r1h"), ("24", "r24h")):
        f[f"up{name}"] = up[f"up{name}"].reindex(t).to_numpy(np.float32)
        x = f[col].to_numpy(np.float32)
        dist = {k: np.sort(v[np.isfinite(v)]) for k, v in ((k, g.to_numpy(np.float32)) for k, g in by_t[col])}
        rank = np.full(len(f), np.nan, np.float32)
        for a, z in zip(cuts[:-1], cuts[1:]):
            k = order[a:z]
            v = dist.get(t[k[0]])
            if v is None or not len(v):
                continue
            less, leq = np.searchsorted(v, x[k], "left"), np.searchsorted(v, x[k], "right")
            rank[k] = np.where(np.isfinite(x[k]), (less + (leq - less + 2) / 2) / (len(v) + 1), np.nan)
        f[f"rank{name}"] = np.where(is_member, member[f"rank{name}"].to_numpy(np.float32), rank).astype(np.float32)
    return f


def feature_frame_b(coins: dict, members: dict, btc_bars: list, ref: pd.DataFrame) -> pd.DataFrame:
    """B 的特徵：和 A 同一支 symbol_features（沒有深度），全池特徵以 ref 為參考。"""
    btc = ml.btc_returns(btc_bars)
    parts = [ml.symbol_features(s, d | {"depth": EMPTY_DEPTH}, btc, members) for s, d in coins.items()]
    f = pd.concat([p for p in parts if len(p)], ignore_index=True)
    return cross_against(f, ref)[["symbol", "seg", "i", "t", "atr_exact"] + ml.FEATURES]


def _job(arg):
    sample, sym, members = arg
    data = load_coin(sample, sym)
    end = C_END if sample == "C" else m.END
    f = ml.symbol_features(sym, data, ml.btc_returns(m.load("BTCUSDT", SUB["C" if sample == "C" else "A"])), members, end=end)
    if not len(f):
        return None
    slip = SLIP_B if sample == "B" else None
    return pd.concat([f, ml.symbol_labels(sym, data["bars"], f, data["fund"], models=("M1",), slip=slip, end=end)], axis=1)


def build(sample: str, members: dict, ex, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    syms = sorted(s for s in members if m.npz_path(s, SUB[sample]).exists())
    print(f"樣本 {sample}：幣池 {len(members)} 個，有資料 {len(syms)}，缺 {sorted(set(members) - set(syms))}", flush=True)
    parts = [x for x in ex.map(_job, [(sample, s, members) for s in syms]) if x is not None]
    f = pd.concat(parts, ignore_index=True)
    if sample == "B":  # 只測 2023 起（B 從不拿來訓練）
        f = cross_against(f[f["t"] >= m.START_MD], ref)
    else:
        f = ml.add_cross(f)
    return f.sort_values(["t", "symbol"], ignore_index=True)


# ---------------------------------------------------------------- 交易與統計

def be_of(f: pd.DataFrame, sample: str) -> np.ndarray:
    slip = SLIP_B if sample == "B" else np.where(f["symbol"].isin(m.MAJORS), 1e-4, 3e-4)
    return m.breakeven(m.stop_dist("M1", f["atr_exact"]), slip)


def book(f: pd.DataFrame, pred: dict, sample: str, coins: dict, margin: float = MARGIN, lag: int = 0) -> pd.DataFrame:
    side = ml.choose(pred[1], pred[-1], be_of(f, sample), margin)
    if lag:  # 同樣訊號晚 lag 根 5 分 K 進場
        n = {(s, k): len(b.t) for s, d in coins.items() for k, b in enumerate(d["bars"])}
        ok = f["i"].to_numpy() + lag < np.array([n[k] for k in zip(f["symbol"], f["seg"])])
        f, side = f.assign(i=f["i"] + np.where(ok, lag, 0)), np.where(ok, side, 0)
    tr = ml.trade(f, side, "M1", coins, slip=SLIP_B if sample == "B" else None, end=C_END if sample == "C" else m.END)
    return m.stamp(tr) if len(tr) else tr


def _ctl_job(arg):
    sample, sym, tr, seed = arg
    return m.controls("M1", tr, sym, funding(sample, sym), seed, sub=SUB[sample], slip=slip_for(sample, sym))


def controls(sample: str, tr: pd.DataFrame, ex) -> list[pd.DataFrame]:
    jobs = [(sample, s, g.reset_index(drop=True), [20261230, ord(sample), int.from_bytes(s.encode()[:6], "little")])
            for s, g in tr.groupby("symbol")]
    got = list(ex.map(_ctl_job, jobs))
    return [m.stamp(m.concat([x[j] for x in got])) for j in (0, 1)]


def months_of(sample: str) -> float:
    a, z = (C_START, C_END) if sample == "C" else (m.START_MD, m.END)
    return (z - a) / m.DAY_MS / 30.4375


def stats(tr: pd.DataFrame, sample: str) -> dict:
    from research.validation_gate import cluster_t_values
    if not len(tr):
        return {"n": 0}
    half = len(tr) // 2
    rec = within(tr, m.RECENT)
    t = cluster_t_values(tr, "r_net") if len(tr) > 2 else {}
    out = {"n": len(tr), "days": tr["time"].dt.floor("D").nunique(), "coins": tr["symbol"].nunique(),
           "per_month": len(tr) / months_of(sample), "win": (tr["net_bp"] > 0).mean(), "be_win": tr["be"].mean(),
           "gross_bp": tr["gross_bp"].mean(), "fund_bp": tr["fund_bp"].mean(), "net_bp": tr["net_bp"].mean(),
           "r_net": tr["r_net"].mean(), "sum_r": tr["r_net"].sum(), "t_day": tday(tr), "t_week": t.get("ISO週(進場)"),
           "t_month": t.get("月(進場)") if tr["time"].dt.strftime("%Y-%m").nunique() > 1 else np.nan, "r_slip2": tr["r_slip2"].mean(), "first_half": tr["r_net"].iloc[:half].mean(),
           "second_half": tr["r_net"].iloc[half:].mean(), "last2y_n": len(rec), "last2y_r": rec["r_net"].mean(),
           "d_pct": tr["d"].mean() * 100, "hold_h": tr["hold"].mean() / 12, "tp": (tr["kind"] == 2).mean(),
           "stop": (tr["kind"] == 1).mean(), "time_exit": (tr["kind"] == 0).mean(), "amb": tr["amb"].mean()}
    for name, sgn in (("long", 1), ("short", -1)):
        g = tr[tr["side"] == sgn]
        out[f"{name}_n"], out[f"{name}_r"] = len(g), g["r_net"].mean()
    return out


def gate(name: str, tr: pd.DataFrame, ctl: list, nb: list, baseline: pd.DataFrame | None = None) -> dict:
    from research.validation_gate import GateConfig, evaluate
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    res = evaluate(tr[c + ["r_slip2"]], baseline=baseline, random_baseline=[x[c] for x in ctl],
                   cfg=GateConfig(family_trials=FAMILY, risk=0.003), neighbors=[x[c] for x in nb])
    ck = res["checks"]
    others = [k for k in res["failed"] if k != "baseline_corr"]
    return {"sample": name, "verdict": "通過" if res["passed"] else "不過", "failed": " ".join(res["failed"]),
            "other_checks_pass": not others, "vegas_corr": ck["baseline_corr"]["value"] if baseline is not None else "未算",
            "family_trials": FAMILY, "family_p": ck["family_p"]["value"], "single_p": ck["family_p"]["p"],
            "p_limit": ck["family_p"]["threshold"], "clusters": ck["n_clusters"]["value"],
            "drop_top5_coins": ck["robust_drop_coins"]["value"], "drop_best_year": ck["robust_drop_year"]["value"],
            "drop_best_days": ck["robust_drop_days"]["value"]}


def max_dd(x: np.ndarray) -> float:
    eq = np.r_[0.0, np.cumsum(x)]
    return float((np.maximum.accumulate(eq) - eq).max())


def cap_open(tr: pd.DataFrame, cap: int = 5) -> tuple[np.ndarray, int]:
    """依進場時間接單，同時最多 cap 張（cap=0 不限）。回傳 (接受與否, 最多同時張數)。tr 要照進場時間排好。"""
    keep, open_, peak = np.zeros(len(tr), bool), [], 0
    for k, (a, z) in enumerate(zip(tr["t_in"].to_numpy(), tr["t_exit"].to_numpy())):
        open_ = [x for x in open_ if x > a]
        if not cap or len(open_) < cap:
            open_.append(z)
            keep[k] = True
            peak = max(peak, len(open_))
    return keep, peak


def account(name: str, tr: pd.DataFrame, sample: str) -> list[dict]:
    """每筆固定風險 0.3% x 500 U = 1.5 U，不複利；回撤依出場時間累計。"""
    tr = tr.sort_values(["t_in", "symbol"]).reset_index(drop=True)
    a, z = (C_START, C_END) if sample == "C" else (m.START_MD, m.END)
    days = pd.date_range(pd.Timestamp(a, unit="ms", tz="UTC"), pd.Timestamp(z, unit="ms", tz="UTC"), freq="D", inclusive="left")
    out = []
    for label, cap in (("unlimited", 0), ("max5", 5)):
        keep, peak = cap_open(tr, cap)
        g = tr[keep]
        r = g.sort_values(["t_exit", "symbol"])["r_net"].to_numpy()
        per = g["time"].dt.floor("D").value_counts().reindex(days, fill_value=0)
        dd = max_dd(r)
        out.append({"sample": name, "book": label, "n": len(g), "r_net": r.mean(), "sum_r": r.sum(), "pnl_u": r.sum() * 1.5,
                    "max_dd_r": dd, "max_dd_u": dd * 1.5, "max_dd_pct_of_500": dd * 0.3, "max_open": peak,
                    "day_mean": per.mean(), "day_median": per.median(), "day_p90": per.quantile(.9), "day_p99": per.quantile(.99),
                    "day_max": per.max(), "day_zero_share": (per == 0).mean(), "notional_median_u": (1.5 / g["d"]).median()})
    return out


def yearly(name: str, tr: pd.DataFrame) -> list[dict]:
    return [{"sample": name, "year": y, "n": len(g), "win": (g["net_bp"] > 0).mean(), "be_win": g["be"].mean(),
             "net_bp": g["net_bp"].mean(), "r_net": g["r_net"].mean(), "sum_r": g["r_net"].sum()}
            for y, g in tr.groupby(tr["time"].dt.year)]


def shuffle_rows(sample: str, f, pred, shuf, coins) -> list[dict]:
    """(a) 打亂標籤的模型用同一門檻；(b) 每季取超出打平最多的前 N 個，N = 真模型該季訊號數。"""
    be = be_of(f, sample)
    real = ml.choose(pred[1], pred[-1], be, MARGIN)
    quarter = pd.to_datetime(f["t"], unit="ms").dt.to_period("Q").astype(str).to_numpy()
    ex_l, ex_s = (np.nan_to_num(shuf[s] - be, nan=-np.inf) for s in (1, -1))
    best = np.maximum(ex_l, ex_s)
    matched = np.zeros(len(f), int)
    for q in np.unique(quarter):
        k = np.flatnonzero((quarter == q) & np.isfinite(best))
        n = int((real[quarter == q] != 0).sum())
        if n and len(k):
            k = k[np.argsort(-best[k], kind="stable")[:n]]
            matched[k] = np.where(ex_l[k] >= ex_s[k], 1, -1)
    y = {s: f[f"y_M1_{s}"].to_numpy(float) for s in (1, -1)}
    rows = []
    for name, side, p in (("real", real, pred), ("shuffled_same_threshold", ml.choose(shuf[1], shuf[-1], be, MARGIN), shuf),
                          ("shuffled_top_matched", matched, shuf)):
        tr = ml.trade(f, side, "M1", coins, slip=SLIP_B if sample == "B" else None)
        rows.append({"sample": sample, "model": name, "auc": ml.auc(np.r_[y[1], y[-1]], np.r_[p[1], p[-1]]),
                     "n_signals": int((side != 0).sum()), "n_trades": len(tr),
                     "win": (tr["net_bp"] > 0).mean() if len(tr) else np.nan,
                     "gross_r": (tr["gross_bp"] / 1e4 / tr["d"]).mean() if len(tr) else np.nan,
                     "cost_r": ((tr["gross_bp"] - tr["net_bp"]) / 1e4 / tr["d"]).mean() if len(tr) else np.nan,
                     "r_net": tr["r_net"].mean() if len(tr) else np.nan})
    return rows


# ---------------------------------------------------------------- 資料缺口與偷看檢查（真實資料）

def funding_gaps(f: pd.DataFrame, sample: str) -> tuple[int, int]:
    """幣池月份裡完全沒有任何資金費率紀錄的（幣, 月）數。"""
    pairs = pd.DataFrame({"symbol": f["symbol"], "month": m.month_of(f["t"].to_numpy())}).drop_duplicates()
    have = {s: set(m.month_of(funding(sample, s)[0])) for s in pairs["symbol"].unique()}
    miss = [(s, x) for s, x in pairs.itertuples(index=False) if x not in have[s]]
    return len(miss), len({s for s, _ in miss})


def real_checks(fa: pd.DataFrame, a_members: dict, b_members: dict, fb: pd.DataFrame) -> list[str]:
    """真實資料抽查：(1) B 特徵在 T 起全部資料換成亂數後不變；(2) A 的幣走 B 的路徑，深度以外的特徵和 A 完全相同。"""
    rng = np.random.default_rng(5)
    out = []
    syms = list(rng.choice(sorted(fb["symbol"].unique()), 80, replace=False))
    coins = {s: load_coin("B", s) for s in syms}
    btc = m.load("BTCUSDT")
    refsyms = sorted(fa["symbol"].unique())
    refcoins = {s: load_coin("A", s) for s in refsyms}
    times = fb.loc[fb["symbol"].isin(syms), "t"].unique()
    bad = rows = 0

    def mess_bars(bars, T):
        res = []
        for b in bars:
            after = b.t >= T
            k = rng.lognormal(0, 1, len(b.t))
            arr = [np.where(after, x * k, x)[b.real] for x in (b.o, b.h, b.l, b.c, b.q, b.b)]
            res.append(m.Bars(b.t[b.real], *arr, np.where(after, rng.normal(0, .01, len(b.t)), b.p)[b.real]))
        return res

    def mess(d, T):
        def frame(x):
            y = x.copy()
            i = y.index >= T
            y.loc[i] = y.loc[i].to_numpy() * rng.lognormal(0, 1, (i.sum(), y.shape[1]))
            return y
        ft, fr = d["fund"]
        return {"bars": mess_bars(d["bars"], T), "fund": (ft, np.where(ft >= T, rng.normal(0, .01, len(fr)), fr))} \
            | {k: frame(d[k]) for k in ("metrics", "spot", "depth")}

    for T in rng.choice(times, 8, replace=False):
        T = int(T)
        alt_ref = ml.feature_frame({s: mess(d, T) for s, d in refcoins.items()}, a_members)
        got = feature_frame_b({s: mess(d, T) for s, d in coins.items()}, b_members, mess_bars(btc, T), alt_ref)
        a, b = (x[(x["t"] == T) & x["symbol"].isin(syms)].sort_values("symbol")[["symbol"] + ml.FEATURES].reset_index(drop=True) for x in (fb, got))
        rows += len(a)
        bad += not a.equals(b)
    out.append(f"B 偷看檢查（真實資料）：8 個時刻、{rows} 列，不一致的時刻 {bad}")
    pick = list(rng.choice(refsyms, 8, replace=False))
    got = feature_frame_b({s: refcoins[s] for s in pick}, a_members, btc, fa)
    cols = ["symbol", "t"] + B_FEATURES
    a = fa[fa["symbol"].isin(pick)].sort_values(["t", "symbol"])[cols].reset_index(drop=True)
    b = got.sort_values(["t", "symbol"])[cols].reset_index(drop=True)
    out.append(f"A 的幣走 B 路徑：{len(a)} 列、{len(B_FEATURES)} 個非深度特徵完全相同 = {a.equals(b)}")
    assert bad == 0 and a.equals(b)
    return out


# ---------------------------------------------------------------- 主程式

def save_csv(name: str, rows) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    d.to_csv(m.OUT / f"st1rm3_{name}_{m.STAMP}.csv", index=False, float_format="%.5g")
    print(f"---- {name}\n{d.round(4).to_string(index=False)}", flush=True)
    return d


def main() -> None:
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 200)
    members = {"A": m.read_pool(), "B": m.read_pool(LOW), "C": m.read_pool(DEC)}
    with ProcessPoolExecutor(4) as ex:
        f = {"A": build("A", members["A"], ex)}
        f["B"] = build("B", members["B"], ex, ref=f["A"])
        f["C"] = build("C", members["C"], ex)
    assert_outside_top30(f["B"], members["A"])
    for s in "ABC":
        cov = f[s][ml.FEATURES].notna().mean()
        print(f"{s}：{len(f[s])} 列、{f[s]['symbol'].nunique()} 個幣；覆蓋率 < 98% 的特徵 {cov[cov < .98].round(3).to_dict()}；"
              f"資金費率完全缺的（幣月, 幣）= {funding_gaps(f[s], s)}", flush=True)
    for line in real_checks(f["A"], members["A"], members["B"], f["B"]):
        print(line, flush=True)
    coins = {s: {x: {"bars": m.load(x, SUB[s]), "fund": funding(s, x)} for x in f[s]["symbol"].unique()} for s in "ABC"}
    fa = f["A"]
    labels = {s: (fa[f"y_M1_{s}"].to_numpy(float), fa[f"x_M1_{s}"].to_numpy(float)) for s in (1, -1)}
    pred, models = {}, []
    pred["A"] = ml.walk_forward(fa, labels, log="A", models=models)
    _, pred["B"] = ml.walk_forward(fa, labels, log="B", features=B_FEATURES, extra=f["B"])
    _, pred["C"] = ml.walk_forward(fa, labels, log="C", extra=f["C"], periods=[(C_START, C_END)])
    first = m.TRADES / "M1_pred.csv.gz"
    if first.exists():  # 和第一輪的 M1 預測比對（確認補資料沒有改到 A）
        old = pd.read_csv(first)
        new = fa[["symbol", "t"]].assign(p=pred["A"][1])
        j = old.merge(new, on=["symbol", "t"])
        print(f"A 和第一輪 M1 預測比對：{len(j)}/{len(old)} 列，做多機率最大差 {(j['p_long'] - j['p']).abs().max():.2g}", flush=True)
    keys = [(s, k) for s in "ABC" for k in (MARGIN, *NEIGHBORS)]
    books = {(s, k): book(f[s], pred[s], s, coins[s], k) for s, k in keys}
    with ProcessPoolExecutor(4) as ex:
        ctl = {s: controls(s, books[s, MARGIN], ex) for s in "ABC"}
    frozen = lambda tr: tr[~((tr["t_in"] >= FROZEN[0]) & (tr["t_in"] < FROZEN[1]))].reset_index(drop=True)
    summary = []
    for s, k in keys:
        row = {"sample": s, "margin": k} | stats(books[s, k], s)
        if k == MARGIN:
            row |= {"ctl1": ctl[s][0]["r_net"].mean(), "ctl2": ctl[s][1]["r_net"].mean(),
                    "ctl1_win": (ctl[s][0]["net_bp"] > 0).mean(), "ctl2_win": (ctl[s][1]["net_bp"] > 0).mean()}
        summary.append(row)
    summary.append({"sample": "A_without_frozen_depth_weeks", "margin": MARGIN} | stats(frozen(books["A", MARGIN]), "A")
                   | {"ctl1": frozen(ctl["A"][0])["r_net"].mean(), "ctl2": frozen(ctl["A"][1])["r_net"].mean()})
    save_csv("summary", summary)
    gates = [gate(s, books[s, MARGIN], ctl[s], [books[s, k] for k in NEIGHBORS]) for s in "AB"]
    gates.append(gate("A_without_frozen_depth_weeks", frozen(books["A", MARGIN]), [frozen(x) for x in ctl["A"]],
                      [frozen(books["A", k]) for k in NEIGHBORS]))
    save_csv("gate", gates)
    save_csv("yearly", [r for s in "ABC" for r in yearly(s, books[s, MARGIN])])
    for s in "ABC":
        books[s, MARGIN].to_csv(m.TRADES / f"m3_{s}.csv.gz", index=False)
        for k in NEIGHBORS:
            books[s, k].to_csv(m.TRADES / f"m3_{s}_nb{k}.csv.gz", index=False)
        for j in (0, 1):
            ctl[s][j].to_csv(m.TRADES / f"m3_{s}_ctl{j + 1}.csv.gz", index=False)
        f[s][["symbol", "seg", "i", "t", "atr_exact"]].assign(p_long=pred[s][1], p_short=pred[s][-1]).to_csv(
            m.TRADES / f"m3_{s}_pred.csv.gz", index=False, float_format="%.6g")
    save_csv("account", [r for s in "ABC" for r in account(s, books[s, MARGIN], s)])
    delay = []
    for s in "ABC":
        for lag in (0, 1, 3):
            x = stats(books[s, MARGIN] if not lag else book(f[s], pred[s], s, coins[s], lag=lag), s)
            delay.append({"sample": s, "delay_min": lag * 5} | {k: x.get(k) for k in ("n", "win", "gross_bp", "net_bp", "r_net", "t_day", "r_slip2")})
    save_csv("delay", delay)

    # 只描述：種子、特徵重要度、拿掉各類特徵、打亂標籤
    imp = pd.DataFrame({k: x.feature_importance("gain") / x.feature_importance("gain").sum()
                        for k, x in enumerate(models)}, index=ml.FEATURES).mean(axis=1).sort_values(ascending=False)
    cols = ("n", "win", "be_win", "net_bp", "r_net", "t_day", "t_week", "r_slip2", "last2y_r")

    def a_row(p, **head):
        x = stats(book(fa, p, "A", coins["A"]), "A")
        return head | {k: x.get(k) for k in cols}

    seeds = [a_row(pred["A"], seed=1)] + [a_row(ml.walk_forward(fa, labels, seed=s), seed=s) for s in SEEDS]
    save_csv("seeds", seeds)
    abl = [a_row(pred["A"], dropped="none", kind="ablation") | {"features": len(ml.FEATURES)}]
    for name, drop in GROUPS.items():
        keep = [x for x in ml.FEATURES if x not in drop]
        abl.append(a_row(ml.walk_forward(fa, labels, features=keep), dropped=name, kind="ablation") | {"features": len(keep)})
    abl += [{"dropped": k, "kind": "importance_top10_gain_share", "features": v} for k, v in imp.head(10).items()]
    save_csv("ablation", abl)
    shuf_a = ml.walk_forward(fa, labels, shuffle_seed=20261230)
    _, shuf_b = ml.walk_forward(fa, labels, shuffle_seed=20261230, features=B_FEATURES, extra=f["B"])
    save_csv("shuffle", shuffle_rows("A", fa, pred["A"], shuf_a, coins["A"]) + shuffle_rows("B", f["B"], pred["B"], shuf_b, coins["B"]))


if __name__ == "__main__":
    main()
