"""第二批 11 組（只做研究）：維加斯總風險上限、HMM 市場狀態、期限結構、穩定幣流量、掛單做市。
規格：docs/prereg/prereg_regime_flow_20270101.md（凍結）。

python -m research.papers_xsec_data                       # 幣的日線、幣池 → /tmp/papers
python -m research.regime_flow data                       # 1 分 K、各鏈穩定幣 → /tmp/bp2
python -m research.regime_flow run --baseline 維加斯帳本.csv.gz   # → reports/signals/regime_flow_*_20270101.csv
維加斯帳本的做法見 reports/signals/report_books_papers_20270101.md「重跑」。

規格沒寫死的地方：維加斯出場時間算到出場那根 K 收完；同一時間的多張新單依帳本順序一張一張判斷；
M1 持有 ≤ 30 分鐘，不計資金費率。
"""

from __future__ import annotations

import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numba import njit

from research import books_papers as bp
from research import tradfi_swing as ts
from research import tradfi_swing_data as td

SEED, RISK, DAY = 20270102, 0.003, pd.Timedelta(days=1)
WORK, SHARED, OUTDIR = Path("/tmp/bp2"), Path("/mnt/project-files/data_cache"), Path("reports/signals")
FAMILY = {"V1": 807, "V2": 807, "V3": 807, "V4": 807, "V5": 807, "R1": 17, "B1": 18, "E1": 18, "S1": 5, "S2": 5, "M1": 32}
MM_COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT")
CHAINS = {"Ethereum": "ETH", "Tron": "TRX", "BSC": "BNB", "Solana": "SOL", "Hyperliquid L1": "HYPE", "Arbitrum": "ARB",
          "Polygon": "MATIC POL", "Avalanche": "AVAX", "Plasma": "XPL", "XRPL": "XRP", "OP Mainnet": "OP", "Stellar": "XLM",
          "Aptos": "APT", "TON": "TON", "Sui": "SUI", "Monad": "MON", "Kaia": "KLAY KAIA", "Near": "NEAR", "Celo": "CELO",
          "Polkadot": "DOT", "Injective": "INJ", "Sonic": "S", "Cardano": "ADA", "Algorand": "ALGO", "Sei": "SEI",
          "Movement": "MOVE", "Flow": "FLOW", "Kava": "KAVA", "Starknet": "STRK", "ZKsync Era": "ZK", "Tezos": "XTZ",
          "Hedera": "HBAR", "Berachain": "BERA", "Fantom": "FTM", "Stacks": "STX"}


# ================================================================ 資料

def _minute_month(a):
    s, m = a
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{s}/1m/{s}-1m-{m}.zip"
    for k in range(4):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if k == 3:
                raise
    z = zipfile.ZipFile(io.BytesIO(r.content))
    d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(5), low_memory=False)
    return d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)


def fetch_data() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    months = [str(p) for p in pd.period_range("2022-12", "2026-11", freq="M")]
    for s in MM_COINS:
        path = WORK / f"{s}_1m.npy"
        if not path.exists():
            with ThreadPoolExecutor(12) as ex:
                d = pd.concat(ex.map(_minute_month, [(s, m) for m in months]))
            np.save(path, d.drop_duplicates(0).sort_values(0).to_numpy())
    out = {}
    for name in CHAINS:
        r = requests.get(f"https://stablecoins.llama.fi/stablecoincharts/{name.replace(' ', '%20')}", timeout=60)
        r.raise_for_status()
        x = r.json()
        s = pd.Series([sum(v or 0 for v in d.get("totalCirculatingUSD", {}).values()) for d in x],
                      index=pd.to_datetime([int(d["date"]) for d in x], unit="s", utc=True).floor("D"))
        out[name] = s[~s.index.duplicated(keep="last")]
        print(name, len(s), s.index.min().date(), s.index.max().date(), flush=True)
    pd.DataFrame(out).sort_index().to_csv(WORK / "chain_stables.csv.gz")


def btc_daily_returns() -> pd.Series:
    """BTC 現貨日報酬，index = 該日（UTC 收盤在隔天 00:00）。"""
    d = pd.read_csv(SHARED / "binance_spot_misc/BTCUSDT_1h.csv.gz")
    c = pd.Series(d["close"].to_numpy(float), pd.to_datetime(d["time"], unit="ms", utc=True)).resample("1D").last().ffill()
    return np.log(c).diff().dropna()


# ================================================================ HMM

@njit(cache=True)
def _filter(x, mu, sd, A, p0):
    """前向濾波；回傳每天收盤後的狀態機率與對數概似。"""
    T, K = len(x), len(mu)
    out, ll, p = np.empty((T, K)), 0.0, p0.copy()
    for t in range(T):
        pred = p if t == 0 else p @ A
        w = pred * np.exp(-0.5 * ((x[t] - mu) / sd) ** 2) / sd + 1e-300
        ll += np.log(w.sum())
        p = w / w.sum()
        out[t] = p
    return out, ll


@njit(cache=True)
def _smooth(f, A):
    """後向：回傳平滑機率與轉移次數期望值。"""
    T, K = f.shape
    g, xi = f.copy(), np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        pred = f[t] @ A
        r = g[t + 1] / pred
        for a in range(K):
            s = 0.0
            for b in range(K):
                v = f[t, a] * A[a, b] * r[b]
                xi[a, b] += v
                s += v
            g[t, a] = s
    return g, xi


def fit_hmm(x: np.ndarray, K: int, iters: int = 200):
    """高斯 HMM 的 EM；起點固定（依 |x| 分組），結果可重現。狀態依標準差由小到大排。"""
    q = np.searchsorted(np.quantile(np.abs(x - x.mean()), np.arange(1, K) / K), np.abs(x - x.mean()))
    mu = np.array([x[q == k].mean() for k in range(K)])
    sd = np.array([x.std() * (0.5 + 1.0 * k / (K - 1)) for k in range(K)])
    A = np.full((K, K), 0.05 / (K - 1))
    np.fill_diagonal(A, 0.95)
    p0, old = np.full(K, 1 / K), -np.inf
    for _ in range(iters):
        f, ll = _filter(x, mu, sd, A, p0)
        g, xi = _smooth(f, A)
        n = g.sum(axis=0)
        mu = (g * x[:, None]).sum(axis=0) / n
        sd = np.maximum(np.sqrt((g * (x[:, None] - mu) ** 2).sum(axis=0) / n), 1e-3)
        A, p0 = xi / xi.sum(axis=1, keepdims=True), g[0]
        if ll - old < 1e-4:
            break
        old = ll
    o = np.argsort(sd)
    return mu[o], sd[o], np.ascontiguousarray(A[np.ix_(o, o)]), p0[o]


def hmm_path(ret: pd.Series, K: int, start="2019-12-01") -> pd.DataFrame:
    """每月 1 日用到前一天為止的資料重估；回傳每天收盤後的 p_low（最安靜狀態機率）與 mu_next（下一天期望報酬）。"""
    x, out = ret.to_numpy(), []
    for m in pd.date_range(pd.Timestamp(start, tz="UTC"), ret.index[-1], freq="MS"):
        n = int(ret.index.searchsorted(m))                      # 估計只用 m 之前的日子
        e = int(ret.index.searchsorted(m + pd.offsets.MonthBegin(1)))
        par = fit_hmm(x[:n], K)
        # 參數在 m（= 前一天收盤）就有，適用前一天收盤到這個月倒數第二天收盤的判斷
        f, _ = _filter(x[:e], *par)
        lo, hi = n - 1, (e - 1 if e < len(x) else e)
        out.append(pd.DataFrame({"p_low": f[lo:hi, 0], "mu_next": f[lo:hi] @ par[2] @ par[0]}, index=ret.index[lo:hi]))
    d = pd.concat(out)
    assert d.index.is_unique
    return d


# ================================================================ V：維加斯的風險改動

def past_quantile(x: np.ndarray, q: float) -> np.ndarray:
    """第 k 個位置 = x[:k] 的 q 分位（不含自己）。"""
    return pd.Series(x).expanding().quantile(q).shift().to_numpy().copy()


class Book:
    """基準帳本加上判斷需要的東西。day = 進場前最後一根已收盤日線的位置。"""

    def __init__(self, base: pd.DataFrame, m, ret: pd.DataFrame, first_hit=None):
        b = base.sort_values(["time", "interval", "symbol"], kind="stable").reset_index(drop=True)
        iv = pd.to_timedelta(np.where(b["interval"] == "4H", 4, 2), unit="h")
        b["end"] = b["exit_t"] + iv
        self.b, self.ret, self.days = b, ret, ret.index
        ns = lambda s: pd.DatetimeIndex(s).tz_convert("UTC").tz_localize(None).to_numpy("datetime64[ns]").astype("int64")
        self.t, self.e = ns(b["time"]), ns(b["end"])
        self.day = np.searchsorted(ns(self.days) + DAY.value, self.t, side="right") - 1
        self.col = np.array([ret.columns.get_loc(s) if s in ret.columns else -1 for s in b["symbol"]])
        self.side, self.r = b["side"].to_numpy(), b["r_net"].to_numpy()
        self.pool = m.pool_day if m is not None else None
        self.safe = first_hit
        self._c: dict = {}

    def corr(self, d: int, n: int) -> np.ndarray:
        if (d, n) not in self._c:
            self._c[d, n] = self.ret.iloc[max(0, d - n + 1):d + 1].corr(min_periods=max(10, n * 2 // 3)).to_numpy()
        return self._c[d, n]


def first_tp1(b: pd.DataFrame, frames) -> np.ndarray:
    """每張單第一次碰到 TP1（1R）那根 K 的收盤時間（ns）；沒碰到 = 極大值。frames(symbol, interval) → K 線。"""
    out = np.full(len(b), np.iinfo("int64").max)
    for (sym, iv), g in b.groupby(["symbol", "interval"]):
        k = frames(sym, iv)
        t = pd.DatetimeIndex(k["time"]).tz_localize(None).to_numpy("datetime64[ns]").astype("int64")
        h, l, c = (k[x].to_numpy(float) for x in ("high", "low", "close"))
        for row, i, j, s, rp in zip(g.index, g["i"], g["j"], g["side"], g["risk_pct"]):
            lvl = c[i] * (1 + s * rp)
            hit = (h[i + 1:j + 1] >= lvl) if s > 0 else (l[i + 1:j + 1] <= lvl)
            if hit.any():
                out[row] = t[i + 1 + int(hit.argmax())] + int(iv[0]) * 3_600 * 10 ** 9
    return out


def port_vol(B: Book, idx: list[int], d: int, n: int) -> float:
    """idx 這些單合起來的日波動（R／日）。"""
    col, s = B.col[idx], B.side[idx].astype(float)
    sd = B.sd[d][col] / B.b["risk_pct"].to_numpy()[idx]
    C = B.corr(d, n)[np.ix_(col, col)]
    C = np.where(np.isfinite(C), C, 0.6)
    C = np.where(col[:, None] == col[None, :], 1.0, C)
    v = s * np.where(np.isfinite(sd), sd, 1.0)
    return float(np.sqrt(max(v @ C @ v, 0)))


def v1(B: Book, q=0.8, n=30) -> np.ndarray:
    B.sd = B.ret.rolling(30, min_periods=20).std().to_numpy()
    N = len(B.b)
    free = np.empty(N)
    live: list[int] = []
    for k in range(N):
        live = [i for i in live if B.e[i] > B.t[k]] + [k]
        free[k] = port_vol(B, live, B.day[k], n)
    lim = past_quantile(free, q)
    lim[B.t < B.t[0] + 365 * DAY.value] = np.inf
    m, live = np.ones(N), []
    for k in range(N):
        live = [i for i in live if B.e[i] > B.t[k]]
        new = port_vol(B, live + [k], B.day[k], n)
        if new > lim[k] and new > (port_vol(B, live, B.day[k], n) if live else 0):
            m[k] = 0
        else:
            live.append(k)
    return m


def avg_corr(B: Book, n: int) -> pd.Series:
    out = np.full(len(B.days), np.nan)
    for d in range(n, len(B.days)):
        j = np.flatnonzero(B.pool[d])
        if len(j) >= 10:
            C = B.corr(d, n)[np.ix_(j, j)]
            out[d] = np.nanmean(C[np.triu_indices(len(j), 1)])
    return pd.Series(out, B.days)


def v2(B: Book, q=0.8, n=30) -> np.ndarray:
    a = avg_corr(B, n)
    hi = (a > a.shift().rolling(365, min_periods=180).quantile(q)).to_numpy()
    return np.where(hi[B.day], 0.5, 1.0)


def v3(B: Book, path: pd.DataFrame, th=0.5) -> np.ndarray:
    p = path["p_low"].reindex(B.days).to_numpy()
    return np.where(p[B.day] > th, 0.5, 1.0)


def v4(B: Book, n=60, lo=0.5, hi=1.5) -> np.ndarray:
    d = pd.Series(B.r, pd.DatetimeIndex(B.b["end"] - pd.Timedelta(1)).floor("D")).groupby(level=0).sum()
    d = d.reindex(pd.date_range(B.b["time"].min().floor("D"), B.days[-1]), fill_value=0.0)
    sd = d.rolling(n).std()
    w = (sd.expanding(180).median() / sd).clip(lo, hi).fillna(1.0)
    return w.reindex(B.days).fillna(1.0).to_numpy()[B.day]


def v5(B: Book, cap=8) -> np.ndarray:
    return skip_rule(B, lambda live, k: sum(B.side[i] == B.side[k] and B.safe[i] > B.t[k] for i in live) >= cap)


def skip_rule(B: Book, blocked) -> np.ndarray:
    m, live = np.ones(len(B.b)), []
    for k in range(len(B.b)):
        live = [i for i in live if B.e[i] > B.t[k]]
        if blocked(live, k):
            m[k] = 0
        else:
            live.append(k)
    return m


def halt5(B: Book, K=5) -> np.ndarray:
    """參照：當天同方向 K 張全額停損 → 停到隔天結束。只算真的有開的單。"""
    m, D = np.ones(len(B.b)), DAY.value
    cnt: dict = {}
    until = {1: 0, -1: 0}
    pend: list[int] = []
    for k in range(len(B.b)):
        for i in sorted([i for i in pend if B.e[i] <= B.t[k]], key=lambda i: B.e[i]):
            pend.remove(i)
            if B.r[i] <= -0.9:
                day, s = (B.e[i] - 1) // D, B.side[i]
                cnt[day, s] = cnt.get((day, s), 0) + 1
                if cnt[day, s] >= K:
                    until[s] = max(until[s], (day + 2) * D)
        if B.t[k] < until[B.side[k]]:
            m[k] = 0
        else:
            pend.append(k)
    return m


def book_stats(day: np.ndarray, R: np.ndarray, n: int) -> dict:
    """day = 出場日位置、R = 每筆 R（已乘倍數）。"""
    x = np.bincount(day, R, n)
    return {"sharpe": x.mean() / x.std() * np.sqrt(365), "max_dd": dd(x), "worst_day_r": x.min(),
            "tail1_r": np.sort(x)[:max(1, n // 100)].mean(), "days_le_5r": int((x <= -5).sum())}


def dd(x: np.ndarray) -> float:
    eq = np.r_[1.0, np.cumprod(1 + RISK * x)]
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def judge_v(name, B: Book, m: np.ndarray, nbs: list[np.ndarray], family: int = 807, perms: int = 500) -> dict:
    """和「平均風險一樣」的原策略比。"""
    from research.validation_gate import GateConfig, _check_robustness, cluster_t_values, family_p
    d0 = lambda w, r: (w / w.mean() - 1) * r
    f = B.b[["symbol", "side", "time", "exit_t"]].assign(r_net=d0(m, B.r), r_slip2=d0(m, B.r + B.b["slip_r"].to_numpy()))
    x = f["r_net"].to_numpy()
    h = len(x) // 2
    nb = [d0(w, B.r).mean() for w in nbs]
    day = (pd.DatetimeIndex(B.b["end"] - pd.Timedelta(1)).floor("D") - B.b["time"].min().floor("D")).days.to_numpy()
    n = day.max() + 1
    mid = int((B.b["time"].iloc[h].floor("D") - B.b["time"].min().floor("D")).days)
    s0, s1 = book_stats(day, B.r, n), book_stats(day, B.r * m / m.mean(), n)
    halves = lambda w: [dd(v) for v in np.split(np.bincount(day, B.r * w / w.mean(), n), [mid])]
    dh0, dh1 = halves(np.ones(len(m))), halves(m)
    rng, month = np.random.default_rng(SEED), B.b["time"].dt.strftime("%Y-%m").to_numpy()
    groups = [np.flatnonzero(month == u) for u in np.unique(month)]
    ps = []
    for _ in range(perms if name[0] == "V" else 0):
        w = m.copy()
        for g in groups:
            w[g] = m[rng.permutation(g)]
        z = book_stats(day, B.r * w / w.mean(), n)
        ps.append((z["sharpe"], z["max_dd"]))
    ps = np.array(ps) if ps else np.full((1, 2), np.nan)
    row = {"config": name, "n": len(x), "blocked_or_cut": float((m < 1).mean()), "mean_mult": m.mean(),
           "r_kept": B.r[m >= 1].mean(), "r_cut": B.r[m < 1].mean(), "diff_r": x.mean(), "half1": x[:h].mean(), "half2": x[h:].mean(),
           "diff_slip2": f["r_slip2"].mean(), "neighbors": "/".join(f"{v:+.4f}" for v in nb),
           "sharpe_perm_pct": np.mean(ps[:, 0] < s1["sharpe"]), "dd_perm_pct": np.mean(ps[:, 1] < s1["max_dd"])}
    row |= {f"{k}_base": v for k, v in s0.items()} | s1
    row |= {"dd_half1_base": dh0[0], "dd_half2_base": dh0[1], "dd_half1": dh1[0], "dd_half2": dh1[1],
            "raw_dd": dd(np.bincount(day, B.r * m, n)), "raw_total_r": (B.r * m).sum(), "base_total_r": B.r.sum()}
    if name[0] != "V":
        return row | {"sharpe_perm_pct": np.nan, "dd_perm_pct": np.nan}
    fam = family_p(f, family, GateConfig(family_trials=family))
    rob = _check_robustness(f, "r_net", GateConfig())
    ok = {"family_p": fam["status"] == "pass", "halves": row["half1"] > 0 and row["half2"] > 0, "double_slippage": row["diff_slip2"] > 0,
          "plateau": all(v > 0 and v >= 0.5 * x.mean() for v in nb), "sharpe": s1["sharpe"] > s0["sharpe"],
          **{k: c["status"] == "pass" for k, c in rob.items()}}
    nb_dd = [book_stats(day, B.r * w / w.mean(), n)["max_dd"] for w in nbs]
    tool = {"both_halves_dd": dh1[0] > dh0[0] and dh1[1] > dh0[1], "dd_20pct": s1["max_dd"] >= 0.8 * s0["max_dd"],
            "sharpe": ok["sharpe"], "neighbors_dd": all(v > s0["max_dd"] for v in nb_dd), "beats_shuffle": row["dd_perm_pct"] >= 0.95}
    return row | {"t_worst": min(cluster_t_values(f, "r_net").values(), key=abs), "p": fam["p"], "family": family, "family_p": fam["value"],
                  "neighbors_dd": "/".join(f"{v:.3f}" for v in nb_dd), "gate": "PASS" if all(ok.values()) else "FAIL",
                  "failed": ",".join(k for k, v in ok.items() if not v), "risk_tool": "YES" if all(tool.values()) else "NO",
                  "tool_failed": ",".join(k for k, v in tool.items() if not v)}


def stop_clusters(B: Book) -> pd.DataFrame:
    """描述：同一天同方向全額停損的張數，和之後 24 小時同方向新單的平均 R。"""
    b = B.b
    st = b[b["r_net"] <= -0.9]
    rows = []
    for s, name in ((1, "long"), (-1, "short")):
        cnt = st[st["side"] == s].groupby((st["end"] - pd.Timedelta(1)).dt.floor("D")).size()
        own = b[b["side"] == s]
        tday = own["time"].dt.floor("D")
        rows.append({"side": name, "after": "所有單", "days": np.nan, "n": len(own), "net_r": own["r_net"].mean(), "se_day": np.nan})
        for lo, hi in ((0, 0), (1, 2), (3, 4), (5, 9), (10, 999)):
            prev = (tday - DAY).map(cnt).fillna(0)
            g = own[(prev >= lo) & (prev <= hi)]
            k = g.groupby(g["time"].dt.floor("D"))["r_net"].agg(["sum", "count"])
            m = g["r_net"].mean()
            rows.append({"side": name, "after": f"前一天停損 {lo}～{hi} 張", "days": len(k), "n": len(g), "net_r": m,
                         "se_day": np.sqrt(((k["sum"] - k["count"] * m) ** 2).sum()) / max(len(g), 1),
                         "share_of_stops": cnt[(cnt >= lo) & (cnt <= hi)].sum() / cnt.sum()})
    return pd.DataFrame(rows)


# ================================================================ R1、B1、S1：BTC、ETH 每週方向

def weekly(g, sides: dict[str, pd.Series], first="2020-01-01", rng=None):
    """sides[代號] = 日期 → 方向（該日收盤就知道）。每週日收盤進、抱 7 天。"""
    rows, c1, c2 = [], [], []
    lo = g.days.get_loc(pd.Timestamp(first, tz="UTC"))
    sundays = [i for i in range(lo, len(g.days) - 7) if g.days[i].dayofweek == 6]
    for sym, s in sides.items():
        v = s.reindex(g.days)
        ok = np.flatnonzero(v.notna().to_numpy())
        for i in sundays:
            z = v.iloc[i]
            if not np.isfinite(z) or z == 0:
                continue
            rows.append(bp.h_trade(g, i, i + 7, int(z), sym))
            if rng is not None:
                c1 += [bp.h_trade(g, i, i + 7, int(q), sym) for q in rng.choice((-1, 1), 10)]
                c2 += [bp.h_trade(g, int(q), int(q) + 7, int(z), sym) for q in rng.choice(ok[(ok >= lo) & (ok < len(g.days) - 7)], 10)]
    return bp._fin(rows), [bp._fin(c1), bp._fin(c2)]


def basis_mom(perp: pd.Series, quarterly: pd.DataFrame, n: int) -> pd.Series:
    """perp = 永續日收盤；quarterly = 每小時 contract、close。回傳去掉自己 365 天中位數的 n 日相對動能。"""
    H = pd.Timedelta(hours=1)
    best = pd.Series(np.nan, perp.index)
    last = pd.Series(pd.NaT, perp.index, dtype="datetime64[ns, UTC]")
    for c, d in quarterly.groupby("contract"):
        exp = pd.to_datetime(c.split("_")[1], format="%y%m%d").tz_localize("UTC")
        s = d.sort_values("time").iloc[24:].set_index("time")["close"]
        s = s[(s.index + H).hour == 0]
        s.index = s.index.floor("D")
        r = np.log(s).diff()[np.r_[False, np.diff(s.index.values) == np.timedelta64(1, "D")]]
        r = r[r.index <= exp - 4 * DAY].reindex(perp.index)           # 到期前 3 天換下一張
        use = r.notna() & (last.isna() | (exp < last))                # 同一天選最早到期的
        best[use], last[use] = r[use], exp
    diff = np.log(perp).diff() - best
    bm = diff.rolling(n, min_periods=int(n * 0.7)).sum()
    return bm - bm.rolling(365, min_periods=180).median()


def stable_z(total: pd.Series) -> pd.Series:
    """index 已經往後移 2 天（= 可以用的那一天收盤）。"""
    g = np.log(total).diff(7)
    z = (g - g.rolling(365, min_periods=300).mean()) / g.rolling(365, min_periods=300).std()
    return z.shift(1)                                                # 標籤日 00:00 的快照 → 隔天收盤（+2 天）才用


def sgn(x: pd.Series, th: float = 0.0) -> pd.Series:
    return pd.Series(np.where(x.isna(), np.nan, np.where(x > th, 1, np.where(x < -th, -1, 0))), x.index)


# ================================================================ E1：能源期限結構

def run_e1(px, n=63, rng=None):
    legs = {}
    for near, far in (("USO", "USL"), ("UNG", "UNL")):
        d = px[near]
        f = px[far]["close"].reindex(d.index)
        sig = np.sign((d["close"] / d["close"].shift(n)) - (f / f.shift(n))).fillna(0).to_numpy()
        me = bp.month_ends(d.index)
        s, end = np.zeros(len(d)), np.full(len(d), -1)
        for i, e in zip(me[:-1], me[1:]):
            s[i], end[i] = sig[i], e
        legs[near] = ts.make_leg(near, d, s, end, mult=3.0 * np.sqrt(5))
    first = pd.Timestamp("2014-01-01")
    main = ts.add_costs(ts.book(legs, False, False))
    main = main[main["time"] >= first].reset_index(drop=True)
    c1, c2 = [], []
    for t in main.itertuples() if rng is not None else ():
        g = legs[t.symbol]
        i = g.ix.get_loc(t.sig_t)
        ln = int(g.end[i]) - i
        c1 += [ts.one_trade(g, i, int(z), False, False) for z in rng.choice((-1, 1), 10)]
        for k in rng.integers(g.ix.searchsorted(first), len(g.c) - ln - 1, 10):
            c2.append(ts.one_trade(g, int(k), t.side, False, False, int(k) + ln))
    return main, [ts.add_costs([r for r in c if r]) for c in (c1, c2)]


# ================================================================ S2：各鏈穩定幣

def chain_score(m, chains: pd.DataFrame, n: int) -> np.ndarray:
    p = m.p
    out = np.full((len(m.reb), len(p.syms)), np.nan)
    c = chains.reindex(pd.date_range(chains.index.min(), max(chains.index.max(), p.days[-1]), tz="UTC")).ffill(limit=3)
    c.index = c.index + DAY                                          # 標籤日 00:00 → 隔天收盤才用
    g = (c / c.shift(n) - 1).where(c.shift(n) >= 2e7).reindex(p.days).to_numpy()
    for k, name in enumerate(chains.columns):
        for coin in CHAINS[name].split():
            if f"{coin}USDT" in p.syms:
                out[:, p.syms.index(f"{coin}USDT")] = g[m.reb, k]
    return out


def run_s2(m, chains):
    from research.papers_xsec import STALE_WEEKS, ls_picker, simulate
    s = {n: chain_score(m, chains, n) for n in (14, 28, 56)}
    sim = lambda n, q=0.3, **kw: simulate(m.p, m.reb, ls_picker(s[n], m.elig & np.isfinite(s[n]), q, **kw))[0]
    return {"main": sim(28), "nb": [sim(14), sim(56), sim(28, 0.4)],
            "ctl": [pd.concat([sim(28, rng=np.random.default_rng(SEED + i)) for i in range(5)], ignore_index=True),
                    sim(28, stale=STALE_WEEKS)]}


# ================================================================ M1：做市

@njit(cache=True)
def _exit(h, l, c, j, side, tgt, hold):
    """成交在 j；從 j+1 起找目標價穿過 1bp。回傳 (出場位置, 是否掛單出場)。"""
    for k in range(j + 1, j + hold + 1):
        if (side > 0 and h[k] >= tgt * 1.0001) or (side < 0 and l[k] <= tgt * 0.9999):
            return k, True
    return j + hold, False


@njit(cache=True)
def _mm(h, l, c, dl, start, hold=30):
    out = []
    i, n = start, len(c)
    while i + 5 + hold < n:
        x, mid, d = i, c[i], dl[i]
        if d > 0:
            bid, ask = mid * (1 - d), mid * (1 + d)
            for j in range(i + 1, i + 6):
                b, a = l[j] <= bid * 0.9999, h[j] >= ask * 1.0001
                if not (a or b):
                    continue
                side = (1 if c[j] < mid else -1) if (a and b) else (1 if b else -1)
                k, mk = _exit(h, l, c, j, side, mid, hold)
                out.append((j, k, side, bid if side > 0 else ask, mid if mk else c[k], mk, d))
                x = k
                break
        i = max(i + 5, start + (x - start + 4) // 5 * 5)            # 平倉後下一個 5 分整點
    return out


def mm_trades(sym, t, fills, maker=2e-4) -> pd.DataFrame:
    """fills：(進場位置, 出場位置, 方向, 進場價, 出場價, 是否掛單出場, δ)。"""
    f = pd.DataFrame(fills, columns=["j", "k", "side", "e", "x", "mk", "d"])
    slip = 1e-4 if sym in ("BTCUSDT", "ETHUSDT") else 3e-4
    g, risk = f["side"] * (f["x"] / f["e"] - 1), 3 * f["d"]
    sl = np.where(f["mk"], 0, slip)
    cost = maker + np.where(f["mk"], maker, 5e-4) + sl
    return pd.DataFrame({"symbol": sym, "side": f["side"].astype(int), "time": pd.to_datetime(t[f["j"]], unit="ms", utc=True),
                         "exit_t": pd.to_datetime(t[f["k"]], unit="ms", utc=True), "r": g / risk, "r_net": (g - cost) / risk,
                         "r_slip2": (g - cost - sl) / risk, "bp_gross": g * 1e4, "bp_net": (g - cost) * 1e4,
                         "maker_exit": f["mk"], "j": f["j"], "k": f["k"], "d": f["d"], "e": f["e"]})


def mm_delta(c, k=1.0):
    """每 5 分鐘（位置 4、9、14…收盤）的 δ：過去 288 個 5 分報酬的標準差，至少 3bp；中間的分鐘沿用前一個。"""
    p = c[4::5]
    sd = pd.Series(np.log(p)).diff().rolling(288).std().to_numpy()
    out = np.full(len(c), np.nan)
    out[4::5] = k * np.maximum(sd, 3e-4)
    return pd.Series(out).ffill().fillna(0).to_numpy()


def run_m1(rng):
    main, nb, c1, c2, drift = [], [[], []], [], [], []
    for sym in MM_COINS:
        t, _, h, l, c = np.load(WORK / f"{sym}_1m.npy").T
        t = t.astype("int64")
        assert (np.diff(t) == 60_000).all()
        start = int(np.searchsorted(t, pd.Timestamp("2023-01-01", tz="UTC").value // 10 ** 6)) + 4
        dl = mm_delta(c)
        fills = _mm(h, l, c, dl, start)
        m = mm_trades(sym, t, fills)
        main.append(m)
        for q, k in enumerate((0.5, 2.0)):
            nb[q].append(mm_trades(sym, t, _mm(h, l, c, mm_delta(c, k), start)))
        ok = len(c) - 31
        rj, rs = rng.integers(start, ok, len(m)), rng.choice((-1, 1), len(m))
        a, b = [], []
        for j0, s0, j1, s1, e1, d1 in zip(rj, m["side"], m["j"], rs, m["e"], m["d"]):
            e, tg = c[j0], c[j0] * (1 + s0 * dl[j0])
            k, mk = _exit(h, l, c, j0, s0, tg, 30)
            a.append((j0, k, s0, e, tg if mk else c[k], mk, dl[j0]))
            tg = e1 * (1 + s1 * d1)
            k, mk = _exit(h, l, c, j1, s1, tg, 30)
            b.append((j1, k, s1, e1, tg if mk else c[k], mk, d1))
        c1.append(mm_trades(sym, t, a))
        c2.append(mm_trades(sym, t, b))
        j = m["j"].to_numpy()
        drift.append({"symbol": sym, "fills": len(m), "delta_bp": m["d"].mean() * 1e4, "maker_exit": m["maker_exit"].mean(),
                      **{f"drift_{w}m_bp": (m["side"].to_numpy() * (c[np.minimum(j + w, len(c) - 1)] / m["e"].to_numpy() - 1)).mean() * 1e4 for w in (1, 5, 30)},
                      "gross_bp": m["bp_gross"].mean(), "net_bp": m["bp_net"].mean(),
                      "net_bp_maker0": mm_trades(sym, t, fills, 0.0)["bp_net"].mean(),
                      "net_r_maker0": mm_trades(sym, t, fills, 0.0)["r_net"].mean()})
    cat = lambda x: pd.concat(x, ignore_index=True)
    return {"main": cat(main), "nb": [cat(x) for x in nb], "ctl": [cat(c1), cat(c2)]}, pd.DataFrame(drift)


# ================================================================ 主程式

def standalone(ctx) -> tuple[list[dict], pd.DataFrame]:
    g, px, m = ctx["g"], dict(ctx["px"]), ctx["m"]
    for s in ("USL", "UNL"):
        if s not in px:
            px[s] = td.clean(td.raw(s))
            px[s].index = pd.DatetimeIndex(px[s].index)
    rng = lambda n: np.random.default_rng([SEED, *map(ord, n)])
    both = lambda s: {"BTCUSDT": s, "ETHUSDT": s}
    out = []

    def add(name, fn, args):
        main, ctl = fn(args[0], rng(name))
        out.append({"name": name, "main": main, "ctl": ctl, "nb": [fn(a, None)[0] for a in args[1:]]})
    paths = {K: hmm_path(btc_daily_returns(), K) for K in (2, 3, 4)}
    add("R1", lambda K, r: weekly(g, both(sgn(paths[K]["mu_next"])), rng=r), [2, 3, 4])
    q = {b: pd.read_csv(SHARED / f"binance_quarterly/{b}_1h.csv.gz", parse_dates=["time"]) for b in ("BTCUSDT", "ETHUSDT")}
    close = pd.DataFrame(g.c, g.days, g.syms)
    add("B1", lambda n, r: weekly(g, {b: sgn(basis_mom(close[b], q[b], n)) for b in q}, rng=r), [28, 14, 56])
    add("E1", lambda n, r: run_e1(px, n, r), [63, 21, 126])
    tot = pd.read_csv(SHARED / "defillama_stable/total.csv.gz")
    z = stable_z(pd.Series(tot["usd"].to_numpy(float), pd.to_datetime(tot["date"], utc=True)).asfreq("D").ffill())
    add("S1", lambda th, r: weekly(g, both(sgn(z, th)), rng=r), [1.0, 0.5, 1.5])
    chains = pd.read_csv(WORK / "chain_stables.csv.gz", index_col=0, parse_dates=True)
    out.append({"name": "S2"} | run_s2(m, chains))
    m1, drift = run_m1(rng("M1"))
    out.append({"name": "M1"} | m1)
    return out, drift


def frames_for(sym, iv):
    from denny_quant.pit_universe import fetch_symbol
    return fetch_symbol(sym, {"4H": "4h", "2H": "2h"}[iv])


def vegas(ctx, base) -> tuple[pd.DataFrame, pd.DataFrame, Book]:
    p = ctx["m"].p
    c = pd.DataFrame(p.close, p.days, p.syms)
    B = Book(base, ctx["m"], np.log(c / c.shift()))
    miss = set(B.b["symbol"]) - set(p.syms)
    assert not miss, miss
    B.safe = first_tp1(B.b, frames_for)
    ret = btc_daily_returns()
    p2, p3 = hmm_path(ret, 2), hmm_path(ret, 3)
    plan = {"V1": [v1(B), v1(B, 0.7), v1(B, 0.9), v1(B, n=60)], "V2": [v2(B), v2(B, 0.7), v2(B, 0.9), v2(B, n=14)],
            "V3": [v3(B, p2), v3(B, p2, 0.7), v3(B, p3)], "V4": [v4(B), v4(B, 30), v4(B, 126), v4(B, hi=1.0)],
            "V5": [v5(B), v5(B, 5), v5(B, 12)],
            "ref_max15": [skip_rule(B, lambda live, k: len(live) >= 15)],
            "ref_side8": [skip_rule(B, lambda live, k: sum(B.side[i] == B.side[k] for i in live) >= 8)], "ref_halt5": [halt5(B)]}
    mult = pd.DataFrame({k: v[0] for k, v in plan.items()})
    pd.concat([B.b[["symbol", "interval", "side", "time", "end", "r_net"]], mult], axis=1).to_csv(WORK / "vegas_mult.csv.gz", index=False)
    return pd.DataFrame([judge_v(k, B, v[0], v[1:]) for k, v in plan.items()]), stop_clusters(B), B


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("data", "run"))
    ap.add_argument("--baseline")
    a = ap.parse_args()
    if a.step == "data":
        return fetch_data()
    base = pd.read_csv(a.baseline, parse_dates=["time", "exit_t"])
    ctx = bp.context()
    save = lambda d, k: d.to_csv(OUTDIR / f"regime_flow_{k}_20270101.csv", index=False, float_format="%.5g")
    v, clusters, _ = vegas(ctx, base)
    save(v, "vegas")
    save(clusters, "stop_clusters")
    print(v.T.to_string(), clusters.to_string(), sep="\n", flush=True)
    res, drift = standalone(ctx)
    save(drift, "maker")
    rows, checks, years = [], [], []
    for r in res:
        g = bp.gate(r, base, FAMILY[r["name"]])
        rows.append(bp.summary(r, g, base))
        checks += [{"config": r["name"], "check": k, "status": c["status"], "value": c["value"], "detail": c["detail"]} for k, c in g["checks"].items()]
        m = bp.utc(r["main"])
        years += [{"config": r["name"], "year": y, "n": len(x), "net_r": x.mean()} for y, x in m.groupby(m["time"].dt.year)["r_net"]]
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in rows[-1].items()}, flush=True)
    for k, x in (("summary", rows), ("gate", checks), ("yearly", years)):
        save(pd.DataFrame(x), k)
    print(drift.round(3).to_string())


if __name__ == "__main__":
    main()
