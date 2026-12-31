"""短單高勝率的 M1／M2（LightGBM 預測做多贏／做空贏）。規格同 research/shortterm_1r.py。

特徵只用 T 以前收盤的資料；每季重訓，訓練樣本一定在該季開始前就已經出場。lightgbm 只在訓練時匯入。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research import shortterm_1r as m
from research.crypto_st_data import STEP

WINDOWS = {"5m": 1, "15m": 3, "1h": 12, "4h": 48, "12h": 144, "24h": 288, "72h": 864, "168h": 2016}
FEATURES = ([f"r{w}" for w in WINDOWS] + [f"x{w}" for w in WINDOWS] + [f"btc{w}" for w in ("1h", "4h", "24h", "168h")]
            + ["atr", "vol1_24", "vol24_7d", "dhi24", "dlo24", "dhi7d", "dlo7d", "dema"]
            + ["qrel", "tk1", "tk4", "tk24", "stk4", "stk24", "spot_um", "prem", "prem_dev", "fund_last", "fund_3d"]
            + ["oi1", "oi4", "oi24", "acct", "acct_d24", "top", "top_d24", "imb1", "imb5"]
            + ["rank1", "rank24", "up1", "up24", "hour", "dow"])
CROSS = ["rank1", "rank24", "up1", "up24"]
QUARTERS = [f"{y}Q{q}" for y in range(2023, 2027) for q in range(1, 5)]
MODELS = ("M1", "M2")
PARAMS = {"objective": "binary", "num_leaves": 31, "learning_rate": 0.03, "min_data_in_leaf": 2000, "feature_fraction": 0.6,
          "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10, "seed": 1, "deterministic": True, "force_row_wise": True,
          "num_threads": 4, "verbosity": -1}


def _ret(b, k: int) -> np.ndarray:
    """ret[j] = 到第 j 根收盤為止、k 根的漲跌。"""
    out = np.full(len(b.c), np.nan)
    out[k:] = b.c[k:] / b.c[:-k] - 1
    return out


def btc_returns(bars: list) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({w: _ret(b, k) for w, k in WINDOWS.items()}, index=b.t) for b in bars])


def _ema4h(b) -> np.ndarray:
    key = b.t // (4 * m.HOUR_MS)
    close = pd.Series(b.c).groupby(key).last()
    ema = close.ewm(span=144, adjust=False, min_periods=144).mean().to_numpy()
    pos = np.searchsorted(close.index.to_numpy(), key)
    done = (b.t + STEP) % (4 * m.HOUR_MS) == 0
    use = np.where(done, pos, pos - 1)
    return np.where(use >= 0, ema[np.maximum(use, 0)], np.nan)


def _sum(x: np.ndarray, k: int) -> np.ndarray:
    return pd.Series(x).rolling(k).sum().to_numpy()


def segment_features(b, i: np.ndarray, data: dict, btc: pd.DataFrame) -> dict[str, np.ndarray]:
    """i = 決策根（T = b.t[i]）。5 分 K 一律取第 i-1 根（含）以前。"""
    j, T = i - 1, b.t[i]
    out = {}
    own = {w: _ret(b, k)[j] for w, k in WINDOWS.items()}
    bt = btc.reindex(b.t[j])
    for w in WINDOWS:
        out[f"r{w}"] = own[w]
        out[f"x{w}"] = own[w] - bt[w].to_numpy()
    for w in ("1h", "4h", "24h", "168h"):
        out[f"btc{w}"] = bt[w].to_numpy()
    atr = b.atr[j]
    out["atr"] = atr
    r = pd.Series(_ret(b, 1))
    v1, v24, v7 = (r.rolling(k).std().to_numpy()[j] for k in (12, 288, 2016))
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vol1_24"], out["vol24_7d"] = v1 / v24, v24 / v7
        h, lo, c = pd.Series(b.h), pd.Series(b.l), b.c[j]
        for name, k in (("24", 288), ("7d", 2016)):
            out[f"dhi{name}"] = (c / h.rolling(k).max().to_numpy()[j] - 1) / atr
            out[f"dlo{name}"] = (c / lo.rolling(k).min().to_numpy()[j] - 1) / atr
        out["dema"] = (c / _ema4h(b)[j] - 1) / atr
        q1, q7 = _sum(b.q, 12)[j], _sum(b.q, 2016)[j]
        out["qrel"] = q1 / (q7 / 168)
        for name, k in (("tk1", 12), ("tk4", 48), ("tk24", 288)):
            q = _sum(b.q, k)[j]
            out[name] = (2 * _sum(b.b, k)[j] - q) / q
        # 每小時檔：只用標 T-1h（含）以前的列
        grid = np.arange(T.min() - 200 * m.HOUR_MS, T.max() + m.HOUR_MS, m.HOUR_MS) if len(T) else np.array([], int)
        at = np.searchsorted(grid, T - m.HOUR_MS)
        spot = data["spot"].reindex(grid)
        for name, k in (("stk4", 4), ("stk24", 24)):
            q = spot["q"].rolling(k).sum().to_numpy()[at]
            out[name] = (2 * spot["b"].rolling(k).sum().to_numpy()[at] - q) / q
        out["spot_um"] = spot["q"].rolling(24).sum().to_numpy()[at] / _sum(b.q, 288)[j]
        met = data["metrics"].reindex(grid)
        oi = met["oi"].to_numpy()
        for name, k in (("oi1", 1), ("oi4", 4), ("oi24", 24)):
            out[name] = oi[at] / oi[at - k] - 1
        for name, col in (("acct", "account_ratio"), ("top", "top_position_ratio")):
            x = met[col].to_numpy()
            out[name], out[f"{name}_d24"] = x[at], x[at] - x[at - 24]
        dep = data["depth"].reindex(grid)
        for name, k in (("imb1", 1), ("imb5", 5)):
            bid, ask = dep[f"p-{k}"].to_numpy()[at], dep[f"p{k}"].to_numpy()[at]
            out[name] = (bid - ask) / (bid + ask)
    p = pd.Series(b.p)
    out["prem"] = b.p[j]
    out["prem_dev"] = (p - p.shift(1).rolling(288, min_periods=200).mean()).to_numpy()[j]
    ft, fr = data["fund"]
    cum = np.r_[0.0, np.cumsum(fr)]
    end = np.searchsorted(ft, T, "left")  # 只算 T 之前已結算的
    out["fund_last"] = np.where(end > 0, fr[np.maximum(end - 1, 0)], np.nan)
    out["fund_3d"] = cum[end] - cum[np.searchsorted(ft, T - 3 * m.DAY_MS, "left")]
    out["hour"] = (T // m.HOUR_MS) % 24
    out["dow"] = (T // m.DAY_MS + 3) % 7
    return out


def symbol_features(sym: str, data: dict, btc: pd.DataFrame, members: dict, end: int | None = None) -> pd.DataFrame:
    end = m.END if end is None else end
    parts = []
    for s, b in enumerate(data["bars"]):
        i = np.flatnonzero(b.t % m.HOUR_MS == 0)
        i = i[i > 0]
        T = b.t[i]
        ok = b.real[i] & b.real[i - 1] & np.isfinite(b.atr[i - 1]) & (T >= m.START) & (T + m.CAP["M1"] * STEP <= end)
        ok &= m.in_pool(sym, T, members)
        i = i[ok]
        if not len(i):
            continue
        f = segment_features(b, i, data, btc)
        d = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()})
        parts.append(d.assign(symbol=sym, seg=s, i=i, t=b.t[i], atr_exact=b.atr[i - 1]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def add_cross(f: pd.DataFrame) -> pd.DataFrame:
    """同一時刻全池的橫向排名與上漲比例。"""
    g = f.groupby("t")
    for name, col in (("1", "r1h"), ("24", "r24h")):
        f[f"rank{name}"] = g[col].rank(pct=True).astype(np.float32)
        up = (f[col] > 0).astype(np.float32).where(f[col].notna())
        f[f"up{name}"] = up.groupby(f["t"]).transform("mean").astype(np.float32)
    return f


def feature_frame(coins: dict, members: dict) -> pd.DataFrame:
    btc = btc_returns(coins["BTCUSDT"]["bars"])
    parts = [symbol_features(s, d, btc, members) for s, d in coins.items()]
    return add_cross(pd.concat(parts, ignore_index=True))[["symbol", "seg", "i", "t", "atr_exact"] + FEATURES]


# ---------------------------------------------------------------- 標籤與滾動訓練

def symbol_labels(sym: str, bars: list, rows: pd.DataFrame, fund, models=MODELS, slip: float | None = None, end: int | None = None) -> dict:
    """每個樣本、每個模型、多空各模擬一次。回傳欄位 y_{cfg}_{side}（淨賺=1）、x_…（出場時間）、r_…。"""
    out = pd.DataFrame(index=rows.index)
    end = m.END if end is None else end
    for cfg in models:
        for side in (1, -1):
            y, te, r = (pd.Series(np.nan, index=rows.index) for _ in range(3))
            for s, g in rows.groupby("seg"):
                b = bars[s]
                g = g[g["t"] + m.CAP[cfg] * STEP <= end]
                if not len(g):
                    continue
                c = pd.DataFrame({"i": g["i"].to_numpy(), "x": g["i"].to_numpy() + m.CAP[cfg], "side": side,
                                  "d": m.stop_dist(cfg, g["atr_exact"])})
                tr = m.simulate(b, sym, c, fund, m.slip_of(cfg, sym) if slip is None else slip)
                y[g.index], te[g.index], r[g.index] = (tr["net_bp"] > 0).to_numpy(float), tr["t_exit"].to_numpy(), tr["r_net"].to_numpy()
            out[f"y_{cfg}_{side}"], out[f"x_{cfg}_{side}"], out[f"r_{cfg}_{side}"] = y, te, r
    return out


def train_mask(t_exit: np.ndarray, qstart: int) -> np.ndarray:
    return t_exit < qstart


def walk_forward(f: pd.DataFrame, labels: dict, quarters=QUARTERS, rounds: int = 400, min_leaf: int = 2000,
                 shuffle_seed: int | None = None, log: str = "", features: list | None = None, seed: int = 1,
                 extra: pd.DataFrame | None = None, periods: list | None = None, models: list | None = None):
    """labels = {side: (y, t_exit)}（y 可含 NaN = 沒有標籤）。回傳 {side: 每列的樣本外預測機率}。

    extra：另一批只預測、不訓練的列；給了就回傳 (pred, extra 的 pred)。periods = [(開始毫秒, 結束毫秒)] 取代 quarters。
    models：傳 list 進來會收下每個訓練好的模型。
    """
    import lightgbm as lgb
    features = FEATURES if features is None else features
    X = f[features].to_numpy(np.float32)
    t = f["t"].to_numpy()
    pred = {s: np.full(len(f), np.nan) for s in labels}
    if extra is not None:
        Xe, te_ = extra[features].to_numpy(np.float32), extra["t"].to_numpy()
        pred_e = {s: np.full(len(extra), np.nan) for s in labels}
    if periods is None:
        periods = [(m.ms(str(p.start_time.date())), m.ms(str((p + 1).start_time.date()))) for p in (pd.Period(q, "Q") for q in quarters)]
    for n, (a, z) in enumerate(periods):
        q = str(pd.Timestamp(a, unit="ms").to_period("Q"))
        test = (t >= a) & (t < z)
        test_e = None if extra is None else (te_ >= a) & (te_ < z)
        if not test.any() and (test_e is None or not test_e.any()):
            continue
        for side, (y, t_exit) in labels.items():
            y = np.asarray(y, float)
            tr = np.flatnonzero(train_mask(t_exit, a) & (t >= m.START) & np.isfinite(y))
            assert t_exit[tr].max() < a, "訓練樣本的出場時間必須早於測試季開始"
            target = y[tr]
            if shuffle_seed is not None:
                target = np.random.default_rng([shuffle_seed, n, side + 1]).permutation(target)
            model = lgb.train(PARAMS | {"min_data_in_leaf": min_leaf, "seed": seed}, lgb.Dataset(X[tr], label=target, feature_name=features),
                              num_boost_round=rounds)
            if test.any():
                pred[side][test] = model.predict(X[test])
            if test_e is not None and test_e.any():
                pred_e[side][test_e] = model.predict(Xe[test_e])
            if models is not None:
                models.append(model)
        if log:
            print(log, q, "train", len(tr), "test", int(test.sum()), flush=True)
    return pred if extra is None else (pred, pred_e)


def choose(p_long: np.ndarray, p_short: np.ndarray, be: np.ndarray, margin: float) -> np.ndarray:
    """機率 >= 打平勝率 + margin 個百分點才進；兩邊都符合選超出較多的。回傳 +1／-1／0。"""
    a, b = (np.nan_to_num(p - be - margin / 100, nan=-1.0) for p in (p_long, p_short))
    return np.where((a >= 0) & (a >= b), 1, np.where(b >= 0, -1, 0))


def auc(y: np.ndarray, p: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(p)
    y, r = y[ok], pd.Series(p[ok]).rank().to_numpy()
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def trade(f: pd.DataFrame, side: np.ndarray, cfg: str, coins: dict, slip: float | None = None, end: int | None = None) -> pd.DataFrame:
    """side != 0 的樣本照規則模擬，同一幣同時一張。"""
    k = np.flatnonzero((side != 0) & (f["t"].to_numpy() + m.CAP[cfg] * STEP <= (m.END if end is None else end)))
    c = f.iloc[k][["symbol", "seg", "i", "atr_exact"]].assign(side=side[k])
    parts = []
    for (sym, s), g in c.groupby(["symbol", "seg"]):
        cand = pd.DataFrame({"i": g["i"].to_numpy(), "x": g["i"].to_numpy() + m.CAP[cfg], "side": g["side"].to_numpy(),
                             "d": m.stop_dist(cfg, g["atr_exact"])})
        parts.append(m.simulate(coins[sym]["bars"][s], sym, cand, coins[sym]["fund"], m.slip_of(cfg, sym) if slip is None else slip))
    return m.one_at_a_time(m.concat(parts))


def deciles(cfg: str, p: np.ndarray, y: np.ndarray, be: np.ndarray, r: np.ndarray, side: np.ndarray) -> list[dict]:
    d = pd.DataFrame({"p": p, "y": y, "be": be, "r": r, "side": side}).dropna()
    out = []
    for name, g in (("all", d), ("long", d[d["side"] == 1]), ("short", d[d["side"] == -1])):
        q = pd.qcut(g["p"].rank(method="first"), 10, labels=False) + 1
        for k, x in g.groupby(q):
            out.append({"cfg": cfg, "side": name, "decile": int(k), "n": len(x), "p_min": x["p"].min(), "p_max": x["p"].max(),
                        "p_mean": x["p"].mean(), "win": x["y"].mean(), "be_win": x["be"].mean(), "r_net": x["r"].mean()})
    return out


# ---------------------------------------------------------------- 主程式

def _load_coin(sym: str) -> dict:
    return {"bars": m.load(sym), "fund": m.funding(sym)} | {k: m.hour_frame(sym, k) for k in ("metrics", "depth", "spot")}


def _job(arg):
    sym, members = arg
    data = _load_coin(sym)
    f = symbol_features(sym, data, btc_returns(m.load("BTCUSDT")), members)
    if not len(f):
        return None
    return pd.concat([f, symbol_labels(sym, data["bars"], f, data["fund"])], axis=1)


def shuffle_rows(f, real_side, shuf, be, coins, y, p_real) -> list[dict]:
    """打亂標籤的 M1：(a) 原門檻；(b) 每季取「超出打平最多」的前 N 個，N = 真模型該季的訊號數。"""
    cfg = "M1"
    th = choose(shuf[1], shuf[-1], be, m.PARAM[cfg][0])
    quarter = pd.to_datetime(f["t"], unit="ms").dt.to_period("Q").astype(str).to_numpy()
    ex_l, ex_s = (np.nan_to_num(shuf[s] - be, nan=-np.inf) for s in (1, -1))
    best = np.maximum(ex_l, ex_s)
    matched = np.zeros(len(f), int)
    for q in np.unique(quarter):
        k = np.flatnonzero((quarter == q) & np.isfinite(best))
        n = int((real_side[quarter == q] != 0).sum())
        if n and len(k):
            k = k[np.argsort(-best[k], kind="stable")[:n]]
            matched[k] = np.where(ex_l[k] >= ex_s[k], 1, -1)
    rows = []
    both = lambda p: auc(np.r_[y[1], y[-1]], np.r_[p[1], p[-1]])
    for name, side, p in (("real", real_side, p_real), ("shuffled_same_threshold", th, shuf), ("shuffled_top_matched", matched, shuf)):
        tr = trade(f, side, cfg, coins)
        cost = ((tr["gross_bp"] - tr["net_bp"]) / 1e4 / tr["d"]).mean() if len(tr) else np.nan
        rows.append({"model": name, "auc": both(p), "n_signals": int((side != 0).sum()), "n_trades": len(tr),
                     "win": (tr["net_bp"] > 0).mean() if len(tr) else np.nan,
                     "gross_r": (tr["gross_bp"] / 1e4 / tr["d"]).mean() if len(tr) else np.nan,
                     "cost_r": cost, "r_net": tr["r_net"].mean() if len(tr) else np.nan,
                     "net_bp": tr["net_bp"].mean() if len(tr) else np.nan})
    return rows


def run() -> dict[str, pd.DataFrame]:
    members = m.read_pool()
    syms = sorted(s for s in members if m.npz_path(s, "crypto_st").exists())
    with ProcessPoolExecutor(4) as ex:
        parts = [x for x in ex.map(_job, [(s, members) for s in syms]) if x is not None]
    f = add_cross(pd.concat(parts, ignore_index=True))
    del parts
    f = f.sort_values(["t", "symbol"], ignore_index=True)
    print(f"M 組樣本 {len(f)} 列（{f['symbol'].nunique()} 個幣）", flush=True)
    cov = f.assign(year=pd.to_datetime(f["t"], unit="ms").dt.year).groupby("year")[FEATURES].apply(lambda x: x.notna().mean())
    m.TRADES.mkdir(parents=True, exist_ok=True)
    cov.T.to_csv(m.OUT / f"st1r_coverage_{m.STAMP}.csv", float_format="%.3f")
    coins = {s: {"bars": m.load(s), "fund": m.funding(s)} for s in f["symbol"].unique()}
    slip = np.where(f["symbol"].isin(m.MAJORS), 1e-4, 3e-4)
    books, dec = {}, []
    for cfg in MODELS:
        y = {s: f[f"y_{cfg}_{s}"].to_numpy(float) for s in (1, -1)}
        labels = {s: (y[s], f[f"x_{cfg}_{s}"].to_numpy(float)) for s in (1, -1)}
        pred = walk_forward(f, labels, log=cfg)
        be = m.breakeven(m.stop_dist(cfg, f["atr_exact"]), slip)
        for par in m.PARAM[cfg]:
            books[f"{cfg}|{par}"] = trade(f, choose(pred[1], pred[-1], be, par), cfg, coins)
        dec += deciles(cfg, np.r_[pred[1], pred[-1]], np.r_[y[1], y[-1]], np.r_[be, be],
                       np.r_[f[f"r_{cfg}_1"].to_numpy(), f[f"r_{cfg}_-1"].to_numpy()], np.r_[np.ones(len(f)), -np.ones(len(f))])
        keep = f[["symbol", "t"]].assign(p_long=pred[1], p_short=pred[-1], be=be)
        keep[np.isfinite(pred[1])].to_csv(m.TRADES / f"{cfg}_pred.csv.gz", index=False, float_format="%.5g")
        if cfg == "M1":
            shuf = walk_forward(f, labels, shuffle_seed=20261230, log="shuffle")
            rows = shuffle_rows(f, choose(pred[1], pred[-1], be, m.PARAM[cfg][0]), shuf, be, coins, y, pred)
            d = pd.DataFrame(rows)
            d.to_csv(m.OUT / f"st1r_shuffle_{m.STAMP}.csv", index=False, float_format="%.5g")
            print(d.round(4).to_string(index=False), flush=True)
    d = pd.DataFrame(dec)
    d.to_csv(m.OUT / f"st1r_ml_deciles_{m.STAMP}.csv", index=False, float_format="%.5g")
    print(d.round(4).to_string(index=False), flush=True)
    return books
