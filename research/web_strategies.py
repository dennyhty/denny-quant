"""網路上近期常被推薦的 5 個策略家族共 10 組（事先登記：reports/signals/prereg_web_strategies_20261129.md）的信號與出場模擬。

只做研究，不碰實盤。所有信號只用訊號 K 棒收盤以前的資料；進場在該收盤；出場從下一根開始檢查
（同一根同時碰到止損與目標算止損；開盤跳空越過止損就用開盤價）。手續費每邊 0.05%，滑價分級與資金費率由
grid_trading.costs.apply_costs 統一加（配對交易兩條腿各算，見 w1_trades）。進場條件：30 日平均日成交額 >= 3,000 萬 U。

規格模糊處的選擇（最字面的讀法），全部記在這裡：
- W1 配對：y = 代號字母序在前的那一支，x = 在後的那一支；log 價 OLS（含截距）、z = 最後一根殘差 / 窗內殘差標準差
  （ddof=0）。ADF 用 Engle-Granger（殘差 ADF、1 階差分落後、無截距，p 值用 MacKinnon N=2，和 statsmodels.coint
  maxlag=1 autolag=None 一致）。進場時固定 (a, b, sigma) 並在持有期間用這組固定參數算 z（z 回 0 = s*z <= 0，
  停損 s*z >= 3.5，都以 4H 收盤判斷，成交在該收盤）；最多持有 L/2 根，滿了以收盤平倉。只在 2 <= |z| < 3.5 進場。
  部位：y 腿名目 1、x 腿名目 |b|（log 價避險比例近似名目比例），方向相反。R 分母 D = (3.5 - |z0|) * sigma0
  （以 y 腿名目為 1 的報酬單位）。每個配對同一時間一張；同一個幣可以同時在不同配對裡。配對只在該月兩個幣都在
  「時點成交額前 20 名」且進場時兩腿 30 日均成交額 >= 3,000 萬時進場；進場後即使掉出前 20 名也持有到出場。
  side = +1 表示做多價差（z0 < 0：買 y 賣 x）。隨機基準：同一個配對、同一年、同一個月池內的隨機 4H 棒，方向取
  該棒 z 的均值回歸方向（z>0 做空價差），不要求 |z| >= 2 與 ADF，同樣的出場與 R 定義（|z0| >= 3.5 的棒不抽）。
- W2：BTC 1H 報酬 = 收盤對前一根收盤；門檻 = 過去 720 根（不含當根）標準差的 2 倍且 >= 1%。山寨 = 池內除 BTC 外的
  所有永續（含 ETH）。β = 過去 720 根（不含當根）每小時報酬的 cov/var（至少 500 筆）。殘差 = 山寨報酬 - β x BTC 報酬。
  BTC 漲取殘差最低的 5 個做多、BTC 跌取殘差最高的 5 個做空。ATR(1H) = Wilder 14。持有 H 根後以第 H 根收盤平倉。
  同一個幣同時只一張。隨機基準：同樣的大動小時、同方向、從合格的山寨裡隨機挑 5 個（20 次）。
- W3：週一區間用 1H 資料（需完整 24 根）；4H 棒由 1H 重取樣（UTC 00/04/..，需 4 根齊全），週二 00:00 到週日 24:00 共 36 根，
  缺根的週跳過。W3a：第一根 4H 收盤站上週一高點做多（跌破低點做空），停損週一中點，目標 = 1R，週日 24:00 前沒出場以最後
  一根 1H 收盤平倉。W3b：4H 棒最低價 < 週一低點為「刺破」；刺破當根（含）之後第一根 4H 收盤 > 週一低點為「收回」，
  進場在該收盤；停損 = 刺破起到收回那根的最低價；目標 = 週一高點（進場價必須 < 目標）；高點鏡像。每幣每週每方向最多 1 筆，
  兩個方向可同時持有。隨機基準：每週隨機一根 4H 棒（週二到週六）、隨機方向進場，停損 =
  進場價往不利方向「週一區間一半」的距離（W3a 目標 1R、W3b 目標對側同距離），出場同樣到週日收盤；每幣每週每次抽籤
  1 筆（20 次），不管該週有沒有真實訊號。
- W4：只做 BTC、ETH 多單；日線由 1h 重取樣（UTC）；ATR(1D) = Wilder 14，停損 = 進場價 - 1.5 ATR（用進場前一棒的 ATR），
  以日線最低價判斷。W4a：週日收盤進場、週一收盤出場（停損只看週一那根）。W4b：每月最後一天 00:00（= 前一天收盤）進場，
  次月 3 日收盤（共 4 根日線）出場。隨機基準：BTC、ETH 各隨機日進場，持有 1 根（W4a）／4 根（W4b），同停損，20 次。
- W5：日線 BTC、ETH，收盤 > 前 N 天（不含當天）最高收盤 = 創 N 日新高（空單鏡像）。追蹤停損 = 最近 floor(N/2) 天
  （含當天）的最低價（空單最高價），收盤後更新並且只往有利方向移，下一根開始檢查。進場時停損不得在進場價之外。
  還沒出場就到資料結尾的單丟掉。隨機基準：每筆真實單換成同一個幣同一年同方向的隨機一天進場，同樣的追蹤停損。
  波動目標版（資訊用）：9 條腿等權、BTC ETH 各一半、近 30 天已實現波動目標年化 25%、槓桿上限 2、扣每邊 0.05% 手續費與滑價，
  不含資金費率。
"""

from __future__ import annotations

import math
import zlib
from functools import lru_cache

import numpy as np
import pandas as pd
from numba import njit
from statsmodels.tsa.adfvalues import mackinnonp

from grid_trading.costs import funding_r_many, fetch_funding, slippage_bps
from grid_trading.pit_universe import coin_of, fetch_symbol
from research.candidates_common import FEE, wilder_atr

ADV_MIN = 30e6
H1 = pd.Timedelta(hours=1)
H4 = pd.Timedelta(hours=4)
DAY = pd.Timedelta(days=1)
NS = {"ns": "datetime64[ns]"}


def ns(t) -> np.ndarray:
    """時間（tz-aware 的 DatetimeIndex / Series）-> int64 奈秒（UTC）。"""
    idx = pd.DatetimeIndex(pd.to_datetime(t, utc=True))
    return idx.tz_localize(None).values.astype("datetime64[ns]").astype("int64")


def ts(a) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(np.asarray(a, dtype="int64").astype("datetime64[ns]")).tz_localize("UTC")


@njit(cache=True)
def walk(o, h, l, c, i, side, stop, target, last):
    """逐筆交易從 i+1 檢查到 last（含）。kind：1 止損、2 目標、3 到期收盤。回傳出場棒、出場價、kind。"""
    n = len(i)
    jx = np.empty(n, np.int64)
    px = np.empty(n)
    kd = np.empty(n, np.int64)
    for k in range(n):
        s, st, tg = side[k], stop[k], target[k]
        e = -1
        p = 0.0
        kk = 0
        for j in range(i[k] + 1, last[k] + 1):
            if s > 0:
                if o[j] <= st:
                    e, p, kk = j, o[j], 1
                    break
                if l[j] <= st:
                    e, p, kk = j, st, 1
                    break
                if tg == tg and h[j] >= tg:
                    e, p, kk = j, tg, 2
                    break
            else:
                if o[j] >= st:
                    e, p, kk = j, o[j], 1
                    break
                if h[j] >= st:
                    e, p, kk = j, st, 1
                    break
                if tg == tg and l[j] <= tg:
                    e, p, kk = j, tg, 2
                    break
        if e < 0:
            e = last[k]
            p = c[e]
            kk = 3
        jx[k], px[k], kd[k] = e, p, kk
    return jx, px, kd


def rows(sym, side, t_entry, t_exit, entry, px, dist, adv, i, j, kind) -> pd.DataFrame:
    """出場價 -> 逐筆交易表（r 含手續費，滑價與資金費率由 apply_costs 加）。dist = 1R 的價格距離。"""
    risk_pct = dist / entry
    r = side * (px - entry) / dist - 2 * FEE / risk_pct
    return pd.DataFrame({"symbol": sym, "coin": coin_of(sym), "side": side.astype(int), "time": t_entry, "exit_t": t_exit,
                         "r": r, "risk_pct": risk_pct, "adv_usdt": adv, "i": i, "j": j, "kind": kind})


# ---------------------------------------------------------------- 資料

@lru_cache(maxsize=64)
def load(sym: str, interval: str) -> dict:
    d = fetch_symbol(sym, interval)
    c = d["close"].to_numpy(float)
    per_day = {"1h": 24, "4h": 6}[interval]
    qv = pd.Series(d["volume"].to_numpy(float) * c)
    return {"t": ns(d["time"]), "o": d["open"].to_numpy(float), "h": d["high"].to_numpy(float),
            "l": d["low"].to_numpy(float), "c": c, "v": d["volume"].to_numpy(float),
            "adv": (qv.rolling(30 * per_day, min_periods=per_day).sum() / 30).to_numpy(),
            "atr": wilder_atr(d["high"], d["low"], c, 14)}


def daily(sym: str) -> dict:
    """UTC 日線（由 1h 重取樣，一天要 24 根齊全）。"""
    d = fetch_symbol(sym, "1h")
    s = d.set_index("time")
    g = s.resample("1D")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum(), "n": g["close"].count()})
    out["qv"] = (s["volume"] * s["close"]).resample("1D").sum()
    out = out[out["n"] == 24]
    c = out["close"].to_numpy(float)
    return {"t": ns(out.index), "o": out["open"].to_numpy(float), "h": out["high"].to_numpy(float),
            "l": out["low"].to_numpy(float), "c": c, "date": out.index,
            "adv": (out["qv"].rolling(30, min_periods=5).mean()).to_numpy(),
            "atr": wilder_atr(out["high"], out["low"], c, 14)}


# ---------------------------------------------------------------- W2：BTC 領先山寨落後

W2_CFG = {"W2a": {"H": 2}, "W2b": {"H": 6}}
W2_WIN = 720


def w2_events() -> dict:
    """BTC 大動的小時：回傳 index（BTC 的 1h 時間）、報酬序列、事件（位置、方向）。"""
    d = fetch_symbol("BTCUSDT", "1h")
    c = pd.Series(d["close"].to_numpy(float), index=pd.DatetimeIndex(d["time"]))
    r = c.pct_change()
    sd = r.rolling(W2_WIN, min_periods=500).std().shift(1)
    ev = (r.abs() >= 2 * sd) & (r.abs() >= 0.01)
    pos = np.flatnonzero(ev.to_numpy())
    return {"index": c.index, "ret": r, "pos": pos, "dir": np.sign(r.to_numpy()[pos]).astype(int)}


def w2_symbol(args) -> pd.DataFrame | None:
    """一個山寨：每個事件小時的殘差、資格、兩種持有時間（H=2、6）的模擬結果。"""
    sym, ev_idx, ev_ret, ev_pos, ev_dir, pool = args
    if sym == "BTCUSDT":
        return None
    a = load(sym, "1h")
    idx = pd.DatetimeIndex(ev_idx)
    s = pd.Series(a["c"], index=ts(a["t"]))
    cl = s.reindex(idx)
    r = cl.pct_change()
    cov = r.rolling(W2_WIN, min_periods=500).cov(ev_ret)
    var = ev_ret.rolling(W2_WIN, min_periods=500).var()
    beta = (cov / var).shift(1)
    resid = (r - beta * ev_ret).to_numpy()[ev_pos]
    # 山寨自己的 K 棒位置
    t_ev = ns(idx[ev_pos])
    pos = np.searchsorted(a["t"], t_ev)
    pos = np.where((pos < len(a["t"])) & (a["t"][np.minimum(pos, len(a["t"]) - 1)] == t_ev), pos, -1)
    ok = (pos >= 0) & np.isfinite(resid)
    if not ok.any():
        return None
    pos_ok = pos[ok]
    ent_t = ts(a["t"][pos_ok]) + H1
    month = ent_t.strftime("%Y-%m")
    in_pool = np.fromiter(((sym, m) in pool for m in month), bool, len(month))
    adv = a["adv"][pos_ok]
    atr = a["atr"][pos_ok]
    entry = a["c"][pos_ok]
    side = ev_dir[ok]
    dist = 1.5 * atr
    good = in_pool & (adv >= ADV_MIN) & np.isfinite(dist) & (dist > 0) & (pos_ok + 7 < len(a["t"]))
    if not good.any():
        return None
    out = []
    for name, cfg in W2_CFG.items():
        H = cfg["H"]
        i = pos_ok[good]
        sd_ = side[good]
        stop = entry[good] - sd_ * dist[good]
        last = i + H
        jx, px, kd = walk(a["o"], a["h"], a["l"], a["c"], i, sd_, stop, np.full(len(i), np.nan), last)
        t_exit = ts(a["t"][jx]) + H1
        df = rows(sym, sd_, ent_t[good], t_exit, entry[good], px, dist[good], adv[good], i, jx, kd)
        df["config"] = name
        df["resid"] = resid[ok][good]
        df["event"] = np.flatnonzero(ok)[good]
        out.append(df)
    return pd.concat(out, ignore_index=True)


def w2_select(raw: pd.DataFrame, config: str, rng=None, k: int = 5) -> pd.DataFrame:
    """每個事件選 k 個：真實 = 殘差最落後的（BTC 漲取最低、跌取最高）；rng 給定 = 隨機挑。"""
    df = raw[raw["config"] == config]
    if rng is None:
        key = np.where(df["side"] > 0, df["resid"], -df["resid"])
        df = df.assign(_k=key).sort_values(["event", "_k"], kind="stable")
    else:
        df = df.assign(_k=rng.random(len(df))).sort_values(["event", "_k"], kind="stable")
    return df.groupby("event").head(k).drop(columns="_k").reset_index(drop=True)


# ---------------------------------------------------------------- W3：週一區間

W3_CFG = {"W3a": {"mode": "breakout"}, "W3b": {"mode": "reclaim"}}


def w3_symbol(args) -> dict | None:
    """一個幣：W3a、W3b 的真實交易和隨機基準（每週一筆）。"""
    sym, pool, seed, draws = args
    a = load(sym, "1h")
    t = ts(a["t"])
    if len(t) < 24 * 30:
        return None
    s = pd.DataFrame({"open": a["o"], "high": a["h"], "low": a["l"], "close": a["c"]}, index=t)
    r4 = s.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    n4 = s["close"].resample("4h").count()
    r4 = r4[n4 == 4]
    rd = s.resample("1D").agg({"high": "max", "low": "min"})
    nd = s["close"].resample("1D").count()
    rd = rd[(nd == 24) & (rd.index.dayofweek == 0)]
    t4 = ns(r4.index)
    h4, l4, c4 = r4["high"].to_numpy(), r4["low"].to_numpy(), r4["close"].to_numpy()
    tn = a["t"]
    rng = np.random.default_rng(seed + (zlib.crc32(sym.encode()) % 10_000))

    def pos1h(x):
        p = np.searchsorted(tn, x)
        return p if p < len(tn) and tn[p] == x else -1

    prop = {"W3a": [], "W3b": []}
    rnd = {"W3a": [], "W3b": []}   # (draw, i, last, side, stop, target)
    for mon, row in rd.iterrows():
        tue, end = ns([mon + DAY])[0], ns([mon + 7 * DAY])[0]
        lo, hi = np.searchsorted(t4, tue), np.searchsorted(t4, end)
        if hi - lo != 36:
            continue
        # 該週（週二到週日）的月份有一端在池內才繼續
        if (sym, (mon + DAY).strftime("%Y-%m")) not in pool and (sym, (mon + 6 * DAY).strftime("%Y-%m")) not in pool:
            continue
        H, L = row["high"], row["low"]
        M = (H + L) / 2
        hh, ll, cc = h4[lo:hi], l4[lo:hi], c4[lo:hi]
        last = pos1h(end - 3_600 * 10 ** 9)
        if last < 0:
            continue

        def entry_idx(k):
            close_t = t4[lo + k] + 4 * 3_600 * 10 ** 9
            return pos1h(close_t - 3_600 * 10 ** 9)

        # W3a
        kl = np.flatnonzero(cc > H)
        ks = np.flatnonzero(cc < L)
        for k, sd in ((kl[0] if len(kl) else None, 1), (ks[0] if len(ks) else None, -1)):
            if k is None:
                continue
            i = entry_idx(k)
            if i < 0 or i >= last:
                continue
            prop["W3a"].append((i, last, sd, M, np.nan, ("tgt1r",)))
        # W3b
        for sd in (1, -1):
            pierce = np.flatnonzero(ll < L) if sd > 0 else np.flatnonzero(hh > H)
            if not len(pierce):
                continue
            k0 = pierce[0]
            rec = np.flatnonzero(cc[k0:] > L) if sd > 0 else np.flatnonzero(cc[k0:] < H)
            if not len(rec):
                continue
            k = k0 + rec[0]
            i = entry_idx(k)
            if i < 0 or i >= last:
                continue
            stop = ll[k0:k + 1].min() if sd > 0 else hh[k0:k + 1].max()
            tgt = H if sd > 0 else L
            e = cc[k]
            if not ((sd > 0 and stop < e < tgt) or (sd < 0 and tgt < e < stop)):
                continue
            prop["W3b"].append((i, last, sd, stop, tgt, ()))
        # 隨機基準：每週隨機一根 4H 棒（週二到週六開盤的，保證後面還有棒）、隨機方向，目標/停損距離 = 週一區間一半
        for dr in range(draws):
            k = int(rng.integers(0, 30))
            i = entry_idx(k)
            if i < 0 or i >= last:
                continue
            sd = int(rng.choice([-1, 1]))
            e = c4[lo + k]
            half = (H - L) / 2
            if half <= 0:
                continue
            rnd["W3a"].append((dr, i, last, sd, e - sd * half, np.nan, "tgt1r"))
            rnd["W3b"].append((dr, i, last, sd, e - sd * half, e + sd * half, ""))
    res = {}
    for name in ("W3a", "W3b"):
        res[name] = _w3_sim(sym, a, prop[name], name)
        res[name + "_rnd"] = _w3_sim_rnd(sym, a, rnd[name], name)
    return res


def _w3_sim(sym, a, prop, name):
    if not prop:
        return None
    i = np.array([p[0] for p in prop])
    last = np.array([p[1] for p in prop])
    sd = np.array([p[2] for p in prop])
    stop = np.array([p[3] for p in prop], float)
    tgt = np.array([p[4] for p in prop], float)
    entry = a["c"][i]
    dist = np.abs(entry - stop)
    if name == "W3a":
        tgt = entry + sd * dist
    ok = dist > 0
    i, last, sd, stop, tgt, entry, dist = (x[ok] for x in (i, last, sd, stop, tgt, entry, dist))
    if not len(i):
        return None
    jx, px, kd = walk(a["o"], a["h"], a["l"], a["c"], i, sd, stop, tgt, last)
    return rows(sym, sd, ts(a["t"][i]) + H1, ts(a["t"][jx]) + H1, entry, px, dist, a["adv"][i], i, jx, kd)


def _w3_sim_rnd(sym, a, prop, name):
    if not prop:
        return None
    dr = np.array([p[0] for p in prop])
    i = np.array([p[1] for p in prop])
    last = np.array([p[2] for p in prop])
    sd = np.array([p[3] for p in prop])
    stop = np.array([p[4] for p in prop], float)
    tgt = np.array([p[5] for p in prop], float)
    entry = a["c"][i]
    dist = np.abs(entry - stop)
    if name == "W3a":
        tgt = entry + sd * dist
    jx, px, kd = walk(a["o"], a["h"], a["l"], a["c"], i, sd, stop, tgt, last)
    df = rows(sym, sd, ts(a["t"][i]) + H1, ts(a["t"][jx]) + H1, entry, px, dist, a["adv"][i], i, jx, kd)
    df["symbol_draw"] = dr
    return df


# ---------------------------------------------------------------- W4：日曆

W4_CFG = {"W4a": {"hold": 1}, "W4b": {"hold": 4}}
CAL_SYMS = ("BTCUSDT", "ETHUSDT")


def w4_trades(cfg: str, rng=None, draws: int = 0):
    """真實（rng=None）或隨機（draws 次，每次每個幣的筆數 = 真實筆數）。"""
    out = []
    for sym in CAL_SYMS:
        d = daily(sym)
        n = len(d["t"])
        dates = d["date"]
        if rng is None:
            if cfg == "W4a":
                sig = np.flatnonzero((dates.dayofweek == 6) & (np.arange(n) + 1 < n))   # 週日收盤進場
                ent, start, last = sig, sig + 1, sig + 1
            else:
                nxt = dates + DAY
                m = np.flatnonzero((nxt.month != dates.month) & (np.arange(n) >= 20))    # 當月最後一天
                m = m[m + 3 < n]
                ent, start, last = m - 1, m, m + 3
            groups = [(0, ent, start, last)]
        else:
            real = w4_trades(cfg)
            cnt = int((real["symbol"] == sym).sum())
            hold = W4_CFG[cfg]["hold"]
            groups = []
            for k in range(draws):
                ent = np.sort(rng.integers(20, n - hold - 1, cnt))
                groups.append((k, ent, ent + 1, ent + hold))
        for k, ent, start, last in groups:
            e = d["c"][ent]
            dist = 1.5 * d["atr"][ent]
            ok = np.isfinite(dist) & (dist > 0) & (ent >= 14)
            ent, start, last, e, dist = (x[ok] for x in (ent, start, last, e, dist))
            side = np.ones(len(ent), int)
            jx, px, kd = walk(d["o"], d["h"], d["l"], d["c"], ent, side, e - dist, np.full(len(ent), np.nan), last)
            df = rows(sym, side, ts(d["t"][ent]) + DAY, ts(d["t"][jx]) + DAY, e, px, dist, d["adv"][ent], ent, jx, kd)
            df["symbol_draw"] = k
            out.append(df)
    df = pd.concat(out, ignore_index=True)
    return df if rng is not None else df.drop(columns="symbol_draw")


# ---------------------------------------------------------------- W5：趨勢集成

W5_N = (5, 10, 20, 30, 60, 90, 150, 250, 360)
W5_CFG = {"W5a": {"short": False}, "W5b": {"short": True}}


@njit(cache=True)
def _w5_leg(o, h, l, c, hi_prev, lo_prev, low_half, high_half, short_ok, start):
    n = len(c)
    mx = n
    ei = np.empty(mx, np.int64)
    es = np.empty(mx, np.int64)
    s0 = np.empty(mx)
    xj = np.empty(mx, np.int64)
    xp = np.empty(mx)
    m = 0
    k = start
    while k < n - 1:
        sd = 0
        if c[k] > hi_prev[k]:
            sd = 1
        elif short_ok and c[k] < lo_prev[k]:
            sd = -1
        if sd == 0:
            k += 1
            continue
        stop = low_half[k] if sd > 0 else high_half[k]
        if (sd > 0 and not stop < c[k]) or (sd < 0 and not stop > c[k]) or stop != stop:
            k += 1
            continue
        stop0 = stop
        e = -1
        p = 0.0
        for j in range(k + 1, n):
            if sd > 0:
                if o[j] <= stop:
                    e, p = j, o[j]
                    break
                if l[j] <= stop:
                    e, p = j, stop
                    break
                if low_half[j] > stop:
                    stop = low_half[j]
            else:
                if o[j] >= stop:
                    e, p = j, o[j]
                    break
                if h[j] >= stop:
                    e, p = j, stop
                    break
                if high_half[j] < stop:
                    stop = high_half[j]
        if e < 0:
            break
        ei[m], es[m], s0[m], xj[m], xp[m] = k, sd, stop0, e, p
        m += 1
        k = e   # 出場當天收盤就可以再進場
    return ei[:m], es[:m], s0[:m], xj[:m], xp[:m]


def w5_signals(d: dict, N: int):
    c = pd.Series(d["c"])
    hi_prev = c.rolling(N).max().shift(1).to_numpy()
    lo_prev = c.rolling(N).min().shift(1).to_numpy()
    half = max(1, N // 2)
    low_half = pd.Series(d["l"]).rolling(half).min().to_numpy()
    high_half = pd.Series(d["h"]).rolling(half).max().to_numpy()
    return hi_prev, lo_prev, low_half, high_half


def w5_trades(short_ok: bool, rng=None, draws: int = 0, real: pd.DataFrame | None = None):
    """真實交易，或隨機基準（rng 給定：每筆真實單換成同幣同年同方向的隨機一天進場）。同時回傳每條腿的日報酬（真實才有）。"""
    out, legs = [], {}
    for sym in CAL_SYMS:
        d = daily(sym)
        n = len(d["t"])
        dates = d["date"]
        for N in W5_N:
            hi_prev, lo_prev, low_half, high_half = w5_signals(d, N)
            start = max(N, 1)
            if rng is None:
                ei, es, s0, xj, xp = _w5_leg(d["o"], d["h"], d["l"], d["c"], hi_prev, lo_prev, low_half, high_half,
                                             short_ok, start)
                groups = [(0, ei, es, s0, xj, xp)]
            else:
                g = real[(real["symbol"] == sym) & (real["N"] == N)]
                groups = []
                for k in range(draws):
                    ei, es = [], []
                    for y, sd in zip(g["time"].dt.year, g["side"]):
                        cand = np.flatnonzero((dates.year == y - 0) & (np.arange(n) >= N) & (np.arange(n) < n - 2))
                        if len(cand):
                            ei.append(int(rng.choice(cand)))
                            es.append(int(sd))
                    ei, es = np.array(ei, int), np.array(es, int)
                    s0 = np.where(es > 0, low_half[ei], high_half[ei]) if len(ei) else np.array([])
                    # 逐筆跑追蹤停損
                    xj, xp, keep = [], [], []
                    for q, (i0, sd, st) in enumerate(zip(ei, es, s0)):
                        if not np.isfinite(st) or (sd > 0 and not st < d["c"][i0]) or (sd < 0 and not st > d["c"][i0]):
                            continue
                        e, p = _trail_one(d, low_half, high_half, int(i0), int(sd), float(st))
                        if e < 0:
                            continue
                        keep.append(q)
                        xj.append(e)
                        xp.append(p)
                    keep = np.array(keep, int)
                    groups.append((k, ei[keep], es[keep], s0[keep], np.array(xj, int), np.array(xp)))
            for k, ei, es, s0, xj, xp in groups:
                if not len(ei):
                    continue
                entry = d["c"][ei]
                dist = np.abs(entry - s0)
                df = rows(sym, es, ts(d["t"][ei]) + DAY, ts(d["t"][xj]) + DAY, entry, xp, dist, d["adv"][ei], ei, xj,
                          np.ones(len(ei), int))
                df["N"] = N
                df["symbol_draw"] = k
                out.append(df)
                if rng is None:
                    # 每條腿的日報酬（含進出場成本），資訊用
                    ret = np.zeros(n)
                    cost = (FEE + slippage_bps(1e10) / 1e4)
                    for a_, sd, e_, p_ in zip(ei, es, xj, xp):
                        if e_ - a_ > 1:
                            ret[a_ + 1:e_] += sd * (d["c"][a_ + 1:e_] / d["c"][a_:e_ - 1] - 1)
                        ret[e_] += sd * (p_ / d["c"][e_ - 1] - 1)
                        ret[a_] -= cost
                        ret[e_] -= cost
                    legs[(sym, N)] = pd.Series(ret, index=dates)
    df = pd.concat(out, ignore_index=True)
    if rng is None:
        return df.drop(columns="symbol_draw"), legs
    return df


def _trail_one(d, low_half, high_half, i0, sd, stop):
    n = len(d["c"])
    for j in range(i0 + 1, n):
        if sd > 0:
            if d["o"][j] <= stop:
                return j, d["o"][j]
            if d["l"][j] <= stop:
                return j, stop
            stop = max(stop, low_half[j])
        else:
            if d["o"][j] >= stop:
                return j, d["o"][j]
            if d["h"][j] >= stop:
                return j, stop
            stop = min(stop, high_half[j])
    return -1, 0.0


def w5_voltarget(legs: dict, target: float = 0.25, cap: float = 2.0, win: int = 30) -> dict:
    """資訊用：9 條腿等權、BTC ETH 各半，近 30 天已實現波動（落後一天）目標年化 25%，槓桿上限 2。"""
    per = {}
    for sym in CAL_SYMS:
        per[sym] = pd.concat([legs[(sym, N)] for N in W5_N if (sym, N) in legs], axis=1).mean(axis=1)
    raw = 0.5 * (per[CAL_SYMS[0]] + per[CAL_SYMS[1]])
    vol = raw.rolling(win, min_periods=win).std().shift(1) * math.sqrt(365)
    lev = (target / vol).clip(upper=cap)
    scaled = (raw * lev).dropna()
    first = scaled.index[0]
    raw = raw[raw.index >= first]

    def summ(x):
        eq = (1 + x).cumprod()
        yrs = len(x) / 365
        return {"ann_ret": float(eq.iloc[-1] ** (1 / yrs) - 1), "sharpe": float(x.mean() / x.std() * math.sqrt(365)),
                "max_dd": float((eq / eq.cummax() - 1).min()), "ann_vol": float(x.std() * math.sqrt(365)),
                "start": str(first.date()), "days": len(x)}

    return {"unscaled": summ(raw), "vol_target": summ(scaled), "mean_lev": float(lev.loc[scaled.index].mean())}


# ---------------------------------------------------------------- W1：配對交易

W1_CFG = {"W1a": {"L": 180}, "W1b": {"L": 360}}
Z_IN, Z_STOP = 2.0, 3.5


def adf_p(u: np.ndarray) -> float:
    """殘差 u 的 ADF（1 階落後、無截距）+ MacKinnon p 值（N=2）。"""
    du = np.diff(u)
    Z = np.column_stack([u[1:-1], du[:-1]])
    y = du[1:]
    g = np.linalg.lstsq(Z, y, rcond=None)[0]
    e = y - Z @ g
    s2 = e @ e / (len(y) - 2)
    try:
        v = s2 * np.linalg.inv(Z.T @ Z)[0, 0]
    except np.linalg.LinAlgError:
        return 1.0
    if not v > 0:
        return 1.0
    return float(mackinnonp(g[0] / math.sqrt(v), regression="c", N=2))


def _pair_arrays(ya: str, xa: str):
    a, b = load(ya, "4h"), load(xa, "4h")
    common, pa, pb = np.intersect1d(a["t"], b["t"], return_indices=True)
    return {"t": common, "py": a["c"][pa], "px": b["c"][pb], "ady": a["adv"][pa], "adx": b["adv"][pb]}


def _roll(d: dict, L: int):
    ly, lx = np.log(d["py"]), np.log(d["px"])
    ly0, lx0 = ly - ly.mean(), lx - lx.mean()
    s = lambda v: pd.Series(v).rolling(L).mean().to_numpy()  # noqa: E731
    mx, my, mxx, myy, mxy = s(lx0), s(ly0), s(lx0 * lx0), s(ly0 * ly0), s(lx0 * ly0)
    cov, varx = mxy - mx * my, mxx - mx ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        b = cov / varx
        a = my - b * mx            # 以中心化後的 log 價為準
        rv = (myy - my ** 2) - b * cov
        sig = np.sqrt(np.where(rv > 0, rv, np.nan))
        z = (ly0 - b * lx0 - a) / sig
    return ly0, lx0, a, b, sig, z


def _pair_exit(d, ly0, lx0, i, L, a, b, sig, s):
    """從 i+1 起用固定 (a,b,sig) 看 z；回傳出場棒與原因（1 停損、2 回歸、3 到期），資料不夠回 (-1, 0)。"""
    end = min(i + L // 2, len(ly0) - 1)
    zz = s * (ly0[i + 1:end + 1] - b * lx0[i + 1:end + 1] - a) / sig
    hit_stop = np.flatnonzero(zz >= Z_STOP)
    hit_rev = np.flatnonzero(zz <= 0)
    fs = hit_stop[0] if len(hit_stop) else 10 ** 9
    fr = hit_rev[0] if len(hit_rev) else 10 ** 9
    if min(fs, fr) < 10 ** 9:
        return (i + 1 + fs, 1) if fs < fr else (i + 1 + fr, 2)
    if i + L // 2 <= len(ly0) - 1:
        return i + L // 2, 3
    return -1, 0


def _pair_trade(d, i, j, kind, a, b, sig, z0):
    s = 1 if z0 > 0 else -1
    py, px = d["py"], d["px"]
    D = (Z_STOP - abs(z0)) * sig
    pnl = -s * (py[j] / py[i] - 1) + s * b * (px[j] / px[i] - 1)
    fee = 2 * FEE * (1 + abs(b))
    slip = 2 * (slippage_bps(d["ady"][i]) + abs(b) * slippage_bps(d["adx"][i])) / 1e4
    return s, D, pnl, fee, slip


def w1_pair(args):
    ya, xa, months, Ls, draws, seed = args
    d = _pair_arrays(ya, xa)
    n = len(d["t"])
    if n < 400:
        return None
    close_t = ts(d["t"]) + H4
    mon = close_t.strftime("%Y-%m")
    allowed = np.isin(mon, list(months))
    rng = np.random.default_rng(seed)
    res = []
    for L in Ls:
        ly0, lx0, a, b, sig, z = _roll(d, L)
        valid = np.isfinite(z) & (np.arange(n) >= L - 1) & (np.arange(n) + 1 < n)
        elig = allowed & (d["ady"] >= ADV_MIN) & (d["adx"] >= ADV_MIN) & np.isfinite(b)
        cand = np.flatnonzero(valid & elig & (np.abs(z) >= Z_IN) & (np.abs(z) < Z_STOP))
        busy = -1
        trades = []
        for i in cand:
            if i < busy:
                continue
            w = slice(i - L + 1, i + 1)
            u = ly0[w] - b[i] * lx0[w] - a[i]
            if adf_p(u) >= 0.05:
                continue
            j, kind = _pair_exit(d, ly0, lx0, i, L, a[i], b[i], sig[i], 1 if z[i] > 0 else -1)
            if j < 0:
                continue
            trades.append((i, j, kind, a[i], b[i], sig[i], z[i]))
            busy = j
        rnd = []
        if trades:
            # 隨機基準：同配對、同年、池內月份、ADV 合格的隨機 4H 棒，方向 = 均值回歸方向
            yrs = close_t.year.to_numpy()
            ok = valid & elig & (np.abs(z) < Z_STOP) & (np.abs(z) > 1e-9)
            for k in range(draws):
                for (i0, *_r) in trades:
                    c2 = np.flatnonzero(ok & (yrs == yrs[i0]))
                    if not len(c2):
                        continue
                    i = int(rng.choice(c2))
                    s = 1 if z[i] > 0 else -1
                    j, kind = _pair_exit(d, ly0, lx0, i, L, a[i], b[i], sig[i], s)
                    if j < 0:
                        continue
                    rnd.append((k, i, j, kind, a[i], b[i], sig[i], z[i]))
        res.append((L, _w1_frame(ya, xa, d, close_t, trades), _w1_frame(ya, xa, d, close_t, rnd, True)))
    return res


def _w1_frame(ya, xa, d, close_t, trades, rnd: bool = False):
    if not trades:
        return None
    recs = []
    for tr in trades:
        k = tr[0] if rnd else 0
        i, j, kind, a, b, sig, z0 = tr[1:] if rnd else tr
        s, D, pnl, fee, slip = _pair_trade(d, i, j, kind, a, b, sig, z0)
        recs.append((k, i, j, kind, s, D, pnl, fee, slip, b, min(d["ady"][i], d["adx"][i])))
    k, i, j, kind, s, D, pnl, fee, slip, b, adv = (np.array(x) for x in zip(*recs))
    ent_t, ext_t = close_t[i], close_t[j]
    f_y, f_x = fetch_funding(ya), fetch_funding(xa)
    fund = (funding_r_many(f_y, ent_t, ext_t, -s, D, 1.0) + funding_r_many(f_x, ent_t, ext_t, s * np.sign(b), D, np.abs(b))) \
        if len(f_y) and len(f_x) else np.zeros(len(i))
    df = pd.DataFrame({"symbol": f"{ya}|{xa}", "coin": f"{coin_of(ya)}|{coin_of(xa)}", "side": (-s).astype(int),
                       "time": ent_t, "exit_t": ext_t, "r": (pnl - fee) / D, "funding_r": fund,
                       "slip_r": -slip / D, "risk_pct": D, "adv_usdt": adv, "i": i, "j": j, "kind": kind, "D": D,
                       "funding_missing": not (len(f_y) > 0 and len(f_x) > 0)})
    df["r_net"] = df["r"] + df["funding_r"] + df["slip_r"]
    if rnd:
        df["symbol_draw"] = k
    return df
