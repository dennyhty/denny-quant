"""短單高勝率（止盈＝止損＝1R）回測，只做研究。規格：reports/signals/prereg_shortterm_1r_20261230.md。

python -m research.shortterm_1r_data   # 先下載缺的資料
python -m research.shortterm_1r        # 全部重跑，輸出 reports/signals/st1r_*_20261230.csv 與 output/st1r/

ST1R_LOCAL 可指到資料快取的本機複本（目錄結構相同）。
時間都是 UTC 毫秒。進場根 i 的開盤時間 = 決策時刻 T；訊號只能用 i-1（含）以前收盤的 5 分 K，
每小時檔（標小時開始、值是小時內的平均或最後值）只能用 T-1h（含）以前的列。
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from denny_quant.data_cache import cache_root
from research.crypto_st import Bars, tday, within
from research.crypto_st_data import STEP

ROOT = Path(os.environ.get("ST1R_LOCAL") or cache_root())
OUT = Path("reports/signals")
TRADES = Path("output/st1r")
STAMP = "20261230"
HOUR_MS, DAY_MS = 3_600_000, 86_400_000
FEE, MAKER = 5e-4, 2e-4
MAJORS = ("BTCUSDT", "ETHUSDT")


def ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").value // 1_000_000)


START, START_MD, END = ms("2022-01-01"), ms("2023-01-01"), ms("2026-12-01")
RECENT = (pd.Timestamp("2024-12-01", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC"))

# 名稱 -> (主設定, 鄰近, 鄰近)；d = (ATR 倍數, 下限)；cap = 5 分 K 根數
PARAM = {"M1": (3, 2, 4), "M2": (3, 2, 4), "P1": (0.005, 0.004, 0.007), "P2": (0.005, 0.004, 0.007), "W1": (3.0, 2.5, 3.5),
         "W2": (5.0, 4.0, 6.0), "N1": (3, 2, 5), "N2": (3, 2, 5), "L1": (5, 4, 6), "D1": (2.0, 1.5, 2.5)}
DIST = {"M1": (1.5, .015), "M2": (3.0, .03), "P1": (2.0, .015), "P2": (2.0, .015), "W1": (1.5, .01), "W2": (1.5, .01),
        "N1": (1.0, .01), "N2": (1.0, .01), "L1": (1.5, .01), "D1": (1.5, .015)}
CAP = {"M1": 144, "M2": 288, "P1": 48, "P2": 48, "W1": 96, "W2": 96, "N1": 48, "N2": 48, "L1": 24, "D1": 96}
FAMILY = {"M1": 2, "M2": 2, "P1": 37, "P2": 37, "W1": 20, "W2": 20, "N1": 22, "N2": 22, "L1": 3, "D1": 3}
BEGIN = {n: START_MD if n[0] in "MD" else START for n in PARAM}
NSYMS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def slip_of(cfg: str, sym: str) -> float:
    if cfg[0] == "P":
        return 10e-4
    return 1e-4 if sym in MAJORS else 3e-4


def stop_dist(cfg: str, atr) -> np.ndarray:
    k, floor = DIST[cfg]
    return np.maximum(k * np.asarray(atr, float), floor)


def breakeven(d, slip, maker_entry: bool = False) -> np.ndarray:
    """打平勝率 = 輸賠 ÷（贏賺＋輸賠）；不含資金費率。"""
    fee_in, slip_in = (MAKER, 0.0) if maker_entry else (FEE, slip)
    win = d - fee_in - MAKER - slip_in
    loss = d + fee_in + FEE + slip_in + 2 * slip
    return loss / (win + loss)


# ---------------------------------------------------------------- 出場模擬

@njit(cache=True)
def sim_exit(o, h, l, c, i, x, side, d, entry, o1, h1, l1, tp_on, tp_skip_first):
    """i 根進場（進場價 entry；o1/h1/l1 = 進場根「進場後」的開高低），最晚 x 根開盤市價出。

    回傳 (出場價, 出場根, 種類 0 時間/1 止損/2 止盈, 同根碰兩邊)。資料不足 x 根時用最後一根收盤出場。
    """
    n = len(o)
    sp = entry * (1 - side * d)
    tp = entry * (1 + side * d)
    for j in range(i, min(x, n)):
        bo, bh, bl = (o1, h1, l1) if j == i else (o[j], h[j], l[j])
        hit_sl = bl <= sp if side > 0 else bh >= sp
        hit_tp = tp_on and (bh > tp if side > 0 else bl < tp)  # 掛單：要穿過才成交
        if hit_sl:
            return (min(sp, bo) if side > 0 else max(sp, bo)), j, 1, hit_tp
        if hit_tp and not (tp_skip_first and j == i):
            return tp, j, 2, False
    if x < n:
        return o[x], x, 0, False
    return c[n - 1], n, 0, False


def simulate(b: Bars, sym: str, cand: pd.DataFrame, fund: tuple[np.ndarray, np.ndarray], slip: float,
             tp_on: bool = True, maker_entry: bool = False) -> pd.DataFrame:
    """cand：i（進場根）、x（最晚出場根）、side、d；可另給 entry、o1、h1、l1（預設用進場根開盤與整根）、
    double（同根兩邊掛單都成交 → 固定 -1R）。其他欄位原樣帶出。每一列各自獨立模擬。"""
    if not len(cand):
        return pd.DataFrame()
    cand = cand.reset_index(drop=True)
    i, x = cand["i"].to_numpy(np.int64), cand["x"].to_numpy(np.int64)
    side, d = cand["side"].to_numpy(np.int64), cand["d"].to_numpy(float)
    col = lambda name, dflt: cand[name].to_numpy(float) if name in cand else dflt
    entry = col("entry", b.o[i])
    o1, h1, l1 = col("o1", b.o[i]), col("h1", b.h[i]), col("l1", b.l[i])
    px, j, kind, amb = np.empty(len(i)), np.empty(len(i), np.int64), np.empty(len(i), np.int64), np.empty(len(i), bool)
    for k in range(len(i)):
        px[k], j[k], kind[k], amb[k] = sim_exit(b.o, b.h, b.l, b.c, i[k], x[k], side[k], d[k], entry[k], o1[k], h1[k], l1[k],
                                                tp_on, maker_entry)
    double = cand["double"].to_numpy(bool) if "double" in cand else np.zeros(len(i), bool)
    j, kind = np.where(double, i, j), np.where(double, 1, kind)  # 兩邊都成交：當根就結束
    t_in = b.t[0] + i * STEP
    t_exit = b.t[0] + (j + (kind > 0)) * STEP
    ft, fr = fund
    cum = np.r_[0.0, np.cumsum(fr)]
    f_end = np.maximum(b.t[0] + j * STEP, t_in)  # 盤中出場的那一根之後的結算不算
    n_f = (cum[np.searchsorted(ft, f_end, "right")] - cum[np.searchsorted(ft, t_in, "right")]) * -side
    gross = side * (px / entry - 1)
    fee_in, slip_in = (MAKER, 0.0) if maker_entry else (FEE, slip)
    fee_out = np.where(kind == 2, MAKER, FEE)
    slip_out = np.select([kind == 1, kind == 2], [2 * slip, 0.0], slip)
    net = gross + n_f - fee_in - fee_out - slip_in - slip_out
    net2 = net - slip_in - slip_out
    # 同一根兩邊掛單都穿過：固定 -1R
    gross, n_f = np.where(double, -d, gross), np.where(double, 0.0, n_f)
    net, net2 = np.where(double, -d, net), np.where(double, -d, net2)
    free = j + (kind > 0)
    out = cand.drop(columns=[c for c in ("entry", "o1", "h1", "l1") if c in cand]).assign(
        symbol=sym, t_in=t_in, t_exit=t_exit, free_t=b.t[0] + free * STEP, hold=free - i, kind=kind,
        amb=amb | double, gross_bp=gross * 1e4, fund_bp=n_f * 1e4, net_bp=net * 1e4, r_net=net / d, r_slip2=net2 / d,
        be=breakeven(d, slip, maker_entry))
    return out.drop(columns=["i", "x"])


def one_at_a_time(tr: pd.DataFrame, at: str = "t_in") -> pd.DataFrame:
    """同一組內同一幣同時只有一張：前一張出場後（free_t）才接受下一個訊號（at 欄 = 下單／進場時間）。"""
    if not len(tr):
        return tr
    tr = tr.sort_values(["symbol", at], kind="stable").reset_index(drop=True)
    keep, free, last = np.zeros(len(tr), bool), 0, None
    for k, (s, t, f) in enumerate(zip(tr["symbol"], tr[at].to_numpy(), tr["free_t"].to_numpy())):
        if s != last:
            free, last = 0, s
        if t >= free:
            keep[k], free = True, f
    return tr[keep].reset_index(drop=True)


# ---------------------------------------------------------------- 資料

def segments(t, o, h, l, c, q, b, p, max_gap: int = 288) -> list[Bars]:
    """缺超過 max_gap 根就切開，各段自己算特徵（不跨長缺口）。"""
    cut = np.flatnonzero(np.diff(t) > (max_gap + 1) * STEP) + 1
    edges = np.r_[0, cut, len(t)]
    return [Bars(*(a[s:e] for a in (t, o, h, l, c, q, b, p))) for s, e in zip(edges[:-1], edges[1:])]


def npz_path(sym: str, sub: str) -> Path:
    return ROOT / sub / f"{sym}.npz"


@lru_cache(maxsize=4)
def load(sym: str, sub: str = "crypto_st") -> list[Bars]:
    z = np.load(npz_path(sym, sub))
    return segments(z["t"], *(z[k].astype(np.float64) for k in "ohlcqbp"))


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size < 40:
        return None
    d = pd.read_csv(path)
    return d if len(d) else None


def hour_frame(sym: str, kind: str) -> pd.DataFrame:
    """kind = metrics / depth / spot。索引 = 小時開始（毫秒）。原有快取＋這次補抓的合併。"""
    base = {"metrics": ROOT / "binance_metrics" / f"{sym}_1h.csv.gz", "depth": ROOT / "binance_depth" / f"{sym}_1h.csv.gz",
            "spot": ROOT / "binance_flow" / f"{sym}_spot_1h.csv.gz"}[kind]
    parts = []
    for p in (base, ROOT / "st1r_side" / kind / f"{sym}.csv.gz"):
        d = read_csv(p)
        if d is None:
            continue
        if "h" in d:
            d["time"] = (pd.to_datetime(d.pop("h"), utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")
        parts.append(d)
    cols = {"metrics": ["oi", "account_ratio", "top_position_ratio"], "depth": ["p-5", "p-1", "p1", "p5"], "spot": ["q", "b"]}[kind]
    if not parts:
        return pd.DataFrame(columns=cols, index=pd.Index([], dtype="int64"), dtype=float)
    d = pd.concat(parts).drop_duplicates("time", keep="first").sort_values("time")
    return d.set_index(d["time"].astype("int64"))[cols].astype(float)


def funding(sym: str) -> tuple[np.ndarray, np.ndarray]:
    parts = [d for d in (read_csv(p / f"{sym}.csv.gz") for p in (ROOT / "binance_funding", ROOT / "st1r_side" / "funding")) if d is not None]
    if not parts:
        raise FileNotFoundError(f"{sym} 沒有資金費率")
    d = pd.concat(parts)
    d = d.assign(time=d["time"].astype("int64") // 60_000 * 60_000).drop_duplicates("time").sort_values("time")
    return d["time"].to_numpy(np.int64), d["rate"].to_numpy(float)


def month_of(t) -> np.ndarray:
    return np.asarray(t, np.int64).astype("datetime64[ms]").astype("datetime64[M]").astype(str)


def in_pool(sym: str, t, members: dict[str, set]) -> np.ndarray:
    return np.isin(month_of(t), list(members.get(sym, ())))


def read_pool(sub: str = "crypto_st") -> dict[str, set]:
    p = pd.read_csv(ROOT / sub / "pool.csv")
    return p.groupby("symbol")["month"].agg(set).to_dict()


# ---------------------------------------------------------------- 訊號（只用 T 以前的資料）

def p_dev(b: Bars) -> np.ndarray:
    """dev[k] = 第 k 根收盤的溢價 − 它之前 24 小時平均。"""
    p = pd.Series(b.p)
    return (p - p.shift(1).rolling(288, min_periods=200).mean()).to_numpy()


def p_signals(b: Bars, thr: float) -> pd.DataFrame:
    dev, atr = p_dev(b), b.atr
    i = np.arange(1, len(b.t))
    i = i[(dev[i - 1] <= -thr) & np.isfinite(atr[i - 1]) & b.real[i] & b.real[i - 1]]
    return pd.DataFrame({"i": i, "side": 1, "d": stop_dist("P1", atr[i - 1])})


def p2_exit(dev: np.ndarray, i: np.ndarray, cap: int) -> np.ndarray:
    """溢價回到平均（dev>=0）的下一根開盤出，最晚 i+cap。"""
    x = i + cap
    for k, s in enumerate(i):
        back = np.flatnonzero(dev[s:s + cap] >= 0)
        if len(back):
            x[k] = s + back[0] + 1
    return x


def w_orders(b: Bars, mult: float) -> pd.DataFrame:
    """每整點：i = 整點那根，buy/sell = 上一根收盤 ∓ mult×ATR。"""
    i = np.flatnonzero(b.t % HOUR_MS == 0)
    i = i[i > 0]
    atr = b.atr[i - 1]
    ok = np.isfinite(atr) & b.real[i] & b.real[i - 1] & (mult * atr < 1)
    i, atr = i[ok], atr[ok]
    ref = b.c[i - 1]
    return pd.DataFrame({"i": i, "buy": ref * (1 - mult * atr), "sell": ref * (1 + mult * atr), "d": stop_dist("W1", atr)})


@njit(cache=True)
def _first_fill(h, l, i, buy, sell):
    j, both, side = np.full(len(i), -1), np.zeros(len(i), np.bool_), np.zeros(len(i), np.int64)
    for k in range(len(i)):
        for m in range(i[k], min(i[k] + 12, len(h))):
            dn, up = l[m] < buy[k], h[m] > sell[k]  # 穿過才成交
            if dn or up:
                j[k], both[k], side[k] = m, dn and up, 1 if dn else -1
                break
    return j, both, side


def w_fills(b: Bars, od: pd.DataFrame, cap: int) -> pd.DataFrame:
    j, both, side = _first_fill(b.h, b.l, od["i"].to_numpy(np.int64), od["buy"].to_numpy(float), od["sell"].to_numpy(float))
    ok = j >= 0
    j, both, side, od = j[ok], both[ok], side[ok], od[ok]
    return pd.DataFrame({"i": j, "x": j + cap, "side": side, "d": od["d"].to_numpy(), "double": both,
                         "entry": np.where(side > 0, od["buy"], od["sell"]), "order_t": b.t[od["i"].to_numpy()]})


def n_signals(b: Bars, mult: float, follow: bool) -> pd.DataFrame:
    mod, dow = b.ny
    atr, rows = b.atr, []
    for clock in (510, 840):  # 08:30、14:00 紐約
        k = np.flatnonzero((mod == clock) & (dow < 5) & b.real)
        k = k[k + 1 < len(b.t)]
        ref = pd.Series(b.q[k]).shift(1).rolling(14).mean().to_numpy()
        s = np.sign(b.c[k] - b.o[k]).astype(np.int64)
        ok = (b.q[k] >= mult * ref) & (s != 0) & np.isfinite(atr[k]) & b.real[k + 1]
        rows.append(pd.DataFrame({"i": k[ok] + 1, "side": s[ok] if follow else -s[ok], "d": stop_dist("N1", atr[k[ok]])}))
    return pd.concat(rows, ignore_index=True).sort_values("i")


def ret5(b: Bars) -> np.ndarray:
    r = np.r_[np.nan, b.c[1:] / b.c[:-1] - 1]
    return np.where(b.real & np.r_[False, b.real[:-1]], r, np.nan)


def btc_shocks(btc: list[Bars], mult: float) -> pd.Series:
    """索引 = 觸發那根 5 分 K 的開盤時間，值 = BTC 該根漲跌。"""
    out = []
    for b in btc:
        r = pd.Series(ret5(b))
        sd = r.shift(1).rolling(2016, min_periods=1800).std()
        k = (r.abs() >= mult * sd).to_numpy() & (sd > 0).to_numpy()
        out.append(pd.Series(r.to_numpy()[k], index=b.t[k]))
    return pd.concat(out)


def l_scores(b: Bars, btc: list[Bars], shocks: pd.Series) -> pd.DataFrame:
    """每個觸發時刻：score = 順 BTC 方向落後多少（beta × BTC − 自己）。i = 下一根。"""
    br = pd.concat([pd.Series(ret5(x), index=x.t) for x in btc])
    own = pd.Series(ret5(b))
    x = pd.Series(br.reindex(b.t).to_numpy())
    x = x.where(own.notna())
    y = own.where(x.notna())
    px, py = x.shift(1), y.shift(1)
    roll = lambda s: s.rolling(2016, min_periods=1800).mean()
    var = roll(px * px) - roll(px) ** 2
    beta = ((roll(px * py) - roll(px) * roll(py)) / var).to_numpy()
    k = np.flatnonzero(np.isin(b.t, shocks.index.to_numpy()) & b.real)
    k = k[k + 1 < len(b.t)]
    atr = b.atr[k]
    mv = shocks.reindex(b.t[k]).to_numpy()
    side = np.sign(mv).astype(np.int64)
    score = side * (beta[k] * mv - own.to_numpy()[k])
    ok = np.isfinite(score) & np.isfinite(atr) & b.real[k + 1]
    return pd.DataFrame({"i": k[ok] + 1, "side": side[ok], "d": stop_dist("L1", atr[ok]), "score": score[ok], "shock_t": b.t[k[ok]]})


def d_signals(b: Bars, depth: pd.DataFrame, z: float) -> pd.DataFrame:
    empty = pd.DataFrame({"i": np.array([], int), "side": np.array([], int), "d": np.array([], float)})
    if not len(depth):
        return empty
    imb = (depth["p-1"] - depth["p1"]) / (depth["p-1"] + depth["p1"])
    grid = imb.reindex(np.arange(imb.index[0], imb.index[-1] + HOUR_MS * 2, HOUR_MS))
    prev = grid.shift(1).rolling(168, min_periods=120)
    score = (grid - prev.mean()) / prev.std()
    score.index = score.index + HOUR_MS  # 標 T-1h 的那列，T 才用得到
    i = np.flatnonzero(b.t % HOUR_MS == 0)
    i = i[i > 0]
    s = score.reindex(b.t[i]).to_numpy()
    atr = b.atr[i - 1]
    ok = (np.abs(np.nan_to_num(s)) >= z) & np.isfinite(atr) & b.real[i] & b.real[i - 1]
    return pd.DataFrame({"i": i[ok], "side": np.sign(s[ok]).astype(int), "d": stop_dist("D1", atr[ok])}) if ok.any() else empty


# ---------------------------------------------------------------- 單幣執行

def limit_to_period(cand: pd.DataFrame, b: Bars, cfg: str, sym: str, members: dict, at: str = "i") -> pd.DataFrame:
    if not len(cand):
        return cand
    t = b.t[0] + cand[at].to_numpy(np.int64) * STEP
    return cand[(t >= BEGIN[cfg]) & (t + CAP[cfg] * STEP <= END) & in_pool(sym, t, members)]


def run_cfg(sym: str, cfg: str, par, members: dict, fund, extra=None) -> pd.DataFrame:
    """一個幣、一組設定的獨立模擬結果（還沒做「同時一張」）。extra：depth（D）、BTC shocks（L）。"""
    out, cap, slip = [], CAP[cfg], slip_of(cfg, sym)
    for b in load(sym):
        if cfg[0] == "W":
            od = limit_to_period(w_orders(b, par), b, cfg, sym, members)
            c = w_fills(b, od, cap) if len(od) else od
            tr = simulate(b, sym, c, fund, slip, maker_entry=True)
        else:
            if cfg[0] == "N":
                c = n_signals(b, par, cfg == "N1")
            elif cfg == "D1":
                c = d_signals(b, extra["depth"], par)
            elif cfg == "L1":
                c = l_scores(b, load("BTCUSDT"), extra["shocks"][par])
            c = limit_to_period(c, b, cfg, sym, members)
            tr = simulate(b, sym, c.assign(x=c["i"] + cap), fund, slip) if len(c) else pd.DataFrame()
        if len(tr):
            out.append(tr)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def minute_entry(b: Bars, i: np.ndarray, m1: dict) -> pd.DataFrame:
    """訊號後等 1 分鐘：T+1 分那根 1 分 K 開盤成交；進場根只用進場後的 1～4 分。缺 1 分 K 回傳 NaN。"""
    t = b.t[0] + i * STEP
    e, h1, l1 = (np.full(len(i), np.nan) for _ in range(3))
    for k, T in enumerate(t):
        a = np.searchsorted(m1["t"], T + 60_000)
        z = np.searchsorted(m1["t"], T + STEP)
        if a < len(m1["t"]) and m1["t"][a] == T + 60_000:
            e[k], h1[k], l1[k] = m1["o"][a], m1["h"][a:z].max(), m1["l"][a:z].min()
    return pd.DataFrame({"entry": e, "o1": e, "h1": h1, "l1": l1})


def load_1m(sym: str) -> dict:
    p = ROOT / "crypto_st_31_100" / "1m" / f"{sym}.npz"
    if not p.exists():
        return {k: np.array([]) for k in "tohl"}
    z = np.load(p)
    return {k: z[k] for k in "tohl"}


def p_candidates(b: Bars, sym: str, cfg: str, thr: float, members: dict) -> pd.DataFrame:
    c = limit_to_period(p_signals(b, thr), b, cfg, sym, members)
    if not len(c):
        return c
    i = c["i"].to_numpy(np.int64)
    return c.assign(x=p2_exit(p_dev(b), i, CAP[cfg]) if cfg == "P2" else i + CAP[cfg])


def run_p(sym: str, members: dict, fund) -> dict[str, tuple[pd.DataFrame, int]]:
    m1, out = load_1m(sym), {}
    for cfg in ("P1", "P2"):
        for par in PARAM[cfg]:
            parts, miss = [], 0
            for b in load(sym, "crypto_st_31_100"):
                c = p_candidates(b, sym, cfg, par, members)
                if not len(c):
                    continue
                c = pd.concat([c.reset_index(drop=True), minute_entry(b, c["i"].to_numpy(np.int64), m1)], axis=1)
                miss += int(c["entry"].isna().sum())
                c = c.dropna(subset=["entry"])
                parts.append(simulate(b, sym, c, fund, slip_of(cfg, sym), tp_on=cfg == "P1"))
            parts = [p for p in parts if len(p)]
            out[f"{cfg}|{par}"] = (one_at_a_time(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame(), miss)
    return out


# ---------------------------------------------------------------- 對照

def controls(cfg: str, tr: pd.DataFrame, sym: str, fund, seed: int, sub: str | None = None, slip: float | None = None) -> list[pd.DataFrame]:
    """每筆 5 次。一：同幣同進場時間、方向隨機；二：同幣同方向、同一時刻換成前後 30 天內隨機一天。
    d 與時間上限照原設定；W、P 的對照二、W 的對照一用市價進場。"""
    rng = np.random.default_rng(seed)
    sub = sub or ("crypto_st_31_100" if cfg[0] == "P" else "crypto_st")
    slip = slip_of(cfg, sym) if slip is None else slip
    m1 = load_1m(sym) if cfg[0] == "P" else None
    base = tr.loc[tr.index.repeat(5), ["t_in", "side", "d"]].reset_index(drop=True)
    one = base.assign(side=rng.choice([-1, 1], len(base)))
    shift = rng.choice(np.r_[-30:0, 1:31], len(base))
    if cfg[0] == "N":
        for _ in range(100):
            day = pd.to_datetime(base["t_in"] + shift * DAY_MS, unit="ms", utc=True).dt.tz_convert("America/New_York").dt.dayofweek
            w = (day >= 5).to_numpy()
            if not w.any():
                break
            shift[w] = rng.choice(np.r_[-30:0, 1:31], w.sum())
    two = base.assign(t_in=base["t_in"] + shift * DAY_MS)
    out = []
    for k, d in enumerate((one, two)):
        parts = []
        for b in load(sym, sub):
            i = b.pos(d["t_in"])
            ok = i > 0
            ok &= np.where(ok, b.real[np.maximum(i, 0)], False)
            c = d[ok].assign(i=i[ok], x=i[ok] + CAP[cfg]).reset_index(drop=True)
            if cfg[0] == "P" and k == 0 and len(c):  # 同一進場時間 → 同一個成交價
                c = pd.concat([c, minute_entry(b, c["i"].to_numpy(np.int64), m1)], axis=1).dropna(subset=["entry"])
            r = simulate(b, sym, c.drop(columns="t_in"), fund, slip, tp_on=cfg != "P2")
            if len(r):
                parts.append(r)
        out.append(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())
    return out


# ---------------------------------------------------------------- 統計

def stamp(tr: pd.DataFrame) -> pd.DataFrame:
    return tr.assign(time=pd.to_datetime(tr["t_in"], unit="ms", utc=True), exit_t=pd.to_datetime(tr["t_exit"], unit="ms", utc=True))\
        .sort_values(["time", "symbol"], ignore_index=True)


def summary_row(cfg: str, d: pd.DataFrame, ctl: list[pd.DataFrame], nb: list[pd.DataFrame]) -> dict:
    months = (pd.Timestamp(END, unit="ms") - pd.Timestamp(BEGIN[cfg], unit="ms")).days / 30.4375
    half = len(d) // 2
    rec = within(d, RECENT)
    side = lambda s: d.loc[d["side"] == s]
    return {"cfg": cfg, "n": len(d), "per_month": len(d) / months, "win": (d["net_bp"] > 0).mean(), "be_win": d["be"].mean(),
            "hold_h": d["hold"].mean() / 12, "d_pct": d["d"].mean() * 100, "tp_share": (d["kind"] == 2).mean(),
            "stop_share": (d["kind"] == 1).mean(), "time_share": (d["kind"] == 0).mean(), "gross_bp": d["gross_bp"].mean(),
            "fund_bp": d["fund_bp"].mean(), "net_bp": d["net_bp"].mean(), "r_net": d["r_net"].mean(), "t_day": tday(d),
            "r_slip2": d["r_slip2"].mean(), "first_half": d["r_net"].iloc[:half].mean(), "second_half": d["r_net"].iloc[half:].mean(),
            "last2y_n": len(rec), "last2y_win": (rec["net_bp"] > 0).mean(), "last2y_r": rec["r_net"].mean(),
            "long_n": len(side(1)), "long_r": side(1)["r_net"].mean(), "short_n": len(side(-1)), "short_r": side(-1)["r_net"].mean(),
            "amb_share": d["amb"].mean(), "ctl1": ctl[0]["r_net"].mean(), "ctl2": ctl[1]["r_net"].mean(),
            "ctl1_win": (ctl[0]["net_bp"] > 0).mean(), "ctl2_win": (ctl[1]["net_bp"] > 0).mean(),
            "nb_lo": nb[0]["r_net"].mean() if len(nb[0]) else np.nan, "nb_hi": nb[1]["r_net"].mean() if len(nb[1]) else np.nan,
            "nb_lo_n": len(nb[0]), "nb_hi_n": len(nb[1])}


def yearly_rows(cfg: str, d: pd.DataFrame) -> list[dict]:
    return [{"cfg": cfg, "year": y, "n": len(g), "win": (g["net_bp"] > 0).mean(), "be_win": g["be"].mean(), "gross_bp": g["gross_bp"].mean(),
             "net_bp": g["net_bp"].mean(), "r_net": g["r_net"].mean(), "sum_r": g["r_net"].sum()} for y, g in d.groupby(d["time"].dt.year)]


def gate(cfg: str, d: pd.DataFrame, ctl: list[pd.DataFrame], nb: list[pd.DataFrame], baseline: pd.DataFrame | None = None) -> dict:
    from research.validation_gate import GateConfig, evaluate
    if not len(d) or not all(len(x) for x in ctl):
        return {"cfg": cfg, "verdict": "不過（沒有交易）", "failed": "n_trades=0", "family_trials": FAMILY[cfg]}
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    res = evaluate(d[c + ["r_slip2"]], baseline=baseline, random_baseline=[x[c] for x in ctl],
                   cfg=GateConfig(family_trials=FAMILY[cfg], risk=0.003), neighbors=[x[c] for x in nb])
    ck = res["checks"]
    others = [k for k in res["failed"] if k != "baseline_corr"]
    row = {"cfg": cfg, "verdict": "通過" if res["passed"] else "不過", "failed": " ".join(res["failed"]),
           "vegas_corr": ck["baseline_corr"]["value"] if baseline is not None else "未算", "other_checks_pass": not others,
           "family_trials": FAMILY[cfg], "family_p": ck["family_p"]["value"], "single_p": ck["family_p"]["p"], "p_limit": ck["family_p"]["threshold"],
           "clusters": ck["n_clusters"]["value"], "drop_top5_coins": ck["robust_drop_coins"]["value"],
           "drop_best_year": ck["robust_drop_year"]["value"], "drop_best_days": ck["robust_drop_days"]["value"]}
    if cfg[0] == "N":
        row["drop_one_coin"] = " ".join(f"{s}:{d.loc[d['symbol'] != s, 'r_net'].mean():+.4f}" for s in NSYMS)
    return row


# ---------------------------------------------------------------- 主程式

def _symbol_job(arg):
    sym, members, shocks = arg
    fund = funding(sym)
    extra = {"depth": hour_frame(sym, "depth"), "shocks": shocks}
    out = {}
    for cfg in ("W1", "W2", "N1", "N2", "L1", "D1"):
        if cfg[0] == "N" and sym not in NSYMS or cfg == "L1" and sym == "BTCUSDT":
            continue
        for par in PARAM[cfg]:
            tr = run_cfg(sym, cfg, par, members, fund, extra)
            if len(tr) and cfg != "L1":  # L1 要先跨幣挑 3 個再做「同時一張」
                tr = one_at_a_time(tr, "order_t" if cfg[0] == "W" else "t_in")
            out[f"{cfg}|{par}"] = tr
    return out


def _p_job(arg):
    sym, members = arg
    return run_p(sym, members, funding(sym))


def _ctl_job(arg):
    sym, jobs = arg
    fund = funding(sym)
    return [(cfg, controls(cfg, tr, sym, fund, seed)) for cfg, tr, seed in jobs]


def pick_l1(tr: pd.DataFrame) -> pd.DataFrame:
    """每個觸發時刻挑落後最多的 3 個，再做「同時一張」。"""
    tr = tr.sort_values(["shock_t", "score", "symbol"], ascending=[True, False, True])
    return one_at_a_time(tr[tr.groupby("shock_t").cumcount() < 3])


NO_TRADES = pd.DataFrame({c: pd.Series(dtype=t) for t, cs_ in (
    (str, ("symbol",)), (np.int64, ("side", "t_in", "t_exit", "free_t", "hold", "kind", "shock_t")), (bool, ("amb",)),
    (float, ("d", "score", "gross_bp", "fund_bp", "net_bp", "r_net", "r_slip2", "be"))) for c in cs_})


def concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """沒有任何交易時回傳帶欄位的空表（某組可能一筆都沒進場）。"""
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else NO_TRADES.copy()


def run_rules(ex) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    members = read_pool()
    syms = sorted(s for s in members if npz_path(s, "crypto_st").exists())
    print(f"前 30 名：{len(syms)} 個幣，缺資料 {sorted(set(members) - set(syms))}", flush=True)
    btc = load("BTCUSDT")
    shocks = {m: btc_shocks(btc, m) for m in PARAM["L1"]}
    parts: dict[str, list] = {}
    for res in ex.map(_symbol_job, [(s, members, shocks) for s in syms], chunksize=2):
        for k, v in res.items():
            parts.setdefault(k, []).append(v)
    book = {k: concat(v) for k, v in parts.items()}
    for par in PARAM["L1"]:
        book[f"L1|{par}"] = pick_l1(book[f"L1|{par}"])
    print("規則組完成", flush=True)
    low = read_pool("crypto_st_31_100")
    psyms = sorted(s for s in low if npz_path(s, "crypto_st_31_100").exists())
    print(f"31～100 名：{len(psyms)} 個幣，缺資料 {sorted(set(low) - set(psyms))}", flush=True)
    parts, miss = {}, {}
    for res in ex.map(_p_job, [(s, low) for s in psyms], chunksize=2):
        for k, (v, m) in res.items():
            parts.setdefault(k, []).append(v)
            miss[k] = miss.get(k, 0) + m
    book |= {k: concat(v) for k, v in parts.items()}
    print("P 組完成；缺 1 分 K 而丟掉的訊號：", miss, flush=True)
    return book, miss


def run_controls(book: dict[str, pd.DataFrame], cfgs, ex) -> dict[str, list[pd.DataFrame]]:
    by: dict[str, list] = {}
    for z, cfg in enumerate(cfgs):
        for s, g in book[f"{cfg}|{PARAM[cfg][0]}"].groupby("symbol"):
            by.setdefault(s, []).append((cfg, g.reset_index(drop=True), [20261230, z, len(by), int.from_bytes(s.encode()[:6], "little")]))
    got: dict[str, list] = {c: [[], []] for c in cfgs}
    for res in ex.map(_ctl_job, by.items(), chunksize=2):
        for cfg, two in res:
            for j in (0, 1):
                got[cfg][j].append(two[j])
    return {c: [stamp(concat(v[0])), stamp(concat(v[1]))] for c, v in got.items()}


def main() -> None:
    from research import shortterm_1r_ml as ml
    cfgs = list(PARAM)
    with ProcessPoolExecutor(4) as ex:
        book, miss = run_rules(ex)
    mbook = ml.run()  # LightGBM 自己用多執行緒，放在行程池外
    book |= mbook
    with ProcessPoolExecutor(4) as ex:
        ctl = run_controls(book, cfgs, ex)
    book = {k: stamp(v) for k, v in book.items()}
    TRADES.mkdir(parents=True, exist_ok=True)
    summary, gates, yearly = [], [], []
    for cfg in cfgs:
        head, lo, hi = (book[f"{cfg}|{p}"] for p in PARAM[cfg])
        head.to_csv(TRADES / f"{cfg}.csv.gz", index=False)
        for p, d in zip(PARAM[cfg][1:], (lo, hi)):
            d.to_csv(TRADES / f"{cfg}_nb{p}.csv.gz", index=False)
        for j in (0, 1):
            ctl[cfg][j].to_csv(TRADES / f"{cfg}_ctl{j + 1}.csv.gz", index=False)
        summary.append(summary_row(cfg, head, ctl[cfg], [lo, hi]))
        yearly += yearly_rows(cfg, head)
        gates.append(gate(cfg, head, ctl[cfg], [lo, hi]))
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 200)
    for name, rows in (("summary", summary), ("gate", gates), ("yearly", yearly)):
        d = pd.DataFrame(rows)
        d.to_csv(OUT / f"st1r_{name}_{STAMP}.csv", index=False, float_format="%.5g")
        print(d.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
