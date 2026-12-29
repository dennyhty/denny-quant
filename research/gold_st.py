"""黃金短線策略回測（2026-12-29，只做研究）。規格：reports/signals/prereg_gold_shortterm_20261229.md。

python -m research.gold_st            # 12 組 + 對照 + 鄰近 + 過關檢查，輸出 reports/signals/gold_st_*.csv
python -m research.gold_st describe   # Denny 的說法：近兩年日內有沒有比較「順」（只描述）

樣本：recent = 2024-08-07 起（2025-12-15 前 Yahoo 黃金期貨小時線，之後幣安 XAUUSDT）；old = PAXG 現貨 2020-09～2024-07。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir

NY = "America/New_York"
SWITCH = pd.Timestamp("2025-12-15", tz="UTC")      # 這之後用幣安 XAUUSDT
OLD_END = pd.Timestamp("2024-08-07", tz="UTC")
MAKER, MAKER_WKND, TAKER_FEE, TAKER_SLIP = 1.0, 3.0, 4.0, 1.0   # bp／邊
PAXG_SIDE, PAXG_SLIP = 5.0, 2.0
R_BP = 50.0                                        # 沒止損的策略 1R = 0.5%
ROLL_BP = 30.0
OUT = Path("reports/signals")
FAMILY = {"S": 4, "M": 3, "B": 14, "T": 21, "W": 4, "P": 4}
COLS = ["time", "exit_t", "side", "p_in", "p_out", "risk_bp", "in_taker", "out_taker"]


# ---------------------------------------------------------------- 資料

def _load(name: str) -> pd.DataFrame:
    d = pd.read_csv(data_dir("gold_st") / f"{name}.csv.gz")
    d.index = pd.to_datetime(d.pop("t"), unit="ms", utc=True)
    return d[~d.index.duplicated()].sort_index()


def _hourly(d: pd.DataFrame) -> pd.DataFrame:
    return d.resample("1h").agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna()


def _weekday_only(h: pd.DataFrame) -> pd.DataFrame:
    """拿掉紐約週五 17:00～週日 18:00（真實黃金休市）。"""
    loc = h.index.tz_convert(NY)
    wk = ((loc.dayofweek == 4) & (loc.hour >= 17)) | (loc.dayofweek == 5) | ((loc.dayofweek == 6) & (loc.hour < 18))
    return h[~wk]


def funding(name: str) -> pd.Series:
    f = pd.read_csv(data_dir("binance_funding") / f"{name}.csv.gz")
    return pd.Series(f["rate"].to_numpy(float) * 1e4, index=pd.DatetimeIndex(pd.to_datetime(f["time"], unit="ms", utc=True)).round("1h")).sort_index()


@dataclass
class Sample:
    name: str
    h: pd.DataFrame                 # 小時線（只含平日時段）
    roll: pd.DatetimeIndex          # 換月跳空發生的小時（該根開盤）
    fund: pd.Series                 # 結算時點 -> bp（多單付）
    fund_avg: float                 # 沒有實際值時每次結算的平均 bp


def samples() -> dict[str, Sample]:
    xau1 = _load("XAUUSDT_1m")
    xau = _hourly(xau1)
    gc = _load("yahoo_GC_F_1h")
    gc = gc[(gc.index.minute == 0) & (gc.index < SWITCH)]
    paxg = _hourly(_load("PAXGUSDT_spot_5m"))
    # 換月：相鄰兩根（間隔 <= 3 小時）開盤價變動和 PAXG 差超過 30bp
    o = np.log(gc["o"])
    gap = gc.index.to_series().diff() <= pd.Timedelta("3h")
    pr = np.log(paxg["o"]).reindex(gc.index)
    diff = ((o.diff() - pr.diff()).abs() * 1e4)[gap.to_numpy()]
    roll = diff[diff > ROLL_BP].index
    f = funding("XAUUSDT")
    recent = pd.concat([gc[["o", "h", "l", "c"]], xau[xau.index >= SWITCH]])
    return {"recent": Sample("recent", _weekday_only(recent), roll, f, float(f.mean())),
            "old": Sample("old", _weekday_only(paxg[paxg.index < OLD_END]), pd.DatetimeIndex([], tz="UTC"), f.iloc[:0], float(f.mean()))}


# ---------------------------------------------------------------- 共用

class Px:
    """某個時間點的價格：那個小時那根的開盤；沒有那根就用前一小時那根的收盤（例如 17:00 休市）。"""

    def __init__(self, h: pd.DataFrame):
        self.o, self.c = h["o"], h["c"]

    def at(self, ts: pd.DatetimeIndex) -> np.ndarray:
        a = self.o.reindex(ts).to_numpy(float)
        b = self.c.reindex(ts - pd.Timedelta("1h")).to_numpy(float)
        return np.where(np.isnan(a), b, a)


def days(h: pd.DataFrame) -> pd.DatetimeIndex:
    """紐約交易日（週一到週五）。"""
    loc = h.index.tz_convert(NY)
    d = pd.DatetimeIndex(sorted(set(loc.normalize()))).tz_localize(None)
    return d[d.dayofweek < 5]


def at(d: pd.DatetimeIndex, hour: int) -> pd.DatetimeIndex:
    """交易日 d 的紐約 hour 點；hour >= 18 表示前一個日曆日（交易日從前一天 18:00 開始）。"""
    base = d - pd.Timedelta("1D") if hour >= 18 else d
    return (base + pd.Timedelta(hours=hour)).tz_localize(NY, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")


def frame(time, exit_t, side, p_in, p_out, risk_bp=R_BP, in_taker=False, out_taker=False) -> pd.DataFrame:
    t = pd.DataFrame({"time": time, "exit_t": exit_t, "side": side, "p_in": p_in, "p_out": p_out, "risk_bp": risk_bp,
                      "in_taker": in_taker, "out_taker": out_taker})
    t = t[(t["side"] != 0) & t["p_in"].notna() & t["p_out"].notna() & t["time"].notna() & t["exit_t"].notna()]
    return t.reset_index(drop=True)


def _side_cost(t: pd.Series, taker: pd.Series, mult: float) -> np.ndarray:
    loc = pd.DatetimeIndex(t).tz_convert(NY)
    mins = loc.hour * 60 + loc.minute      # 週五 17:00 整那一刻還算平日（收盤前平倉）
    wk = ((loc.dayofweek == 4) & (mins > 17 * 60)) | (loc.dayofweek == 5) | ((loc.dayofweek == 6) & (loc.hour < 18))
    maker = np.where(wk, MAKER_WKND, MAKER) * mult
    return np.where(taker.to_numpy(bool), TAKER_FEE + TAKER_SLIP * mult, maker)


def finish(tr: pd.DataFrame, s: Sample, symbol: str = "XAUUSDT") -> pd.DataFrame:
    """加上成本、資金費、R。丟掉跨過換月跳空或跨過資料來源切換的交易。"""
    extra = ["symbol", "gross_bp", "fund_bp", "net_bp", "r_net", "r_slip2", "r_taker", "r_nopromo"]
    if len(tr) == 0:
        return tr.reindex(columns=list(tr.columns) + extra)
    tr = tr.copy()
    lo, hi = tr["time"].to_numpy(), tr["exit_t"].to_numpy()
    bad = np.zeros(len(tr), bool)
    for r in s.roll.to_numpy():
        bad |= (lo < r) & (hi >= r)
    if s.name == "recent":
        bad |= (tr["time"] < SWITCH).to_numpy() & (tr["exit_t"] >= SWITCH).to_numpy()
    tr = tr[~bad].reset_index(drop=True)
    if len(tr) == 0:
        return tr.reindex(columns=list(tr.columns) + extra)
    gross = tr["side"] * (tr["p_out"] / tr["p_in"] - 1) * 1e4
    # 資金費：(進場, 出場] 之間的結算時點；合約期間用實際值，其他用平均
    stamps = pd.date_range(tr["time"].min().floor("4h"), tr["exit_t"].max().ceil("4h"), freq="4h")
    rate = s.fund.reindex(stamps).fillna(s.fund_avg)
    cum = rate.cumsum()
    fa = cum.reindex(tr["exit_t"].dt.floor("4h")).to_numpy() - cum.reindex(tr["time"].dt.floor("4h")).to_numpy()
    fund = tr["side"].to_numpy() * fa
    c1 = _side_cost(tr["time"], tr["in_taker"], 1) + _side_cost(tr["exit_t"], tr["out_taker"], 1)
    c2 = _side_cost(tr["time"], tr["in_taker"], 2) + _side_cost(tr["exit_t"], tr["out_taker"], 2)
    tr["symbol"], tr["gross_bp"], tr["fund_bp"] = symbol, gross, fund
    tr["net_bp"] = gross - c1 - fund
    tr["r_net"] = tr["net_bp"] / tr["risk_bp"]
    tr["r_slip2"] = (gross - c2 - fund) / tr["risk_bp"]
    tr["r_taker"] = (gross - 2 * (TAKER_FEE + TAKER_SLIP) - fund) / tr["risk_bp"]
    nopromo = 2.0 * ((~tr["in_taker"]).astype(float) + (~tr["out_taker"]).astype(float))
    tr["r_nopromo"] = (gross - c1 - nopromo - fund) / tr["risk_bp"]
    return tr


# ---------------------------------------------------------------- 策略

def timed(s: Sample, h_in: int, h_out: int, sig: tuple[int, int] | None = None, side: int = 1) -> pd.DataFrame:
    """固定時間進出。sig=(a, b) 時方向 = a 點到 b 點的漲跌。h_out <= h_in 且 h_in >= 18 表示隔天。"""
    px, d = Px(s.h), days(s.h)
    t_in, t_out = at(d, h_in), at(d, h_out)
    if sig is None:
        sd = np.full(len(d), side)
    else:
        a, b = px.at(at(d, sig[0])), px.at(at(d, sig[1]))
        sd = np.where(np.isnan(a) | np.isnan(b), 0, np.sign(b / a - 1)).astype(int)
    return frame(t_in, t_out, sd, px.at(t_in), px.at(t_out))


def _day_bars(s: Sample):
    """每個交易日的小時線（依紐約時間整點），回傳 (交易日, {小時: 列})。"""
    h = s.h
    loc = h.index.tz_convert(NY)
    tday = (loc + pd.Timedelta("6h")).normalize().tz_localize(None)   # 18:00 起算新的一天
    for d, g in h.groupby(tday):
        if d.dayofweek < 5:
            yield d, g, g.index.tz_convert(NY).hour.to_numpy()


def asia_range(g: pd.DataFrame, hrs: np.ndarray, end: int):
    m = (hrs >= 18) | (hrs < end)
    if m.sum() < (6 + end) - 1:      # 最多缺一根
        return None
    return float(g["h"][m].max()), float(g["l"][m].min())


def breakout(s: Sample, end: int = 3) -> pd.DataFrame:
    """B1：亞洲區間突破，止損在中點，16:00 平倉。"""
    rows = []
    for d, g, hrs in _day_bars(s):
        rg = asia_range(g, hrs, end)
        if rg is None:
            continue
        hi, lo = rg
        mid = (hi + lo) / 2
        if (hi / lo - 1) * 1e4 < 15:
            continue
        idx = np.where((hrs >= end) & (hrs < 16))[0]
        ent = None
        for k in idx:
            if hrs[k] >= 12:
                break
            o, bh, bl = g["o"].iloc[k], g["h"].iloc[k], g["l"].iloc[k]
            up, dn = bh >= hi, bl <= lo
            if up and dn:
                break                       # 同一根兩邊都碰到，分不出先後，這天不做
            if up or dn:
                sd = 1 if up else -1
                e = max(hi, o) if up else min(lo, o)
                ent = (k, sd, e)
                break
        if ent is None:
            continue
        k, sd, e = ent
        risk = abs(e / mid - 1) * 1e4
        x, xt, taker = None, None, False
        for j in idx[idx >= k]:
            o, bh, bl = g["o"].iloc[j], g["h"].iloc[j], g["l"].iloc[j]
            if (bl <= mid) if sd > 0 else (bh >= mid):    # 進場那根也保守算止損
                x = (min(mid, o) if sd > 0 else max(mid, o)) if j > k else mid
                xt, taker = g.index[j], True
                break
        if x is None:
            j = np.where(hrs == 16)[0]
            if len(j) == 0:
                continue
            x, xt = g["o"].iloc[j[0]], g.index[j[0]]
        rows.append((g.index[k], xt, sd, e, x, risk, True, taker))
    return pd.DataFrame(rows, columns=COLS)


def breakout_1m(s: Sample, m1: pd.DataFrame, end: int = 3) -> pd.DataFrame:
    """B1 的精確版（只有合約段有 1 分鐘線）：規則相同，用 1 分鐘線判斷先碰到哪一邊、止損有沒有先到。

    小時線版在進場那根只要低點碰到中點就算止損（分不出先後時取不利的），這版用來量那個假設偏了多少。不算新試驗。
    """
    rows = []
    for d, g, hrs in _day_bars(s):
        if g.index[0] < SWITCH:
            continue
        rg = asia_range(g, hrs, end)
        if rg is None:
            continue
        hi, lo = rg
        mid = (hi + lo) / 2
        if (hi / lo - 1) * 1e4 < 15:
            continue
        t0 = pd.Timestamp(d).tz_localize(NY)
        x = m1.loc[(t0 + pd.Timedelta(hours=end)).tz_convert("UTC"): (t0 + pd.Timedelta(hours=16)).tz_convert("UTC") - pd.Timedelta("1min")]
        if len(x) < 60:
            continue
        o, bh, bl = x["o"].to_numpy(), x["h"].to_numpy(), x["l"].to_numpy()
        n_in = (12 - end) * 60
        up, dn = np.where(bh[:n_in] >= hi)[0], np.where(bl[:n_in] <= lo)[0]
        ku, kd = (up[0] if len(up) else 10 ** 9), (dn[0] if len(dn) else 10 ** 9)
        if ku == kd:
            continue
        k, sd = (ku, 1) if ku < kd else (kd, -1)
        e = max(hi, o[k]) if sd > 0 else min(lo, o[k])
        hit = np.where((bl[k + 1:] <= mid) if sd > 0 else (bh[k + 1:] >= mid))[0]
        if len(hit):
            j = k + 1 + hit[0]
            px, xt, taker = (min(mid, o[j]) if sd > 0 else max(mid, o[j])), x.index[j], True
        else:
            px, xt, taker = x["c"].iloc[-1], x.index[-1] + pd.Timedelta("1min"), False
        rows.append((x.index[k], xt, sd, e, px, abs(e / mid - 1) * 1e4, True, taker))
    return pd.DataFrame(rows, columns=COLS)


def fakeout(s: Sample, end: int = 3) -> pd.DataFrame:
    """B2：突破亞洲高低點又收回區間內，反向做，止損在當日極值，止盈在區間中點，16:00 平倉。"""
    rows = []
    for d, g, hrs in _day_bars(s):
        rg = asia_range(g, hrs, end)
        if rg is None:
            continue
        hi, lo = rg
        mid = (hi + lo) / 2
        idx = np.where((hrs >= end) & (hrs < 16))[0]
        for n, k in enumerate(idx[:-1]):
            if hrs[k] >= 10:
                break
            bh, bl, c = g["h"].iloc[k], g["l"].iloc[k], g["c"].iloc[k]
            up, dn = (bh > hi) and (lo < c < hi), (bl < lo) and (lo < c < hi)
            if up and dn:
                break
            if not (up or dn):
                continue
            sd = -1 if up else 1
            k1 = idx[n + 1]
            e = g["o"].iloc[k1]
            stop = float(g["h"].iloc[: k + 1].max()) if up else float(g["l"].iloc[: k + 1].min())
            risk = sd * (e / stop - 1) * 1e4
            if risk < 10 or sd * (mid - e) <= 0:
                break
            x, xt, taker = None, None, False
            for j in idx[idx >= k1]:
                o, bh, bl = g["o"].iloc[j], g["h"].iloc[j], g["l"].iloc[j]
                if (bh >= stop) if sd < 0 else (bl <= stop):
                    x, xt, taker = (max(stop, o) if sd < 0 else min(stop, o)), g.index[j], True
                    break
                if (bl < mid) if sd < 0 else (bh > mid):
                    x, xt = mid, g.index[j]
                    break
            if x is None:
                j = np.where(hrs == 16)[0]
                if len(j) == 0:
                    break
                x, xt = g["o"].iloc[j[0]], g.index[j[0]]
            rows.append((g.index[k1], xt, sd, e, x, risk, False, taker))
            break
    return pd.DataFrame(rows, columns=COLS)


def trend(s: Sample, n: int = 24) -> pd.DataFrame:
    """T1：小時收盤創前 n 根新高（低）順向進，1.5 ATR 止損，跌破前 8 根低點或滿 24 根出場。"""
    h = s.h
    o, hi, lo, c = (h[k].to_numpy(float) for k in "ohlc")
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.c_[hi - lo, np.abs(hi - pc), np.abs(lo - pc)], axis=1)
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    up = pd.Series(hi).rolling(n).max().shift(1).to_numpy()
    dn = pd.Series(lo).rolling(n).min().shift(1).to_numpy()
    x8h = pd.Series(hi).rolling(8).max().shift(1).to_numpy()
    x8l = pd.Series(lo).rolling(8).min().shift(1).to_numpy()
    loc = h.index.tz_convert(NY)
    late = np.asarray((loc.dayofweek == 4) & (loc.hour >= 12))          # 週五 12:00 後不進
    fri16 = np.asarray((loc.dayofweek == 4) & (loc.hour == 16))
    seg = (h.index.to_series().diff() > pd.Timedelta("12h")).cumsum().to_numpy()   # 週末或資料斷點
    rows, i, m = [], n + 14, len(c)
    while i < m - 2:
        sd = 1 if c[i] > up[i] else (-1 if c[i] < dn[i] else 0)
        k = i + 1
        if sd == 0 or late[i] or late[k] or seg[k] != seg[i] or fri16[k]:
            i += 1
            continue
        e = o[k]
        stop = e - sd * 1.5 * atr[i]
        j, x, xt, taker = k, None, None, False
        while True:
            if (lo[j] <= stop) if sd > 0 else (hi[j] >= stop):
                x, xt, taker = (min(stop, o[j]) if sd > 0 else max(stop, o[j])), h.index[j], True
                break
            nxt = j + 1
            if nxt >= m or seg[nxt] != seg[j]:
                x, xt = c[j], h.index[j] + pd.Timedelta("1h")
                break
            if ((c[j] < x8l[j]) if sd > 0 else (c[j] > x8h[j])) or j - k + 1 >= 24 or fri16[nxt]:
                x, xt = o[nxt], h.index[nxt]
                break
            j = nxt
        rows.append((h.index[k], xt, sd, e, x, 1.5 * atr[i] / e * 1e4, True, taker))
        i = max(j, i + 1)
    return pd.DataFrame(rows, columns=COLS)


def weekend(p: pd.Series, thr: float = 0.0, h_out: int = 19) -> pd.DataFrame:
    """W：週日 17:00 相對週五 17:00 的偏離反向做，週日 h_out 點平倉。p = 1 分鐘收盤（24/7）。"""
    loc = p.index.tz_convert(NY)
    sun = pd.DatetimeIndex(sorted(set(loc.normalize()[loc.dayofweek == 6]))).tz_localize(None)

    def px(base, hour):
        t = (base + pd.Timedelta(hours=hour)).tz_localize(NY).tz_convert("UTC")
        return t, p.reindex(t - pd.Timedelta("1min")).to_numpy(float)     # 那一刻之前最後一根的收盤

    _, ref = px(sun - pd.Timedelta("2D"), 17)
    t_in, p_in = px(sun, 17)
    t_out, p_out = px(sun, h_out)
    dev = p_in / ref - 1
    sd = np.where(np.abs(dev) >= thr, -np.sign(dev), 0)
    sd = np.where(np.isnan(dev), 0, sd).astype(int)
    out = frame(t_in, t_out, sd, p_in, p_out)
    out["event"] = out["time"].dt.strftime("%Y%m%d")
    return out


def basis_z(win: int) -> pd.DataFrame:
    a, b = _hourly(_load("PAXGUSDT_perp_5m")), _hourly(_load("XAUUSDT_1m"))
    j = pd.concat([a["o"].rename("pa_o"), a["c"].rename("pa_c"), b["o"].rename("xa_o"), b["c"].rename("xa_c")], axis=1).dropna()
    sp = np.log(j["pa_c"] / j["xa_c"])
    j["z"] = (sp - sp.rolling(win).mean()) / sp.rolling(win).std()
    return j.dropna()


def basis(win: int = 168, z_in: float = 2.0, max_h: int = 72, weak: bool = False) -> pd.DataFrame:
    """P：PAXG／XAU 永續價差回歸。side=+1 表示買 PAXG、賣 XAU。weak=True 是對照（|z|<1 也照做）。"""
    j = basis_z(win)
    z, idx = j["z"].to_numpy(), j.index
    rows, i, m = [], 0, len(j)
    while i < m - 2:
        go = abs(z[i]) < 1 if weak else abs(z[i]) >= z_in
        if not go or idx[i + 1] - idx[i] != pd.Timedelta("1h"):
            i += 1
            continue
        sd, k = (-1 if z[i] > 0 else 1), i + 1
        e = k
        while True:          # z[e-1] 是第 e 根開盤前已知的 z
            e += 1
            if e >= m - 1 or e - k >= max_h or sd * z[e - 1] >= 0:
                break
        rows.append((idx[k], idx[e], sd, j["pa_o"].iloc[k], j["pa_o"].iloc[e], j["xa_o"].iloc[k], j["xa_o"].iloc[e]))
        i = e
    return pd.DataFrame(rows, columns=["time", "exit_t", "side", "pa_in", "pa_out", "xa_in", "xa_out"])


def finish_basis(tr: pd.DataFrame) -> pd.DataFrame:
    fx, fp = funding("XAUUSDT"), funding("PAXGUSDT")

    def fsum(f):
        c = f.cumsum()
        return np.array([c.asof(b) - c.asof(a) for a, b in zip(tr["time"], tr["exit_t"])])

    gross = tr["side"] * ((tr["pa_out"] / tr["pa_in"] - 1) - (tr["xa_out"] / tr["xa_in"] - 1)) * 1e4
    fund = tr["side"].to_numpy() * (fsum(fp) - fsum(fx))
    no = pd.Series(False, index=tr.index)
    xa1 = _side_cost(tr["time"], no, 1) + _side_cost(tr["exit_t"], no, 1)
    xa2 = _side_cost(tr["time"], no, 2) + _side_cost(tr["exit_t"], no, 2)
    tr = tr.assign(symbol="PAXG-XAU", gross_bp=gross, fund_bp=fund, risk_bp=R_BP)
    tr["net_bp"] = gross - xa1 - 2 * (PAXG_SIDE + PAXG_SLIP) - fund
    tr["r_net"] = tr["net_bp"] / R_BP
    tr["r_slip2"] = (gross - xa2 - 2 * (PAXG_SIDE + 2 * PAXG_SLIP) - fund) / R_BP
    tr["r_taker"] = (gross - 2 * (TAKER_FEE + TAKER_SLIP) - 2 * (PAXG_SIDE + PAXG_SLIP) - fund) / R_BP
    tr["r_nopromo"] = (tr["net_bp"] - 4.0) / R_BP
    return tr


# ---------------------------------------------------------------- 對照

def always_long(tr: pd.DataFrame, s: Sample) -> pd.DataFrame:
    """同樣的交易（同樣的進出場時間與價格），方向一律改成做多。"""
    return finish(tr[COLS].assign(side=1), s)


def shuffled(tr: pd.DataFrame, s: Sample, reps: int = 50, seed: int = 20261229) -> pd.DataFrame:
    """同樣的交易（同樣的進出場時間與價格），方向隨機打亂，重複 reps 次。"""
    side = tr["side"].to_numpy()
    rng = np.random.default_rng(seed)
    return pd.concat([finish(tr[COLS].assign(side=rng.permutation(side)), s) for _ in range(reps)], ignore_index=True)


def other_hours(s: Sample, h_in: int, h_out: int, side: int) -> pd.DataFrame:
    """S 的對照：同方向、同長度，換成其他每個小時起算。"""
    n = (h_out - h_in) % 24
    out = []
    for k in range(1, 24):
        a, b = (h_in + k) % 24, (h_in + k + n) % 24
        if a == 17 or (a < 17 <= a + n) or (18 > b > 17):
            continue                       # 跨過 17:00 休市的不比
        if a >= 18 or b > a:
            out.append(timed(s, a, b, side=side))
    return finish(pd.concat(out, ignore_index=True), s)


# ---------------------------------------------------------------- 組合起來

def build(s: Sample) -> dict[str, dict]:
    """回傳 {組名: {main, controls, neighbors}}（S、M、B、T；已含成本）。"""
    f = lambda t: finish(t, s)  # noqa: E731
    spec = {
        "S1": (lambda: timed(s, 18, 3), [lambda: timed(s, 19, 4)]),
        "S2": (lambda: timed(s, 5, 10, side=-1), [lambda: timed(s, 4, 9, side=-1), lambda: timed(s, 6, 11, side=-1)]),
        "M1": (lambda: timed(s, 16, 17, (18, 16)), [lambda: timed(s, 15, 16, (18, 15))]),
        "M2": (lambda: timed(s, 8, 12, (3, 8)), [lambda: timed(s, 7, 11, (2, 7)), lambda: timed(s, 9, 13, (4, 9))]),
        "M3": (lambda: timed(s, 3, 8, (18, 3)), [lambda: timed(s, 2, 7, (18, 2)), lambda: timed(s, 4, 9, (19, 4))]),
        "B1": (lambda: breakout(s, 3), [lambda: breakout(s, 2), lambda: breakout(s, 4)]),
        "B2": (lambda: fakeout(s, 3), [lambda: fakeout(s, 2), lambda: fakeout(s, 4)]),
        "T1": (lambda: trend(s, 24), [lambda: trend(s, 18), lambda: trend(s, 30)]),
    }
    out = {}
    for name, (main, neigh) in spec.items():
        raw = main()
        m = f(raw)
        if name == "S1":
            ctrl = [other_hours(s, 18, 3, 1), f(timed(s, 6, 15))]
        elif name == "S2":
            ctrl = [other_hours(s, 5, 10, -1), f(timed(s, 18, 23, side=-1))]
        else:
            ctrl = [always_long(m, s), shuffled(m, s)]
        out[name] = {"main": m, "controls": ctrl, "neighbors": [f(x()) for x in neigh]}
    return out


def build_w(p: pd.Series, s: Sample, symbol: str = "XAUUSDT") -> dict[str, dict]:
    f = lambda t: finish(t, s, symbol)  # noqa: E731（event 欄會跟著留下）
    allw = weekend(p, 0.0)
    w1 = weekend(p, 0.003)
    small = allw[~allw["time"].isin(w1["time"])]
    al = lambda t: f(t.assign(side=1))  # noqa: E731
    rng = np.random.default_rng(20261229)
    shuf = pd.concat([f(allw.assign(side=rng.choice(allw["side"].to_numpy(), len(allw)))) for _ in range(50)], ignore_index=True)
    return {"W1": {"main": f(w1), "controls": [f(small), al(w1)], "neighbors": [f(weekend(p, 0.002)), f(weekend(p, 0.004))]},
            "W2": {"main": f(allw), "controls": [al(allw), shuf], "neighbors": [f(weekend(p, 0.0, 20))]}}


def build_p() -> dict[str, dict]:
    out = {}
    for name, (win, mh) in {"P1": (168, 72), "P2": (72, 24)}.items():
        m = finish_basis(basis(win, 2.0, mh))
        rng = np.random.default_rng(20261229)
        sh = []
        for _ in range(50):
            b = basis(win, 2.0, mh)
            b["side"] = rng.choice([-1, 1], len(b))
            sh.append(finish_basis(b))
        out[name] = {"main": m, "controls": [finish_basis(basis(win, 2.0, mh, weak=True)), pd.concat(sh, ignore_index=True)],
                     "neighbors": [finish_basis(basis(win, 1.5, mh)), finish_basis(basis(win, 2.5, mh))]}
    return out


def tstat(x: pd.Series, t: pd.Series) -> float:
    """依進場日分群的 t。"""
    if len(x) < 3:
        return float("nan")
    g = (x - x.mean()).groupby(pd.DatetimeIndex(t).floor("D")).sum()
    return float(x.mean() * len(x) / np.sqrt((g ** 2).sum()))


def summary(name: str, pack: dict, sample: str) -> dict:
    m = pack["main"]
    if len(m) == 0:
        return {"組": name, "樣本": sample, "筆數": 0}
    yrs = (m["exit_t"].max() - m["time"].min()).days / 365.25
    return {"組": name, "樣本": sample, "筆數": len(m), "每年筆數": len(m) / yrs, "勝率": (m["net_bp"] > 0).mean(),
            "毛利bp": m["gross_bp"].mean(), "淨利bp": m["net_bp"].mean(), "淨R": m["r_net"].mean(), "t": tstat(m["r_net"], m["time"]),
            "全吃單R": m["r_taker"].mean(), "無優惠R": m["r_nopromo"].mean(), "滑價加倍R": m["r_slip2"].mean(),
            "資金費bp": m["fund_bp"].mean(), "年合計R": m["r_net"].sum() / yrs,
            "對照R": "／".join(f"{c['r_net'].mean():+.3f}" for c in pack["controls"]),
            "鄰近R": "／".join(f"{c['r_net'].mean():+.3f}" for c in pack["neighbors"])}


def gate(name: str, pack: dict, base: pd.DataFrame | None) -> dict:
    from research.validation_gate import GateConfig, evaluate

    m = pack["main"]
    if len(m) < 5:
        return {"組": name, "結論": "交易太少", "沒過": ""}
    cols = ["symbol", "side", "time", "exit_t", "r_net", "r_slip2"] + (["event"] if "event" in m.columns else [])
    cfg = GateConfig(family_trials=FAMILY[name[0]], risk=0.003)
    res = evaluate(m[cols], baseline=base, random_baseline=[c[["symbol", "side", "time", "exit_t", "r_net"]] for c in pack["controls"]],
                   cfg=cfg, rcol="r_net", neighbors=[c[["symbol", "side", "time", "exit_t", "r_net"]] for c in pack["neighbors"]])
    (OUT / "gold_st_gate").mkdir(exist_ok=True)
    (OUT / "gold_st_gate" / f"{name}.txt").write_text(res["verdict"] + "\n" + "\n".join(
        f"{k}: {v['status']} {v.get('detail', '')}" for k, v in res["checks"].items()), encoding="utf-8")
    fp = res["checks"].get("family_p", {})
    return {"組": name, "結論": res["verdict"], "家族p": fp.get("value"), "沒過": ",".join(res.get("failed", [])),
            "略過": ",".join(res.get("skipped", []))}


def main() -> None:
    ss = samples()
    xau1 = _load("XAUUSDT_1m")["c"]
    packs = build(ss["recent"]) | build_w(xau1[xau1.index >= SWITCH - pd.Timedelta("3D")], ss["recent"]) | build_p()
    old = build(ss["old"])
    pax = _load("PAXGUSDT_perp_5m")["c"].resample("1min").ffill()
    fp = funding("PAXGUSDT")
    wp = build_w(pax, Sample("paxg", ss["recent"].h, pd.DatetimeIndex([], tz="UTC"), fp, float(fp.mean())), "PAXGUSDT")
    rows = [summary(k, v, "近兩年") for k, v in packs.items()] + [summary(k, v, "2020-09～2024-07（PAXG）") for k, v in old.items()]
    rows += [summary(k, v, "PAXG 永續 2025-03 起") for k, v in wp.items()]
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "gold_st_summary_20261229.csv", index=False)
    try:
        from research.candidates_common import vegas_book
        base = vegas_book()
    except FileNotFoundError:
        base = None
    g = pd.DataFrame([gate(k, v, base) for k, v in packs.items()])
    g.to_csv(OUT / "gold_st_gate_20261229.csv", index=False)
    for k, v in packs.items():
        v["main"].to_csv(OUT / "gold_st_gate" / f"{k}_trades.csv.gz", index=False)
    # 近兩年拆成期貨段與合約段
    seg = []
    for k, v in packs.items():
        m = v["main"]
        for nm, x in (("期貨段（～2025-12）", m[m["time"] < SWITCH]), ("合約段（2025-12～）", m[m["time"] >= SWITCH])):
            if len(x):
                seg.append({"組": k, "段": nm, "筆數": len(x), "毛利bp": x["gross_bp"].mean(), "淨R": x["r_net"].mean(), "t": tstat(x["r_net"], x["time"])})
    pd.DataFrame(seg).to_csv(OUT / "gold_st_segments_20261229.csv", index=False)
    b1x = finish(breakout_1m(ss["recent"], _load("XAUUSDT_1m")), ss["recent"])
    b1h = packs["B1"]["main"]
    b1h = b1h[b1h["time"] >= SWITCH]
    ex = pd.DataFrame([{"版本": nm, "筆數": len(x), "勝率": (x["net_bp"] > 0).mean(), "毛利bp": x["gross_bp"].mean(), "淨R": x["r_net"].mean(),
                        "t": tstat(x["r_net"], x["time"]), "滑價加倍R": x["r_slip2"].mean(), "月數": x["time"].dt.strftime("%Y%m").nunique()}
                       for nm, x in (("小時線（保守）", b1h), ("1 分鐘線（精確）", b1x))])
    ex.to_csv(OUT / "gold_st_b1_exact_20261229.csv", index=False)
    b1x.to_csv(OUT / "gold_st_gate" / "B1_exact_trades.csv.gz", index=False)
    print(ex.round(3).to_string(index=False))
    with pd.option_context("display.width", 280, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print(tab.to_string(index=False))
        print(pd.DataFrame(seg).to_string(index=False))
        print(g.to_string(index=False))


def describe() -> None:
    ss = samples()
    rows = []
    paxg = _weekday_only(_hourly(_load("PAXGUSDT_spot_5m")))
    same = Sample("paxg_recent", paxg[paxg.index >= OLD_END], ss["old"].roll, ss["old"].fund, 0.0)
    for nm, s in (("2020-09～2024-07（PAXG）", ss["old"]), ("2024-08～2026-12（PAXG，同一把尺）", same), ("2024-08～2026-12（期貨＋合約）", ss["recent"])):
        h = s.h
        r1 = np.log(h["c"] / h["o"])
        loc = h.index.tz_convert(NY)
        tday = (loc + pd.Timedelta("6h")).normalize()
        g = r1.groupby(tday)
        full = g.count() >= 22
        v1 = (r1 ** 2).groupby(tday).sum()[full].mean()
        row = {"期間": nm, "日波動bp": float(np.sqrt(v1) * 1e4)}
        for n in (4, 8, 23):
            blk = r1.groupby([tday, (g.cumcount() // n)]).agg(["sum", "count"])
            blk = blk[blk["count"] == n]["sum"]
            row[f"VR{n}"] = float((blk ** 2).mean() / (n * (r1 ** 2).mean()))
        rows.append(row)
    d = pd.DataFrame(rows)
    d["日波動÷掛單來回2bp"] = d["日波動bp"] / 2
    d["日波動÷吃單來回10bp"] = d["日波動bp"] / 10
    d.to_csv(OUT / "gold_st_describe_20261229.csv", index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    describe() if "describe" in sys.argv else main()
