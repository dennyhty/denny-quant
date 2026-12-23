"""短線策略跨商品測試（2026-12-23，只做研究）。規格：reports/signals/prereg_shortterm_20261223.md。

python -m research.shortterm download   # 5 分 K 存到 data_cache/binance_5m
python -m research.shortterm
"""

from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numba import njit

from denny_quant.data_cache import data_dir

GROUPS = {"幣": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT"], "金屬": ["XAUUSDT", "XAGUSDT"],
          "美股": ["TSLAUSDT", "NVDAUSDT", "MUUSDT", "SPYUSDT", "QQQUSDT", "SNDKUSDT", "SOXLUSDT"]}
URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/5m/{s}-5m-{m}.zip"
FEES = {"USDT": (2.0, 5.0), "USDC": (0.0, 4.0)}  # 掛單、吃單（bp）
SLIP = {"幣": 1.0, "金屬": 2.0, "美股": 2.0}
STRATS = ("REV", "VWAP", "BRK", "EMA", "ORB")
THROUGH = 1e-4
T_NEED = 3.35


def _month(s: str, m: str):
    r = requests.get(URL.format(s=s, m=m), timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    raw = zipfile.ZipFile(io.BytesIO(r.content))
    d = pd.read_csv(raw.open(raw.namelist()[0]), header=None, usecols=range(6), low_memory=False)
    return d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)


def download() -> None:
    root = data_dir("binance_5m")
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        for g, syms in GROUPS.items():
            months = [str(p) for p in pd.period_range("2022-01" if g == "幣" else "2025-10", "2026-11", freq="M")]
            for s in syms:
                p = root / f"{s}_5m.csv.gz"
                if p.exists():
                    continue
                parts = [x for x in ex.map(lambda m: _month(s, m), months) if x is not None]
                if parts:
                    d = pd.concat(parts)
                    d.columns = ["t", "o", "h", "l", "c", "v"]
                    d.drop_duplicates("t").sort_values("t").to_csv(p, index=False)
                    print(s, len(d), flush=True)


@njit(cache=True)
def sim(o, h, l, c, atr, side, tp_px, maker, slip, n_hold, thru):
    """回傳 (訊號根, 出場根, 方向, 毛利 bp, 進場是否吃單, 出場是否吃單)。tp_px 為 nan 時止盈 = 2R。"""
    out = []
    n, i = len(c), 0
    while i < n - 2:
        s = side[i]
        if s == 0 or not atr[i] > 0:
            i += 1
            continue
        if maker:
            e, k = c[i], -1
            for j in range(i + 1, min(i + 4, n)):
                if (s > 0 and l[j] <= e * (1 - thru)) or (s < 0 and h[j] >= e * (1 + thru)):
                    k = j
                    break
            if k < 0:
                i += 1
                continue
        else:
            k = i + 1
            e = o[k] * (1 + s * slip)
        stop = e - s * 1.5 * atr[i]
        tp = tp_px[i] if tp_px[i] == tp_px[i] else e + s * 3.0 * atr[i]
        if s * (tp - e) <= 0:
            i += 1
            continue
        x, xt, j = 0.0, True, k
        while True:
            if s * ((l[j] if s > 0 else h[j]) - stop) <= 0:
                px = stop if (j == k or s * (o[j] - stop) > 0) else o[j]
                x = px * (1 - s * slip)
                break
            # 掛單成交那根不知道先後，不認當根止盈
            if not (maker and j == k) and s * ((h[j] if s > 0 else l[j]) - tp * (1 + s * thru)) >= 0:
                x, xt = tp, False
                break
            if j - k >= n_hold or j == n - 1:
                x = c[j] * (1 - s * slip)
                break
            j += 1
        out.append((i, j, s, s * (x / e - 1) * 1e4, 0 if maker else 1, 1 if xt else 0))
        i = j
    return out


def signals(d: pd.DataFrame, strat: str, group: str, mins: int):
    c, h, l = d["c"], d["h"], d["l"]
    side, tp = pd.Series(0, index=d.index), pd.Series(np.nan, index=d.index)
    if strat == "REV":
        m, sd = c.rolling(20).mean(), c.rolling(20).std()
        side = (c < m - 2 * sd).astype(int) - (c > m + 2 * sd).astype(int)
        tp = m
    elif strat == "VWAP":
        day = d.index.floor("D")
        p = (h + l + c) / 3
        cv, cpv, cp2 = d["v"].groupby(day).cumsum(), (p * d["v"]).groupby(day).cumsum(), (p * p * d["v"]).groupby(day).cumsum()
        vw = cpv / cv
        sd = np.sqrt((cp2 / cv - vw ** 2).clip(lower=0))
        ok = d.groupby(day).cumcount() >= 12
        side = ((c < vw - 2 * sd) & ok).astype(int) - ((c > vw + 2 * sd) & ok).astype(int)
        tp = vw
    elif strat in ("BRK", "EMA"):
        e200 = c.ewm(span=200, adjust=False).mean()
        if strat == "BRK":
            up, dn = c > h.rolling(20).max().shift(1), c < l.rolling(20).min().shift(1)
        else:
            x = np.sign(c.ewm(span=9, adjust=False).mean() - c.ewm(span=21, adjust=False).mean())
            up, dn = (x > 0) & (x.shift(1) <= 0), (x < 0) & (x.shift(1) >= 0)
        side = (up & (c > e200)).astype(int) - (dn & (c < e200)).astype(int)
    else:
        loc = d.index if group == "幣" else d.index.tz_convert("America/New_York")
        off = 0 if group == "幣" else 570
        mod = loc.hour * 60 + loc.minute - off
        day = loc.strftime("%Y%m%d")
        valid = np.ones(len(d), bool) if group == "幣" else np.asarray(loc.dayofweek < 5)
        inr = (mod >= 0) & (mod < 60) & valid
        hi = pd.Series(np.where(inr, h, np.nan), index=d.index).groupby(day).cummax().groupby(day).ffill()
        lo = pd.Series(np.where(inr, l, np.nan), index=d.index).groupby(day).cummin().groupby(day).ffill()
        post = (mod >= 60) & valid & (mod < (1440 if group == "幣" else 390))
        side = ((c > hi) & post).astype(int) - ((c < lo) & post).astype(int)
        side = side.where((side != 0) & ((side != 0).groupby(day).cumsum() == 1), 0)
    side[: 200] = 0
    return side.to_numpy(np.int64), tp.to_numpy(float)


def one(args) -> list:
    g, s = args
    p = data_dir("binance_5m") / f"{s}_5m.csv.gz"
    if not p.exists():
        return []
    d5 = pd.read_csv(p)
    d5.index = pd.to_datetime(d5.pop("t"), unit="ms", utc=True)
    out = []
    for mins in (5, 15):
        d = d5 if mins == 5 else d5.resample("15min").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum"}).dropna()
        pc = d["c"].shift(1)
        tr = pd.concat([d["h"] - d["l"], (d["h"] - pc).abs(), (d["l"] - pc).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
        a = [d[k].to_numpy(float) for k in "ohlc"]
        for st in STRATS:
            side, tp = signals(d, st, g, mins)
            for maker in (False, True):
                r = pd.DataFrame(sim(*a, atr, side, tp, maker, SLIP[g] / 1e4, 48, THROUGH),
                                 columns=["i", "j", "side", "gross", "et", "xt"])
                if len(r):
                    r = r.assign(group=g, sym=s, strat=st, tf=mins, entry="掛單" if maker else "吃單", time=d.index[r["i"]])
                    out.append(r)
    return out


def tday(x: pd.Series, t: pd.Series) -> float:
    g = (x - x.mean()).groupby(t.dt.floor("D")).sum()
    return float(x.mean() * len(x) / np.sqrt((g ** 2).sum()))


def main() -> None:
    with ProcessPoolExecutor(4) as ex:
        tr = pd.concat([y for x in ex.map(one, [(g, s) for g, v in GROUPS.items() for s in v]) for y in x], ignore_index=True)
    rows = []
    for k, x in tr.groupby(["group", "strat", "tf", "entry"], sort=False):
        mid = x["time"].min() + (x["time"].max() - x["time"].min()) / 2
        days = (x["time"].max() - x["time"].min()).days
        r = dict(zip(("group", "strat", "tf", "entry"), k)) | {"n": len(x), "per_day": len(x) / days, "gross_bp": x["gross"].mean()}
        for f, (mk, tk) in FEES.items():
            net = x["gross"] - np.where(x["et"] == 1, tk, mk) - np.where(x["xt"] == 1, tk, mk)
            t, h1, h2 = tday(net, x["time"]), net[x["time"] < mid].mean(), net[x["time"] >= mid].mean()
            r |= {f"net_{f}": net.mean(), f"t_{f}": t, f"win_{f}": (net > 0).mean(), f"h1_{f}": h1, f"h2_{f}": h2,
                  f"pass_{f}": bool(t >= T_NEED and h1 > 0 and h2 > 0)}
        r["t_gross"] = tday(x["gross"], x["time"])
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv("reports/signals/shortterm_20261223.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.max_rows", 99):
        print(out.round(2).sort_values("net_USDC", ascending=False).to_string(index=False))


if __name__ == "__main__":
    download() if "download" in sys.argv else main()
