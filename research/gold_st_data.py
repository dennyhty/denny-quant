"""黃金短線研究的資料下載（2026-12-29，只做研究）。規格：reports/signals/prereg_gold_shortterm_20261229.md。

python -m research.gold_st_data            # K 線（幣安 XAU 永續、指數價、PAXG 現貨與永續、Yahoo 黃金期貨 1H）
python -m research.gold_st_data ticks      # 抽樣日的逐筆成交（估價差、驗證掛單成交假設）
"""

from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from denny_quant.data_cache import data_dir

ROOT = data_dir("gold_st")
BASE = "https://data.binance.vision/data"
# (檔名, 路徑樣板, 起始月)
KLINES = {
    "XAUUSDT_1m": ("futures/um/{f}/klines/XAUUSDT/1m/XAUUSDT-1m-{d}.zip", "2025-12"),
    "XAUUSDT_index_1m": ("futures/um/{f}/indexPriceKlines/XAUUSDT/1m/XAUUSDT-1m-{d}.zip", "2025-12"),
    "XAGUSDT_1m": ("futures/um/{f}/klines/XAGUSDT/1m/XAGUSDT-1m-{d}.zip", "2026-01"),
    "PAXGUSDT_perp_5m": ("futures/um/{f}/klines/PAXGUSDT/5m/PAXGUSDT-5m-{d}.zip", "2025-03"),
    "PAXGUSDT_spot_5m": ("spot/{f}/klines/PAXGUSDT/5m/PAXGUSDT-5m-{d}.zip", "2020-09"),
}
LAST_MONTH, DAILY_MONTH = "2026-11", "2026-12"


def _get(url: str):
    for k in range(4):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if k == 3:
                raise
    return None


def _kline(url: str):
    raw = _get(url)
    if raw is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), low_memory=False)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)
    d.columns = ["t", "o", "h", "l", "c", "v"]
    big = d["t"] > 1e14  # 現貨 2025 起改成微秒
    d.loc[big, "t"] = d.loc[big, "t"] // 1000
    return d


def klines() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(12) as ex:
        for name, (tpl, start) in KLINES.items():
            p = ROOT / f"{name}.csv.gz"
            if p.exists():
                continue
            urls = [f"{BASE}/{tpl.format(f='monthly', d=m)}" for m in map(str, pd.period_range(start, LAST_MONTH, freq="M"))]
            urls += [f"{BASE}/{tpl.format(f='daily', d=d.strftime('%Y-%m-%d'))}"
                     for d in pd.date_range(f"{DAILY_MONTH}-01", f"{DAILY_MONTH}-28")]
            parts = [x for x in ex.map(_kline, urls) if x is not None]
            d = pd.concat(parts).drop_duplicates("t").sort_values("t")
            d.to_csv(p, index=False)
            print(name, len(d), pd.to_datetime(d["t"].iloc[[0, -1]], unit="ms").tolist(), flush=True)
    for sym in ("GC=F", "SI=F"):
        p = ROOT / f"yahoo_{sym.replace('=', '_')}_1h.csv.gz"
        if p.exists():
            continue
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1h&range=730d",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        j = r.json()["chart"]["result"][0]
        q = j["indicators"]["quote"][0]
        d = pd.DataFrame({"t": [x * 1000 for x in j["timestamp"]], "o": q["open"], "h": q["high"], "l": q["low"],
                          "c": q["close"], "v": q["volume"]}).dropna(subset=["c"])
        d.to_csv(p, index=False)
        print(sym, len(d), pd.to_datetime(d["t"].iloc[[0, -1]], unit="ms").tolist(), flush=True)


def _ticks(day: str):
    raw = _get(f"{BASE}/futures/um/daily/aggTrades/XAUUSDT/XAUUSDT-aggTrades-{day}.zip")
    if raw is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    d = pd.read_csv(z.open(z.namelist()[0]))
    d = d.rename(columns={"transact_time": "t", "is_buyer_maker": "bm", "price": "p", "quantity": "q"})[["t", "p", "q", "bm"]]
    d["bm"] = d["bm"].astype(str).str.lower().eq("true")
    return d


def ticks() -> None:
    """每月第 2 個週三與第 3 個週六（平日、週末各一天），2026-01 起。"""
    out = ROOT / "ticks"
    out.mkdir(parents=True, exist_ok=True)
    days = []
    for m in pd.period_range("2026-01", LAST_MONTH, freq="M"):
        ds = pd.date_range(m.start_time, m.end_time)
        days += [ds[ds.dayofweek == 2][1], ds[ds.dayofweek == 5][2]]
    for d in days:
        p = out / f"{d:%Y%m%d}.csv.gz"
        if p.exists():
            continue
        x = _ticks(f"{d:%Y-%m-%d}")
        if x is not None:
            x.to_csv(p, index=False)
            print(d.date(), len(x), flush=True)


if __name__ == "__main__":
    ticks() if "ticks" in sys.argv else klines()
