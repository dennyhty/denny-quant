"""第二份登記（跨交易所溢價與鏈上指標）的資料下載：Coinbase 與 Upbit 1H K 線、Coin Metrics 日資料、美元兌韓元。2026-12-29。

規則：reports/signals/prereg_premium_onchain_20261229.md。快取：data_dir("coinbase_1h")、("upbit_1h")、("coinmetrics")、("yahoo_macro")。
請求放慢到每個網站每秒 ≤ 5 次；404 以外的錯誤重試，全部失敗就丟例外（不當成沒資料）。寫檔先寫暫存檔再改名。

python -m research.premium_data coinbase|upbit|coinmetrics|fx
"""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from denny_quant.data_cache import data_dir

CB_DIR = data_dir("coinbase_1h")
UP_DIR = data_dir("upbit_1h")
CM_DIR = data_dir("coinmetrics")
FX_DIR = data_dir("yahoo_macro")
START = pd.Timestamp("2020-01-01", tz="UTC")
CM_METRICS = ["CapMVRVCur", "FlowInExNtv", "FlowOutExNtv", "SplyExNtv", "AdrActCnt"]


class Limiter:
    def __init__(self, per_sec: float):
        self.gap, self.next, self.lock = 1.0 / per_sec, 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


CB_LIM, UP_LIM = Limiter(5), Limiter(5)


def _get(url: str, lim: Limiter | None = None, tries: int = 6, **kw):
    last = None
    for k in range(tries):
        if lim:
            lim.wait()
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}, **kw)
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(3 * (k + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}：{last}")


def _atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)


# ---------------------------------------------------------------- Coinbase

def cb_candles(product: str, lo: pd.Timestamp, hi: pd.Timestamp, gran: int = 3600) -> list:
    """[時間(秒), 低, 高, 開, 收, 量]，新到舊。時間是 K 線開盤時間（UTC）。"""
    r = _get(f"https://api.exchange.coinbase.com/products/{product}/candles", CB_LIM,
             params={"granularity": gran, "start": lo.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": hi.strftime("%Y-%m-%dT%H:%M:%SZ")})
    return [] if r is None else r.json()


def parse_cb(rows: list) -> pd.DataFrame:
    """Coinbase 回傳新到舊 → 轉成舊到新，欄位 time（開盤時間 UTC）、close、volume。"""
    if not rows:
        return pd.DataFrame(columns=["time", "close", "volume"])
    d = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
    d["time"] = pd.to_datetime(d["t"], unit="s", utc=True)
    return d.drop_duplicates("time").sort_values("time")[["time", "close", "volume"]].reset_index(drop=True)


def fetch_cb(coin: str) -> int:
    path = CB_DIR / f"{coin}.csv.gz"
    if path.exists():
        return 0
    prod = f"{coin}-USD"
    end = pd.Timestamp.now(tz="UTC").floor("h")
    # 先用日線找上市日（每次 300 天）
    lo, first = START, None
    while lo < end:
        rows = cb_candles(prod, lo, min(lo + pd.Timedelta(days=299), end), 86400)
        if rows:
            first = pd.to_datetime(min(r[0] for r in rows), unit="s", utc=True)
            break
        lo += pd.Timedelta(days=300)
    if first is None:
        _atomic(pd.DataFrame(columns=["time", "close", "volume"]), path)
        return 0
    parts, t = [], first.floor("D")
    while t < end:
        parts.append(parse_cb(cb_candles(prod, t, min(t + pd.Timedelta(hours=299), end))))
        t += pd.Timedelta(hours=300)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("time").sort_values("time")
    _atomic(df, path)
    return len(df)


# ---------------------------------------------------------------- Upbit

def parse_up(rows: list) -> pd.DataFrame:
    """Upbit 有 UTC 與 KST 兩個時間欄，這裡只用 candle_date_time_utc（開盤時間）。新到舊 → 舊到新。"""
    if not rows:
        return pd.DataFrame(columns=["time", "close", "krw_turnover"])
    d = pd.DataFrame(rows)
    d["time"] = pd.to_datetime(d["candle_date_time_utc"], utc=True)
    d = d.rename(columns={"trade_price": "close", "candle_acc_trade_price": "krw_turnover"})
    return d.drop_duplicates("time").sort_values("time")[["time", "close", "krw_turnover"]].reset_index(drop=True)


def fetch_up(coin: str) -> int:
    path = UP_DIR / f"{coin}.csv.gz"
    if path.exists():
        return 0
    parts, to = [], pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=1)
    while to > START:
        r = _get("https://api.upbit.com/v1/candles/minutes/60", UP_LIM,
                 params={"market": f"KRW-{coin}", "count": 200, "to": to.strftime("%Y-%m-%dT%H:%M:%SZ")})
        rows = [] if r is None else r.json()
        if not rows:
            break
        d = parse_up(rows)
        parts.append(d)
        nxt = d["time"].min()
        if nxt >= to:
            break
        to = nxt
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["time", "close", "krw_turnover"])
    df = df.drop_duplicates("time").sort_values("time")
    df = df[df["time"] >= START]
    _atomic(df, path)
    return len(df)


# ---------------------------------------------------------------- Coin Metrics、匯率

def fetch_cm() -> None:
    for asset in ("btc", "eth"):
        path = CM_DIR / f"{asset}_1d.csv.gz"
        rows, token = [], None
        while True:
            p = {"assets": asset, "metrics": ",".join(CM_METRICS), "frequency": "1d", "page_size": 10000,
                 "start_time": "2010-07-01"}
            if token:
                p["next_page_token"] = token
            r = _get("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics", None, params=p)
            j = r.json()
            rows += j["data"]
            token = j.get("next_page_token")
            if not token:
                break
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["time"], utc=True).dt.strftime("%Y-%m-%d")
        for m in CM_METRICS:
            df[m] = pd.to_numeric(df.get(m), errors="coerce")
        _atomic(df[["date", *CM_METRICS]], path)
        print(asset, len(df), df["date"].min(), df["date"].max(), flush=True)


def fetch_fx() -> None:
    path = FX_DIR / "KRWX_1d.csv.gz"
    r = _get("https://query1.finance.yahoo.com/v8/finance/chart/KRW=X", None,
             params={"period1": 946684800, "period2": int(time.time()), "interval": "1d"})
    j = r.json()["chart"]["result"][0]
    df = pd.DataFrame({"date": pd.to_datetime(j["timestamp"], unit="s", utc=True).strftime("%Y-%m-%d"),
                       "close": j["indicators"]["quote"][0]["close"]}).dropna()
    _atomic(df.drop_duplicates("date", keep="last"), path)
    print("fx", len(df), df["date"].min(), df["date"].max())


def pool_coins() -> list[str]:
    """基準交易用到的幣（含 BTC、ETH）。"""
    from research.universe_buckets import base_coin
    tr = pd.read_csv("output/od_signals.csv.gz", usecols=["symbol"])
    return sorted({base_coin(s)[-1] for s in tr["symbol"].unique()} | {"BTC", "ETH"})


def listings() -> tuple[set, set]:
    cb = requests.get("https://api.exchange.coinbase.com/products", timeout=30).json()
    ub = requests.get("https://api.upbit.com/v1/market/all", timeout=30).json()
    return ({p["base_currency"] for p in cb if p["quote_currency"] == "USD"},
            {m["market"][4:] for m in ub if m["market"].startswith("KRW-")})


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "coinbase"
    coins = pool_coins()
    cb, up = listings()
    if cmd == "coinbase":
        todo = ["BTC", "ETH", "USDT"] + [c for c in coins if c in cb and c not in ("BTC", "ETH")]
        with ThreadPoolExecutor(6) as ex:
            for c, n in zip(todo, ex.map(fetch_cb, todo)):
                print("coinbase", c, n, flush=True)
    elif cmd == "upbit":
        todo = ["BTC"] + [c for c in coins if c in up and c != "BTC"]
        with ThreadPoolExecutor(6) as ex:
            for c, n in zip(todo, ex.map(fetch_up, todo)):
                print("upbit", c, n, flush=True)
    elif cmd == "coinmetrics":
        fetch_cm()
    elif cmd == "fx":
        fetch_fx()


if __name__ == "__main__":
    main()
