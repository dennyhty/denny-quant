"""鏈上與衍生品數據研究的資料下載與整理（2026-12-29，只做研究）。

事先登記：reports/signals/prereg_onchain_derivs_20261229.md。四種資料，快取都在 data_dir(...) 底下：

  D1 defillama_cex     api.llama.fi/protocol/{slug} 的 tokens（各交易所錢包每個幣的數量，日資料）
  D2 binance_depth     data.binance.vision bookDepth → 每個合約一個 csv.gz，每小時一列（買／賣 ±1~5% 內平均掛單金額）
  D3 binance_quarterly BTC、ETH 季度合約 1H 收盤（所有合約合併一檔）
  D4 binance_bvol      BTC、ETH 的 BVOL 指數，每小時最後一筆

寫檔都先寫暫存檔再改名。

python -m research.onchain_derivs_data cex|quarterly|bvol|stable
python -m research.onchain_derivs_data depth      # 依 output/vx_trades.csv.gz 需要的（代號, 日期）下載
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from denny_quant.data_cache import data_dir

CEX_SLUGS = ["binance-cex", "okx", "bybit", "bitfinex", "bitget", "kucoin", "gate-io", "htx", "crypto-com", "mexc",
             "robinhood"]
VISION = "https://data.binance.vision"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
CEX_DIR = data_dir("defillama_cex")
DEPTH_DIR = data_dir("binance_depth")
QUARTERLY_DIR = data_dir("binance_quarterly")
BVOL_DIR = data_dir("binance_bvol")


def _atomic_csv(df: pd.DataFrame, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False, compression="gzip", **kw)
    os.replace(tmp, path)


def _get(url: str, tries: int = 5) -> requests.Response | None:
    """404（檔案不存在）回傳 None；其他錯誤重試，全部失敗就丟例外（不能把網路錯誤當成「沒有資料」存起來）。"""
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}：{last}")


# ---------------------------------------------------------------- D1 交易所儲備

def fetch_cex() -> None:
    for slug in CEX_SLUGS:
        path = CEX_DIR / f"{slug}.csv.gz"
        if path.exists():
            continue
        r = _get(f"https://api.llama.fi/protocol/{slug}")
        if r is None:
            print("失敗", slug, file=sys.stderr)
            continue
        d = r.json()
        usd = {x["date"]: x["tokens"] for x in d.get("tokensInUsd", [])}
        rows = []
        for x in d.get("tokens", []):
            ts = x["date"]
            if ts % 86400:  # 非整日（最後一筆是當下的部分資料）不用
                continue
            u = usd.get(ts, {})
            for tok, q in x["tokens"].items():
                rows.append((ts, tok, q, u.get(tok, np.nan)))
        df = pd.DataFrame(rows, columns=["ts", "token", "qty", "usd"])
        df["date"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
        _atomic_csv(df[["date", "token", "qty", "usd"]], path)
        print(slug, len(df), df["date"].min(), df["date"].max(), flush=True)


def fetch_stable() -> None:
    """D5：全市場穩定幣總量（日資料，美元）。"""
    path = data_dir("defillama_stable") / "total.csv.gz"
    r = _get("https://stablecoins.llama.fi/stablecoincharts/all")
    d = r.json()
    df = pd.DataFrame({"date": pd.to_datetime([int(x["date"]) for x in d], unit="s", utc=True).strftime("%Y-%m-%d"),
                       "usd": [x["totalCirculatingUSD"].get("peggedUSD") for x in d]})
    _atomic_csv(df, path)
    print("stable", len(df), df["date"].min(), df["date"].max())


def load_cex() -> pd.DataFrame:
    parts = []
    for slug in CEX_SLUGS:
        p = CEX_DIR / f"{slug}.csv.gz"
        if p.exists():
            d = pd.read_csv(p)
            d["ex"] = slug
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- D3 季度合約

def _s3_keys(prefix: str) -> list[str]:
    keys, marker = [], ""
    while True:
        r = _get(f"{S3}?prefix={prefix}&marker={marker}")
        if r is None:
            break
        ks = re.findall(r"<Key>([^<]*)</Key>", r.text)
        keys += [k for k in ks if k.endswith(".zip")]
        if "<IsTruncated>true</IsTruncated>" not in r.text:
            break
        marker = ks[-1]
    return keys


def _read_klines_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        raw = z.read(z.namelist()[0]).decode()
    df = pd.read_csv(io.StringIO(raw), header=None if not raw[:1].isalpha() else 0)
    df = df.iloc[:, :6]
    df.columns = ["open_time", "open", "high", "low", "close", "volume"]
    return df


def fetch_quarterly() -> None:
    for base in ("BTC", "ETH"):
        path = QUARTERLY_DIR / f"{base}USDT_1h.csv.gz"
        r = _get(f"{S3}?delimiter=/&prefix=data/futures/um/monthly/klines/{base}USDT_")
        contracts = sorted(set(re.findall(rf"klines/({base}USDT_\d{{6}})/", r.text)))
        keys = []
        for c in contracts:
            for kind in ("monthly", "daily"):
                keys += _s3_keys(f"data/futures/um/{kind}/klines/{c}/1h/")
        # 日檔只補月檔還沒涵蓋的月份
        have_m = {(k.split("/")[5], k[-11:-4]) for k in keys if "/monthly/" in k}
        keys = [k for k in keys if "/monthly/" in k or (k.split("/")[5], k[-14:-7]) not in have_m]

        def one(k):
            r = _get(f"{VISION}/{k}")
            if r is None:
                return None
            d = _read_klines_zip(r.content)
            d["contract"] = k.split("/")[5]
            return d
        with ThreadPoolExecutor(12) as ex:
            got = [d for d in ex.map(one, keys) if d is not None]
        df = pd.concat(got, ignore_index=True)
        ts = pd.to_numeric(df["open_time"])
        unit = "us" if ts.max() > 4e12 else "ms"
        df["time"] = pd.to_datetime(ts, unit=unit, utc=True)
        df = df[["time", "contract", "close"]].drop_duplicates(["time", "contract"]).sort_values(["contract", "time"])
        _atomic_csv(df, path)
        print(base, len(contracts), "contracts", len(df), df["time"].min(), df["time"].max(), flush=True)


def load_quarterly(base: str) -> pd.DataFrame:
    d = pd.read_csv(QUARTERLY_DIR / f"{base}USDT_1h.csv.gz", parse_dates=["time"])
    d["time"] = pd.to_datetime(d["time"], utc=True)
    return d


# ---------------------------------------------------------------- D4 BVOL

def _bvol_day(args):
    sym, day = args
    r = _get(f"{VISION}/data/option/daily/BVOLIndex/{sym}BVOLUSDT/{sym}BVOLUSDT-BVOLIndex-{day}.zip")
    if r is None:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), usecols=["calc_time", "index_value"])
    d["h"] = pd.to_datetime(d["calc_time"], unit="ms", utc=True).dt.floor("h")
    return d.groupby("h")["index_value"].last().reset_index()


def fetch_bvol() -> None:
    end = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(days=1)
    for sym in ("BTC", "ETH"):
        path = BVOL_DIR / f"{sym}_1h.csv.gz"
        old = pd.read_csv(path, parse_dates=["h"]) if path.exists() else pd.DataFrame(columns=["h", "index_value"])
        if len(old):
            old["h"] = pd.to_datetime(old["h"], utc=True)
        start = (old["h"].max().floor("D") + pd.Timedelta(days=1)) if len(old) else pd.Timestamp("2023-06-20", tz="UTC")
        days = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end, freq="D")]
        with ThreadPoolExecutor(16) as ex:
            got = [d for d in ex.map(_bvol_day, [(sym, d) for d in days]) if d is not None]
        df = pd.concat([old] + got, ignore_index=True).drop_duplicates("h").sort_values("h")
        _atomic_csv(df, path)
        print(sym, len(df), df["h"].min(), df["h"].max(), flush=True)


def load_bvol(sym: str = "BTC") -> pd.Series:
    d = pd.read_csv(BVOL_DIR / f"{sym}_1h.csv.gz")
    d["h"] = pd.to_datetime(d["h"], utc=True)
    return d.set_index("h")["index_value"]


# ---------------------------------------------------------------- D2 掛單深度

def _depth_day(args):
    sym, day = args
    r = _get(f"{VISION}/data/futures/um/daily/bookDepth/{sym}/{sym}-bookDepth-{day}.zip")
    if r is None:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), usecols=["timestamp", "percentage", "notional"])
    d["h"] = pd.to_datetime(d["timestamp"], utc=True).dt.floor("h")
    d = d[d["percentage"].isin([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])]
    p = d.pivot_table(index="h", columns="percentage", values="notional", aggfunc="mean")
    p.columns = [f"p{int(c)}" for c in p.columns]
    return p.reset_index()


def depth_path(sym: str) -> Path:
    return DEPTH_DIR / f"{sym}_1h.csv.gz"


def fetch_depth(need: dict[str, set[str]], workers: int = 24) -> None:
    """need：代號 → 需要的日期（YYYY-MM-DD）。已經有的小時不重抓；沒有檔案（404）的日期記在 .miss。"""
    jobs = []
    for sym, days in need.items():
        have = set()
        if depth_path(sym).exists():
            h = pd.read_csv(depth_path(sym), usecols=["h"])
            have = set(h["h"].str[:10])
        miss = set()
        mp = depth_path(sym).with_suffix(".miss")
        if mp.exists():
            miss = set(mp.read_text().split())
        jobs += [(sym, d) for d in sorted(days - have - miss)]
    print(f"需要下載 {len(jobs)} 個（代號, 日）", flush=True)
    res: dict[str, list] = {}
    missing: dict[str, list] = {}
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for (sym, day), d in zip(jobs, ex.map(_depth_day, jobs)):
            (res.setdefault(sym, []) if d is not None else missing.setdefault(sym, [])).append(d if d is not None else day)
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(jobs)}", flush=True)
    for sym, parts in res.items():
        old = pd.read_csv(depth_path(sym)) if depth_path(sym).exists() else pd.DataFrame()
        new = pd.concat(parts, ignore_index=True)
        new["h"] = new["h"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
        df = pd.concat([old, new], ignore_index=True).drop_duplicates("h").sort_values("h")
        _atomic_csv(df, depth_path(sym))
    for sym, days in missing.items():
        mp = depth_path(sym).with_suffix(".miss")
        mp.parent.mkdir(parents=True, exist_ok=True)
        old = set(mp.read_text().split()) if mp.exists() else set()
        mp.write_text("\n".join(sorted(old | set(days))))


def load_depth(sym: str) -> pd.DataFrame | None:
    p = depth_path(sym)
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d["h"] = pd.to_datetime(d["h"], utc=True)
    return d.set_index("h").sort_index()


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cex"
    if cmd == "cex":
        fetch_cex()
    elif cmd == "quarterly":
        fetch_quarterly()
    elif cmd == "bvol":
        fetch_bvol()
    elif cmd == "stable":
        fetch_stable()
    elif cmd == "depth":
        tr = pd.read_csv("output/vx_trades.csv.gz", parse_dates=["time"])
        tr = tr[tr["time"] >= "2023-01-01"]
        need: dict[str, set[str]] = {}
        for sym, g in tr.groupby("symbol"):
            ds = set()
            for t in g["time"]:
                t = t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
                for k in (0, 1, 2):
                    ds.add((t - pd.Timedelta(days=k)).strftime("%Y-%m-%d"))
            need[sym] = ds
        fetch_depth(need)


if __name__ == "__main__":
    main()
