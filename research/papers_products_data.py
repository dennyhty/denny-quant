"""E／O／S／D 組的資料下載與讀取（事先登記：reports/signals/prereg_papers_20261230.md，只做研究）。

python -m research.papers_products_data     # 下載現貨月檔與季度合約日成交額，並把需要的快取檔複製到本機

共用快取在網路磁碟上，所以需要的檔案先複製到本機（PAPERS_LOCAL，預設 /tmp/papers2）再讀。
"""

from __future__ import annotations

import io
import os
import re
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from denny_quant.data_cache import data_dir

VISION = "https://data.binance.vision"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
UA = {"User-Agent": "research-client"}
LOCAL = Path(os.environ.get("PAPERS_LOCAL", "/tmp/papers2"))
MISC = data_dir("binance_spot_misc")

# PAX 在 2021-09 改名 USDP，是同一個幣
STABLES = ["USDCUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "PAXUSDT", "USD1USDT", "USDEUSDT", "BUSDUSDT"]
WRAPPED = ["WBETHETH", "BNSOLSOL", "WBTCBTC"]
CARRY = ["BTCUSDT", "ETHUSDT"]
LAST_MONTH = "2026-11"


def _get(url: str, tries: int = 5):
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, timeout=60, headers=UA)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"下載失敗：{url}：{last}")


def _keys(prefix: str) -> list[str]:
    r = _get(f"{S3}?delimiter=/&prefix={prefix}")
    return sorted(k for k in re.findall(r"<Key>([^<]+\.zip)</Key>", r.text) if k[-11:-4] <= LAST_MONTH)


def _read_zip(key: str) -> pd.DataFrame:
    r = _get(f"{VISION}/{key}")
    if r is None:
        raise RuntimeError(f"檔案不見了：{key}")
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = z.read(z.namelist()[0]).decode()
    d = pd.read_csv(io.StringIO(raw), header=None, usecols=[0, 1, 2, 3, 4, 5, 7],
                    names=["time", "open", "high", "low", "close", "volume", "quote_volume"])
    d = d[pd.to_numeric(d["time"], errors="coerce").notna()].astype(float)
    d.loc[d["time"] > 1e14, "time"] /= 1000  # 新檔案是微秒
    d["time"] = d["time"].astype("int64")
    return d


def _save(d: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.gz")
    d.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _fetch_monthly(prefix: str, path: Path) -> None:
    if path.exists():
        return
    keys = _keys(prefix)
    if not keys:
        print("沒有檔案", prefix)
        return
    with ThreadPoolExecutor(8) as ex:
        d = pd.concat(list(ex.map(_read_zip, keys)))
    d = d.drop_duplicates("time").sort_values("time")
    _save(d, path)
    print(path.name, len(d), keys[0][-11:-4], keys[-1][-11:-4], flush=True)


def fetch() -> None:
    for s in STABLES + WRAPPED + CARRY:
        _fetch_monthly(f"data/spot/monthly/klines/{s}/1h/", MISC / f"{s}_1h.csv.gz")
    # 季度合約的日成交額（快取裡的季度檔只有收盤價；滑價分級要用成交額）
    for base in ("BTC", "ETH"):
        path = MISC / f"quarterly_qv_{base}USDT_1d.csv.gz"
        if path.exists():
            continue
        r = _get(f"{S3}?delimiter=/&prefix=data/futures/um/monthly/klines/{base}USDT_")
        contracts = sorted(set(re.findall(rf"klines/({base}USDT_\d{{6}})/", r.text)))
        parts = []
        for c in contracts:
            for k in _keys(f"data/futures/um/monthly/klines/{c}/1d/"):
                parts.append(_read_zip(k).assign(contract=c))
        d = pd.concat(parts).drop_duplicates(["contract", "time"]).sort_values(["contract", "time"])
        _save(d[["time", "contract", "quote_volume"]], path)
        print(path.name, len(d), len(contracts), flush=True)


def stage() -> None:
    """把需要的快取檔複製到本機。"""
    cache = data_dir()
    want = [(cache / "binance_sym" / f"{s}_1h.csv.gz", LOCAL / f"{s}_1h.csv.gz") for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]
    for kind in ("bvol", "quarterly"):
        for b in ("BTC", "ETH"):
            n = f"{b}_1h.csv.gz" if kind == "bvol" else f"{b}USDT_1h.csv.gz"
            want.append((cache / f"binance_{kind}" / n, LOCAL / kind / n))
    want += [(cache / "binance_funding" / f"{s}.csv.gz", LOCAL / "funding" / f"{s}.csv.gz") for s in ("BTCUSDT", "ETHUSDT")]
    want += [(p, LOCAL / "spot" / p.name) for p in MISC.glob("*.csv.gz")]
    for src, dst in want:
        if not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)


def _ms(d: pd.DataFrame) -> pd.DataFrame:
    d["time"] = pd.to_datetime(d["time"], unit="ms", utc=True)
    return d


def perp(sym: str) -> pd.DataFrame:
    """永續 1h；time = 開盤時間。quote_volume 用 volume*close 估。"""
    d = _ms(pd.read_csv(LOCAL / f"{sym}_1h.csv.gz"))
    d["quote_volume"] = d["volume"] * d["close"]
    return d.sort_values("time").reset_index(drop=True)


def spot(sym: str) -> pd.DataFrame:
    return _ms(pd.read_csv(LOCAL / "spot" / f"{sym}_1h.csv.gz")).sort_values("time").reset_index(drop=True)


def bvol(base: str) -> pd.Series:
    """index = 小時開頭 h，值 = 該小時最後一筆（所以 h+1 小時才知道）。"""
    d = pd.read_csv(LOCAL / "bvol" / f"{base}_1h.csv.gz")
    d["h"] = pd.to_datetime(d["h"], utc=True)
    return d.set_index("h")["index_value"].sort_index()


def quarterly(base: str) -> pd.DataFrame:
    d = pd.read_csv(LOCAL / "quarterly" / f"{base}USDT_1h.csv.gz")
    d["time"] = pd.to_datetime(d["time"], utc=True)
    return d.sort_values(["contract", "time"]).reset_index(drop=True)


def quarterly_qv(base: str) -> pd.DataFrame:
    return _ms(pd.read_csv(LOCAL / "spot" / f"quarterly_qv_{base}USDT_1d.csv.gz"))


def funding(sym: str) -> pd.DataFrame:
    d = pd.read_csv(LOCAL / "funding" / f"{sym}.csv.gz")
    return pd.DataFrame({"time": pd.to_datetime(d["time"], unit="ms", utc=True), "rate": d["rate"].astype(float)})


if __name__ == "__main__":
    fetch()
    stage()
