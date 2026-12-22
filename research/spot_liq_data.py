"""現貨／合約 1H 主動買賣量，以及幣本位真實爆倉單（只做研究，給 research/spot_liq.py 用）。

python -m research.spot_liq_data flow   # → data_cache/binance_flow/{代號}_{um|spot}_1h.csv.gz（time 毫秒、OHLC、q 成交額、b 主動買入額）
python -m research.spot_liq_data liq    # → data_cache/binance_flow/liq_cm_1h.csv.gz（幣本位永續每小時爆倉，2023-06 ~ 2024-10）
"""

from __future__ import annotations

import io
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import _list_prefixes, _session
from denny_quant.spot_history import FILES, _keys

DIR = data_dir("binance_flow")
COLS = {0: "time", 1: "open", 2: "high", 3: "low", 4: "close", 7: "q", 10: "b"}
CM_LIQ = "data/futures/cm/daily/liquidationSnapshot/"


def spot_symbol(sym: str, listed: set[str]) -> str | None:
    """合約代號 → 現貨代號：先找同名，再去掉 1000000 / 1000 / 1M 前綴。"""
    if sym in listed:
        return sym
    for pre in ("1000000", "1000", "1M"):
        if sym.startswith(pre) and sym[len(pre):] in listed:
            return sym[len(pre):]
    return None


def _get(key: str, s: requests.Session) -> bytes:
    for k in range(5):
        try:
            r = s.get(FILES + key, timeout=60)
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            return z.read(z.namelist()[0])
        except (requests.RequestException, zipfile.BadZipFile):
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"download failed: {key}")


def _read(key: str, s: requests.Session) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(_get(key, s)), header=None, usecols=list(COLS), low_memory=False).rename(columns=COLS)
    df = df[pd.to_numeric(df["time"], errors="coerce").notna()].astype(float)  # 新檔有標題列
    df.loc[df["time"] > 1e14, "time"] /= 1000  # 2025 起現貨檔是微秒
    df["time"] = df["time"].astype("int64")
    return df


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.gz")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def path_of(sym: str, market: str) -> Path:
    return DIR / f"{sym}_{market}_1h.csv.gz"


def load_flow(sym: str, market: str) -> pd.DataFrame:
    p = path_of(sym, market)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df


def fetch_flow(sym: str, spot: str | None, s: requests.Session, ex: ThreadPoolExecutor) -> str:
    msg = []
    for market, code, base in (("um", sym, "data/futures/um/monthly/klines"), ("spot", spot, "data/spot/monthly/klines")):
        p = path_of(sym, market)
        if p.exists() or code is None:
            continue
        for k in range(5):
            try:
                keys = [x for x in _keys(f"{base}/{code}/1h/", s) if x[-11:-7] >= "2019"]
                break
            except requests.RequestException:
                time.sleep(3 * (k + 1))
        else:
            raise RuntimeError(f"list failed: {code}")
        if keys:
            df = pd.concat(ex.map(lambda k: _read(k, s), keys)).drop_duplicates("time").sort_values("time")
            _save(df, p)
            msg.append(f"{market} {len(df)}")
    return " ".join(msg)


def _shard(args: tuple) -> None:
    pairs, workers = args
    s = _session(workers)
    with ThreadPoolExecutor(workers) as ex:
        for sym, spot in pairs:
            print(sym, spot, fetch_flow(sym, spot, s, ex), file=sys.stderr, flush=True)


def flow_all(procs: int = 4) -> None:
    from research.vegas_divergence import symbols
    pre = "data/spot/monthly/klines/"
    listed = {p[len(pre):].strip("/") for p in _list_prefixes(pre, _session(8))}
    pairs = [(x, spot_symbol(x, listed)) for x in symbols()]
    with ProcessPoolExecutor(procs) as ex:  # 解析 CSV 吃 CPU，用多行程
        list(ex.map(_shard, [(pairs[i::procs], 12) for i in range(procs)]))


def liq_all(workers: int = 32) -> None:
    """幣本位永續的強平單：去重（檔案每筆重複兩次）後，SELL＝多單被爆、BUY＝空單被爆，單位為張（面額固定 USD）。"""
    s = _session(workers)
    syms = [p[len(CM_LIQ):].strip("/") for p in _list_prefixes(CM_LIQ, s)]
    parts = []

    def one(key: str) -> pd.DataFrame:
        d = pd.read_csv(io.BytesIO(_get(key, s))).drop_duplicates()
        d["h"] = d["time"] // 3_600_000 * 3_600_000
        return d.groupby(["h", "side"])["accumulated_fill_quantity"].sum().unstack(fill_value=0)

    with ThreadPoolExecutor(workers) as ex:
        for sym in [x for x in syms if x.endswith("_PERP")]:
            keys = _keys(f"{CM_LIQ}{sym}/", s)
            d = pd.concat(ex.map(one, keys)).groupby(level=0).sum().reindex(columns=["SELL", "BUY"], fill_value=0)
            parts.append(d.rename(columns={"SELL": "long_liq", "BUY": "short_liq"}).rename_axis("time").reset_index()
                         .assign(symbol=sym.replace("USD_PERP", "USDT"), days=len(keys)))
            print(sym, len(keys), file=sys.stderr, flush=True)
    _save(pd.concat(parts, ignore_index=True).fillna(0), DIR / "liq_cm_1h.csv.gz")


if __name__ == "__main__":
    {"flow": flow_all, "liq": liq_all}[sys.argv[1]]()
