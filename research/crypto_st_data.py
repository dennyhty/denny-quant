"""加密幣短線研究的資料：時點幣池前 30 名的 5 分 K（含主動買入額）與 5 分溢價指數。

python -m research.crypto_st_data [第幾份 共幾份]   # 存到 data_cache/crypto_st/{代號}.npz，可分份同時跑
只抓需要的月份：在幣池的月份，加前一個月暖身、後一個月收尾。
"""

from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import fetch_symbol, membership
from research.new_listing import is_stocklike

ROOT = data_dir("crypto_st")
URL = "https://data.binance.vision/data/futures/um/monthly/{kind}/{s}/5m/{s}-5m-{m}.zip"
FIRST, LAST, N = "2022-01", "2026-11", 30
STEP = 300_000


def _stock(s: str) -> bool:
    d = fetch_symbol(s, "4h")
    if d.empty:
        return False
    d = d.assign(time=(d["time"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms"))
    return is_stocklike(d)


def build_pool() -> pd.DataFrame:
    """欄位 month、symbol、rank（只算加密幣後的名次）。

    先取前 60 名再剔除美股／商品合約；若剔除後不足 30 個會直接報錯，不會默默少算。
    """
    from denny_quant.pit_universe import _load_table
    t = _load_table()
    m = membership(n=60, table=t)
    m = m[(m["month"] >= FIRST) & (m["month"] <= LAST)]
    prev = (pd.PeriodIndex(m["month"], freq="M") - 1).astype(str)
    q = t.set_index(["month", "symbol"])["quote_volume"]
    m = m.assign(q=q.reindex(pd.MultiIndex.from_arrays([prev, m["symbol"]])).to_numpy())
    with ThreadPoolExecutor(8) as ex:
        syms = sorted(m["symbol"].unique())
        bad = {s for s, b in zip(syms, ex.map(_stock, syms)) if b}
    print("排除的美股／商品：", sorted(bad))
    m = m[~m["symbol"].isin(bad)].sort_values(["month", "q"], ascending=[True, False])
    m["rank"] = m.groupby("month").cumcount() + 1
    m = m[m["rank"] <= N]
    if (m.groupby("month").size() < N).any():
        raise ValueError("有月份湊不滿 30 個幣")
    return m[["month", "symbol", "rank"]].reset_index(drop=True)


def _get(kind: str, s: str, m: str) -> pd.DataFrame | None:
    for k in range(4):
        try:
            r = requests.get(URL.format(kind=kind, s=s, m=m), timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            break
        except requests.RequestException:
            if k == 3:
                raise
    z = zipfile.ZipFile(io.BytesIO(r.content))
    d = pd.read_csv(z.open(z.namelist()[0]), header=None, low_memory=False)
    return d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)


def fetch(s: str, months: list[str], ex: ThreadPoolExecutor) -> str:
    p = ROOT / f"{s}.npz"
    if p.exists():
        return "cached"
    k = [x for x in ex.map(lambda m: _get("klines", s, m), months) if x is not None]
    if not k:
        return "missing"
    k = pd.concat(k).drop_duplicates(0).sort_values(0)
    k = k[k[5] > 0]
    r = [x for x in ex.map(lambda m: _get("premiumIndexKlines", s, m), months) if x is not None]
    pr = pd.concat(r).drop_duplicates(0).set_index(0)[4] if r else pd.Series(dtype=float)
    out = {"t": k[0].to_numpy(np.int64)} | {n: k[c].to_numpy(np.float64) for n, c in zip(("o", "h", "l", "c"), (1, 2, 3, 4))}
    out |= {"q": k[7].to_numpy(np.float32), "b": k[10].to_numpy(np.float32), "p": pr.reindex(k[0]).to_numpy(np.float32)}
    tmp = p.with_name(f"{s}.tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.rename(p)
    return f"{len(k)} 根，溢價缺 {np.isnan(out['p']).mean():.1%}"


@lru_cache
def pool() -> pd.DataFrame:
    return pd.read_csv(ROOT / "pool.csv")


def main(shard: int = 0, of: int = 1) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "pool.csv").exists():
        build_pool().to_csv(ROOT / "pool.csv", index=False)
    need: dict[str, set] = {}
    for s, m in pool()[["symbol", "month"]].itertuples(index=False):
        q = pd.Period(m, "M")
        need.setdefault(s, set()).update(str(q + k) for k in (-1, 0, 1) if str(q + k) <= LAST)
    with ThreadPoolExecutor(24) as ex:
        for s, ms in sorted(need.items())[shard::of]:
            print(s, fetch(s, sorted(ms), ex), flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
