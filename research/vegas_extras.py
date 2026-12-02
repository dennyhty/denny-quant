"""維加斯四個新想法（2026-12-02，只做研究）：止盈 2/4/6R、持倉量（OI）過濾、多空比反向過濾、依市場波動調整倉位。

事先登記：reports/signals/prereg_vegas_extras_20261202.md（跑數字之前 commit）。
基準＝現在的實盤規則：維加斯 2H+4H、時點 CMC 前 100 且近 30 天日均成交額 >= 3,000 萬 U、TP 1/3/5R、
空單在單幣最近結算資金費率 < 0 或全市場負費率比例 >= 30% 時不做（PR #90）。

python -m research.vegas_extras metrics   # data.binance.vision 每日 metrics → data_cache/binance_metrics/{代號}_1h.csv.gz
python -m research.vegas_extras run       # 訊號＋兩種止盈＋特徵 → output/vx_trades.csv.gz
python -m research.vegas_extras report [--log]
報告：reports/signals/report_vegas_extras_20261202.md
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from grid_trading.binance_metrics import FIELDS, _first_day, _read_day
from grid_trading.data_cache import data_dir

OUT = Path("output")
MCACHE = data_dir("binance_metrics")
START = pd.Timestamp("2020-01-01", tz="UTC")
END_DAY = "2026-11-30"


# ---------------------------------------------------------------- metrics 下載

def metrics_path(sym: str) -> Path:
    return MCACHE / f"{sym}_1h.csv.gz"


def fetch_sym_metrics(sym: str, workers: int = 24) -> int:
    """一個合約的每日 metrics，取每小時最後一筆（time = 該小時開盤，毫秒）。已存在就跳過。"""
    path = metrics_path(sym)
    if path.exists():
        return -1
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers))
    first = None
    for k in range(4):
        try:
            first = _first_day(sym, s)
            break
        except requests.RequestException:
            time.sleep(3 * (k + 1))
    if first is None:
        MCACHE.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["time", *FIELDS.values()]).to_csv(path, index=False)
        return 0
    days = pd.date_range(first, pd.Timestamp(END_DAY), freq="D")
    with ThreadPoolExecutor(workers) as ex:
        parts = [d for d in ex.map(lambda d: _read_day(sym, d, s), days) if d is not None]
    MCACHE.mkdir(parents=True, exist_ok=True)
    if not parts:
        pd.DataFrame(columns=["time", *FIELDS.values()]).to_csv(path, index=False)
        return 0
    df = pd.concat(parts).drop_duplicates("time", keep="last").sort_values("time")
    for c in FIELDS.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    h = df.set_index("time").resample("1h", label="left", closed="left").last().dropna(how="all").reset_index()
    h["time"] = (h["time"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.gz")
    h.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return len(h)


def load_sym_metrics(sym: str) -> pd.DataFrame:
    path = metrics_path(sym)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df


def metrics_all() -> None:
    from research.vegas_divergence import symbols
    syms = symbols()
    print(f"{len(syms)} 個合約", file=sys.stderr)
    for k, s in enumerate(syms):
        t0 = time.time()
        n = fetch_sym_metrics(s)
        print(f"  {k + 1}/{len(syms)} {s}: {n} 小時 {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    OUT.mkdir(exist_ok=True)
    if cmd == "metrics":
        metrics_all()
    elif cmd == "run":
        tr = run()
        tr.to_csv(OUT / "vx_trades.csv.gz", index=False)
    elif cmd == "report":
        s, v = report()
        if "--log" in sys.argv:
            log(s, v)


if __name__ == "__main__":
    main()
