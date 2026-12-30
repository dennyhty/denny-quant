"""tradfi_swing 的資料：Yahoo 日線（含還原）、幣安永續 5 分 K。規格：docs/prereg/prereg_tradfi_swing_20261230.md。

python -m research.tradfi_swing_data            # 抓缺的 Yahoo 日線並印出資料檢查
"""

from __future__ import annotations

import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from denny_quant.data_cache import data_dir
from research.earnings_drift_checks import SP100_2015

CACHE = data_dir("yahoo_tradfi")
PERP_CACHE = Path(os.environ.get("TRADFI_PERP_CACHE", "/tmp/tradfi_perp"))
UA = {"User-Agent": "Mozilla/5.0"}
END = pd.Timestamp("2026-11-30")

COUNTRY = ["EWY", "EWT", "EWH", "FXI", "EWZ", "EWJ", "SOXX", "IWM", "XLE", "GDX"]
FX = ["EURUSD=X", "GBPUSD=X", "JPY=X", "BRL=X"]
FUT = ["GC=F", "SI=F", "PL=F", "PA=F", "HG=F"]
STOCKS = list(SP100_2015)
SYMBOLS = (["SPY", "QQQ", "TLT", "^VIX", "^VIX3M"] + COUNTRY + STOCKS + FX + FUT
           + ["GLD", "SLV", "PPLT", "USO", "BNO", "UNG", "SOXL", "SOXS", "TQQQ", "SQQQ", "UVXY"])
PERP = {"GC=F": "XAU", "SI=F": "XAG", "PL=F": "XPT", "PA=F": "XPD", "HG=F": "COPPER", "USO": "CL", "BNO": "BZ",
        "UNG": "NATGAS", "EURUSD=X": "EURUSD", "GBPUSD=X": "GBPUSD", "JPY=X": "USDJPY", "BRL=X": "USDBRL",
        "BRK-B": "BRKB"}


def perp_symbol(tk: str) -> str:
    return PERP.get(tk, tk) + "USDT"


def next_open(tk: str) -> bool:
    """期貨、外匯隔日開盤進出；美股/ETF 用訊號日收盤。"""
    return tk.endswith(("=F", "=X"))


def _atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.gz")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _path(tk: str) -> Path:
    return CACHE / f"{tk.replace('=', '_').replace('^', '_')}.csv.gz"


def fetch_yahoo(tk: str) -> None:
    for attempt in range(5):
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}",
                         params={"interval": "1d", "period1": 0, "period2": int(time.time())}, headers=UA, timeout=60)
        if r.status_code == 200:
            break
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    if "close" not in q:
        raise RuntimeError(f"Yahoo 沒有 {tk} 的日線")
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])
    t = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(res["meta"]["exchangeTimezoneName"])
    _atomic(pd.DataFrame({"date": t.strftime("%Y-%m-%d"), **{k: q[k] for k in ("open", "high", "low", "close", "volume")},
                          "adjclose": adj}), _path(tk))


def raw(tk: str) -> pd.DataFrame:
    if not _path(tk).exists():
        fetch_yahoo(tk)
    d = pd.read_csv(_path(tk), parse_dates=["date"]).set_index("date")
    return d[d.index <= END]


def clean(d: pd.DataFrame) -> pd.DataFrame:
    """去掉空值/非正值/重複日，開高低收乘 adjclose/close；高低至少包住開收。"""
    d = d[~d.index.duplicated(keep="last")].dropna(subset=["open", "high", "low", "close", "adjclose"])
    d = d[(d[["open", "high", "low", "close", "adjclose"]] > 0).all(axis=1)]
    out = d[["open", "high", "low", "close"]].mul(d["adjclose"] / d["close"], axis=0)
    out["high"] = out[["high", "open", "close"]].max(axis=1)
    out["low"] = out[["low", "open", "close"]].min(axis=1)
    return out


def rescale_uvxy(d: pd.DataFrame, cut: str = "2018-02-28", k: float = 0.75) -> pd.DataFrame:
    """2018-02-28 以前是 2 倍：那段每根相對前收的漲跌乘 0.75 重建（開高低同比例）。"""
    pc = d["close"].shift().fillna(d["open"].iloc[0])
    m = pd.Series(np.where(d.index < pd.Timestamp(cut), k, 1.0), d.index)
    rel = d[["open", "high", "low", "close"]].div(pc, axis=0).sub(1).mul(m, axis=0).add(1)
    level = d["open"].iloc[0] * rel["close"].cumprod()
    prev = level.shift().fillna(d["open"].iloc[0])
    return rel.mul(prev, axis=0)


def load_all() -> dict[str, pd.DataFrame]:
    missing = [t for t in SYMBOLS if not _path(t).exists()]
    def one(t):
        try:
            fetch_yahoo(t)
        except RuntimeError as e:
            print(e, file=sys.stderr)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, missing))
    px = {t: clean(raw(t)) for t in SYMBOLS if _path(t).exists()}
    px["UVXY"] = rescale_uvxy(px["UVXY"])
    return px


# ---------------------------------------------------------------- 幣安永續 5 分 K

def fetch_perp(sym: str) -> pd.DataFrame:
    """data.binance.vision 月檔（到 2026-11）。沒有這個合約回傳空表。"""
    path = PERP_CACHE / f"{sym}.csv.gz"
    if not path.exists():
        parts, s = [], requests.Session()
        for m in pd.period_range("2025-12", "2026-11", freq="M"):
            url = f"https://data.binance.vision/data/futures/um/monthly/klines/{sym}/5m/{sym}-5m-{m}.zip"
            for attempt in range(4):
                try:
                    r = s.get(url, timeout=60)
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
            if r.status_code == 404:
                continue
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                x = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, usecols=range(5),
                                names=["t", "open", "high", "low", "close"])
            parts.append(x[pd.to_numeric(x["t"], errors="coerce").notna()].astype(float))
        df = pd.concat(parts) if parts else pd.DataFrame(columns=["t", "open", "high", "low", "close"])
        _atomic(df, path)
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.pop("t"), unit="ms")   # UTC（不帶時區）
    return df


# ---------------------------------------------------------------- 資料檢查

def sanity(px: dict) -> str:
    out, cal = [], px["SPY"].index
    rows = []
    for t, c in px.items():
        r = raw(t)
        ret = c["close"].pct_change()
        tr = (c["high"] - c["low"]) / c["close"]
        ref = cal[(cal >= c.index[0]) & (cal <= c.index[-1])]
        med = tr.rolling(250, min_periods=50).median()
        spike = (ret.abs() > 8 * ret.rolling(250, min_periods=50).std()) & (ret.shift(-1) * ret < 0) & (ret.shift(-1).abs() > 0.7 * ret.abs())
        rows.append({"symbol": t, "first": c.index[0].date(), "last": c.index[-1].date(), "n": len(c),
                     "null_rows": int(r[["open", "high", "low", "close"]].isna().any(axis=1).sum()),
                     "nonpos": int((r[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
                     "raw_bad_hl": int(((r["high"] < r[["open", "close"]].max(axis=1) * 0.999) |
                                        (r["low"] > r[["open", "close"]].min(axis=1) * 1.001)).sum()),
                     "dup": int(r.index.duplicated().sum()), "miss_vs_spy": len(ref.difference(c.index)),
                     "extra_vs_spy": len(c.index[c.index >= cal[0]].difference(cal)),
                     "max_abs_ret": round(float(ret.abs().max()), 3), "max_ret_day": ret.abs().idxmax().date(),
                     "revert_spikes": int(spike.sum()),
                     "wide_range": int((tr > 8 * med).sum()), "flat": int((tr == 0).sum())})
    out = pd.DataFrame(rows)
    return out


if __name__ == "__main__":
    px = load_all()
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        t = sanity(px)
        t.to_csv("reports/signals/tradfi_swing_data_check_20261230.csv", index=False)
        print(t.to_string(index=False))
