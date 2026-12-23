"""美股財報後順勢（E）。規格：reports/signals/prereg_events_macro_20261223.md。

財報時間 = SEC 8-K 第 2.02 項（營運結果）的收件時間，UTC。股票 = 幣安有合約的美股（research.binance_stock_perps 的名單）。
CIK 對照表：資料快取 sec_8k/_cik.csv（ticker, cik，取自 PyPI 套件 edgartools 內附的 SEC 名單），抓資料時會用 SEC 回傳的代號再核對一次。

python -m research.earnings_drift
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from denny_quant.data_cache import data_dir
from research import rwa_underlying as ru
from research.binance_stock_perps import load_universe
from research.token_unlock import tweek

SPLIT = pd.Timestamp("2024-01-01")
HOLDS, SIDE_COST, Z_MIN = (5, 20, 60), 0.0015, 2.0
UA = {"User-Agent": "research-client/1.0"}


def _save(path, write) -> None:
    """先寫暫存檔再改名，多個程序同時抓也不會留下壞檔。"""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(tmp)
    os.replace(tmp, path)


def filings(tk: str, cik: int) -> pd.DatetimeIndex:
    p = data_dir("sec_8k") / f"{tk}.json"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(0.5)  # SEC 上限每秒 10 次
        d = requests.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", headers=UA, timeout=40).json()
        parts = [d["filings"]["recent"]]
        for f in d["filings"]["files"]:
            time.sleep(0.5)
            parts.append(requests.get(f"https://data.sec.gov/submissions/{f['name']}", headers=UA, timeout=40).json())
        hits = sorted({a for q in parts for a, i, m in zip(q["acceptanceDateTime"], q["items"], q["form"]) if m == "8-K" and "2.02" in i})
        _save(p, lambda q: q.write_text(json.dumps({"tickers": d["tickers"], "t": hits})))
    d = json.loads(p.read_text())
    if tk not in d["tickers"]:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(pd.to_datetime(d["t"], utc=True))


def prices(tk: str) -> pd.DataFrame:
    p = data_dir("yahoo_us") / f"{tk}_1d.csv.gz"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        got = ru._get(tk, {"interval": "1d", "period1": 0, "period2": int(time.time())})
        _save(p, lambda q: got.to_csv(q, index=False, compression="gzip"))
    try:
        d = pd.read_csv(p, parse_dates=["time"])
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    d.index = pd.DatetimeIndex(d["time"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize())
    d = d[~d.index.duplicated(keep="last")]
    return d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]


class Book:
    """單一股票：對 SPY 的超額報酬、停損模擬。"""

    def __init__(self, d: pd.DataFrame, spy: pd.DataFrame):
        ix = d.index.intersection(spy.index)
        d, s = d.loc[ix], spy.loc[ix]
        self.ix, self.o, self.h, self.l, self.c = ix, *(d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        self.so, self.sc = s["open"].to_numpy(float), s["close"].to_numpy(float)
        ab = d["close"].pct_change() - s["close"].pct_change()
        self.z = (ab / ab.rolling(60).std().shift()).to_numpy()
        pc = d["close"].shift()
        self.atr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1).rolling(20).mean().to_numpy()

    def trade(self, i: int, side: float, hold: int) -> dict | None:
        """第 i 日收盤算訊號，隔天開盤進場；停損 3×ATR = 1R；報酬扣掉同期間 SPY。"""
        if i + hold >= len(self.c) or not self.atr[i] > 0:
            return None
        e = self.o[i + 1]
        stop, j, x = e - side * 3 * self.atr[i], i + hold, None
        for k in range(i + 1, i + hold + 1):
            if (self.l[k] <= stop) if side > 0 else (self.h[k] >= stop):
                j, x = k, (min(stop, self.o[k]) if side > 0 else max(stop, self.o[k]))
                break
        x = self.c[j] if x is None else x
        rp = 3 * self.atr[i] / e
        raw = side * (x / e - 1)
        return {"time": self.ix[i], "exit_t": self.ix[j], "side": side, "risk_pct": rp, "raw_r": (raw - 2 * SIDE_COST) / rp,
                "r": (raw - side * (self.sc[j] / self.so[i + 1] - 1) - 2 * SIDE_COST) / rp}


def main() -> None:
    cik = pd.read_csv(data_dir("sec_8k") / "_cik.csv").dropna().drop_duplicates("ticker").set_index("ticker")["cik"]
    tks = [t for t in load_universe().query("type == 'EQUITY'")["ticker"] if t in cik.index]
    spy = prices("SPY")
    with ThreadPoolExecutor(4) as ex:
        fil = dict(zip(tks, ex.map(lambda t: filings(t, int(cik[t])), tks)))
        px = dict(zip(tks, ex.map(prices, tks)))
    rng, rows, nfil = np.random.default_rng(20261223), [], 0
    for t in tks:
        if len(fil[t]) < 4 or len(px[t]) < 150:
            continue
        nfil += 1
        b = Book(px[t], spy)
        opens = (b.ix + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").tz_convert("UTC")
        react = np.unique(opens.searchsorted(fil[t]))
        react = react[(react < len(b.ix)) & (react > 0)]
        for i in react:
            if not abs(b.z[i]) >= Z_MIN:
                continue
            s = float(np.sign(b.z[i]))
            pool = [int(x) for x in rng.integers(80, len(b.ix) - 1, 8) if np.abs(react - x).min() > 5]
            for h in HOLDS:
                if a := b.trade(int(i), s, h):
                    ctl = [q["r"] for x in pool if (q := b.trade(x, s, h))]
                    rows.append({"cfg": f"持有{h}日", "sym": t, "z": b.z[i], **a, "ctl": np.mean(ctl) if ctl else np.nan})
    tr = pd.DataFrame(rows)
    tr.to_csv("output/earnings_trades.csv", index=False)
    print("有合約的股票", len(tks), "有財報 8-K 的", nfil)
    out = []
    for c, g in tr.groupby("cfg", sort=False):
        a, b, q = g[g["time"] < SPLIT], g[g["time"] >= SPLIT], g.dropna(subset=["ctl"])
        out.append({"cfg": c, "n": len(g), "mean_r": g["r"].mean(), "win": (g["r"] > 0).mean(), "t_week": tweek(g["r"], g["time"]),
                    "pre": a["r"].mean(), "post": b["r"].mean(), "t_post": tweek(b["r"], b["time"]), "n_post": len(b),
                    "long": g.loc[g["side"] > 0, "r"].mean(), "short": g.loc[g["side"] < 0, "r"].mean(),
                    "ctl_r": q["ctl"].mean(), "z_vs_ctl": tweek(q["r"] - q["ctl"], q["time"]), "unhedged_r": g["raw_r"].mean(),
                    **{str(y): v for y, v in b.groupby(b["time"].dt.year)["r"].mean().items()}})
    res = pd.DataFrame(out)
    res.to_csv("reports/signals/earnings_drift_20261223.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
