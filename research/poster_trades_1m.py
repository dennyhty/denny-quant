"""網路交易圖策略的 1 分 K 複查：1 小時 K 有六成交易分不清先止盈或先止損，這裡隨機抽幣×月份用 1 分 K 重跑。

python -m research.poster_trades_1m [抽樣數]
"""

from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

from denny_quant.costs import fetch_funding, funding_r_many, slippage_bps
from denny_quant.pit_universe import fetch_symbol, membership
from research.poster_trades import ENTRIES, EXITS, HOLD, LADDER, OUT, RUN, TP, WARMUP, levels, sim

URL = "https://data.binance.vision/data/futures/um/monthly/klines/{s}/1m/{s}-1m-{m}.zip"
HOUR = pd.Timedelta(hours=1)


def minutes(sym: str, month: str) -> pd.DataFrame | None:
    r = requests.get(URL.format(s=sym, m=month), timeout=60)
    if r.status_code != 200:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(5), low_memory=False)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)
    d.columns = ["t", "open", "high", "low", "close"]
    d["time"] = pd.to_datetime(d["t"], unit="ms", utc=True)
    return d.reset_index(drop=True)


def one(args) -> list[pd.DataFrame]:
    sym, month, seed = args
    d1 = fetch_symbol(sym, "1h")
    first = pd.Timestamp(month, tz="UTC")
    if len(d1) < WARMUP + 200 or d1["time"].iat[WARMUP] > first:
        return []
    m = minutes(sym, month)
    if m is None or len(m) < 30_000:
        return []
    o, h, l, c = (m[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(m)
    # 每分鐘能用的是「已收完的最後一根 1H」
    done = m["time"].dt.floor("h") - HOUR
    last_min = (m["time"].dt.minute == 59).to_numpy()
    use = pd.DatetimeIndex(np.where(last_min, m["time"].dt.floor("h").dt.tz_localize(None), done.dt.tz_localize(None))).tz_localize("UTC")
    ok = (m["time"] < m["time"].iat[-1] - pd.Timedelta(hours=HOLD + 1)).to_numpy()
    before = d1[d1["time"] < first].tail(WARMUP)
    adv = float((before["volume"] * before["close"]).mean() * 24)
    slip = np.full(n, slippage_bps(adv) / 1e4)
    k = 0.5 if sym in ("BTCUSDT", "ETHUSDT") else 1.0
    fund = fetch_funding(sym)
    rng = np.random.default_rng(seed)
    out = []
    for en in ENTRIES:
        a1, b1 = levels(d1, en)
        a, b = (pd.Series(x, index=d1["time"]).reindex(use).to_numpy().copy() for x in (a1, b1))
        mk = en == "E3"
        if not mk:   # 價格已經穿過的價位不能再掛
            a[c <= a] = np.nan
            b[c >= b] = np.nan
        if mk:
            a[~last_min] = np.nan
            b[~last_min] = np.nan
        for ex, (sl, run) in EXITS.items():
            p = (0.0 if mk else LADDER * k, sl * k, TP * k, run, RUN * k, HOLD * 60)
            base = sim(o, h, l, c, slip, a, b, ok, mk, *p, False, True, 60)
            opt = sim(o, h, l, c, slip, a, b, ok, mk, *p, True, True, 60)
            todo = [("base", base), ("opt", opt)]
            sides = np.array([x[2] for x in base])
            for _ in range(5):
                ra, rb = np.full(n, np.nan), np.full(n, np.nan)
                for s, arr in ((1, ra), (-1, rb)):
                    pick = rng.choice(np.flatnonzero(ok), int((sides == s).sum()) if len(sides) else 0, replace=False)
                    arr[pick] = c[pick]
                    if not mk:   # 掛單留到成交或 1 小時後取消
                        arr[:] = pd.Series(arr).ffill(limit=59).to_numpy()
                if not mk:
                    ra[c < ra] = np.nan
                    rb[c > rb] = np.nan
                todo.append(("rnd", sim(o, h, l, c, slip, ra, rb, ok, mk, *p, False, True, 60)))
            for kind, rows in todo:
                if not rows:
                    continue
                r = pd.DataFrame(rows, columns=["i", "j", "side", "gross", "net", "plan", "held", "amb"])
                r["time"] = m["time"].iloc[r["i"]].to_numpy()
                r["exit_t"] = m["time"].iloc[r["j"]].to_numpy()
                r["time"], r["exit_t"] = pd.to_datetime(r["time"], utc=True), pd.to_datetime(r["exit_t"], utc=True)
                r["r_net"] = r["net"] / r["plan"] + funding_r_many(fund, r["time"], r["exit_t"], r["side"], r["plan"], r["held"])
                out.append(r.assign(symbol=sym, cfg=en + ex, kind=kind, ret=r["r_net"] * r["plan"]))
    return out


def main() -> None:
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 800
    mem = membership(n=100)
    mem = mem[(mem["month"].astype(str) >= "2020-02") & (mem["month"].astype(str) <= "2026-11")]
    s = mem.sample(size, random_state=20261223)
    with ProcessPoolExecutor(8) as pool:
        got = list(pool.map(one, [(a, str(b), i) for i, (a, b) in enumerate(zip(s["symbol"], s["month"]))]))
    print("有資料的幣×月份", sum(bool(g) for g in got), "/", size)
    pd.concat([x for g in got for x in g], ignore_index=True).to_pickle(OUT / "trades_1m.pkl")


if __name__ == "__main__":
    main()
