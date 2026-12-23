"""新上架永續合約做空（2026-12-23，只做研究）。規格：reports/signals/prereg_new_listing_20261223.md。

python -m research.new_listing
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import TRADFI

STOP, COST = 0.30, 0.0010 + 2 * 0.0015
CFG = [(e, h) for e in (1, 3) for h in (7, 30)]
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")
DRAWS = 5


def is_stocklike(d: pd.DataFrame) -> bool:
    """美股／ETF／商品：2025 年後上架，且週末 4H 振幅中位數不到平日的 70%（加密幣幾乎都在 0.7～1.0，兩群分得很開）。"""
    ts = pd.to_datetime(d["time"], unit="ms")
    r, w = d["high"] / d["low"] - 1, ts.dt.dayofweek >= 5
    return ts.iat[0].year >= 2025 and r[w].median() < 0.70 * r[~w].median()


def short(d: pd.DataFrame, f: pd.DataFrame, i0: int, hold: int) -> dict:
    """第 i0 根收盤做空，持有 hold 天。"""
    e, stop = d["close"].iat[i0], d["close"].iat[i0] * (1 + STOP)
    w = d.iloc[i0 + 1: i0 + 1 + hold * 6]
    hit = np.flatnonzero(w["high"].to_numpy() >= stop)
    if len(hit):
        x, j = max(stop, w["open"].iat[hit[0]]), hit[0]
    else:
        x, j = w["close"].iat[-1], len(w) - 1
    t0, t1 = d["time"].iat[i0] + 14_400_000, w["time"].iat[j] + 14_400_000
    fund = f.loc[(f["time"] > t0) & (f["time"] <= t1), "rate"].sum()
    return {"time": pd.Timestamp(t0, unit="ms", tz="UTC"), "r": (1 - x / e + fund - COST) / STOP, "fund_r": fund / STOP,
            "stopped": bool(len(hit))}


def one(p) -> tuple[str, list]:
    s = p.name[:-10]
    fp = data_dir("binance_funding") / f"{s}.csv.gz"
    if s in TRADFI or s.removesuffix("USDT") in TRADFI or not s.endswith("USDT"):
        return "tradfi", []
    d = pd.read_csv(p).sort_values("time", ignore_index=True)
    if d["time"].iat[0] < pd.Timestamp("2020-03-01", tz="UTC").timestamp() * 1000:
        return "old", []
    if is_stocklike(d):
        return "tradfi", []
    if not fp.exists():
        return "nofund", []
    f, out = pd.read_csv(fp), []
    rng = np.random.default_rng(sum(map(ord, s)))
    for e, h in CFG:
        i0 = e * 6 - 1
        if len(d) > i0 + h * 6:
            out.append({"sym": s, "cfg": f"D{e} 持有{h}天", "kind": "real", **short(d, f, i0, h)})
        c = [i for i in rng.integers(90 * 6, 180 * 6, DRAWS) if i + h * 6 < len(d)]
        out += [{"sym": s, "cfg": f"D{e} 持有{h}天", "kind": "random", **short(d, f, i, h)} for i in c]
    return "ok", out


def tweek(x: pd.DataFrame) -> float:
    m = x["r"].mean()
    g = (x["r"] - m).groupby(x["time"].dt.strftime("%G%V")).sum()
    return float(m * len(x) / np.sqrt((g ** 2).sum()))


def main() -> None:
    fs = sorted(data_dir("binance_sym").glob("*_4h.csv.gz"))
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(one, fs))
    print(pd.Series([a for a, _ in res]).value_counts().to_dict())
    tr = pd.DataFrame([r for _, o in res for r in o])
    rows = []
    for c, g in tr.groupby("cfg"):
        x, z = g[g["kind"] == "real"], g[g["kind"] == "random"]
        a, b = x[x["time"] < SPLIT], x[x["time"] >= SPLIT]
        t = tweek(x)
        rows.append({"cfg": c, "n": len(x), "mean_r": x["r"].mean(), "win": (x["r"] > 0).mean(), "stopped": x["stopped"].mean(),
                     "fund_r": x["fund_r"].mean(), "t_week": t, "pre2024": a["r"].mean(), "post2024": b["r"].mean(),
                     "t_post": tweek(b), "random_r": z["r"].mean(), "random_post": z.loc[z["time"] >= SPLIT, "r"].mean(),
                     "pass": bool(t >= 2.5 and a["r"].mean() > 0 and b["r"].mean() > 0 and x["r"].mean() > z["r"].mean()),
                     **{str(y): v for y, v in x.groupby(x["time"].dt.year)["r"].mean().items()}})
    out = pd.DataFrame(rows)
    out.to_csv("reports/signals/new_listing_20261223.csv", index=False)
    tr.to_csv("output/new_listing_trades.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
