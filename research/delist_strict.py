"""現貨下架做空的嚴格驗證（規則固定，只做研究）。規格：reports/signals/prereg_delist_strict_20261223.md。

先跑 research.delist_data、research.delist_short（要用它的合約交易與公告清單）；更早的公告清單在 binance_announcements/news_old.csv。
python -m research.delist_strict
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import TRADFI
from research import delist_short as ds
from research.delist_data import COLS

SPOT = "https://data.binance.vision/data/spot/monthly/klines"
NOT_REAL = {"DGD", "HNT", "NPXS", "COVER-Old", "IDRT", "USDP", "UTK"}  # 換幣、解散、穩定幣
DAY = 86_400_000


@lru_cache(None)
def spot_month(sym: str, month: str) -> pd.DataFrame | None:
    p = Path("/tmp/delist_spot") / f"{sym}_{month}.pkl"
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        for k in range(4):
            r = requests.get(f"{SPOT}/{sym}/1m/{sym}-1m-{month}.zip", timeout=60)
            if r.status_code in (200, 404):
                break
            time.sleep(2 * (k + 1))
        if r.status_code == 404:
            d = pd.DataFrame(columns=COLS)
        else:
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), names=COLS)
            d["time"] = np.where(d["time"] > 10**14, d["time"] // 1000, d["time"])  # 2025 起是微秒
        d.to_pickle(p)
    d = pd.read_pickle(p)
    return None if d.empty else d


def spot_1m(sym: str, release: int) -> pd.DataFrame | None:
    t = pd.Timestamp(release, unit="ms")
    ms = sorted({(t - pd.Timedelta(days=1)).strftime("%Y-%m"), (t + pd.Timedelta(days=8)).strftime("%Y-%m")})
    got = [x for x in (spot_month(sym, m) for m in ms) if x is not None]
    if not got:
        return None
    d = pd.concat(got).sort_values("time", ignore_index=True)
    d = d[(d["time"] >= release - DAY) & (d["time"] <= release + 8 * DAY)].reset_index(drop=True)
    near = d[(d["time"] > release - 3_600_000) & (d["time"] <= release)]
    return d if near["volume"].sum() > 0 else None


def usd_prices(coin: str, release: int) -> tuple[str, pd.DataFrame] | None:
    d = spot_1m(coin + "USDT", release)
    if d is not None:
        return coin + "USDT", d
    d = spot_1m(coin + "BTC", release)
    if d is None:
        return None
    b = spot_1m("BTCUSDT", release)[["time", "open", "high", "low", "close"]]
    m = d.merge(b, on="time", suffixes=("", "_b"))
    for c in ("open", "high", "low", "close"):  # 高點用同一分鐘 BTC 收盤，避免兩個極值相乘
        m[c] = m[c] * m["close_b" if c in ("high", "low", "close") else "open_b"]
    return coin + "BTC", m[COLS]


def spot_events() -> pd.DataFrame:
    a = pd.read_csv(data_dir("binance_announcements") / "delisting.csv.gz")[["title", "release"]]
    b = pd.read_csv(data_dir("binance_announcements") / "news_old.csv")[["title", "release"]]
    b = b[b["release"] < a["release"].min()]
    rows = []
    for r in pd.concat([b, a]).sort_values("release").itertuples():
        if not re.match(ds.RE_A, r.title) or re.search(ds.SKIP_A, r.title):
            continue
        for c in re.findall(r"\b[A-Z0-9]{1,10}\b", r.title.split("Delist", 1)[1].split(" on 20")[0]):
            if c not in NOT_REAL:
                rows.append((c, r.release, r.title))
    return pd.DataFrame(rows, columns=["coin", "release", "title"]).drop_duplicates(["coin", "release"])


def spot_trade(ev) -> dict | None:
    got = usd_prices(ev.coin, ev.release)
    if got is None:
        return None
    sym, d = got
    lt = int(d.loc[d["volume"] > 0, "time"].iat[-1])
    cb = lt - 60 * ds.MIN if lt < ev.release + 8 * DAY - 3 * 3_600_000 else None
    nof = pd.DataFrame({"time": [], "rate": []})
    x = ds.short_1m(d, nof, ev.release, 5, ds.HOLDS["7d"], cb)
    return x and {"sym": sym, "release": ev.release, **x}


def day(x: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(x["release"], unit="ms").dt.strftime("%Y-%m-%d")


def stats(x: pd.DataFrame, r: str = "r") -> dict:
    k = day(x)
    g = x.groupby(k)[r].agg(["sum", "size", "mean"])
    top = g["sum"].nlargest(3).index
    rest = g.drop(top)
    ix = np.random.default_rng(1).integers(0, len(g), (20_000, len(g)))
    b = g["sum"].to_numpy()[ix].sum(1) / g["size"].to_numpy()[ix].sum(1)
    return {"n": len(x), "days": len(g), "mean": x[r].mean(), "win": (x[r] > 0).mean(), "t": ds.cluster_t(x[r], k),
            "eq_mean": g["mean"].mean(), "eq_t": g["mean"].mean() / g["mean"].std() * len(g) ** 0.5,
            "drop3": rest["sum"].sum() / rest["size"].sum(), "boot_p": (b <= 0).mean(), "days_pos": (g["sum"] > 0).mean()}


def advs(sym: str, rels: list[int]) -> list[float]:
    """每個公告時間往前 30 天的成交額（4 小時 K），歷史不夠回 NaN。"""
    d = pd.read_csv(data_dir("binance_sym") / f"{sym}_4h.csv.gz")
    t, q = d["time"].to_numpy(), (d["volume"] * d["close"]).to_numpy()
    out = []
    for r in rels:
        m = (t >= r - 30 * DAY) & (t < r)
        out.append(q[m].sum() if m.sum() > 150 and t.max() > r + 8 * DAY else np.nan)
    return out


def similar_r(sym: str, rels: list[int]) -> dict[int, float]:
    """這個幣在每個公告後的下一個整點，用同一套規則做空的 R（1 小時 K）。"""
    d, f = ds.load_1h(sym)
    if f is None:
        return {}
    xs = {r: ds.short_1m(d, f, (r // 3_600_000 + 1) * 3_600_000 - 5 * ds.MIN, 5, ds.HOLDS["7d"]) for r in rels}
    return {r: x["r"] for r, x in xs.items() if x}


def similar_market(p: pd.DataFrame, names: list[str]) -> list[float]:
    """每筆：同一時間、30 天成交額最接近的 10 個沒下架合約的平均 R。"""
    rels = sorted(p["release"].unique().tolist())
    own = {s: advs_own(s, rels) for s in p["sym"].unique()}
    with ProcessPoolExecutor(4) as ex:
        tab = pd.DataFrame(dict(zip(names, ex.map(advs, names, [rels] * len(names), chunksize=20))), index=rels)
        pick = {}
        for z in p.itertuples():
            v = tab.loc[z.release].dropna()
            v = v[v > 0]
            pick[z.sym, z.release] = np.log(v / own[z.sym][z.release]).abs().nsmallest(14).index.tolist()
        need: dict[str, set] = {}
        for (_, r), ss in pick.items():
            for s in ss:
                need.setdefault(s, set()).add(r)
        got = dict(zip(need, ex.map(similar_r, need, [sorted(v) for v in need.values()], chunksize=5)))
    return [float(np.mean([got[s][z.release] for s in pick[z.sym, z.release] if z.release in got[s]][:10])) for z in p.itertuples()]


def advs_own(sym: str, rels: list[int]) -> dict[int, float]:
    d = pd.read_csv(data_dir("binance_sym") / f"{sym}_4h.csv.gz")
    q = d["volume"] * d["close"]
    return {r: q[(d["time"] >= r - 30 * DAY) & (d["time"] < r)].sum() for r in rels}


def stress(tr: pd.DataFrame) -> pd.Series:
    """延遲 60 分鐘的單；進場滑價改 1%、止損成交再差 10%。"""
    x = tr[(tr["src"] == "real") & (tr["delay"] == 60) & (tr["hold"] == "7d")]
    return x["r"] - (0.0100 - ds.SLIP_IN[60]) / ds.STOP - x["stopped"] * (1 + ds.STOP) * 0.10 / ds.STOP


def main() -> None:
    pd.options.display.width = 220
    pd.options.display.max_columns = 30
    ev = spot_events()
    with ThreadPoolExecutor(6) as ex:
        s = pd.DataFrame([x for x in ex.map(spot_trade, ev.itertuples()) if x])
    tr = pd.read_csv("output/delist_short_trades.csv")
    tr = tr[(tr["kind"] == "A") & ~tr["nofund"]]
    p = tr[(tr["src"] == "real") & (tr["delay"] == 5) & (tr["hold"] == "7d")].copy()
    old = s[s["release"] < pd.Timestamp("2024-01-01").value // 10**6].copy()
    perp = tr["sym"].str.removeprefix("1000").str.removesuffix("USDT")
    s2 = s[(s["release"] >= pd.Timestamp("2024-01-01").value // 10**6) & ~s["sym"].str.replace("(USDT|BTC)$", "", regex=True).isin(perp)]
    names = sorted({q.name[:-10] for q in data_dir("binance_sym").glob("*USDT_1h.csv.gz")} - TRADFI
                   - {c + "USDT" for c in ev["coin"]})
    p["mkt"] = similar_market(p, names)
    p["ex"] = p["r"] - p["mkt"]
    both = pd.concat([old, p])
    rows = {"S 2018-2023 現貨": stats(old), "S 扣 0.05R": stats(old.assign(r=old["r"] - 0.05)), "S2 2024+ 沒合約的幣": stats(s2),
            "合約樣本": stats(p), "合約減相似幣": stats(p, "ex"), "合併": stats(both)}
    out = pd.DataFrame(rows).T
    out.to_csv("reports/signals/delist_strict_20261223.csv")
    pd.concat([old, s2])[["sym", "release", "entry", "exit", "gross_r", "r", "stopped"]].to_csv(
        "reports/signals/delist_strict_spot_trades_20261223.csv", index=False)
    print(out.astype(float).round(3).to_string())
    y = pd.to_datetime(p["entry"]).dt.year
    print("去掉一年", {int(k): round(p.loc[y != k, "r"].mean(), 3) for k in y.unique()}, "壓力", round(stress(tr).mean(), 3))
    print(old.groupby(day(old)).agg(n=("r", "size"), r=("r", "mean"), stopped=("stopped", "mean")).round(2).to_string())
    miss = ev[~(ev["coin"] + ev["release"].astype(str)).isin(s["sym"].str.replace("(USDT|BTC)$", "", regex=True) + s["release"].astype(str))]
    print("沒資料", miss.assign(d=day(miss))[["d", "coin"]].agg(" ".join, axis=1).tolist())


if __name__ == "__main__":
    main()
