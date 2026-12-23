"""代幣解鎖做空（U）。規格：reports/signals/prereg_events_macro_20261223.md。資料：DefiLlama 解鎖表＋幣安 4H＋資金費率。

python -m research.token_unlock
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from denny_quant.costs import fetch_funding
from denny_quant.data_cache import data_dir
from research.new_listing import SPLIT, is_stocklike, short

BASE = "https://defillama-datasets.llama.fi"
DAY = 86_400_000
WINDOWS = {"前30天": (-30, 30), "前7天": (-7, 7), "後14天": (1, 14)}  # (進場日相對解鎖日, 持有天數)
INSIDE = {"insiders", "privateSale"}
# 代號撞名（幣安那檔是別的東西）或同一代幣重複收錄
SKIP = {"ramsesx", "arbitrum-exchange", "velodrome-v3", "gensyn", "layerbank", "concrete", "synfutures"}


def _json(url: str, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        path.write_text(r.text)
    d = json.loads(path.read_text())
    return json.loads(d["body"]) if isinstance(d, dict) and "body" in d else d


def symbol_map(root, names, perps) -> dict[str, str]:
    """DefiLlama 名稱 → 幣安合約。先用 DefiLlama 自己的代號，沒有再用 CMC 同 slug 的代號。"""
    prot = {str(x["id"]): x.get("symbol") for x in _json("https://api.llama.fi/protocols", root / "_protocols.json")}
    slug = {x["slug"]: x["symbol"] for p in sorted(data_dir("cmc_hist").glob("*.json")) for x in json.loads(p.read_text())}
    out = {}
    for n in names:
        if n in SKIP:
            continue
        d = _json(f"{BASE}/emissions/{n}", root / f"{n}.json")
        ids = [str(i) for i in (d.get("metadata", {}).get("protocolIds") or []) + (d.get("defillamaIds") or [])]
        for s in [*(prot.get(i) for i in ids), slug.get(n), slug.get(d.get("gecko_id"))]:
            hit = next((q for q in (f"{s}USDT".upper(), f"1000{s}USDT".upper(), f"1000000{s}USDT".upper()) if q in perps), None)
            if hit:
                out[n] = hit
                break
    return out


def events(d: dict) -> pd.DataFrame:
    """每個 UTC 日的懸崖式解鎖量 ÷ 前一天已釋出量（都不含標示為「不流通」的國庫）。"""
    cat = {lab: c for c, labs in (d.get("categories") or {}).items() for lab in labs}
    series = [pd.Series({r["timestamp"] // 86400: r["unlocked"] for r in s["data"]})
              for s in d["documentedData"]["data"] if cat.get(s["label"]) != "noncirculating" and s["data"]]
    if not series:
        return pd.DataFrame()
    circ = pd.concat(series, axis=1).sort_index().ffill().fillna(0).sum(axis=1)
    rows = {}
    for e in d.get("metadata", {}).get("unlockEvents") or []:
        day = int(e["timestamp"]) // 86400
        for a in e.get("cliffAllocations") or []:
            c = cat.get(a["recipient"], a.get("category"))
            if c == "noncirculating":
                continue
            r = rows.setdefault(day, {"all": 0.0, "inside": 0.0})
            r["all"] += a["amount"] or 0
            r["inside"] += (a["amount"] or 0) if c in INSIDE else 0
    ev = pd.DataFrame.from_dict(rows, orient="index", columns=["all", "inside"]).sort_index()
    base = circ.reindex(ev.index - 1, method="ffill").to_numpy()
    return ev.div(np.where(base > 0, base, np.nan), axis=0)


def spaced(s: pd.Series, gap: int = 30) -> pd.Series:
    """同幣 30 天內只留最大的一次。"""
    keep: list[int] = []
    for d in s.sort_values(ascending=False).index:
        if all(abs(d - k) >= gap for k in keep):
            keep.append(d)
    return s.loc[sorted(keep)]


def load_px(sym: str):
    d = pd.read_csv(data_dir("binance_sym") / f"{sym}_4h.csv.gz").sort_values("time", ignore_index=True)
    if not len(d) or is_stocklike(d):
        return sym, None
    p = data_dir("binance_funding") / f"{sym}.csv.gz"
    if not p.exists() and fetch_funding(sym).empty:
        return sym, None
    return sym, (d, pd.read_csv(p), d["time"].to_numpy())


def at(px, day: int, hold: int, min_age: int = 30) -> dict | None:
    """UTC day 00:00 做空、持有 hold 天；上架未滿 min_age 天或資料不夠就不做。"""
    d, f, t = px
    ms = day * DAY - 14_400_000
    i = int(np.searchsorted(t, ms))
    if i >= len(t) or t[i] != ms or ms - t[0] < min_age * DAY or i + hold * 6 >= len(t):
        return None
    if t[i + hold * 6] - t[i] != hold * DAY:
        return None  # 中間有停牌缺口
    return short(d, f, i, hold)


def tweek(r, time) -> float:
    r, m = pd.Series(np.asarray(r)), float(np.mean(r))
    g = (r - m).groupby(pd.Series(pd.DatetimeIndex(time).strftime("%G%V"))).sum()
    return m * len(r) / float(np.sqrt((g ** 2).sum()))


def main() -> None:
    root = data_dir("defillama_unlocks")
    names = _json(f"{BASE}/emissionsProtocolsList", root / "_list.json")
    names = [n for n in names if re.fullmatch(r"[\w.\-]+", n)]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda n: _json(f"{BASE}/emissions/{n}", root / f"{n}.json"), names))
        perps = {p.name[:-10] for p in data_dir("binance_sym").glob("*_4h.csv.gz")}
        smap = symbol_map(root, names, perps)
        px = {s: v for s, v in ex.map(load_px, sorted(p for p in perps if p.endswith("USDT"))) if v}
    evs, seen = [], set()
    for n, s in smap.items():
        if s not in px or s in seen:
            continue
        e = events(_json("", root / f"{n}.json"))
        if len(e):
            seen.add(s)
            for k in ("all", "inside"):
                q = spaced(e.loc[e[k] >= 0.01, k])
                evs += [{"name": n, "sym": s, "kind": k, "day": int(d), "pct": v} for d, v in q.items()]
    ev = pd.DataFrame(evs)
    print("對得上合約的代幣", len(smap), "有價格與懸崖解鎖的", len(seen))
    rng, syms, rows = np.random.default_rng(20261223), np.array(sorted(px)), []
    for r in ev.itertuples():
        mine = ev.loc[(ev["sym"] == r.sym) & (ev["kind"] == r.kind), "day"].to_numpy()
        for w, (off, hold) in WINDOWS.items():
            a = at(px[r.sym], r.day + off, hold)
            if a is None:
                continue
            same = []
            for s in rng.permutation(syms):
                if s != r.sym and (b := at(px[s], r.day + off, hold, 90)):
                    same.append(b["r"])
                    if len(same) == 5:
                        break
            t, rnd = px[r.sym][2], []
            for x in rng.integers(t[0] // DAY + 30, max(t[-1] // DAY - hold, t[0] // DAY + 31), 20):
                if np.abs(mine - x).min() > 30 and (b := at(px[r.sym], int(x), hold)):
                    rnd.append(b["r"])
            rows.append({"cfg": f"{w}｜{'全部' if r.kind == 'all' else '團隊與投資人'}", "sym": r.sym, "pct": r.pct,
                         "unlock": pd.Timestamp(r.day * DAY, unit="ms"), **a, "same_day": np.mean(same) if same else np.nan,
                         "own_rnd": np.mean(rnd) if rnd else np.nan})
    tr = pd.DataFrame(rows)
    tr.to_csv("output/unlock_trades.csv", index=False)
    out = []
    for c, g in tr.groupby("cfg", sort=False):
        a, b, q = g[g["time"] < SPLIT], g[g["time"] >= SPLIT], g.dropna(subset=["same_day"])
        o = g.dropna(subset=["own_rnd"])
        out.append({"cfg": c, "n": len(g), "coins": g["sym"].nunique(), "mean_r": g["r"].mean(), "win": (g["r"] > 0).mean(),
                    "stopped": g["stopped"].mean(), "fund_r": g["fund_r"].mean(), "t_week": tweek(g["r"], g["time"]),
                    "n_pre": len(a), "pre": a["r"].mean(), "post": b["r"].mean(), "same_day": q["same_day"].mean(),
                    "z_same_day": tweek(q["r"] - q["same_day"], q["time"]), "own_rnd": o["own_rnd"].mean(),
                    "z_own": tweek(o["r"] - o["own_rnd"], o["time"]),
                    **{str(y): v for y, v in g.groupby(g["time"].dt.year)["r"].mean().items()}})
    res = pd.DataFrame(out)
    res.to_csv("reports/signals/token_unlock_20261223.csv", index=False)
    with pd.option_context("display.width", 280, "display.max_columns", 40):
        print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
