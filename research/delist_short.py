"""幣安公告下架後做空（2026-12-23，只做研究）。規格：reports/signals/prereg_delist_short_20261223.md。

python -m research.delist_data && python -m research.delist_short
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import TRADFI
from research.delist_data import klines_1m

STOP, FEE = 0.30, 0.0010
MIN = 60_000
SLIP_IN = {1: 0.0050, 5: 0.0050, 60: 0.0025}
SLIP_OUT, SLIP_STOP = 0.0025, 0.0100
HOLDS = {"24h": 1440, "7d": 10080}


def short_1m(d: pd.DataFrame, f: pd.DataFrame, t_pub: int, delay: int, hold: int, close_by: int | None = None,
             slip_mult: float = 1.0) -> dict | None:
    """公告後 delay 分鐘的下一根開盤做空，持有 hold 分鐘；close_by（毫秒）前一定平倉。做不了回傳 None。"""
    t = d["time"].to_numpy()
    i = int(np.searchsorted(t, t_pub + delay * MIN))
    if i >= len(t) or t[i] > t_pub + (delay + 5) * MIN:  # 當下沒在交易
        return None
    end = t[i] + hold * MIN
    if close_by is not None:
        if close_by - t[i] < 120 * MIN:
            return None
        end = min(end, close_by)
    j = int(np.searchsorted(t, end))  # 出場 = 第一根時間 >= end 的開盤
    if j >= len(t):
        return None
    e, o, h = d["open"].iat[i], d["open"].to_numpy(), d["high"].to_numpy()
    stop = e * (1 + STOP)
    hit = np.flatnonzero(h[i:j] >= stop)
    if len(hit):
        k = i + hit[0]
        x, slip = max(stop, o[k]) if hit[0] else stop, SLIP_STOP
    else:
        k, x, slip = j, o[j], SLIP_OUT
    fund = float(f.loc[(f["time"] > t[i]) & (f["time"] <= t[k]), "rate"].sum())
    cost = FEE + slip_mult * (SLIP_IN[delay] + slip * x / e)
    return {"entry": pd.Timestamp(t[i], unit="ms", tz="UTC"), "exit": pd.Timestamp(t[k], unit="ms", tz="UTC"),
            "r": (1 - x / e + fund - cost) / STOP, "gross_r": (1 - x / e) / STOP, "fund_r": fund / STOP, "stopped": bool(len(hit))}


def cluster_t(r: pd.Series, key: pd.Series) -> float:
    g = (r - r.mean()).groupby(key).sum()
    return float(r.mean() * len(r) / np.sqrt((g ** 2).sum())) if len(g) > 1 else float("nan")


# --- 事件表 ---------------------------------------------------------------

# 2022 年初的公告內文沒寫完整合約代號，直接照標題列出
TITLE_B = {"2022-04-04 05:21": ["1000BTTCUSDT", "YFIIUSDT"], "2022-05-12 14:59": ["LUNAUSDT"], "2022-05-13 02:27": ["ANCUSDT"],
           "2022-05-18 10:59": ["AKROUSDT", "DODOUSDT"], "2022-06-02 10:18": ["TLMUSDT", "ICPUSDT"], "2022-06-10 10:02": ["SCUSDT"],
           "2022-08-09 02:59": ["BTSUSDT"], "2022-08-17 09:55": ["BLZUSDT"], "2022-11-28 03:30": ["CVCUSDT"],
           "2025-08-06 07:30": ["DEFIUSDT", "MEMEFIUSDT"]}
SWAPS = {"HNTUSDT", "IPUSDT", "UTKUSDT"}  # 公告同時支援換幣／改名
RE_A = r"Binance (?:Will Delist|Announced the First)"
SKIP_A = r"Margin Pairs|Options|UAH"


def events(a: pd.DataFrame) -> pd.DataFrame:
    """公告 -> (kind, sym, release)。同一合約 30 天內多則只留最早；是否真的在交易由 1 分 K 判斷。"""
    a = a.sort_values("release")
    rows = []
    for r in a.itertuples():
        t = pd.Timestamp(r.release, unit="ms")
        if pd.Series([r.title]).str.match(RE_A)[0] and not re.search(SKIP_A, r.title):
            cs = re.findall(r"\b[A-Z0-9]{1,10}\b", r.title.split("Delist", 1)[1].split(" on 20")[0])
            rows += [("A", p + c + "USDT", r.release, r.title) for c in cs for p in ("", "1000")]
        elif ("Futures" in r.title and re.search("delist", r.title, re.I) and not re.search("TradFi|Postponed", r.title)):
            ss = TITLE_B.get(t.strftime("%Y-%m-%d %H:%M")) or sorted(set(re.findall(r"\b([A-Z0-9]+USDT)\b", r.body)))
            rows += [("B", s, r.release, r.title) for s in ss]
    e = pd.DataFrame(rows, columns=["kind", "sym", "release", "title"])
    e = e[~e["sym"].isin(SWAPS)]
    gap = e.groupby("sym")["release"].diff()
    return e[~(gap < 30 * 86_400_000)].reset_index(drop=True)


def load_1m(sym: str, t: pd.Timestamp, days: int) -> pd.DataFrame:
    p = Path("/tmp/delist_1m") / f"{sym}_{t:%Y%m%d}_{days}.pkl"
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        klines_1m(sym, t, days).to_pickle(p)
    return pd.read_pickle(p)


def last_trade(d: pd.DataFrame, days: int, t: pd.Timestamp) -> int | None:
    """視窗內合約就停止成交時，回傳最後有成交的時間（毫秒）；沒停就 None。"""
    x = int(d.loc[d["volume"] > 0, "time"].iat[-1])
    end = int((t.floor("D") + pd.Timedelta(days=days)).timestamp() * 1000)
    return x if x < end - 3 * 3_600_000 else None


def grid(d: pd.DataFrame, f: pd.DataFrame, rel: int, last: int | None, **tag) -> list[dict]:
    out = []
    for dl in SLIP_IN:
        for hn, h in HOLDS.items():
            cb = None if last is None else last - 60 * MIN
            x, x2 = (short_1m(d, f, rel, dl, h, cb, m) for m in (1.0, 2.0))
            if x:
                out.append({**tag, "delay": dl, "hold": hn, **x, "r_slip2": x2["r"]})
    return out


def one_event(ev) -> tuple[list, dict | None]:
    t = pd.Timestamp(ev.release, unit="ms", tz="UTC")
    tag = {"kind": ev.kind, "sym": ev.sym, "release": ev.release}
    d = load_1m(ev.sym, t - pd.Timedelta(days=1), 10)
    now = d[(d["time"] >= ev.release - 10 * MIN) & (d["time"] <= ev.release) & (d["volume"] > 0)]
    if now.empty:
        return [], None
    fp = data_dir("binance_funding") / f"{ev.sym}.csv.gz"
    f = pd.read_csv(fp) if fp.exists() else pd.DataFrame({"time": [], "rate": []})
    nofund = f.empty or f["time"].max() < ev.release
    last = last_trade(d, 10, t - pd.Timedelta(days=1))
    rows = grid(d, f, ev.release, last, src="real", nofund=nofund, **tag)
    # 公告前後走勢（基準 = 發布那一分鐘的開盤）
    s, tm = d.set_index("time")["open"], ev.release // MIN * MIN
    p0 = s.get(tm, np.nan)
    path = {f"m{k}": s.get(tm + k * MIN, np.nan) / p0 - 1 for k in (-60, -5, 1, 2, 3, 6, 16, 61, 1440)}
    v = d.set_index("time")["volume"]
    base = v[(v.index >= tm - 120 * MIN) & (v.index < tm - 10 * MIN)].mean()
    vx = {f"v{k}": v.get(tm + k * MIN, np.nan) / base for k in range(-3, 4)}
    info = {**tag, "title": ev.title, "nofund": nofund, "last_h": (last - ev.release) / 3.6e6 if last else np.nan, **path, **vx,
            "qvol_5m_after": float((d["volume"] * d["close"])[(d["time"] >= tm + 5 * MIN) & (d["time"] < tm + 10 * MIN)].sum())}
    rng = np.random.default_rng(ev.release % 2**32 + sum(map(ord, ev.sym)))
    for k, off in enumerate(rng.uniform(30, 90, 5)):  # 對照一：同一個幣、公告前隨機時間
        t0 = t - pd.Timedelta(days=float(off))
        z = load_1m(ev.sym, t0, 9)
        if len(z):
            rows += grid(z, f, int(t0.timestamp() * 1000), None, src="random", nofund=nofund, **tag)
    return rows, info


def market(ev, syms: list[str], rel_syms: set[str]) -> list[dict]:
    """對照二：同一時間隨機 10 個其他幣，下一個整點進場（1 小時 K）。"""
    rng = np.random.default_rng(ev.release % 2**32 + 7)
    rows, h1 = [], (ev.release // 3_600_000 + 1) * 3_600_000
    for s in rng.permutation([x for x in syms if x not in rel_syms]):
        d, f = load_1h(s)
        if d["time"].iat[0] > h1 or d["time"].iat[-1] < h1 + 8 * 86_400_000 or f is None:
            continue
        for dl in SLIP_IN:
            for hn, h in HOLDS.items():
                x = short_1m(d, f, h1 - dl * MIN, dl, h)
                if x:
                    rows.append({"kind": ev.kind, "sym": s, "release": ev.release, "src": "market", "nofund": False, "delay": dl, "hold": hn, **x})
        if len({r["sym"] for r in rows}) == 10:
            break
    return rows


@lru_cache(None)
def load_1h(s: str):
    fp = data_dir("binance_funding") / f"{s}.csv.gz"
    d = pd.read_csv(data_dir("binance_sym") / f"{s}_1h.csv.gz").sort_values("time", ignore_index=True)
    return d, pd.read_csv(fp) if fp.exists() else None


def summary(tr: pd.DataFrame) -> pd.DataFrame:
    day = pd.to_datetime(tr["release"], unit="ms").dt.strftime("%Y-%m-%d")
    out = []
    for (k, dl, h), g in tr.groupby(["kind", "delay", "hold"]):
        x = g[g["src"] == "real"]
        mid = np.sort(x["release"].unique())[x["release"].nunique() // 2]
        t = cluster_t(x["r"], day[x.index])
        a, b = x.loc[x["release"] < mid, "r"].mean(), x.loc[x["release"] >= mid, "r"].mean()
        rnd, mk = (g.loc[g["src"] == s, "r"].mean() for s in ("random", "market"))
        m = x["r"].mean()
        out.append({"kind": k, "delay": dl, "hold": h, "n": len(x), "days": day[x.index].nunique(), "mean_r": m, "median_r": x["r"].median(),
                    "win": (x["r"] > 0).mean(), "stopped": x["stopped"].mean(), "gross_r": x["gross_r"].mean(), "fund_r": x["fund_r"].mean(),
                    "t": t, "half1": a, "half2": b, "random": rnd, "market": mk, "slip2": x["r_slip2"].mean(),
                    "pass": bool(m > max(0, rnd, mk) and t >= 2.64 and a > 0 and b > 0)})
    return pd.DataFrame(out)


def main() -> None:
    a = pd.read_csv(data_dir("binance_announcements") / "delisting.csv.gz")
    ev = events(a)
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(one_event, ev.itertuples()))
    info = pd.DataFrame([i for _, i in res if i])
    names = sorted({p.name[:-10] for p in data_dir("binance_sym").glob("*USDT_1h.csv.gz")} - TRADFI)
    rel = set(ev["sym"])
    with ThreadPoolExecutor(4) as ex:
        mk = [r for rs in ex.map(lambda e: market(e, names, rel), info.drop_duplicates("release").itertuples()) for r in rs]
    tr = pd.DataFrame([r for rs, _ in res for r in rs] + mk)
    Path("output").mkdir(exist_ok=True)
    tr.to_csv("output/delist_short_trades.csv", index=False)
    info.to_csv("reports/signals/delist_events_20261223.csv", index=False)
    s = summary(tr[~tr["nofund"]])
    s.to_csv("reports/signals/delist_short_20261223.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(len(ev), len(info), "沒資金費率:", info.loc[info["nofund"], "sym"].tolist())
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
