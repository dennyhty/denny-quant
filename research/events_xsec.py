"""公告事件與價格事件七個新點子的回測（2026-12-29，只做研究）。
規格（回測前登記，不可看了數字再改）：reports/signals/prereg_events_xsec_20261229.md

python -m research.events_xsec          # 全部 12 組
python -m research.events_xsec E1 E5    # 只跑某幾節

進場、成本、止損沿用 research/delist_short.py 的寫法。和規格不同的地方（都不是看了結果才定的）寫在報告「實作說明」。
"""

from __future__ import annotations

import re
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import TRADFI, keep_symbol
from research.delist_data import day_1m
from research.delist_short import cluster_t, events as delist_events

MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000
FEE = 0.0010
OUT = Path("reports/signals")
TMP = Path("/tmp/events_xsec")


# --- 資料讀取 -------------------------------------------------------------

@lru_cache(None)
def load_bars(sym: str, iv: str = "1h") -> pd.DataFrame | None:
    p = data_dir("binance_sym") / f"{sym}_{iv}.csv.gz"
    if not p.exists():
        return None
    return pd.read_csv(p).sort_values("time", ignore_index=True)


@lru_cache(None)
def load_fund(sym: str) -> pd.DataFrame | None:
    p = data_dir("binance_funding") / f"{sym}.csv.gz"
    return pd.read_csv(p) if p.exists() else None


def meta() -> pd.DataFrame:
    """每個永續的 1H 開始／結束時間（快取，讀一次 ~900 個檔）。"""
    p = TMP / "meta.pkl"
    TMP.mkdir(exist_ok=True)
    if p.exists():
        return pd.read_pickle(p)
    names = sorted(f.name[:-10] for f in data_dir("binance_sym").glob("*USDT_1h.csv.gz"))
    def rd(sym):
        t = pd.read_csv(data_dir("binance_sym") / f"{sym}_1h.csv.gz", usecols=["time"])["time"]
        return sym, int(t.min()), int(t.max())

    with ThreadPoolExecutor(12) as ex:
        rows = list(ex.map(rd, names))
    m = pd.DataFrame(rows, columns=["sym", "start", "end"]).set_index("sym")
    m.to_pickle(p)
    return m


def data_end() -> int:
    return int(meta().loc["BTCUSDT", "end"]) + HOUR


def perp_syms(base: str, t: int, min_age_ms: int = 0) -> list[str]:
    """公告時間 t 當下正在交易的 USDT 永續（X、1000X、1000000X），上架滿 min_age_ms。"""
    m = meta()
    out = []
    for p in ("", "1000", "1000000"):
        s = f"{p}{base}USDT"
        if s in m.index and m.at[s, "start"] <= t - min_age_ms and m.at[s, "end"] >= t:
            out.append(s)
    return out


def day1m(sym: str, day: str) -> pd.DataFrame | None:
    p = TMP / f"{sym}_{day}.pkl"
    if p.exists():
        return pd.read_pickle(p)
    d = day_1m(sym, day)
    if d is not None:
        d.to_pickle(p)
    else:
        pd.DataFrame().to_pickle(p)
    return d


def build_path(sym: str, t_target: int, need_1m: bool = True) -> tuple[pd.DataFrame | None, bool]:
    """進場那天用 1 分 K，之後用 1H。回傳 (路徑, 有沒有 1 分 K)。"""
    h = load_bars(sym)
    if h is None:
        return None, False
    if not need_1m:
        return h, False
    day = pd.Timestamp(t_target, unit="ms", tz="UTC").strftime("%Y-%m-%d")
    m = day1m(sym, day)
    if m is None or m.empty:
        return h, False
    d0 = (t_target // DAY) * DAY
    path = pd.concat([m[["time", "open", "high", "low", "close", "volume"]], h[h["time"] >= d0 + DAY]], ignore_index=True)
    return path, True


# --- 交易模擬 -------------------------------------------------------------

def trade(d: pd.DataFrame, f: pd.DataFrame | None, t_entry: int, hold_ms: int, side: int, stop: float, slip_in: float,
          slip_out: float, slip_stop: float, tol_ms: int, close_by: int | None = None, alive_after: int | None = None) -> dict | None:
    """side -1 做空、+1 做多。t_entry 之後第一根 K 的開盤進場（最多等 tol_ms）。做不了回傳 None。
    stop = 價格止損幅度，也是 1R。出場 = 持有期滿後第一根 K 的開盤（沒有就用最後一根）；止損用 K 棒高低價，跳空用開盤價。"""
    t = d["time"].to_numpy()
    i = int(np.searchsorted(t, t_entry))
    if i >= len(t) or t[i] > t_entry + tol_ms:
        return None
    end = int(t[i]) + hold_ms
    last_end = int(t[-1]) + (HOUR if (t[-1] % HOUR == 0 and len(t) > 1 and t[-1] - t[-2] >= HOUR) else MIN)
    if close_by is not None:
        end = min(end, close_by)
    if last_end < end:  # 資料在持有期滿前結束
        if alive_after is not None and int(t[-1]) >= alive_after:
            return None  # 合約還在，只是還沒走完（截尾），不算
        end = last_end - 60 * MIN  # 合約先關閉：最後交易時間前 60 分鐘平倉
        if end - t[i] < 120 * MIN:
            return None
    j = int(np.searchsorted(t, end))
    if j >= len(t):
        j = len(t) - 1
    if j <= i:
        return None
    o, h, lo = d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy()
    e = o[i]
    if side < 0:
        lvl = e * (1 + stop)
        hit = np.flatnonzero(h[i:j] >= lvl)
    else:
        lvl = e * (1 - stop)
        hit = np.flatnonzero(lo[i:j] <= lvl)
    if len(hit):
        k = i + int(hit[0])
        x = (max(lvl, o[k]) if side < 0 else min(lvl, o[k])) if hit[0] else lvl
        so = slip_stop
    else:
        k, x, so = j, o[j], slip_out
    fund = 0.0
    if f is not None and len(f):
        fund = float(f.loc[(f["time"] > t[i]) & (f["time"] <= t[k]), "rate"].sum())
        fund = -side * fund  # 做空收正的費率，做多付
    gross = side * (x - e) / e
    out = {"entry": int(t[i]), "exit": int(t[k]), "gross_r": gross / stop, "fund_r": fund / stop, "stopped": bool(len(hit))}
    for tag, m in (("r", 1.0), ("r_slip2", 2.0)):
        out[tag] = (gross + fund - FEE - m * (slip_in + so * x / e)) / stop
    out["entry_px"] = float(e)
    return out


def fund_missing(f: pd.DataFrame | None, t: int) -> bool:
    return f is None or f.empty or int(f["time"].max()) < t


def ts(ms: int) -> pd.Timestamp:
    return pd.Timestamp(ms, unit="ms", tz="UTC")


def seed(*a) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32("|".join(map(str, a)).encode()))


# --- 公告 -----------------------------------------------------------------

def ann_dir() -> Path:
    return data_dir("binance_announcements")


def _split_coins(s: str) -> list[str]:
    parts = [c.strip() for c in re.split(r"[,&]|\band\b", s)]
    return [c for c in parts if re.fullmatch(r"[A-Z0-9]{1,15}", c)]


def tag_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(列入觀察標籤, 移除標籤) 兩張表：release, base, ann。只取標題裡列出的幣。"""
    n = pd.read_csv(ann_dir() / "news_old.csv")
    n = n[n["title"].str.contains("Monitoring Tag|Seed Tag") & n["title"].str.contains("Binance Will")]
    inc, rem = [], []
    for r in n.itertuples():
        title = re.sub(r"\s+on\s+20\d\d-\d\d-\d\d$", "", r.title)
        m = re.search(r"Extend the Monitoring Tag to Include (.+?)(?:,? and Remove|,? Remove|$)", title)
        if m:
            inc += [(r.release, c, r.code) for c in _split_coins(m.group(1))]
        for mm in re.finditer(r"Remove the (?:Seed|Monitoring) Tag for (.+?)(?:,? and Remove|,? Remove|$)", title):
            rem += [(r.release, c, r.code) for c in _split_coins(mm.group(1))]
    mk = lambda x: pd.DataFrame(x, columns=["release", "base", "ann"])
    return mk(inc), mk(rem)


def margin_events() -> pd.DataFrame:
    d = pd.read_csv(ann_dir() / "delisting.csv.gz")
    d = d[d["title"].str.contains("Margin Will Delist") & ~d["title"].str.contains("/")]
    rows = []
    for r in d.sort_values("release").itertuples():
        m = re.search(r"Margin Will Delist (?:the )?([A-Z0-9]+)(?: on | from )", r.title)
        if m:
            rows.append((r.release, m.group(1), r.code))
    return pd.DataFrame(rows, columns=["release", "base", "ann"])


STABLE_WRAP = {"USDT", "USDC", "FDUSD", "TUSD", "BUSD", "USD1", "USDP", "EUR", "AEUR", "WBTC", "WBETH", "BETH", "WBNB", "RWUSD", "USDE", "PAXG", "XAUT"}


def listing_events() -> pd.DataFrame:
    b = pd.read_csv(ann_dir() / "listing_titles.csv")
    rows = []
    for r in b.sort_values("release").itertuples():
        m = re.match(r"Binance Will List (.+?) \(([A-Z0-9]+)\)(?: and (.+?) \(([A-Z0-9]+)\))?", r.title)
        if not m or "Futures" in r.title:
            continue
        for s in (m.group(2), m.group(4)):
            if s and s not in STABLE_WRAP:
                rows.append((r.release, s, r.code))
    return pd.DataFrame(rows, columns=["release", "base", "ann"])


def launch_events() -> pd.DataFrame:
    b = pd.read_csv(ann_dir() / "listing_titles.csv")
    b = b[b["title"].str.match(r"Introducing .*\(([A-Z0-9]+)\).* on Binance (Launchpool|Megadrop)")]
    b = b.assign(base=b["title"].str.extract(r"\(([A-Z0-9]+)\)")[0], kind=b["title"].str.extract(r"Binance (Launchpool|Megadrop)")[0])
    b = b.sort_values("release").drop_duplicates("base")
    return b[["release", "base", "kind", "code"]].rename(columns={"code": "ann"}).reset_index(drop=True)


@lru_cache(None)
def spot_delists() -> pd.DataFrame:
    a = pd.read_csv(ann_dir() / "delisting.csv.gz")
    e = delist_events(a)
    return e[e["kind"] == "A"][["sym", "release"]]


# --- 事件型回測（E1~E4）---------------------------------------------------

class Spec:
    def __init__(self, name, side, stop, hold_h, delay_min, slip_in, desc):
        self.name, self.side, self.stop, self.hold_ms, self.delay, self.slip_in, self.desc = name, side, stop, int(hold_h * HOUR), delay_min, slip_in, desc


SLIP_OUT, SLIP_STOP = 0.0025, 0.0100


def run_trade(sym: str, t_entry: int, spec: Spec, need_1m: bool, tol: int, close_alive: bool = True) -> dict | None:
    d, has1m = build_path(sym, t_entry, need_1m)
    if d is None:
        return None
    f = load_fund(sym)
    x = trade(d, f, t_entry, spec.hold_ms, spec.side, spec.stop, spec.slip_in, SLIP_OUT, SLIP_STOP, tol,
              alive_after=data_end() - 3 * DAY)
    if x:
        x.update(nofund=fund_missing(f, x["entry"]), has1m=has1m)
    return x


def price_path(sym: str, t_rel: int) -> dict:
    """公告後 1/5/15/60 分鐘價格已走了多少（基準 = 公告當分鐘開盤）。"""
    m = day1m(sym, ts(t_rel).strftime("%Y-%m-%d"))
    if m is None or m.empty:
        return {}
    s = m.set_index("time")["open"]
    t0 = t_rel // MIN * MIN
    p0 = s.get(t0, np.nan)
    hi = m[(m["time"] >= t0) & (m["time"] < t0 + 60 * MIN)]["high"].max()
    return {**{f"m{k}": s.get(t0 + k * MIN, np.nan) / p0 - 1 for k in (1, 5, 15, 60)}, "max60": hi / p0 - 1}


def control_same_coin(sym: str, t_rel: int, spec: Spec, ev_key, n=5) -> list[dict]:
    """對照一：同一個幣、公告前 30～90 天的隨機時間，每件 5 次，同規則（下一個整點進場）。"""
    rng, rows = seed(ev_key, sym, "c1"), []
    for off in rng.uniform(30, 90, n):
        t0 = int(t_rel - off * DAY)
        t0 = (t0 // HOUR + 1) * HOUR
        d = load_bars(sym)
        if d is None or d["time"].iat[0] > t0 - 10 * DAY:
            continue
        x = trade(d, load_fund(sym), t0, spec.hold_ms, spec.side, spec.stop, spec.slip_in, SLIP_OUT, SLIP_STOP, HOUR, alive_after=data_end() - 3 * DAY)
        if x:
            rows.append({**x, "src": "random", "nofund": False})
    return rows


def control_market(t_rel: int, exclude: set[str], spec: Spec, ev_key, n=10, pool=None, interval="1h") -> list[dict]:
    """對照二：同一時間隨機 10 個其他幣，同規則（下一個整點進場）。"""
    m = meta()
    t1 = (t_rel // HOUR + 1) * HOUR
    ok = m[(m["start"] <= t1 - 10 * DAY) & (m["end"] >= t1 + spec.hold_ms)].index
    cand = [s for s in ok if keep_symbol(s) and s not in exclude] if pool is None else pool
    rng, rows = seed(ev_key, "c2"), []
    for s in rng.permutation(cand):
        x = trade(load_bars(s), load_fund(s), t1, spec.hold_ms, spec.side, spec.stop, spec.slip_in, SLIP_OUT, SLIP_STOP, HOUR)
        if x:
            rows.append({**x, "src": "market", "nofund": False, "sym": s})
        if len(rows) >= n:
            break
    return rows


def run_events(ev: pd.DataFrame, spec: Spec, min_age_ms: int, extra=None) -> pd.DataFrame:
    """ev: release, base, ann。對每個事件在當下有永續的幣跑 spec；回傳 real + random + market 交易表。"""
    t_delay = spec.delay * MIN
    rows, seen = [], set()

    def one(r):
        out = []
        for s in perp_syms(r.base, r.release, min_age_ms)[:1]:
            tgt = r.release + t_delay
            x = run_trade(s, tgt, spec, True, 5 * MIN if spec.delay < 60 else HOUR)
            if not x:
                continue
            pp = price_path(s, r.release)
            out.append({**x, **pp, "src": "real", "sym": s, "base": r.base, "release": r.release, "ann": r.ann, "kind": getattr(r, "kind", "")})
            for c in control_same_coin(s, r.release, spec, r.ann):
                out.append({**c, "sym": s, "release": r.release, "ann": r.ann})
        return out

    with ThreadPoolExecutor(10) as ex:
        res = list(ex.map(one, ev.itertuples()))
    flat = [x for rs in res for x in rs]
    tr = pd.DataFrame(flat)
    if tr.empty:
        return tr
    real_syms = tr[tr["src"] == "real"].groupby("ann")["sym"].apply(set)
    mk = []
    for ann, rel in tr[tr["src"] == "real"].drop_duplicates("ann")[["ann", "release"]].itertuples(index=False):
        for c in control_market(int(rel), real_syms.get(ann, set()), spec, ann):
            mk.append({**c, "release": rel, "ann": ann})
    return pd.concat([tr, pd.DataFrame(mk)], ignore_index=True)


# --- 和實盤策略的相關 -----------------------------------------------------

LIVE = {"vegas": ("vegas_backtest", "4H+2H"), "engulf_1d": ("engulf_backtest", "1D"),
        "new_listing": ("new_listing_backtest", "new_listing"), "delist_short": ("delist_backtest", "delist_short")}


def live_corr(real: pd.DataFrame) -> dict:
    """這組設定每日損益（0.3% 風險，出場日入帳）和網站回測的實盤策略每日損益的相關係數。"""
    import json
    day = pd.to_datetime(real["exit"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    mine = (real["r"] * 0.3).groupby(day).sum()
    out = {}
    for k, (f, book) in LIVE.items():
        d = json.load(open(f"web/perf/{f}.json"))
        c = pd.Series(d["books"][book]["curve"]["simple_pct"], index=d["dates"]).diff().fillna(0)
        x = pd.concat([c, mine.reindex(c.index).fillna(0)], axis=1)
        out[f"corr_{k}"] = float(x.corr().iat[0, 1])
    return out


# --- 彙整 -----------------------------------------------------------------

def summarize(name: str, tr: pd.DataFrame, cluster: str = "ann", min_clusters: int = 20, years: float | None = None, tcrit: float = 2.64,
              extra_ok: tuple[bool, str] | None = None) -> dict:
    real = tr[(tr["src"] == "real") & (~tr["nofund"])]
    nof = int(((tr["src"] == "real") & tr["nofund"]).sum())
    if real.empty:
        return {"config": name, "n": 0, "clusters": 0, "verdict": "樣本不足"}
    key = real[cluster].astype(str)
    mean, t = float(real["r"].mean()), cluster_t(real["r"], key)
    ev_t = real.groupby(cluster)["entry"].min()
    mid = ev_t.sort_values().iloc[len(ev_t) // 2]
    first = real[cluster].map(ev_t) < mid
    a, b = float(real.loc[first, "r"].mean()), float(real.loc[~first, "r"].mean())
    rnd = float(tr.loc[tr["src"] == "random", "r"].mean()) if (tr["src"] == "random").any() else float("nan")
    mkt = float(tr.loc[tr["src"] == "market", "r"].mean()) if (tr["src"] == "market").any() else float("nan")
    yrs = years or max((real["entry"].max() - real["entry"].min()) / (365.25 * DAY), 0.5)
    ncl = real[cluster].nunique()
    checks = {"mean>0": mean > 0, f"t>={tcrit}": t >= tcrit, "halves>0": a > 0 and b > 0,
              "beats_controls": mean > max(0.0 if np.isnan(rnd) else rnd, 0.0 if np.isnan(mkt) else mkt) and not (np.isnan(rnd) and np.isnan(mkt)),
              "slip2>0": float(real["r_slip2"].mean()) > 0}
    if extra_ok is not None:
        checks[extra_ok[1]] = extra_ok[0]
    if ncl < min_clusters:
        verdict = "樣本不足"
    else:
        verdict = "通過初篩" if all(checks.values()) else "不通過"
    ev_per_year = ncl / yrs
    wk = pd.to_datetime(real["entry"], unit="ms").dt.to_period("W")
    worst = float(real["r"].groupby(wk).sum().min())
    rec = real[real["entry"] >= data_end() - 365 * DAY]
    try:
        corr = live_corr(real)
    except Exception:  # 沒有網站檔就不報
        corr = {}
    return {"config": name, "n": len(real), "clusters": ncl, "nofund_excluded": nof, "mean_r": mean, "median_r": float(real["r"].median()),
            "win": float((real["r"] > 0).mean()), "stopped": float(real["stopped"].mean()), "gross_r": float(real["gross_r"].mean()),
            "fund_r": float(real["fund_r"].mean()), "t_cluster": t, "half1": a, "half2": b, "ctrl_random": rnd, "ctrl_market": mkt,
            "slip2": float(real["r_slip2"].mean()), "events_per_year": ev_per_year,
            "usd500_year": mean * 0.003 * 500 * (len(real) / yrs), "worst_week_r": worst, "recent12_n": len(rec), "recent12_mean_r": float(rec["r"].mean()) if len(rec) else float("nan"), **corr, "verdict": verdict,
            "failed": ",".join(k for k, v in checks.items() if not v), **{f"pp_{k}": float(real[k].mean()) for k in ("m1", "m5", "m15", "m60", "max60", "runup24") if k in real}}


# --- E1 / E2 / E3 / E4 ----------------------------------------------------

def e1(inc: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    sd = spot_delists()
    out = []
    for nm, hold in (("E1a", 7 * 24), ("E1b", 30 * 24)):
        spec = Spec(nm, -1, 0.30, hold, 5, 0.0050, "")
        tr = run_events(inc, spec, 10 * DAY)
        if len(tr):
            hit = []
            for r in tr.itertuples():
                x = sd[(sd["sym"] == r.sym) & (sd["release"] > r.entry) & (sd["release"] < r.exit)] if r.src == "real" else sd.iloc[0:0]
                hit.append(len(x) > 0)
            tr["delist_during"] = hit
        out.append((nm, tr))
    return out


def e2(rem: pd.DataFrame):
    spec = Spec("E2", +1, 0.20, 7 * 24, 5, 0.0050, "")
    return [("E2", run_events(rem, spec, 10 * DAY))]


def e3(mg: pd.DataFrame):
    sd = spot_delists()
    keep = []
    for r in mg.itertuples():
        syms = {f"{p}{r.base}USDT" for p in ("", "1000")}
        near = sd[sd["sym"].isin(syms) & (sd["release"] <= r.release + DAY) & (sd["release"] >= r.release - 30 * DAY)]
        keep.append(len(near) == 0)
    n_all = len(mg)
    mg = mg[keep]
    print(f"E3 margin 公告 {n_all} 則，排除同幣現貨下架 {n_all - len(mg)} 則", flush=True)
    spec = Spec("E3", -1, 0.30, 7 * 24, 5, 0.0050, "")
    return [("E3", run_events(mg, spec, 10 * DAY))]


def e4(lst: pd.DataFrame):
    out = []
    for nm, dl, slip in (("E4a", 60, 0.0025), ("E4b", 24 * 60, 0.0025)):
        spec = Spec(nm, -1, 0.30, 7 * 24, dl, slip, "")
        out.append((nm, run_events(lst, spec, 24 * HOUR)))
    return out


# --- U：Upbit 韓元市場開盤後做空（prereg_upbit_listing_20261229.md）-----------

def upbit_t0() -> pd.DataFrame:
    """各 KRW 市場第一根 1 分 K 的時間（毫秒）。api.upbit.com 往前翻頁；快取。"""
    import requests
    p = TMP / "upbit_t0.pkl"
    if p.exists():
        return pd.read_pickle(p)
    fd = pd.read_csv(data_dir("upbit") / "krw_first_day.csv")
    fd = fd[pd.to_datetime(fd["first_day"]) >= "2020-01-01"]

    def first_candle(row):
        m, to = row.market, (pd.Timestamp(row.first_day) + pd.Timedelta(days=2)).strftime("%Y-%m-%dT00:00:00")
        best = None
        for _ in range(40):
            for k in range(5):
                r = requests.get("https://api.upbit.com/v1/candles/minutes/1", params={"market": m, "to": to, "count": 200}, timeout=30)
                if r.status_code == 200:
                    break
                time.sleep(1 + k)
            else:
                return m, None
            c = r.json()
            if not c:
                break
            best = min(x["candle_date_time_utc"] for x in c)
            if len(c) < 200:
                break
            to = best
            time.sleep(0.12)
        return m, (int(pd.Timestamp(best, tz="UTC").timestamp() * 1000) if best else None)

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(first_candle, fd.itertuples()))
    out = pd.DataFrame(res, columns=["market", "t0"]).dropna()
    out.to_pickle(p)
    return out


def upbit_events() -> pd.DataFrame:
    sd = spot_delists()
    t0 = upbit_t0()
    rows = []
    for r in t0.itertuples():
        base = r.market.split("-")[1]
        if base in STABLE_WRAP:
            continue
        syms = {f"{p}{base}USDT" for p in ("", "1000", "1000000")}
        if len(sd[sd["sym"].isin(syms) & (sd["release"] > r.t0 - 30 * DAY) & (sd["release"] <= r.t0)]):
            continue
        rows.append((int(r.t0), base, str(int(r.t0) // (7 * DAY))))
    return pd.DataFrame(rows, columns=["release", "base", "ann"]).sort_values("release").reset_index(drop=True)


def runup24(sym: str, t: int) -> float:
    d = load_bars(sym)
    s = d.set_index("time")["open"]
    h = t // HOUR * HOUR
    return float(s.get(h, np.nan) / s.get(h - 24 * HOUR, np.nan) - 1)


def upbit():
    ev = upbit_events()
    print("U Upbit 韓元市場事件（2020 起、非穩定幣、無下架公告）", len(ev), flush=True)
    out = []
    for nm, dl in (("K1", 60), ("K2", 24 * 60)):
        spec = Spec(nm, -1, 0.30, 7 * 24, dl, 0.0025, "")
        tr = run_events(ev, spec, 14 * DAY)
        if len(tr):
            tr["runup24"] = [runup24(r.sym, r.release) if r.src == "real" else np.nan for r in tr.itertuples()]
        out.append((nm, tr))
    return out


# --- E5 BNB ---------------------------------------------------------------

BN = 0.0005  # E5、E6 滑價每邊 0.05%（規格寫 E4，但 BNB／BTC／美股只出現在 E5、E6，照原意套用）


def e5_trade(t_entry: int, legs: str) -> dict | None:
    """legs: 'a' 只做多 BNB（止損 -10%）、'b' 做多 BNB 同時做空 BTC（價差 -10% 止損，R = 單邊名目 10%）。"""
    stop, hold = 0.10, 72 * HOUR
    pa, ha = build_path("BNBUSDT", t_entry, True)
    if legs == "a":
        return trade(pa, load_fund("BNBUSDT"), t_entry, hold, +1, stop, BN, BN, BN, 5 * MIN if ha else HOUR)
    pb, hb = build_path("BTCUSDT", t_entry, True)
    tol = 5 * MIN if (ha and hb) else HOUR
    d = pa.merge(pb, on="time", suffixes=("_b", "_t"))
    t = d["time"].to_numpy()
    i = int(np.searchsorted(t, t_entry))
    if i >= len(t) or t[i] > t_entry + tol:
        return None
    j = int(np.searchsorted(t, int(t[i]) + hold))
    if j >= len(t) or j <= i:
        return None
    ob, ot = d["open_b"].to_numpy(), d["open_t"].to_numpy()
    eb, et = ob[i], ot[i]
    lo_sp = (d["low_b"].to_numpy() / eb - 1) - (d["high_t"].to_numpy() / et - 1)  # 同一根內最不利的組合（保守）
    hit = np.flatnonzero(lo_sp[i:j] <= -stop)
    if len(hit):
        k, sp, stopped = i + int(hit[0]), -stop, True
        o_sp = ob[k] / eb - ot[k] / et
        sp = min(-stop, o_sp) if hit[0] else -stop
    else:
        k, sp, stopped = j, ob[j] / eb - ot[j] / et, False
    fb, ft = load_fund("BNBUSDT"), load_fund("BTCUSDT")
    fu = 0.0
    for f, sg in ((fb, +1), (ft, -1)):
        if f is not None:
            fu += -sg * float(f.loc[(f["time"] > t[i]) & (f["time"] <= t[k]), "rate"].sum())
    leg_cost = lambda m: 2 * (FEE + m * 2 * BN)  # 兩腿各：手續費來回 + 進出滑價
    out = {"entry": int(t[i]), "exit": int(t[k]), "gross_r": sp / stop, "fund_r": fu / stop, "stopped": stopped}
    for tag, m in (("r", 1.0), ("r_slip2", 2.0)):
        out[tag] = (sp + fu - leg_cost(m)) / stop
    return out


def e5(lc: pd.DataFrame):
    out = []
    t0 = int(pd.Timestamp("2020-09-01", tz="UTC").timestamp() * 1000)
    wk = lambda ms: (ms - t0) // (7 * DAY)
    for nm, legs in (("E5a", "a"), ("E5b", "b")):
        rows, last_exit = [], 0
        for r in lc.itertuples():
            if r.release < t0 or r.release < last_exit:
                continue
            x = e5_trade(r.release + 5 * MIN, legs)
            if x:
                last_exit = x["exit"]
                rows.append({**x, "src": "real", "nofund": False, "release": r.release, "ann": str(wk(r.release)), "base": r.base, "kind": r.kind})
        rng = seed("E5", legs)
        weeks = range(0, int((data_end() - 4 * DAY - t0) // (7 * DAY)))
        for w in weeks:
            tt = int(t0 + w * 7 * DAY + rng.uniform(0, 7 * DAY - 1))
            tt = (tt // HOUR + 1) * HOUR
            x = e5_trade(tt, legs)
            if x:
                rows.append({**x, "src": "random", "nofund": False, "release": tt, "ann": str(w)})
        out.append((nm, pd.DataFrame(rows)))
    return out


# --- E6 美股週末 ----------------------------------------------------------

E6_EXCL = {"BZ", "CL", "NATGAS", "PAXG", "XAG", "XAU", "XAUT", "SAMSUNG", "SKHY", "SKHYNIX"}  # 商品、韓股
NYSE_CLOSED = {"2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"}


def stock_1h(sym: str) -> pd.DataFrame | None:
    """幣安美股永續 1H：vision 月檔（整月）加上本月的日檔。"""
    import io
    import zipfile
    import requests
    p = TMP / f"stock_{sym}.pkl"
    if p.exists():
        x = pd.read_pickle(p)
        return None if x.empty else x
    base = "https://data.binance.vision/data/futures/um"
    got = []
    cols = ["time", "open", "high", "low", "close", "volume"]

    def grab(url):
        r = requests.get(url, timeout=60)
        if r.status_code != 200:
            return None
        z = zipfile.ZipFile(io.BytesIO(r.content))
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), names=cols, dtype=str)
        return d[d["time"].str.isdigit()].astype(float).astype({"time": "int64"})

    for m in pd.period_range("2025-12", "2026-12", freq="M"):
        x = grab(f"{base}/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip")
        if x is None and m == pd.Period("2026-12", "M"):
            for dd in pd.date_range("2026-12-01", "2026-12-31"):
                y = grab(f"{base}/daily/klines/{sym}/1h/{sym}-1h-{dd:%Y-%m-%d}.zip")
                if y is not None:
                    got.append(y)
        elif x is not None:
            got.append(x)
    d = pd.concat(got, ignore_index=True).sort_values("time", ignore_index=True) if got else pd.DataFrame()
    d.to_pickle(p)
    return None if d.empty else d


def e6():
    tradfi = sorted(TRADFI - E6_EXCL)
    with ThreadPoolExecutor(6) as ex:
        data = dict(zip(tradfi, ex.map(stock_1h, [f"{b}USDT" for b in tradfi])))
    data = {k: v for k, v in data.items() if v is not None}
    print("E6 美股／ETF 永續", len(data), "檔：", ",".join(sorted(data)), "；排除商品／韓股：", ",".join(sorted(E6_EXCL)), flush=True)
    ny = "America/New_York"
    first = min(v["time"].iat[0] for v in data.values())
    fris = pd.date_range(ts(first).tz_convert(ny).normalize(), ts(data_end()).tz_convert(ny), freq="W-FRI")
    rows, skipped = [], {"holiday": 0, "no_data": 0}
    for fri in fris:
        mon = fri + pd.Timedelta(days=3)
        if fri.strftime("%Y-%m-%d") in NYSE_CLOSED or mon.strftime("%Y-%m-%d") in NYSE_CLOSED:
            skipped["holiday"] += 1
            continue
        loc = lambda day, hr: int(pd.Timestamp(f"{day:%Y-%m-%d} {hr:02d}:00", tz=ny).tz_convert("UTC").timestamp() * 1000)
        t_ref, t_sig, t_exit = loc(fri, 15), loc(fri + pd.Timedelta(days=2), 15), loc(mon, 9)  # K 棒開始時間；收盤 = 開始 + 1H
        if t_exit + HOUR > data_end():
            continue
        wk = fri.strftime("%Y-%m-%d")
        for s, d in data.items():
            t = d["time"].to_numpy()
            a, b, c = (int(np.searchsorted(t, x)) for x in (t_ref, t_sig, t_exit))
            if max(a, b, c) >= len(t) or t[a] != t_ref or t[b] != t_sig or t[c] != t_exit:
                skipped["no_data"] += 1
                continue
            drift = d["close"].iat[b] / d["close"].iat[a] - 1
            side = -int(np.sign(drift))
            e = d["close"].iat[b]
            lo, hi = d["low"].to_numpy()[b + 1:c + 1], d["high"].to_numpy()[b + 1:c + 1]
            stop = 0.03
            lvl = e * (1 - stop) if side > 0 else e * (1 + stop)
            hit = np.flatnonzero(lo <= lvl) if side > 0 else np.flatnonzero(hi >= lvl)
            o_ = d["open"].to_numpy()[b + 1:c + 1]
            if len(hit):
                k = hit[0]
                x = min(lvl, o_[k]) if side > 0 else max(lvl, o_[k])
                stopped = True
            else:
                x, stopped = d["close"].iat[c], False
            f = load_fund(f"{s}USDT")
            fu = 0.0 if f is None else -side * float(f.loc[(f["time"] > t_sig + HOUR) & (f["time"] <= t_exit + HOUR), "rate"].sum())
            gross = side * (x - e) / e
            rec = {"entry": t_sig + HOUR, "exit": t_exit + HOUR, "gross_r": gross / stop, "fund_r": fu / stop, "stopped": stopped,
                   "ann": wk, "sym": s, "drift": drift, "nofund": fund_missing(f, t_exit + HOUR), "release": t_sig + HOUR}
            for tag, m in (("r", 1.0), ("r_slip2", 2.0)):
                rec[tag] = (gross + fu - FEE - m * 2 * BN) / stop
            rows.append(rec)
    allr = pd.DataFrame(rows)
    print("E6 週末跳過", skipped, "；樣本", len(allr), flush=True)
    out = []
    for nm, thr in (("E6a", 0.01), ("E6b", 0.02)):
        hit = allr[allr["drift"].abs() >= thr].assign(src="real")
        ctl = allr[allr["drift"].abs() < thr].assign(src="random")
        out.append((nm, pd.concat([hit, ctl], ignore_index=True)))
    return out


# --- E7 暴漲後做空 --------------------------------------------------------

def e7():
    names = sorted(s for s in (f.name[:-10] for f in data_dir("binance_sym").glob("*USDT_4h.csv.gz")) if keep_symbol(s))
    with ThreadPoolExecutor(12) as ex:
        bars = dict(zip(names, ex.map(lambda s: load_bars(s, "4h"), names)))
    bars = {k: v for k, v in bars.items() if v is not None and len(v) > 200}
    adv, jump = {}, {}
    for s, d in bars.items():
        q = (d["volume"] * d["close"]).to_numpy()
        adv[s] = pd.Series(q).rolling(180, min_periods=180).sum().to_numpy() / 30.0  # 30 天（180 根 4H）平均日成交額
        jump[s] = (d["close"] / d["close"].shift(6) - 1).to_numpy()
    sd = spot_delists()
    end_ok = data_end() - 3 * DAY
    fund_cache = {}
    res = []
    for nm, thr in (("E7a", 0.50), ("E7b", 1.00)):
        spec = Spec(nm, -1, 0.30, 7 * 24, 0, 0.0025, "")
        rows, ctl1, trig = [], [], []
        for s, d in bars.items():
            t = d["time"].to_numpy()
            cool = 0
            for i in np.flatnonzero(jump[s] >= thr):
                if i < 180 or i + 1 >= len(t) or t[i] < cool:
                    continue
                tt = int(t[i]) + 4 * HOUR  # 這根收盤 = 下一根開盤
                if t[i + 1] != tt or t[0] > tt - 30 * DAY or not adv[s][i] >= 10e6:
                    continue
                if len(sd[(sd["sym"] == s) & (sd["release"] > tt - 30 * DAY) & (sd["release"] <= tt)]):
                    continue
                x = trade(d, load_fund(s), tt, spec.hold_ms, -1, 0.30, 0.0025, SLIP_OUT, SLIP_STOP, 4 * HOUR, alive_after=end_ok)
                if not x:
                    continue
                cool = tt + 14 * DAY
                wk = str(tt // (7 * DAY))
                f = load_fund(s)
                rows.append({**x, "src": "real", "sym": s, "release": tt, "ann": wk, "nofund": fund_missing(f, tt)})
                trig.append((s, tt, wk))
                rng = seed(nm, s, tt)
                for off in rng.uniform(30, 90, 5):
                    t0 = int((tt - off * DAY) // (4 * HOUR) * 4 * HOUR + 4 * HOUR)
                    j = int(np.searchsorted(t, t0))
                    if j < 180 or j >= len(t) or t[j] != t0 or t[0] > t0 - 30 * DAY or not adv[s][j - 1] >= 10e6:
                        continue
                    c = trade(d, load_fund(s), t0, spec.hold_ms, -1, 0.30, 0.0025, SLIP_OUT, SLIP_STOP, 4 * HOUR, alive_after=end_ok)
                    if c:
                        rows.append({**c, "src": "random", "sym": s, "release": tt, "ann": wk, "nofund": False})
        for s, tt, wk in trig:
            rng = seed(nm, "mk", s, tt)
            cand = [k for k, d in bars.items() if k != s and d["time"].iat[0] <= tt - 30 * DAY and d["time"].iat[-1] >= tt + spec.hold_ms]
            n = 0
            for k in rng.permutation(cand):
                d = bars[k]
                j = int(np.searchsorted(d["time"].to_numpy(), tt))
                if j < 180 or not adv[k][j - 1] >= 10e6:
                    continue
                c = trade(d, load_fund(k), tt, spec.hold_ms, -1, 0.30, 0.0025, SLIP_OUT, SLIP_STOP, 4 * HOUR, alive_after=end_ok)
                if c:
                    rows.append({**c, "src": "market", "sym": k, "release": tt, "ann": wk, "nofund": False})
                    n += 1
                if n >= 10:
                    break
        res.append((nm, pd.DataFrame(rows)))
    return res


# --- 主程式 ---------------------------------------------------------------

def main(argv: list[str]) -> None:
    want = set(argv) or {"E1", "E2", "E3", "E4", "E5", "E6", "E7", "U"}
    TMP.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    meta()
    inc, rem = tag_events()
    jobs = {"E1": lambda: e1(inc), "E2": lambda: e2(rem), "E3": lambda: e3(margin_events()), "E4": lambda: e4(listing_events()),
            "E5": lambda: e5(launch_events()), "E6": e6, "E7": e7, "U": upbit}
    print("事件數：E1/E2 標籤", len(inc), len(rem), "；E3 margin", len(margin_events()), "；E4 上現貨", len(listing_events()),
          "；E5 launchpool/megadrop", len(launch_events()), flush=True)
    summ, alltr = [], []
    for k, fn in jobs.items():
        if k not in want:
            continue
        for nm, tr in fn():
            if tr is None or tr.empty:
                summ.append({"config": nm, "n": 0, "clusters": 0, "verdict": "樣本不足"})
                continue
            cl = "ann"
            extra = None
            tr = tr.copy()
            if "delist_during" in tr:
                ex = tr[(tr["src"] == "real") & ~tr["delist_during"] & ~tr["nofund"]]
                extra = (len(ex) > 0 and ex["r"].mean() > 0, "ex_delist>0")
            s = summarize(nm, tr, cl, tcrit=2.69 if nm in ("K1", "K2") else 2.64, extra_ok=extra)
            if extra and len(ex):
                s["ex_delist_mean"], s["ex_delist_n"] = float(ex["r"].mean()), len(ex)
            summ.append(s)
            tr.insert(0, "config", nm)
            alltr.append(tr)
            print(nm, {k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in s.items()}, flush=True)
    sm = pd.DataFrame(summ)
    if "E5a" in set(sm["config"]) and "E5b" in set(sm["config"]):  # E5a 還要看 E5b（扣掉大盤）也要賺
        b = sm.loc[sm["config"] == "E5b", "mean_r"].iat[0]
        i = sm.index[sm["config"] == "E5a"][0]
        if sm.at[i, "verdict"] == "通過初篩" and not b > 0:
            sm.at[i, "verdict"], sm.at[i, "failed"] = "不通過", "E5b<=0"
    sm.to_csv(OUT / "events_xsec_20261229.csv", index=False)
    if alltr:
        pd.concat(alltr, ignore_index=True).to_csv(Path("output") / "events_xsec_trades.csv", index=False) if Path("output").exists() else None
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
