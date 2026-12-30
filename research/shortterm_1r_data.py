"""短單高勝率研究要補抓的資料。規格：reports/signals/prereg_shortterm_1r_20261230.md。

python -m research.shortterm_1r_data side    # 前 30 名缺的 metrics／掛單深度／現貨／資金費率 → data_cache/st1r_side/
python -m research.shortterm_1r_data low     # 排名 31～100 的幣池、5 分 K、溢價、資金費率 → data_cache/crypto_st_31_100/
python -m research.shortterm_1r_data 1m      # 31～100 名有 P 訊號的日子抓 1 分 K
python -m research.shortterm_1r_data fills   # 隨機 100 個 P1 成交抓逐筆成交做比對（要先跑過 research.shortterm_1r）
python -m research.shortterm_1r_data b_side  # 第二輪樣本 B：31～100 名的持倉量／現貨／資金費率（補進 st1r_side/）
python -m research.shortterm_1r_data dec     # 第二輪樣本 C：2026-12-01～28 → crypto_st_202612/

寫到 ST1R_LOCAL（沒設就是資料快取根目錄）。已經有的檔案不重抓。下載重試後仍失敗會丟例外，404 才當作沒有資料。
"""

from __future__ import annotations

import io
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from denny_quant.binance_metrics import FIELDS
from research import crypto_st_data as cd
from research import shortterm_1r as m

VISION = "https://data.binance.vision/data"
WORKERS = 24
SIDE, LOW = "st1r_side", "crypto_st_31_100"
_local = threading.local()


def get_csv(path: str, **kw) -> pd.DataFrame | None:
    """下載 data.binance.vision 的 zip 內 csv；404 回傳 None。"""
    s = getattr(_local, "s", None) or requests.Session()
    _local.s = s
    for k in range(6):
        try:
            r = s.get(f"{VISION}/{path}", timeout=120)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            return pd.read_csv(z.open(z.namelist()[0]), **kw)
        except (requests.RequestException, zipfile.BadZipFile):
            if k == 5:
                raise
            time.sleep(2 * (k + 1))


def save(d: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.gz")
    d.to_csv(tmp, index=False)
    tmp.replace(path)


def klines(path: str) -> pd.DataFrame | None:
    d = get_csv(path, header=None, low_memory=False)
    if d is None:
        return None
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].astype(float)
    d.loc[d[0] > 1e14, 0] /= 1000  # 現貨 2025 起是微秒
    return d


def metrics_day(a):
    sym, day = a
    d = get_csv(f"futures/um/daily/metrics/{sym}/{sym}-metrics-{day}.zip")
    if d is None or "create_time" not in d:
        return None
    d = d.rename(columns=FIELDS)
    d["time"] = pd.to_datetime(d["create_time"], utc=True)
    cols = ["oi", "account_ratio", "top_position_ratio"]
    d[cols] = d[cols].apply(pd.to_numeric, errors="coerce")
    d = d.sort_values("time").set_index("time")[cols].resample("1h").last().dropna(how="all").reset_index()
    d["time"] = (d["time"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")
    return d


def depth_day(a):
    sym, day = a
    d = get_csv(f"futures/um/daily/bookDepth/{sym}/{sym}-bookDepth-{day}.zip", usecols=["timestamp", "percentage", "notional"])
    if d is None:
        return None
    d = d[d["percentage"].isin([-5, -1, 1, 5])]
    if d.empty:
        return None
    h = pd.to_datetime(d["timestamp"], utc=True).dt.floor("h")
    p = d.assign(h=h).pivot_table(index="h", columns="percentage", values="notional", aggfunc="mean").reindex(columns=[-5, -1, 1, 5])
    p.columns = ["p-5", "p-1", "p1", "p5"]
    p = p.reset_index()
    p.insert(0, "time", (p.pop("h") - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms"))
    return p


def funding_month(a):
    sym, month = a
    d = get_csv(f"futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{month}.zip")
    if d is None:
        return None
    return pd.DataFrame({"time": d["calc_time"].astype("int64"), "rate": d["last_funding_rate"].astype(float)})


def spot_name(sym: str) -> list[str]:
    out = [sym]
    out += [sym[len(p):] for p in ("1000000", "1000", "1M") if sym.startswith(p)]
    return out


def spot_month(a):
    sym, month = a
    for s in spot_name(sym):
        d = klines(f"spot/monthly/klines/{s}/1h/{s}-1h-{month}.zip")
        if d is not None:
            return pd.DataFrame({"time": d[0].astype("int64"), "q": d[7], "b": d[10]})
    return None


def run_jobs(kind: str, fn, jobs: dict[str, list], ex) -> None:
    """jobs：代號 → 時間清單。每個代號寫一個檔（沒有任何資料也寫空檔，代表查過了）。"""
    todo = {s: v for s, v in jobs.items() if not (m.ROOT / SIDE / kind / f"{s}.csv.gz").exists()}
    n = sum(map(len, todo.values()))
    print(f"{kind}：{len(todo)} 個幣、{n} 個檔", flush=True)
    done, miss = 0, 0
    for sym, items in sorted(todo.items()):
        got = list(ex.map(fn, [(sym, x) for x in items]))
        parts = [d for d in got if d is not None]
        miss += len(got) - len(parts)
        d = pd.concat(parts, ignore_index=True).drop_duplicates("time").sort_values("time") if parts else pd.DataFrame(columns=["time"])
        save(d, m.ROOT / SIDE / kind / f"{sym}.csv.gz")
        done += len(items)
        if done // 3000 != (done - len(items)) // 3000:
            print(f"  {kind} {done}/{n}", flush=True)
    print(f"{kind} 完成，404 或空檔 {miss}", flush=True)


def need_periods(pool: pd.DataFrame, before_days: int = 8) -> tuple[dict, dict]:
    """代號 → 需要的日期（幣池月份＋前 8 天暖身）、月份（幣池月份＋前一個月）。"""
    days, months = {}, {}
    for s, mo in pool[["symbol", "month"]].itertuples(index=False):
        p = pd.Period(mo, "M")
        a = p.start_time - pd.Timedelta(days=before_days)
        days.setdefault(s, set()).update(pd.date_range(a, p.end_time.floor("D")).strftime("%Y-%m-%d"))
        months.setdefault(s, set()).update(str(p + k) for k in (-1, 0) if str(p + k) <= cd.LAST)
    last = "2026-11-30"
    return {s: {x for x in v if "2021-12-01" <= x <= last} for s, v in days.items()}, months


def have_days(sym: str, kind: str) -> set:
    base = {"metrics": m.ROOT / "binance_metrics" / f"{sym}_1h.csv.gz", "depth": m.ROOT / "binance_depth" / f"{sym}_1h.csv.gz"}[kind]
    d = m.read_csv(base)
    if d is None:
        return set()
    t = pd.to_datetime(d["h"], utc=True) if "h" in d else pd.to_datetime(d["time"], unit="ms", utc=True)
    g = t.dt.floor("D").value_counts()
    return set(g[g >= 20].index.strftime("%Y-%m-%d"))


def have_months(path, col: str = "time") -> set:
    d = m.read_csv(path)
    if d is None:
        return set()
    t = pd.to_datetime(d[col], unit="ms")
    g = t.dt.to_period("M").value_counts()
    return set(g[g >= 0.9 * g.index.days_in_month * (24 if len(d) > 20000 else 2)].index.astype(str))


def fetch_funding(months: dict, ex) -> None:
    jobs = {}
    for s, v in months.items():
        have = have_months(m.ROOT / "binance_funding" / f"{s}.csv.gz")
        if v - have:
            jobs[s] = sorted(v - have)
    run_jobs("funding", funding_month, jobs, ex)


def side() -> None:
    pool = pd.read_csv(m.ROOT / "crypto_st" / "pool.csv")
    days, months = need_periods(pool)
    with ThreadPoolExecutor(WORKERS) as ex:
        fetch_funding(months, ex)
        jobs = {s: sorted(set(months[s]) - _spot_have(s)) for s in months}
        run_jobs("spot", spot_month, {s: v for s, v in jobs.items() if v}, ex)
        for kind, fn, first in (("metrics", metrics_day, "2021-12-01"), ("depth", depth_day, "2023-01-01")):
            jobs = {s: sorted(x for x in v - have_days(s, kind) if x >= first) for s, v in days.items()}
            run_jobs(kind, fn, {s: v for s, v in jobs.items() if v}, ex)


def _spot_have(sym: str) -> set:
    d = m.read_csv(m.ROOT / "binance_flow" / f"{sym}_spot_1h.csv.gz")
    if d is None:
        return set()
    # 原有檔是整段歷史：有任何一列的月份就算有（中間缺的是停牌）
    return set(pd.to_datetime(d["time"], unit="ms").dt.to_period("M").astype(str))


# ---------------------------------------------------------------- 排名 31～100

def build_low_pool() -> pd.DataFrame:
    """和 pool.csv 同一規則往下延伸；回傳 31～100 名。順便核對前 30 名和 pool.csv 一致。"""
    from denny_quant.pit_universe import _load_table, membership
    t = _load_table()
    mem = membership(n=220, table=t)
    mem = mem[(mem["month"] >= cd.FIRST) & (mem["month"] <= cd.LAST)]
    prev = (pd.PeriodIndex(mem["month"], freq="M") - 1).astype(str)
    q = t.set_index(["month", "symbol"])["quote_volume"]
    mem = mem.assign(q=q.reindex(pd.MultiIndex.from_arrays([prev, mem["symbol"]])).to_numpy())
    syms = sorted(mem["symbol"].unique())
    with ThreadPoolExecutor(8) as ex:
        bad = {s for s, b in zip(syms, ex.map(cd._stock, syms)) if b}
    print("排除的美股／商品：", sorted(bad))
    mem = mem[~mem["symbol"].isin(bad)].sort_values(["month", "q"], ascending=[True, False])
    mem["rank"] = mem.groupby("month").cumcount() + 1
    top = pd.read_csv(m.ROOT / "crypto_st" / "pool.csv")
    a = set(map(tuple, mem.loc[mem["rank"] <= 30, ["month", "symbol"]].to_numpy()))
    b = set(map(tuple, top[["month", "symbol"]].to_numpy()))
    print(f"前 30 名核對：重算有、pool.csv 沒有 {sorted(a - b)}；反過來 {sorted(b - a)}")
    low = mem[(mem["rank"] > 30) & (mem["rank"] <= 100)]
    low = low[[(mo, s) not in b for mo, s in zip(low["month"], low["symbol"])]]
    n = low.groupby("month").size()
    print(f"31～100 名：每月 {n.min()}～{n.max()} 個")
    return low[["month", "symbol", "rank"]].reset_index(drop=True)


def low() -> None:
    root = m.ROOT / LOW
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "pool.csv").exists():
        build_low_pool().to_csv(root / "pool.csv", index=False)
    pool = pd.read_csv(root / "pool.csv")
    need: dict[str, set] = {}
    for s, mo in pool[["symbol", "month"]].itertuples(index=False):
        p = pd.Period(mo, "M")
        need.setdefault(s, set()).update(str(p + k) for k in (-1, 0, 1) if str(p + k) <= cd.LAST)
    cd.ROOT = root  # 重用 crypto_st_data.fetch（同樣的格式），只換存放目錄
    print(f"{len(need)} 個幣、{sum(map(len, need.values()))} 個幣月", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        for k, (s, ms_) in enumerate(sorted(need.items())):
            r = cd.fetch(s, sorted(ms_), ex)
            if k % 50 == 0 or r == "missing":
                print(k, s, r, flush=True)
        _, months = need_periods(pool)
        fetch_funding(months, ex)


# ---------------------------------------------------------------- P 組的 1 分 K 與逐筆

def one_minute() -> None:
    members = m.read_pool(LOW)
    thr = min(m.PARAM["P1"])
    total = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        for k, sym in enumerate(sorted(members)):
            out = m.ROOT / LOW / "1m" / f"{sym}.npz"
            if out.exists() or not m.npz_path(sym, LOW).exists():
                continue
            days = set()
            for b in m.load(sym, LOW):
                c = m.limit_to_period(m.p_signals(b, thr), b, "P1", sym, members)
                if len(c):
                    days |= set((b.t[c["i"].to_numpy()] // m.DAY_MS).tolist())
            days = sorted(pd.to_datetime(np.array(sorted(days), int), unit="D").strftime("%Y-%m-%d"))
            total += len(days)
            got = [d for d in ex.map(lambda x: klines(f"futures/um/daily/klines/{sym}/1m/{sym}-1m-{x}.zip"), days) if d is not None]
            d = pd.concat(got).drop_duplicates(0).sort_values(0) if got else pd.DataFrame(columns=range(12), dtype=float)
            if len(d):
                d = d[d[5] > 0]
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f"{sym}.tmp.npz")
            np.savez_compressed(tmp, t=d[0].to_numpy(np.int64), o=d[1].to_numpy(float), h=d[2].to_numpy(float), l=d[3].to_numpy(float))
            tmp.rename(out)
            if k % 25 == 0:
                print(k, sym, len(days), "累計", total, flush=True)
    print("1m 完成", total, flush=True)


def _fill(a):
    sym, t_in = a
    day = pd.Timestamp(t_in, unit="ms").strftime("%Y-%m-%d")
    d = get_csv(f"futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{day}.zip", header=None, low_memory=False)
    if d is None:
        return np.nan, np.nan
    d = d[pd.to_numeric(d[5], errors="coerce").notna()]
    t = d[5].astype("int64").to_numpy()
    buyer_maker = d[6].astype(str).str.lower().to_numpy() == "true"
    k = np.flatnonzero((t >= t_in + 2000) & ~buyer_maker)  # 訊號後 2 秒起第一筆主動買
    return (float(d[1].iloc[k[0]]), (t[k[0]] - t_in) / 1000) if len(k) else (np.nan, np.nan)


def fills() -> None:
    tr = pd.read_csv(m.TRADES / "P1.csv.gz")
    s = tr.iloc[np.sort(np.random.default_rng(20261230).choice(len(tr), min(100, len(tr)), replace=False))].reset_index(drop=True)
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(_fill, zip(s["symbol"], s["t_in"])))
    assumed = []
    for sym, t in zip(s["symbol"], s["t_in"]):
        z = m.load_1m(sym)
        assumed.append(float(z["o"][np.searchsorted(z["t"], t + 60_000)]))
    d = s[["symbol", "time"]].assign(assumed=assumed, first_buy=[g[0] for g in got], seconds_after=[g[1] for g in got])
    d["diff_bp"] = (d["first_buy"] / d["assumed"] - 1) * 1e4  # 正 = 實際買得比回測假設貴（回測滑價另加 10bp）
    d.to_csv(m.OUT / f"st1r_pfill_{m.STAMP}.csv", index=False, float_format="%.8g")
    x = d["diff_bp"].dropna()
    print(f"{len(x)}/{len(d)} 筆有逐筆；實際－假設（bp）平均 {x.mean():.2f}、中位 {x.median():.2f}、10%/90% {x.quantile(.1):.1f}/{x.quantile(.9):.1f}；"
          f"超過 10bp 滑價的比例 {(x > 10).mean():.0%}")


# ---------------------------------------------------------------- 第二輪（M3）：31～100 名的持倉量／現貨／資金費率（樣本 B）

def _side_frame(sym: str, kind: str) -> pd.DataFrame | None:
    return m.read_csv(m.ROOT / SIDE / kind / f"{sym}.csv.gz")


def _periods_in(d: pd.DataFrame | None, freq: str) -> set:
    if d is None:
        return set()
    t = pd.to_datetime(d["time"], unit="ms")
    if freq == "D":
        g = t.dt.floor("D").value_counts()
        return set(g[g >= 20].index.strftime("%Y-%m-%d"))
    return set(t.dt.to_period("M").astype(str))


def merge_jobs(kind: str, fn, jobs: dict[str, list], ex) -> None:
    """和 run_jobs 同一種檔案格式，但已有的檔案是「補進缺的列」（原有的列一律保留）。"""
    n = sum(map(len, jobs.values()))
    print(f"{kind}：{len(jobs)} 個幣、{n} 個檔", flush=True)
    done, miss, t0 = 0, 0, time.time()
    for sym, items in sorted(jobs.items()):
        got = list(ex.map(fn, [(sym, x) for x in items]))
        new = [d for d in got if d is not None]
        miss += len(got) - len(new)
        path = m.ROOT / SIDE / kind / f"{sym}.csv.gz"
        parts = [d for d in (_side_frame(sym, kind),) if d is not None] + new
        if new or not path.exists():
            d = pd.concat(parts, ignore_index=True).drop_duplicates("time", keep="first").sort_values("time") if parts else pd.DataFrame(columns=["time"])
            save(d, path)
        done += len(items)
        if done // 5000 != (done - len(items)) // 5000:
            print(f"  {kind} {done}/{n}，{(time.time() - t0) / 60:.1f} 分", flush=True)
    print(f"{kind} 完成，404 {miss}，{(time.time() - t0) / 60:.1f} 分", flush=True)


def b_side() -> None:
    """樣本 B：幣池月份＋前 8 天的持倉量、幣池月與前一月的現貨、前後各一月的資金費率。不抓掛單深度。"""
    pool = pd.read_csv(m.ROOT / LOW / "pool.csv")
    days, months = need_periods(pool)
    with ThreadPoolExecutor(WORKERS) as ex:
        jobs = {}
        for s, v in months.items():
            after = {str(pd.Period(x, "M") + 1) for x in v}
            need = {x for x in v | after if x <= cd.LAST}
            need -= have_months(m.ROOT / "binance_funding" / f"{s}.csv.gz") | _periods_in(_side_frame(s, "funding"), "M")
            if need:
                jobs[s] = sorted(need)
        merge_jobs("funding", funding_month, jobs, ex)
        jobs = {s: sorted(set(v) - _spot_have(s) - _periods_in(_side_frame(s, "spot"), "M")) for s, v in months.items()}
        merge_jobs("spot", spot_month, {s: v for s, v in jobs.items() if v}, ex)
        jobs = {s: sorted(x for x in v - have_days(s, "metrics") - _periods_in(_side_frame(s, "metrics"), "D") if x >= "2022-12-01")
                for s, v in days.items()}  # 測試期 2023 起；B 不拿來訓練
        merge_jobs("metrics", metrics_day, {s: v for s, v in jobs.items() if v}, ex)


# ---------------------------------------------------------------- 第二輪（M3）：2026-12（樣本 C），另外存，不動舊快取

DEC = "crypto_st_202612"
DEC_DAYS = [f"2026-12-{d:02d}" for d in range(1, 29)]


def dec_pool() -> pd.DataFrame:
    """和 pool.csv 同一規則（11 月成交額、排除美股／商品、前 30）。"""
    from denny_quant.pit_universe import _load_table, membership
    t = _load_table()
    mem = membership(n=60, table=t)
    mem = mem[mem["month"] == "2026-12"]
    q = t[t["month"] == "2026-11"].set_index("symbol")["quote_volume"]
    mem = mem.assign(q=mem["symbol"].map(q))
    with ThreadPoolExecutor(8) as ex:
        bad = {s for s, b in zip(mem["symbol"], ex.map(cd._stock, mem["symbol"])) if b}
    print("排除的美股／商品：", sorted(bad))
    mem = mem[~mem["symbol"].isin(bad)].sort_values("q", ascending=False).head(30)
    assert len(mem) == 30
    return mem.assign(rank=range(1, 31))[["month", "symbol", "rank"]].reset_index(drop=True)


def _dec_bars(sym: str, ex) -> str:
    """舊快取（到 11 月底）＋缺的 10、11 月月檔＋12 月日檔 → DEC/{sym}.npz（同樣格式）。"""
    out = m.ROOT / DEC / f"{sym}.npz"
    if out.exists():
        return "cached"
    keys = "tohlcqbp"
    old = None
    p = m.npz_path(sym, "crypto_st")
    if p.exists():
        z = np.load(p)
        old = pd.DataFrame({k: z[k] for k in keys})
    have = set() if old is None else set(m.month_of(old["t"].to_numpy()))
    months = [x for x in ("2026-10", "2026-11") if x not in have]

    def get(kind):
        a = list(ex.map(lambda mo: klines(f"futures/um/monthly/{kind}/{sym}/5m/{sym}-5m-{mo}.zip"), months))
        b = list(ex.map(lambda d: klines(f"futures/um/daily/{kind}/{sym}/5m/{sym}-5m-{d}.zip"), DEC_DAYS))
        parts = [x for x in a + b if x is not None]
        return (pd.concat(parts).drop_duplicates(0).sort_values(0) if parts else None), sum(x is None for x in b)

    k, miss = get("klines")
    pr, miss_p = get("premiumIndexKlines")
    k = k[k[5] > 0]
    new = pd.DataFrame({"t": k[0].to_numpy(np.int64)} | {n: k[c].to_numpy(np.float64) for n, c in zip("ohlcqb", (1, 2, 3, 4, 7, 10))})
    new["p"] = pr.set_index(0)[4].reindex(new["t"]).to_numpy() if pr is not None else np.nan
    d = new if old is None else pd.concat([old, new]).drop_duplicates("t", keep="first").sort_values("t")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{sym}.tmp.npz")
    np.savez_compressed(tmp, t=d["t"].to_numpy(np.int64), o=d["o"], h=d["h"], l=d["l"], c=d["c"],
                        q=d["q"].astype(np.float32), b=d["b"].astype(np.float32), p=d["p"].astype(np.float32))
    tmp.rename(out)
    return f"{len(d)} 根，12 月缺日檔 {miss}、溢價缺 {miss_p}"


def _spot_day(a):
    sym, day = a
    for s in spot_name(sym):
        d = klines(f"spot/daily/klines/{s}/1h/{s}-1h-{day}.zip")
        if d is not None:
            return pd.DataFrame({"time": d[0].astype("int64"), "q": d[7], "b": d[10]})
    return None


def derive_funding(t: np.ndarray, p: np.ndarray, start: int, end: int, hours: int) -> pd.DataFrame:
    """用 5 分溢價指數推算資金費率：F = [P + clamp(0.01% − P, ±0.05%)] × (N/8)，P = 結算區間（N 小時）內時間加權
    （越後面越重）平均。這是推算值，不是交易所公布的數字（沒有各幣的上下限與特殊利率）。"""
    step = hours * m.HOUR_MS
    rows = []
    for s in range(start - start % step + step, end + 1, step):
        a, z = np.searchsorted(t, s - step), np.searchsorted(t, s)
        x = p[a:z]
        ok = np.isfinite(x)
        if ok.sum() < hours * 6:
            continue
        w = np.arange(1, len(x) + 1)[ok]
        avg = float(np.average(x[ok], weights=w))
        rows.append((s, (avg + float(np.clip(1e-4 - avg, -5e-4, 5e-4))) * hours / 8))
    return pd.DataFrame(rows, columns=["time", "rate"])


def dec() -> None:
    root = m.ROOT / DEC
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "pool.csv").exists():
        dec_pool().to_csv(root / "pool.csv", index=False)
    pool = pd.read_csv(root / "pool.csv")
    warm = list(pd.date_range("2026-11-23", "2026-11-30").strftime("%Y-%m-%d"))
    check = []
    with ThreadPoolExecutor(WORKERS) as ex:
        for s in pool["symbol"]:
            print(s, _dec_bars(s, ex), flush=True)
            for kind, fn in (("metrics", metrics_day), ("depth", depth_day)):
                if (root / kind / f"{s}.csv.gz").exists():
                    continue
                have = have_days(s, kind) | _periods_in(_side_frame(s, kind), "D")
                got = [d for d in ex.map(fn, [(s, x) for x in [y for y in warm if y not in have] + DEC_DAYS]) if d is not None]
                save(pd.concat(got).drop_duplicates("time").sort_values("time") if got else pd.DataFrame(columns=["time"]), root / kind / f"{s}.csv.gz")
            if not (root / "spot" / f"{s}.csv.gz").exists():
                got = []
                if "2026-11" not in _spot_have(s) | _periods_in(_side_frame(s, "spot"), "M"):
                    got.append(spot_month((s, "2026-11")))
                got = [d for d in got + list(ex.map(_spot_day, [(s, x) for x in DEC_DAYS])) if d is not None]
                save(pd.concat(got).drop_duplicates("time").sort_values("time") if got else pd.DataFrame(columns=["time"]), root / "spot" / f"{s}.csv.gz")
            # 資金費率：11 月用實際月檔；12 月沒有公開檔案，用溢價指數推算（用 11 月核對推算誤差）
            nov = [d for d in (m.read_csv(m.ROOT / x / f"{s}.csv.gz") for x in ("binance_funding", f"{SIDE}/funding")) if d is not None]
            nov = pd.concat(nov) if nov else pd.DataFrame(columns=["time", "rate"])
            nov = nov[(nov["time"] >= m.ms("2026-11-01")) & (nov["time"] < m.ms("2026-12-01"))]
            if not len(nov):
                got = funding_month((s, "2026-11"))
                nov = got if got is not None else nov
            nov = nov.assign(time=nov["time"].astype("int64") // 60_000 * 60_000).drop_duplicates("time").sort_values("time")
            gap = nov["time"].diff().dropna()
            hours = int(round(gap.iloc[-20:].median() / m.HOUR_MS)) if len(gap) else 8
            real = funding_month((s, "2026-12"))
            z = np.load(root / f"{s}.npz")
            t, p = z["t"], z["p"].astype(float)
            d_dec = real if real is not None else derive_funding(t, p, m.ms("2026-12-01") - 1, m.ms("2026-12-29"), hours)
            test = derive_funding(t, p, m.ms("2026-11-01"), m.ms("2026-12-01") - m.HOUR_MS, hours).merge(nov, on="time", suffixes=("_est", ""))
            check.append(test.assign(symbol=s, hours=hours, dec_source="實際" if real is not None else "推算", dec_n=len(d_dec)))
            save(pd.concat([nov[["time", "rate"]], d_dec]).drop_duplicates("time").sort_values("time"), root / "funding" / f"{s}.csv.gz")
    c = pd.concat(check)
    c.to_csv(m.OUT / f"st1rm3_funding_check_{m.STAMP}.csv", index=False, float_format="%.8g")
    err = (c["rate_est"] - c["rate"]) * 1e4
    print(f"資金費率推算核對（11 月 {len(c)} 次結算）：平均絕對誤差 {err.abs().mean():.3f}bp、平均誤差 {err.mean():+.3f}bp、"
          f"相關 {c['rate_est'].corr(c['rate']):.3f}；12 月來源 {c.groupby('symbol')['dec_source'].first().value_counts().to_dict()}")


if __name__ == "__main__":
    {"side": side, "low": low, "1m": one_minute, "fills": fills, "b_side": b_side, "dec": dec}[sys.argv[1]]()
