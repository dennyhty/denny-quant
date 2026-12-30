"""X／L／M 組的資料準備（reports/signals/prereg_papers_20261230.md，只做研究）。

共用快取是網路磁碟，所以先把用得到的檔案平行複製到 /tmp/papers/cache，之後都讀本機。
只在共用快取新增兩個子資料夾：cmc_supply（CMC 週快照的流通量）、binance_daily_flow（日線成交額、筆數、主動買額）。

    python -m research.papers_xsec_data      # 下載／複製後把原始資料存成 /tmp/papers/inputs.pkl
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

SHARED = Path("/mnt/project-files/data_cache")
WORK = Path("/tmp/papers")
LOCAL = WORK / "cache"
INPUTS = WORK / "inputs.pkl"
END = pd.Timestamp("2026-11-30", tz="UTC")           # 資料與進場的最後一天
SUPPLY_FIRST = "2019-06-02"                           # 週日；X1 的 180 天鄰近需要往前半年多
CMC_URL = "https://api.coinmarketcap.com/data-api/v3/cryptocurrency/listings/historical"


@dataclass
class Inputs:
    """原始資料（還沒做任何跨時間計算）。"""

    data: dict        # symbol -> 日線 DataFrame（time, open, high, low, close, volume, qv, n）
    funding: dict     # symbol -> DataFrame(time, rate)
    flow: dict        # symbol -> 日線 DataFrame(time, quote_volume, trades, taker_buy_quote)
    hourly: dict      # symbol -> Series(1h 收盤，index = 開盤時間)
    metrics: dict     # symbol -> DataFrame(index = 小時開盤時間；top_position_ratio, account_ratio)
    supply: pd.DataFrame   # date（週日）, symbol, slug, rank, supply
    ranks: pd.DataFrame    # month, symbol, rank
    pool: set              # {(symbol, 'YYYY-MM')}


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _copy(rel: str) -> bool:
    src, dst = SHARED / rel, LOCAL / rel
    if dst.exists():
        return True
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return True


def _copy_many(rels: list[str]) -> list[str]:
    """回傳共用快取裡沒有的檔案。"""
    with ThreadPoolExecutor(24) as ex:
        ok = list(ex.map(_copy, rels))
    return [r for r, good in zip(rels, ok) if not good]


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.gz")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------- CMC 流通量週快照

def fetch_supply() -> list[str]:
    """每個週日一個快照 → cmc_supply/{日期}.csv.gz。回傳抓不到的日期。"""
    out = SHARED / "cmc_supply"
    out.mkdir(parents=True, exist_ok=True)
    session, failed = requests.Session(), []
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(SUPPLY_FIRST, END.tz_localize(None), freq="W-SUN")]
    for d in days:
        path = out / f"{d}.csv.gz"
        if path.exists():
            continue
        for k in range(5):
            try:
                resp = session.get(CMC_URL, params={"date": d, "start": 1, "limit": 1000, "convertId": 2781}, timeout=60)
                resp.raise_for_status()
                data = resp.json()["data"]
                if not data:
                    raise ValueError("empty")
                _atomic_csv(pd.DataFrame([{"rank": c["cmcRank"], "symbol": c["symbol"], "slug": c["slug"],
                                           "supply": c.get("circulatingSupply")} for c in data]), path)
                break
            except Exception as e:  # noqa: BLE001
                _log(f"cmc {d}: {type(e).__name__} {e}")
                time.sleep(3 * (k + 1))
        else:
            failed.append(d)
        time.sleep(0.5)
    return failed


def load_supply() -> pd.DataFrame:
    rels = [f"cmc_supply/{p.name}" for p in sorted((SHARED / "cmc_supply").glob("*.csv.gz"))]
    _copy_many(rels)
    parts = []
    for p in sorted((LOCAL / "cmc_supply").glob("*.csv.gz")):
        d = pd.read_csv(p, keep_default_na=False, na_values=[""])
        d["date"] = pd.Timestamp(p.name[:10], tz="UTC")
        parts.append(d)
    s = pd.concat(parts, ignore_index=True)
    # 同代號多個幣取名次最前的
    return s.sort_values(["date", "rank"]).drop_duplicates(["date", "symbol"]).reset_index(drop=True)


# ---------------------------------------------------------------- 日線主動買賣

def fetch_flow(symbols: list[str]) -> list[str]:
    """1d 月檔（含成交額、筆數、主動買額）→ binance_daily_flow/{代號}.csv.gz。回傳抓不到的代號。"""
    from denny_quant.binance_history import _months, _read_zip

    out = SHARED / "binance_daily_flow"
    out.mkdir(parents=True, exist_ok=True)
    have = {p.name[:-7] for p in out.glob("*.csv.gz")}
    todo = [s for s in symbols if s not in have]
    if not todo:
        return []
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16))
    failed = []
    with ThreadPoolExecutor(16) as ex:
        for i, sym in enumerate(todo):
            try:
                keys = _months(sym, "1d", session)
                parts = list(ex.map(lambda k: _read_zip(k, session, True), keys))
                if not parts:
                    failed.append(sym)
                    continue
                df = pd.concat(parts)[["time", "quote_volume", "trades", "taker_buy_quote"]]
                _atomic_csv(df.drop_duplicates("time", keep="last").sort_values("time"), out / f"{sym}.csv.gz")
            except Exception as e:  # noqa: BLE001
                _log(f"flow {sym}: {type(e).__name__} {e}")
                failed.append(sym)
            if i % 50 == 0:
                _log(f"flow {i}/{len(todo)}")
    return failed


# ---------------------------------------------------------------- 組裝

def _ms_index(df: pd.DataFrame) -> pd.DataFrame:
    t = df["time"]
    if not pd.api.types.is_datetime64_any_dtype(t):
        unit = "ms"
        t = pd.to_datetime(t.astype("int64"), unit=unit, utc=True)
    df = df.assign(time=t)
    return df[df["time"] < END + pd.Timedelta(days=1)]


def build_inputs() -> Inputs:
    os.environ["GRID_DATA_CACHE"] = str(LOCAL)      # 之後 import 的模組都讀本機副本，下載也只寫本機
    LOCAL.mkdir(parents=True, exist_ok=True)
    _copy_many([f"cmc_hist/{p.name}" for p in (SHARED / "cmc_hist").glob("*.json")])

    from denny_quant.costs import fetch_funding
    from denny_quant.pit_universe import fetch_symbol
    from research.candidates_common import to_daily
    from research.onchain_strategies import build_pool
    from research.universe_buckets import cmc_ranks
    from research.vegas_divergence import symbols

    syms = sorted(set(symbols()) | {"BTCUSDT"})
    _log(f"曾進 CMC 前 100 的合約 {len(syms)}")
    miss4h = _copy_many([f"binance_sym/{s}_4h.csv.gz" for s in syms])
    _copy_many([f"binance_funding/{s}.csv.gz" for s in syms])
    _log(f"4h 不在共用快取 {len(miss4h)}（另外下載到本機）")

    def daily(s):
        d = to_daily(fetch_symbol(s, "4h"))
        return s, _ms_index(d)

    with ThreadPoolExecutor(4) as ex:
        data = {s: d for s, d in ex.map(daily, syms) if len(d) > 30}
    mem = build_pool(data)
    mem = mem[mem["month"] <= END.strftime("%Y-%m")]
    pool = set(zip(mem["symbol"], mem["month"]))
    psyms = sorted(set(mem["symbol"]) | {"BTCUSDT"})
    data = {s: data[s] for s in psyms}
    _log(f"曾在幣池的合約 {len(psyms)}")

    miss1h = _copy_many([f"binance_sym/{s}_1h.csv.gz" for s in psyms])
    _copy_many([f"binance_metrics/{s}_1h.csv.gz" for s in psyms])
    _log(f"1h 不在共用快取 {len(miss1h)}（另外下載到本機）")
    funding, hourly, metrics = {}, {}, {}
    for s in psyms:
        funding[s] = fetch_funding(s)
        h = fetch_symbol(s, "1h")
        if len(h):
            h = _ms_index(h)
            hourly[s] = pd.Series(h["close"].to_numpy(float), index=pd.DatetimeIndex(h["time"]))
        p = LOCAL / "binance_metrics" / f"{s}_1h.csv.gz"
        if p.exists():
            m = pd.read_csv(p)
            if len(m):
                m = _ms_index(m)
                metrics[s] = m.set_index("time")[["top_position_ratio", "account_ratio"]].astype(float)

    flow_failed = fetch_flow(psyms)
    _copy_many([f"binance_daily_flow/{s}.csv.gz" for s in psyms])
    flow = {}
    for s in psyms:
        p = LOCAL / "binance_daily_flow" / f"{s}.csv.gz"
        if p.exists():
            flow[s] = _ms_index(pd.read_csv(p))

    supply_failed = fetch_supply()
    supply = load_supply()

    def gap(s):    # 這些序列的最後時間比日線早幾天
        last = data[s]["time"].iloc[-1]
        out = {}
        for name, t in (("funding", funding[s]["time"].max() if len(funding[s]) else None),
                        ("hourly", hourly[s].index.max() if s in hourly else None),
                        ("flow", flow[s]["time"].max() if s in flow else None),
                        ("metrics", metrics[s].index.max() if s in metrics else None)):
            out[name] = 9999 if t is None else (last - t.floor("D")).days
        return out

    g = pd.DataFrame({s: gap(s) for s in psyms}).T
    cov = {"pool_symbols": len(psyms), "pool_rows": len(mem), "pool_months": [mem["month"].min(), mem["month"].max()],
           "missing": {k: g.index[g[k] == 9999].tolist() for k in g}, "stale_gt3d": {k: g.index[(g[k] > 3) & (g[k] < 9999)].tolist() for k in g},
           "flow_failed": flow_failed, "supply_failed": supply_failed, "supply_weeks": int(supply["date"].nunique())}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "coverage.json").write_text(json.dumps(cov, ensure_ascii=False, indent=1))
    _log(json.dumps(cov, ensure_ascii=False))
    return Inputs(data, funding, flow, hourly, metrics, supply, cmc_ranks(), pool)


def load_inputs(refresh: bool = False) -> Inputs:
    if INPUTS.exists() and not refresh:
        with INPUTS.open("rb") as f:
            return pickle.load(f)
    inp = build_inputs()
    with INPUTS.open("wb") as f:
        pickle.dump(inp, f)
    return inp


if __name__ == "__main__":
    # 用模組本身的 Inputs 類別存檔，之後 load 得回來
    from research import papers_xsec_data as me

    me.load_inputs(refresh=True)
