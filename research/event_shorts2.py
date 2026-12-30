"""第二批事件做空 5 種想法 10 組（2026-12-30，只做研究）。
規格（跑數字前登記，不可看了數字再改）：docs/prereg/prereg_event_shorts2_20261230.md

python -m research.event_shorts2 fetch   # 公告內文、各交易所第一根 K（慢，有快取）
python -m research.event_shorts2 clean   # 事件清單 → reports/signals/event_shorts2_events_*.csv（不算任何報酬）
python -m research.event_shorts2 check   # 跑之前的三項檢查
python -m research.event_shorts2 run     # 10 組、鄰近、對照、validation_gate

交易模擬、對照沿用 research/events_xsec.py；止損、成本、去重的寫法見下。
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import research.events_xsec as ex
from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import STABLE, TRADFI, keep_symbol

MIN, HOUR, DAY = ex.MIN, ex.HOUR, ex.DAY
OUT = Path("reports/signals")
TAG = "20261230"
NOT_COIN = {"BEP20", "BEP2", "ERC20", "CAP20", "TRC20"}
NOT_TRADED = STABLE | ex.STABLE_WRAP | TRADFI
Y2020 = int(pd.Timestamp("2020-01-01", tz="UTC").value // 10**6)
Y2021 = int(pd.Timestamp("2021-01-01", tz="UTC").value // 10**6)


def raw_dir() -> Path:
    return data_dir("event_shorts2")


def ms(x) -> int:
    t = pd.Timestamp(x)
    return int((t.tz_localize("UTC") if t.tzinfo is None else t).value // 10**6)


def save(path: Path, obj) -> None:
    """先寫暫存檔再改名（共用資料夾是網路磁碟）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    data = json.dumps(obj, ensure_ascii=False).encode()
    tmp.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
    os.replace(tmp, path)


def load(path: Path, default):
    if not path.exists():
        return default
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if path.suffix == ".gz" else b)


_last: dict[str, float] = {}


def get_json(url: str, params: dict | None = None, gap: float = 0.22):
    """公開 API：同一個網域兩次請求至少隔 gap 秒（<= 5 次/秒）。404 回 None。"""
    host = url.split("/")[2]
    for k in range(6):
        wait = _last.get(host, 0) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.monotonic()
        try:
            r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "research-client"})
        except requests.RequestException:
            time.sleep(2 * (k + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url} {params}: 重試失敗")


# --- 只用真的有成交的 K 棒 -------------------------------------------------

def live_only(d: pd.DataFrame | None, min_run: int = 24) -> pd.DataFrame | None:
    """拿掉連續 min_run 根以上零成交的 K：合約下架後快取裡還有一路持平的假 K，不拿掉會被當成還在交易。"""
    if d is None or d.empty:
        return d
    z = (d["volume"] <= 0).to_numpy()
    if not z.any():
        return d
    run = np.cumsum(np.r_[True, z[1:] != z[:-1]])
    size = np.bincount(run)[run]
    return d[~(z & (size >= min_run))].reset_index(drop=True)


def install_live() -> None:
    """把 events_xsec 的行情和合約起訖換成只含有成交的部分（規格：標的要「當下正在交易」）。K1 重現用原版。"""
    from functools import lru_cache
    if getattr(ex, "_live", False):
        return
    bars0, meta0 = ex.load_bars, ex.meta
    bars = lru_cache(None)(lambda s, iv="1h": live_only(bars0(s, iv)))
    m = meta0().copy()
    with ThreadPoolExecutor(12) as pool:
        for s, d in zip(m.index, pool.map(bars, m.index)):
            if len(d):
                m.loc[s, ["start", "end"]] = int(d["time"].iat[0]), int(d["time"].iat[-1])
            else:
                m = m.drop(s)
    ex.load_bars, ex.meta, ex._live = bars, lambda: m, True


# --- 公告 -----------------------------------------------------------------

def announcements() -> pd.DataFrame:
    """catalog 157、48、49、161 合併，同一則只留一次。"""
    files = [(157, raw_dir() / "cat157.csv"), (48, ex.ann_dir() / "listing_titles.csv"),
             (49, ex.ann_dir() / "news_old.csv"), (161, raw_dir() / "cat161.csv")]
    a = pd.concat([pd.read_csv(p).assign(cat=c) for c, p in files], ignore_index=True)
    return a.drop_duplicates("code")[["code", "title", "release", "cat"]].sort_values("release", ignore_index=True)


def is_upgrade_title(t: str) -> bool:
    return bool(re.match(r"Binance Will Support ", t) and re.search(r"Network Upgrade|Hard Fork", t))


def is_swap_title(t: str) -> bool:
    return bool(re.match(r"Binance Will Support the ", t)
                and re.search(r"Token Swap|Contract Swap|Mainnet Swap|Rebranding|Redenomination", t, re.IGNORECASE)
                and not re.search(r"Has Completed|Updates?\b", t))


def is_removal_title(t: str) -> bool:
    return bool(re.match(r"Notice of Removal of (Spot )?Trading Pairs", t))


def paren_tickers(s: str) -> list[str]:
    return [c for c in dict.fromkeys(re.findall(r"[(（]\s*([A-Z0-9]{1,15})\s*[)）]", s)) if c not in NOT_COIN]


def swap_old_tickers(title: str) -> list[str]:
    """換發公告標題的舊代號：「to」之前括號裡的代號；沒有括號時取 Mainnet/Token Swap 前的大寫字。"""
    head = re.split(r"\s[Tt]o\s", re.sub(r"\s+-\s+20\d\d-\d\d-\d\d$", "", title))[0]
    got = paren_tickers(head)
    if not got:
        m = re.search(r"Support the ([A-Z0-9]{2,10}) (?:Mainnet|Token|Contract|Smart)", head)
        got = [m.group(1)] if m else []
    return got


_DT = re.compile(r"(20\d\d)[-/](\d\d)[-/](\d\d)(?:\s*(?:at\s+)?(\d{1,2}):(\d\d)(?::\d\d)?\s*([AP]M)?)?\s*(?:\(\s*UTC\s*\)|UTC)?")


def _to_ms(m: re.Match) -> int:
    y, mo, d, hh, mi, ap = m.groups()
    if hh is None:
        hh, mi = 23, 59  # 只有日期：當天 23:59
    hh = int(hh)
    if ap:
        hh = hh % 12 + (12 if ap == "PM" else 0)
    return ms(f"{y}-{mo}-{d} {hh:02d}:{int(mi):02d}")


def upgrade_time(body: str, coin: str | None = None) -> int | None:
    """內文「take place … at 日期 時間 (UTC)」。多個幣各有時間時取提到該幣那一句。"""
    text = re.sub(r"\s+", " ", body.replace("\xa0", " "))
    found = []
    for m in re.finditer(r"\btak(?:e|es|ing) ?(?:a t )?place\b", text):
        t = _DT.search(text, m.end(), m.end() + 260)
        if not t:
            continue
        between = text[m.start():t.start()]
        if not re.search(r"\b(at|on|around|approximately)\b|a t\b", between) or re.search(r"suspend", between, re.IGNORECASE):
            continue
        sent_start = max(text.rfind(". ", 0, m.start()), 0)
        found.append((text[sent_start:m.start()], _to_ms(t)))
    if coin:
        own = [w for subject, w in found if f"({coin})" in subject]
        if own:
            return own[0]
        # 只在別的幣那幾句找到時間就不借用（那不是這個幣的升級時間）
        found = [(x, w) for x, w in found if not paren_tickers(x)]
    return found[0][1] if found else None


def removed_pairs(body: str) -> list[tuple[str, str]]:
    """移除公告裡的現貨交易對 (base, quote)。槓桿段落整段不取。"""
    text = re.sub(r"\s+", " ", body.replace("\xa0", " "))
    text = re.split(r"Risk [Ww]arning\s*:", text)[0]
    pairs, on = [], True
    # 依段落標記切開：遇到槓桿段落就停止收，遇到現貨段落再開始
    marks = (r"((?:Cross |Isolated )?Margin Pairs?\s*[:：]|following (?:cross |isolated )?margin (?:trading )?pairs?|(?:Binance Margin|Binance Futures) will "
             r"|Spot (?:Trading )?Pairs?\s*[:：]|following (?:spot )?trading pairs?)")
    for seg in re.split(marks, text):
        if re.fullmatch(marks, seg):
            on = not re.search("Margin|margin|Futures", seg)
            continue
        if not on:
            continue
        for sent in re.split(r"(?<=[.!?]) ", seg):
            if not re.search(r"\b(isolated|cross) margin\b|\bmargin pairs?\b", sent, re.IGNORECASE):
                pairs += re.findall(r"(?<![A-Z0-9/])([A-Z0-9]{1,15})/([A-Z]{2,5})(?![A-Z0-9/])", sent)
    return list(dict.fromkeys(pairs))


def bodies(codes: list[str]) -> dict[str, str]:
    from research.delist_data import fetch_body
    p = raw_dir() / "bodies.json.gz"
    got = load(p, {})
    todo = [c for c in codes if c not in got]
    for i, c in enumerate(todo):
        got[c] = fetch_body(c)
        if i % 50 == 49 or i == len(todo) - 1:
            save(p, got)
            print(f"  內文 {i + 1}/{len(todo)}", flush=True)
    return got


def wanted_bodies() -> list[str]:
    a = announcements()
    c = a[a["title"].map(is_upgrade_title) & (a["release"] >= Y2021)]
    e = a[a["title"].map(is_removal_title) & (a["release"] >= Y2020 - 120 * DAY)]
    return list(c["code"]) + list(e["code"])


# --- 各交易所第一根 K -----------------------------------------------------

def has_perp(base: str) -> bool:
    m = ex.meta()
    return any(f"{p}{base}USDT" in m.index for p in ("", "1000", "1000000"))


def cb_products() -> list[dict]:
    return json.loads((raw_dir() / "api.exchange.coinbase.com_products").read_text())


def cb_candles(pid: str, start: int, end: int, gran: int) -> list:
    iso = lambda t: ex.ts(t).strftime("%Y-%m-%dT%H:%M:%SZ")
    return get_json(f"https://api.exchange.coinbase.com/products/{pid}/candles",
                    {"start": iso(start), "end": iso(end), "granularity": gran}) or []


def cb_first(pid: str) -> dict:
    """往前找第一根 1 分 K：日 K（每次 300 天）→ 該日小時 K → 該小時 1 分 K。2019 起找，早於 2020 的反正不算。"""
    end = ex.data_end()
    for lo in range(ms("2019-01-01"), end, 300 * DAY):
        c = cb_candles(pid, lo, min(lo + 299 * DAY, end), DAY // 1000)
        if c:
            day = min(x[0] for x in c) * 1000
            break
    else:
        return {"t0": None}
    if day < Y2020:
        return {"t0": day, "pre2020": True}
    # Coinbase 有時在上架日 00:00 回一根沒有任何 1 分 K 的假小時 K：往後找第一個有 1 分 K 的小時
    hours = sorted(x[0] * 1000 for x in cb_candles(pid, day, day + 3 * DAY, 3600))
    for hour in hours[:12]:
        m = cb_candles(pid, hour, hour + HOUR - MIN, 60)
        if m:
            first = min(m, key=lambda x: x[0])
            return {"t0": first[0] * 1000, "px": first[4]}
    return {"t0": day, "no_1m": True}


def fetch_coinbase() -> None:
    p = raw_dir() / "coinbase_first.json"
    got = load(p, {})
    todo = [x["id"] for x in cb_products() if x["quote_currency"] in ("USD", "USDT", "USDC") and has_perp(x["base_currency"])
            and x["base_currency"] not in NOT_TRADED and x["id"] not in got]
    for i, pid in enumerate(todo):
        got[pid] = cb_first(pid)
        if i % 20 == 19 or i == len(todo) - 1:
            save(p, got)
            print(f"  coinbase {i + 1}/{len(todo)}", flush=True)


def bt_page(market: str, unit: str, to: str | None) -> list:
    q = {"market": market, "count": 200}
    if to:
        q["to"] = to
    c = get_json(f"https://api.bithumb.com/v1/candles/{unit}", q)
    if not isinstance(c, list):
        raise RuntimeError(f"bithumb {q}: {c}")
    return c


def bt_oldest(market: str, unit: str, to: str | None) -> dict | None:
    """to（韓國時間、不含）之前最舊的一根（一次最多 200 根）。"""
    c = bt_page(market, unit, to)
    return min(c, key=lambda x: x["candle_date_time_utc"]) if c else None


def bt_first(market: str) -> dict:
    """月 K → 該月日 K → 該日 60 分 K → 該小時 1 分 K，各一次請求。"""
    kst = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S")
    mon = bt_oldest(market, "months", None)
    if not mon:
        return {"first_day": None}
    day = bt_oldest(market, "days", kst(pd.Timestamp(mon["candle_date_time_kst"]) + pd.Timedelta(days=32)))
    rec = {"first_month": mon["candle_date_time_utc"], "first_day": day and day["candle_date_time_utc"]}
    if day and day["candle_date_time_utc"] >= "2020-01-01":
        hour = bt_oldest(market, "minutes/60", kst(pd.Timestamp(day["candle_date_time_kst"]) + pd.Timedelta(days=2)))
        if hour:
            one = bt_oldest(market, "minutes/1", kst(pd.Timestamp(hour["candle_date_time_kst"]) + pd.Timedelta(hours=1)))
            rec["first_1m"] = one and one["candle_date_time_utc"]
            rec["first_60m"] = hour["candle_date_time_utc"]
    return rec


def fetch_bithumb() -> None:
    p = raw_dir() / "bithumb_first.json"
    got = load(p, {})
    mk = get_json("https://api.bithumb.com/v1/market/all")
    todo = [x["market"] for x in mk if x["market"].startswith("KRW-") and has_perp(x["market"][4:])
            and x["market"][4:] not in NOT_TRADED and x["market"] not in got]
    for i, m in enumerate(todo):
        got[m] = bt_first(m)
        if i % 20 == 19 or i == len(todo) - 1:
            save(p, got)
            print(f"  bithumb {i + 1}/{len(todo)}", flush=True)


def fetch_okx() -> None:
    p = raw_dir() / "okx_first.json"
    got = load(p, {})
    ins = get_json("https://www.okx.com/api/v5/public/instruments", {"instType": "SPOT"})["data"]
    todo = [x for x in ins if x["quoteCcy"] == "USDT" and has_perp(x["baseCcy"]) and x["baseCcy"] not in NOT_TRADED
            and x["instId"] not in got]
    for i, x in enumerate(todo):
        t0 = int(x.get("contTdSwTime") or x.get("listTime") or 0)
        rec = {"t0": t0, "listTime": x.get("listTime"), "contTdSwTime": x.get("contTdSwTime")}
        if t0 >= Y2020:  # T0 之前已經有日 K = 不是第一次開盤
            r = get_json("https://www.okx.com/api/v5/market/history-candles",
                         {"instId": x["instId"], "bar": "1Dutc", "after": t0 - DAY, "limit": 5})
            rec["older"] = len(r["data"]) if r and r.get("code") == "0" else None
        got[x["instId"]] = rec
        if i % 20 == 19 or i == len(todo) - 1:
            save(p, got)
            print(f"  okx {i + 1}/{len(todo)}", flush=True)


def fetch_prices() -> None:
    """Bithumb、OKX 在 T0 那一小時的收盤價（美元），用來核對和幣安合約是不是同一個幣。"""
    p = raw_dir() / "venue_px.json"
    got = load(p, {})
    okx = load(raw_dir() / "okx_first.json", {})
    for i, f in okx.items():
        if f["t0"] >= Y2020 and not f.get("older") and f"okx:{i}" not in got:
            r = get_json("https://www.okx.com/api/v5/market/history-candles",
                         {"instId": i, "bar": "1H", "after": f["t0"] // HOUR * HOUR + HOUR, "limit": 1})
            got[f"okx:{i}"] = float(r["data"][0][4]) if r and r.get("data") else None
    save(p, got)
    for m, f in load(raw_dir() / "bithumb_first.json", {}).items():
        if f.get("first_1m") and f"bithumb:{m}" not in got:
            to = (pd.Timestamp(f["first_1m"]).floor("h") + pd.Timedelta(hours=10)).strftime("%Y-%m-%dT%H:%M:%S")  # 韓國時間 = UTC+9
            a, b = (get_json("https://api.bithumb.com/v1/candles/minutes/60", {"market": x, "to": to, "count": 1}) for x in (m, "KRW-BTC"))
            t = ms(f["first_1m"]) // HOUR * HOUR
            d = ex.load_bars("BTCUSDT")
            btc = d.loc[d["time"] == t, "close"]
            got[f"bithumb:{m}"] = float(a[0]["trade_price"] / b[0]["trade_price"] * btc.iat[0]) if a and b and len(btc) else None
    save(p, got)


def fetch(what: str = "all") -> None:
    jobs = {"bodies": lambda: bodies(wanted_bodies()), "coinbase": fetch_coinbase, "bithumb": fetch_bithumb, "okx": fetch_okx,
            "prices": fetch_prices}
    for k, fn in jobs.items():
        if what in ("all", k):
            fn()


# --- 事件清單（清理；不看事件後的價格）------------------------------------

EV_COLS = ["release", "base", "ann"]


def hack_symbol(h: dict, by_id: dict, children: dict) -> tuple[str | None, str]:
    p = by_id.get(str(h.get("defillamaId")))
    ok = lambda s: s and s != "-"
    if p and ok(p.get("symbol")):
        return p["symbol"].upper(), "defillamaId"
    parent = h.get("parentProtocolId") or (p or {}).get("parentProtocol")
    syms = {c["symbol"].upper() for c in children.get(parent, []) if ok(c.get("symbol"))}
    if len(syms) == 1:
        return syms.pop(), "parentProtocol"
    return None, "對不到代號" if not syms else "母協議有多個代號"


# 人工核對後判定代號撞名（不同專案）的駭客事件：(defillama 事件名稱, 代號) -> 原因。算報酬前就定好。
HACK_COLLISIONS: dict[tuple[str, str], str] = {
    ("TeleSwap", "TST"): "TeleSwap 的 TST 是 Teleport System Token；幣安 TST 是 BNB Chain 的迷因幣 Test",
    ("Sonic ICP", "SONIC"): "Sonic ICP 是 Internet Computer 上的 DEX；幣安 SONIC 是 Solana 的 Sonic SVM",
}


def hack_events() -> pd.DataFrame:
    hacks = json.loads((raw_dir() / "api.llama.fi_hacks").read_text())
    prot = json.loads((raw_dir() / "protocols.json").read_text())
    by_id = {str(p["id"]): p for p in prot}
    children: dict = {}
    for p in prot:
        if p.get("parentProtocol"):
            children.setdefault(p["parentProtocol"], []).append(p)
    rows = []
    for h in sorted(hacks, key=lambda x: (x["date"], x["name"])):
        sym, how = hack_symbol(h, by_id, children)
        day = h["date"] // 86400 * 86_400_000
        rows.append({"date": ex.ts(day).strftime("%Y-%m-%d"), "name": h["name"], "base": sym, "map": how, "amount": h.get("amount"),
                     "event_ms": day, "release": day + DAY + 12 * HOUR, "ann": f"{h['name']}|{ex.ts(day):%Y-%m-%d}",
                     "description": re.sub(r"\s+", " ", h.get("description") or "")[:400]})
    d = pd.DataFrame(rows)
    why = []
    for r in d.itertuples():
        if not r.base:
            why.append(r.map)
        elif r.base in NOT_TRADED:
            why.append("穩定幣／包裝幣／美股")
        elif not r.amount or r.amount < 1e5:
            why.append("金額空白或 < 10 萬")
        elif not ex.perp_syms(r.base, r.event_ms, 14 * DAY):
            why.append("當時沒有滿 14 天的永續")
        elif (r.name, r.base) in HACK_COLLISIONS:
            why.append("代號撞名：" + HACK_COLLISIONS[(r.name, r.base)])
        else:
            why.append("")
    d = d.assign(drop=why)
    d.loc[~d["drop"].str.match(r"$|代號撞名"), "description"] = ""   # 只留核對要看的敘述，檔案小
    return d


def upgrade_events(body: dict[str, str]) -> pd.DataFrame:
    a = announcements()
    a = a[a["title"].map(is_upgrade_title) & (a["release"] >= Y2021)]
    rows = []
    for r in a.itertuples():
        coins = paren_tickers(r.title)
        if not coins:
            rows.append({"ann": r.code, "release": r.release, "base": "", "upgrade": None, "title": r.title, "drop": "標題沒有括號代號"})
        for c in coins:
            up = upgrade_time(body.get(r.code, ""), c)
            drop = ("穩定幣／包裝幣／美股" if c in NOT_TRADED else "讀不到升級時間" if up is None
                    else "升級時間早於公告" if up < r.release else "晚於公告 30 天以上" if up > r.release + 30 * DAY else "")
            rows.append({"ann": r.code, "release": r.release, "base": c, "upgrade": up, "title": r.title, "drop": drop})
    d = pd.DataFrame(rows)
    dup = (d["drop"] == "") & d.duplicated(["base", "upgrade", "drop"])
    d.loc[dup, "drop"] = "同一次升級的重複公告"
    return d


def swap_events() -> pd.DataFrame:
    a = announcements()
    a = a[a["title"].map(is_swap_title)]
    rows, last = [], {}
    for r in a.itertuples():
        olds = swap_old_tickers(r.title)
        if not olds:
            rows.append({"ann": r.code, "release": r.release, "base": "", "title": r.title, "drop": "標題沒有代號"})
        for c in olds:
            drop = "穩定幣／包裝幣／美股" if c in NOT_TRADED else "不是第一則公告（180 天內）" if r.release - last.get(c, -10**15) < 180 * DAY else ""
            last.setdefault(c, r.release)
            if not drop:
                last[c] = r.release
            rows.append({"ann": r.code, "release": r.release, "base": c, "title": r.title, "drop": drop})
    return pd.DataFrame(rows)


def removal_events(body: dict[str, str]) -> pd.DataFrame:
    a = announcements()
    a = a[a["title"].map(is_removal_title) & (a["release"] >= Y2020 - 120 * DAY)]
    rows = []
    for r in a.itertuples():
        pairs = removed_pairs(body.get(r.code, ""))
        if not pairs:
            rows.append({"ann": r.code, "release": r.release, "base": "", "pairs": "", "title": r.title, "drop": "讀不到交易對"})
        for base in dict.fromkeys(b for b, _ in pairs):
            ps = " ".join(f"{b}/{q}" for b, q in pairs if b == base)
            drop = "BTC／ETH／BNB／穩定幣等" if base in NOT_TRADED | {"BTC", "ETH", "BNB"} else ""
            rows.append({"ann": r.code, "release": r.release, "base": base, "pairs": ps, "title": r.title, "drop": drop})
    return pd.DataFrame(rows)


def rename_times() -> dict[str, list[int]]:
    """幣安換發／改名公告裡提到的代號（新舊都算）→ 公告時間。"""
    a = announcements()
    a = a[a["title"].str.contains(r"Token Swap|Contract Swap|Mainnet Swap|Rebrand|Redenomination|Token Merge|Ticker", case=False)]
    out: dict[str, list[int]] = {}
    for r in a.itertuples():
        for c in set(paren_tickers(r.title)) | set(swap_old_tickers(r.title)):
            out.setdefault(c, []).append(int(r.release))
    return out


def venue_events(venue: str) -> pd.DataFrame:
    """coinbase／bithumb／okx 的 T0 清單。release = T0，ann = T0 所在週。"""
    rows = []
    if venue == "coinbase":
        first = load(raw_dir() / "coinbase_first.json", {})
        by_base: dict[str, dict] = {}
        for x in cb_products():
            if x["id"] in first:
                by_base.setdefault(x["base_currency"], {})[x["quote_currency"]] = (x["id"], x["status"], first[x["id"]])
        for base, q in sorted(by_base.items()):
            pick = next((q[k] for k in ("USD", "USDT", "USDC") if k in q and q[k][2].get("t0")), None)
            if pick is None:
                rows.append({"base": base, "market": "/".join(v[0] for v in q.values()), "release": None, "drop": "查無任何 K 線"})
                continue
            pid, status, f = pick
            earlier = [v[0] for v in q.values() if v[2].get("t0") and v[2]["t0"] < f["t0"] // DAY * DAY - 7 * DAY]
            drop = ("2020 以前" if f["t0"] < Y2020 else "沒有 1 分 K" if f.get("no_1m") else "")
            rows.append({"base": base, "market": pid, "status": status, "release": f["t0"], "px": f.get("px"),
                         "earlier_quote": " ".join(earlier), "drop": drop})
    elif venue == "bithumb":
        for m, f in sorted(load(raw_dir() / "bithumb_first.json", {}).items()):
            day, one = f.get("first_day"), f.get("first_1m")
            drop = ("查無任何 K 線" if not day else "2020 以前" if day < "2020-01-01" else
                    "1 分 K 起點和日 K 起點差超過 1 天" if not one or abs(ms(one) - ms(day)) > DAY + 9 * HOUR else "")
            rows.append({"base": m[4:], "market": m, "release": ms(one) if one else (ms(day) if day else None), "drop": drop})
    else:
        for i, f in sorted(load(raw_dir() / "okx_first.json", {}).items()):
            t0 = f["t0"]
            drop = ("2020 以前" if t0 < Y2020 else "T0 之前已有日 K（不是第一次開盤）" if f.get("older") else
                    "無法確認是否第一次開盤" if f.get("older") is None else "")
            rows.append({"base": i.split("-")[0], "market": i, "release": t0 or None, "drop": drop})
    d = pd.DataFrame(rows)
    ren = rename_times()
    for r in d.itertuples():
        if not r.drop and any(abs(t - r.release) <= 30 * DAY for t in ren.get(r.base, [])):
            d.at[r.Index, "drop"] = "30 天內有換發／改名公告"
    d["ann"] = [str(int(t) // (7 * DAY)) if pd.notna(t) else "" for t in d["release"]]
    return d


def price_ratio(base: str, t: int) -> float | None:
    """幣安合約在 T0 所在小時的開盤價（還原 1000 倍），核對是不是同一個幣。"""
    syms = ex.perp_syms(base, t, 14 * DAY)
    if not syms:
        return None
    s = syms[0]
    d = ex.load_bars(s)
    x = d.loc[d["time"] == t // HOUR * HOUR, "open"]
    mult = int(s[: s.index(base)] or 1)
    return float(x.iat[0]) / mult if len(x) else None


def check_same_coin(tables: dict) -> None:
    """該交易所的價格和幣安合約差超過 2 倍 = 同代號的別的幣，整筆刪除。"""
    venue_px = load(raw_dir() / "venue_px.json", {})
    for venue in ("coinbase", "bithumb", "okx"):
        d = tables[f"B_{venue}"]
        d["px_ratio"] = np.nan
        for r in d.itertuples():
            if r.drop:
                continue
            here = r.px if venue == "coinbase" else venue_px.get(f"{venue}:{r.market}")
            p = price_ratio(r.base, int(r.release))
            if p and here:
                ratio = float(here) / p
                d.at[r.Index, "px_ratio"] = round(ratio, 3)
                if not 0.5 <= ratio <= 2.0:
                    d.at[r.Index, "drop"] = "價格和幣安合約差超過 2 倍（疑似同代號不同幣）"


def event_files() -> dict[str, Path]:
    return {k: OUT / f"event_shorts2_events_{k}_{TAG}.csv" for k in
            ("A_hacks", "B_coinbase", "B_bithumb", "B_okx", "C_upgrade", "D_swap", "E_removal")}


def clean() -> None:
    install_live()
    OUT.mkdir(parents=True, exist_ok=True)
    body = load(raw_dir() / "bodies.json.gz", {})
    missing = [c for c in wanted_bodies() if c not in body]
    if missing:
        raise RuntimeError(f"還有 {len(missing)} 則內文沒抓")
    tables = {"A_hacks": hack_events(), "B_coinbase": venue_events("coinbase"), "B_bithumb": venue_events("bithumb"),
              "B_okx": venue_events("okx"), "C_upgrade": upgrade_events(body), "D_swap": swap_events(), "E_removal": removal_events(body)}
    check_same_coin(tables)
    for k, p in event_files().items():
        d = tables[k]
        d.to_csv(p, index=False)
        print(k, len(d), d["drop"].replace("", "保留").value_counts().to_dict(), flush=True)


def events(key: str) -> pd.DataFrame:
    d = pd.read_csv(event_files()[key], keep_default_na=False, na_values=[""])
    d = d[d["drop"].isna()].copy()
    d["release"] = d["release"].astype("int64")
    d["ann"] = d["ann"].astype(str)
    return d.sort_values(["release", "base"], ignore_index=True)


# --- 回測 -----------------------------------------------------------------

@dataclass(frozen=True)
class Cfg:
    name: str
    family: str
    src: str                 # 事件清單
    side: int = -1
    stop: float = 0.30
    hold_h: float = 7 * 24
    delay_min: int = 5       # 事件時間到進場
    slip_in: float = 0.0050
    at: str = "release"      # 事件時間欄位
    until: str = ""          # 有值：抱到這個欄位的時間平倉
    min_amount: float = 0.0
    lag_days: int = 0        # A 的額外鄰近：再晚幾天


MAIN = [
    Cfg("A1", "A", "A_hacks", delay_min=0, slip_in=0.0025, min_amount=1e6),
    Cfg("A2", "A", "A_hacks", delay_min=0, slip_in=0.0025, min_amount=1e5),
    Cfg("B1", "B", "B_coinbase", delay_min=60, slip_in=0.0025),
    Cfg("B2", "B", "B_coinbase", delay_min=24 * 60, slip_in=0.0025),
    Cfg("B3", "B", "B_bithumb", delay_min=60, slip_in=0.0025),
    Cfg("B5", "B", "B_okx", delay_min=60, slip_in=0.0025),
    Cfg("C1", "C", "C_upgrade", slip_in=0.0025, at="upgrade"),
    Cfg("C2", "C", "C_upgrade", side=1, stop=0.15, until="upgrade"),
    Cfg("D1", "D", "D_swap"),
    Cfg("E1", "E", "E_removal"),
]
FAMILY = {"A": 2, "B": 9, "C": 2, "D": 1, "E": 20}   # 預先登記的合計組數


def neighbours(c: Cfg) -> list[tuple[str, Cfg]]:
    from dataclasses import replace
    late = {"delay_min": 60, "slip_in": 0.0025}
    if c.name == "C2":
        return [("止損10%", replace(c, stop=0.10)), ("止損20%", replace(c, stop=0.20)), ("公告+60分", replace(c, **late))]
    out = [("持有3天", replace(c, hold_h=72)), ("持有14天", replace(c, hold_h=14 * 24)), ("止損20%", replace(c, stop=0.20))]
    if c.family == "A":
        out.append(("再晚一天", replace(c, lag_days=1)))
    if c.name == "B1":
        out.append(("T0+120分", replace(c, delay_min=120)))
    if c.name == "B2":
        out.append(("T0+48小時", replace(c, delay_min=48 * 60)))
    return out


def delist_between(sym_base: str, lo: int, hi: int) -> bool:
    """(lo, hi] 之間有這個幣的幣安現貨下架公告。"""
    sd = ex.spot_delists()
    syms = {f"{p}{sym_base}USDT" for p in ("", "1000", "1000000")}
    return bool((sd["sym"].isin(syms) & (sd["release"] > lo) & (sd["release"] <= hi)).any())


def path_1m_exit(sym: str, t_entry: int, t_exit: int) -> pd.DataFrame | None:
    """進場日、出場日用 1 分 K，其他 1H（C2 要在升級時間平倉）。"""
    d, _ = ex.build_path(sym, t_entry, True)
    if d is None:
        return None
    d0 = t_exit // DAY * DAY
    m = ex.day1m(sym, ex.ts(t_exit).strftime("%Y-%m-%d"))
    if d0 > t_entry // DAY * DAY and m is not None and not m.empty:
        d = pd.concat([d[(d["time"] < d0) | (d["time"] >= d0 + DAY)], m[d.columns.intersection(m.columns)]])
        d = d.sort_values("time", ignore_index=True)
    return d


def price_jump(sym: str, entry: int, exit_: int) -> bool:
    """持有期間（前後各 1 天）1H K 有缺口超過 3 小時，或開盤和前收差超過 30%：股數重新計價的假跳空。"""
    d = ex.load_bars(sym)
    x = d[(d["time"] >= entry - DAY) & (d["time"] <= exit_ + DAY)]
    if len(x) < 2:
        return False
    gap = np.diff(x["time"].to_numpy()).max() > 3 * HOUR
    jump = np.abs(x["open"].to_numpy()[1:] / x["close"].to_numpy()[:-1] - 1).max() > 0.30
    return bool(gap or jump)


def one_trade(c: Cfg, r, sym: str, t_entry: int) -> tuple[dict | None, ex.Spec]:
    hold_h = c.hold_h if not c.until else (int(r[c.until]) - t_entry) / HOUR
    spec = ex.Spec(c.name, c.side, c.stop, hold_h, c.delay_min, c.slip_in, "")
    tol = 5 * MIN if c.delay_min < 60 else HOUR
    if not c.until:
        return ex.run_trade(sym, t_entry, spec, True, tol), spec
    d = path_1m_exit(sym, t_entry, int(r[c.until]))
    if d is None:
        return None, spec
    f = ex.load_fund(sym)
    x = ex.trade(d, f, t_entry, spec.hold_ms, c.side, c.stop, c.slip_in, ex.SLIP_OUT, ex.SLIP_STOP, tol,
                 close_by=int(r[c.until]), alive_after=ex.data_end() - 3 * DAY)
    if x:
        x.update(nofund=ex.fund_missing(f, x["entry"]), has1m=True)
    return x, spec


def run_config(c: Cfg, ev: pd.DataFrame, controls: bool = True, shift: bool = False) -> pd.DataFrame:
    """ev 需要 release, base, ann（C 另有 upgrade；A 另有 event_ms, amount）。回傳 real + random + market 交易表。
    同一個幣前一筆還沒出場時跳過；事件前 30 天內有現貨下架公告的跳過。"""
    if c.min_amount:
        ev = ev[ev["amount"] >= c.min_amount]
        kept, last = [], {}
        for i, b, t in zip(ev.index, ev["base"], ev["event_ms"]):  # 同一個幣 14 天內只算第一筆
            if t - last.get(b, -10**15) >= 14 * DAY:
                kept.append(i)
                last[b] = t
        ev = ev.loc[kept]
    ev = ev.copy()
    ev["tev"] = (ev["event_ms"] if c.family == "A" else ev[c.at]).astype("int64")   # 事件時間
    ev["tin"] = (ev["release"] if c.family == "A" else ev["tev"] + c.delay_min * MIN) + c.lag_days * DAY   # 目標進場時間
    if c.until:
        ev = ev[ev[c.until] - ev["release"] >= 6 * HOUR]
    if shift:  # 安慰劑：事件時間隨機移 30～90 天
        off = shift_ms(c.name, ev)
        for col in ("tev", "tin", c.until):
            if col:
                ev[col] = ev[col] + off
    ev = ev.sort_values(["tin", "base"])
    rows, last_exit = [], {}
    n = {"清單事件": len(ev), "沒有滿 14 天的永續": 0, "30 天內有下架公告": 0, "同幣前一筆未出場": 0, "無法成交或資料未走完": 0}
    for _, r in ev.iterrows():
        base, t_ev, t_entry = r["base"], int(r["tev"]), int(r["tin"])
        syms = [s for s in ex.perp_syms(base, t_ev, 14 * DAY) if keep_symbol(s)]
        if not syms or base in NOT_TRADED:
            n["沒有滿 14 天的永續"] += 1
            continue
        sym = syms[0]
        if delist_between(base, t_ev - 30 * DAY, t_entry):
            n["30 天內有下架公告"] += 1
            continue
        if t_entry < last_exit.get(base, 0):
            n["同幣前一筆未出場"] += 1
            continue
        x, _spec = one_trade(c, r, sym, t_entry)
        if not x:
            n["無法成交或資料未走完"] += 1
            continue
        last_exit[base] = x["exit"]
        rows.append({**x, "src": "real", "sym": sym, "base": base, "release": t_ev, "ann": r["ann"],
                     "delist_during": delist_between(base, t_entry, x["exit"])})
    tr = pd.DataFrame(rows)
    tr.attrs["funnel"] = {**n, "交易": len(tr)}
    if tr.empty or not controls:
        return tr
    out = pd.concat([tr, control_rows(c, tr, ev)], ignore_index=True)
    out.attrs["funnel"] = tr.attrs["funnel"]
    return out


def shift_ms(name: str, ev: pd.DataFrame) -> np.ndarray:
    """每件事件固定的隨機位移：30～90 天，前後各半。"""
    return np.array([int(ex.seed("shift", name, a, b).uniform(30, 90) * DAY) * (1 if ex.seed("dir", name, a, b).random() < 0.5 else -1)
                     for a, b in zip(ev["ann"], ev["base"])], dtype="int64")


def control_rows(c: Cfg, tr: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """兩個對照（events_xsec 的函式），同方向、同止損、同持有時間。"""
    until = dict(zip(zip(ev["ann"], ev["base"]), ev[c.until])) if c.until else {}
    spec_of = lambda h: ex.Spec(c.name, c.side, c.stop, h, c.delay_min, c.slip_in, "")
    # 時間基準：A 的進場時間固定（隔天 12:00）；其他照 events_xsec 用事件時間
    ref = lambda r: int(r["entry"]) - 1 if c.family == "A" else int(r["release"])
    real = tr.to_dict("records")
    planned = [spec_of((until[(r["ann"], r["base"])] - r["entry"]) / HOUR if c.until else c.hold_h) for r in real]

    def same(i):
        r = real[i]
        return [{**x, "sym": r["sym"], "release": r["release"], "ann": r["ann"]}
                for x in ex.control_same_coin(r["sym"], ref(r), planned[i], f"{r['ann']}|{r['release']}")]

    with ThreadPoolExecutor(8) as pool:
        out = [x for xs in pool.map(same, range(len(real))) for x in xs]
    groups: dict = {}
    for i, r in enumerate(real):
        key = (r["ann"], ref(r) // HOUR, int(round(planned[i].hold_ms / HOUR)) if c.until else 0)
        groups.setdefault(key, []).append(i)
    for key, idx in groups.items():
        r = real[idx[0]]
        for x in ex.control_market(ref(r), {real[i]["sym"] for i in idx}, planned[idx[0]], f"{r['ann']}|{key[1]}|{key[2]}"):
            out.append({**x, "release": r["release"], "ann": r["ann"]})
    return pd.DataFrame(out)


# --- 檢查 -----------------------------------------------------------------

def k1_table(ev: pd.DataFrame, delay: int = 60) -> pd.DataFrame:
    """和 events_xsec 的 Upbit K1 完全同一條路（run_events）。"""
    spec = ex.Spec("K1", -1, 0.30, 7 * 24, delay, 0.0025, "")
    return ex.run_events(ev, spec, 14 * DAY)


def scrambled(cut: int):
    """把 cut 之後的 K 棒價格換成亂數（時間不變）。回傳還原函式。"""
    bars0, day0 = ex.load_bars, ex.day1m

    def mess(d, sym):
        if d is None or d.empty:
            return d
        d = d.copy()
        m = d["time"] > cut
        k = ex.seed("scramble", sym).uniform(0.3, 3.0, int(m.sum()))
        for col in ("open", "high", "low", "close"):
            d.loc[m, col] = d.loc[m, col] * k
        return d

    from functools import lru_cache
    ex.load_bars = lru_cache(None)(lambda s, iv="1h": mess(bars0(s, iv), s))
    ex.day1m = lambda s, day: mess(day0(s, day), s)

    def restore():
        ex.load_bars, ex.day1m = bars0, day0
    return restore


def entries(tr: pd.DataFrame, cut: int) -> list:
    if tr.empty:
        return []
    x = tr[(tr["src"] == "real") & (tr["entry"] <= cut)]
    return sorted(zip(x["sym"], x["entry"], x["ann"].astype(str)))


def lookahead(c: Cfg, ev: pd.DataFrame, cuts: list[int]) -> list[bool]:
    base = run_config(c, ev, controls=False)
    out = []
    for cut in cuts:
        restore = scrambled(cut)
        try:
            alt = run_config(c, ev, controls=False)
        finally:
            restore()
        out.append(entries(base, cut) == entries(alt, cut))
    return out


def mean_of(tr: pd.DataFrame, src: str) -> float:
    if tr.empty:
        return float("nan")
    x = tr[(tr["src"] == src) & (~tr["nofund"].astype(bool))]
    return float(x["r"].mean()) if len(x) else float("nan")


def check() -> None:
    from research.candidates_common import vegas_book
    base = vegas_book()
    ev = ex.upbit_events()
    k1 = k1_table(ev)
    real = k1[(k1["src"] == "real") & (~k1["nofund"])]
    print(f"[2] K1：{len(real)} 筆、{real['ann'].nunique()} 群、平均 {real['r'].mean():+.4f}R；隨機 {mean_of(k1, 'random'):+.4f}、同時間 {mean_of(k1, 'market'):+.4f}", flush=True)
    install_live()
    k1 = k1_table(ev)
    real = k1[(k1["src"] == "real") & (~k1["nofund"])]
    print(f"[2] K1（拿掉下架後的假 K）：{len(real)} 筆、{real['ann'].nunique()} 群、平均 {real['r'].mean():+.4f}R；隨機 {mean_of(k1, 'random'):+.4f}、同時間 {mean_of(k1, 'market'):+.4f}", flush=True)
    cuts = [ms("2022-07-01"), ms("2024-07-01"), ms("2025-10-01")]
    restore_cmp = []
    for cut in cuts:
        restore = scrambled(cut)
        try:
            restore_cmp.append(entries(k1_table(ev), cut) == entries(k1, cut))
        finally:
            restore()
    print("[1] 偷看未來 K1", restore_cmp, flush=True)
    for c in MAIN:
        print(f"[1] 偷看未來 {c.name}", lookahead(c, events(c.src), cuts), flush=True)
    sh = ev.assign(release=ev["release"] + shift_ms("K1", ev))
    sh["ann"] = (sh["release"] // (7 * DAY)).astype(str)
    s = k1_table(sh.sort_values("release", ignore_index=True))
    print(f"[3] K1 事件時間移 30～90 天：{int((s['src'] == 'real').sum())} 筆、平均 {mean_of(s, 'real'):+.4f}R；隨機 {mean_of(s, 'random'):+.4f}、同時間 {mean_of(s, 'market'):+.4f}", flush=True)
    res = gate(s, "K1_shift", 14, base)
    print("[3] K1 位移後關卡：", res["verdict"], flush=True)
    for c in MAIN:
        t = run_config(c, events(c.src), shift=True)
        r = gate(t, c.name + "_shift", FAMILY[c.family], base, None, c.side)
        print(f"[3] {c.name} 位移：{int((t['src'] == 'real').sum()) if len(t) else 0} 筆、平均 {mean_of(t, 'real'):+.4f}R；隨機 {mean_of(t, 'random'):+.4f}、同時間 {mean_of(t, 'market'):+.4f}；"
              f"家族 p {'通過' if r and r['checks']['family_p']['passed'] else '沒過'}", flush=True)


# --- 關卡與彙整 -----------------------------------------------------------

def to_gate(tr: pd.DataFrame, side: int) -> pd.DataFrame:
    utc = lambda s: pd.to_datetime(s.astype("int64"), unit="ms", utc=True)
    return pd.DataFrame({"symbol": tr["sym"].to_numpy(), "side": side, "time": utc(tr["entry"]).to_numpy(),
                         "exit_t": utc(tr["exit"]).to_numpy(), "r_net": tr["r"].to_numpy(float),
                         "r_slip2": tr["r_slip2"].to_numpy(float), "event": tr["ann"].astype(str).to_numpy()})


def gate(tr: pd.DataFrame, name: str, family: int, base: pd.DataFrame | None, nbs: list[pd.DataFrame] | None = None, side: int = -1):
    from research.validation_gate import GateConfig, evaluate
    if tr.empty:
        return None
    ok = tr[~tr["nofund"].astype(bool)]
    part = {s: ok[ok["src"] == s] for s in ("real", "random", "market")}
    if part["real"].empty:
        return None
    ctl = [to_gate(part[s], side) for s in ("random", "market") if len(part[s])]
    ctl = ctl if len(ctl) == 2 else None   # 少一個對照 = 不完整
    return evaluate(to_gate(part["real"], side), baseline=base, random_baseline=ctl,
                    cfg=GateConfig(family_trials=family, risk=0.003),
                    neighbors=[to_gate(n, side) for n in nbs] if nbs else None)


def upbit_overlap(tr: pd.DataFrame) -> pd.Series:
    t0 = ex.upbit_t0()
    by: dict[str, list] = {}
    for m, t in zip(t0["market"], t0["t0"]):
        by.setdefault(m.split("-")[1], []).append(int(t))
    return pd.Series([any(abs(t - r.release) <= 7 * DAY for t in by.get(r.base, [])) for r in tr.itertuples()], index=tr.index)


def one_summary(c: Cfg, tr: pd.DataFrame, nbs: list[tuple[str, pd.DataFrame]], base: pd.DataFrame) -> tuple[dict, str]:
    real = tr[(tr["src"] == "real") & (~tr["nofund"].astype(bool))] if len(tr) else tr
    row = {"config": c.name, "trades": len(real), "nofund": int(((tr["src"] == "real") & tr["nofund"].astype(bool)).sum()) if len(tr) else 0}
    if not len(real):
        return {**row, "result": "不完整（沒有交易）"}, ""
    nb_frames = [n[(n["src"] == "real") & (~n["nofund"].astype(bool))] for _, n in nbs if len(n)]
    res = gate(tr, c.name, FAMILY[c.family], base, nb_frames if len(nb_frames) == len(nbs) else None, c.side)
    ck = res["checks"]
    fp = ck["family_p"]
    a, b = ck["halves"]["value"]
    net = res["info"]["mean_r"]
    yrs = max((real["entry"].max() - real["entry"].min()) / (365.25 * DAY), 0.5)
    rec = real[real["entry"] >= ex.data_end() - 365 * DAY]
    nd = real[~real["delist_during"].astype(bool)]
    row.update(clusters=fp["clusters"], mean_r=net, worst_p=fp["p"], p_limit=fp["threshold"] / fp["family_trials"], half1=a, half2=b,
               ctrl_random=mean_of(tr, "random"), ctrl_market=mean_of(tr, "market"), slip2=float(real["r_slip2"].mean()),
               median_r=float(real["r"].median()), win=float((real["r"] > 0).mean()), stopped=float(real["stopped"].mean()),
               gross_r=float(real["gross_r"].mean()), fund_r=float(real["fund_r"].mean()), worst_trade_r=float(real["r"].min()),
               worst_trade_pct=float(real["r"].min() * c.stop), per_year=len(real) / yrs, recent12_n=len(rec),
               recent12_mean_r=float(rec["r"].mean()) if len(rec) else np.nan, corr_vegas=ck["baseline_corr"]["value"],
               usd500_year=net * 0.003 * 500 * len(real) / yrs, delist_during_n=len(real) - len(nd),
               ex_delist_mean=float(nd["r"].mean()) if len(nd) else np.nan,
               neighbours="；".join(f"{nm} {mean_of(n, 'real'):+.3f}({int((n['src'] == 'real').sum()) if len(n) else 0})" for nm, n in nbs))
    extra = []
    if not row["ex_delist_mean"] > 0:
        extra.append("扣掉持有期間下架後 <= 0")
    if c.family == "B":
        ov = upbit_overlap(real)
        rest = real[~ov]
        row.update(upbit_overlap_n=int(ov.sum()), ex_upbit_mean=float(rest["r"].mean()) if len(rest) else np.nan,
                   runup24=float(np.nanmean([ex.runup24(r.sym, r.release) for r in real.itertuples()])),
                   max60=float(np.nanmean([ex.price_path(r.sym, r.release).get("max60", np.nan) for r in real.itertuples()])))
        if not row["ex_upbit_mean"] > 0:
            extra.append("扣掉 Upbit 重疊後 <= 0")
    fails = [ck[k]["label"] for k in res["failed"]] + extra
    row["result"] = ("不過" if fails else "不完整" if res["incomplete"] else "過關")
    row["failed"] = "；".join(fails)
    row["skipped"] = "；".join(ck[k]["label"] for k in res["skipped"])
    from research.validation_gate import report_md
    return row, report_md(res, c.name)


def run() -> None:
    install_live()
    from research.candidates_common import vegas_book
    base = vegas_book()
    summ, gates, real_all, yearly, funnel = [], [], {}, [], []
    for c in MAIN:
        ev = events(c.src)
        tr = run_config(c, ev)
        funnel.append({"config": c.name, **tr.attrs["funnel"], "有 1 分 K": int(tr.loc[tr["src"] == "real", "has1m"].sum()) if len(tr) else 0})
        nbs = [(nm, run_config(n, ev, controls=False)) for nm, n in neighbours(c)]
        jumps = []
        if c.name == "D1" and len(tr):  # 假跳空整筆排除（連同對照與鄰近）
            bad = tr[(tr["src"] == "real")]
            bad = bad[[price_jump(r.sym, r.entry, r.exit) for r in bad.itertuples()]]
            jumps = list(zip(bad["sym"], bad["ann"]))
            print("D1 假跳空排除", [(s, ex.ts(int(t)).strftime("%Y-%m-%d")) for s, t in zip(bad["sym"], bad["entry"])], flush=True)
            tr = tr[~tr["ann"].isin(bad["ann"]) | ~tr["sym"].isin(bad["sym"])]
            nbs = [(nm, n[~(n["ann"].isin(bad["ann"]) & n["sym"].isin(bad["sym"]))]) for nm, n in nbs]
        row, md = one_summary(c, tr, nbs, base)
        if c.name == "D1":
            row["jump_excluded"] = len(jumps)
        summ.append(row)
        gates.append(md)
        if len(tr):
            real = tr[(tr["src"] == "real") & (~tr["nofund"].astype(bool))]
            real_all[c.name] = real
            y = pd.to_datetime(real["entry"], unit="ms").dt.year
            yearly += [{"config": c.name, "year": int(k), "n": len(g), "mean_r": float(g["r"].mean())} for k, g in real.groupby(y)]
        print(c.name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    over = []
    for i, a in enumerate(("B1", "B3", "B5")):
        for b in ("B1", "B3", "B5")[i + 1:]:
            x, y = real_all.get(a), real_all.get(b)
            if x is None or y is None:
                continue
            hit = sum(bool(((y["base"] == r.base) & ((y["release"] - r.release).abs() <= 7 * DAY)).any()) for r in x.itertuples())
            over.append({"a": a, "b": b, "overlap_7d": hit, "n_a": len(x), "n_b": len(y)})
    pd.DataFrame(summ).to_csv(OUT / f"event_shorts2_summary_{TAG}.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / f"event_shorts2_yearly_{TAG}.csv", index=False)
    pd.DataFrame(over).to_csv(OUT / f"event_shorts2_b_overlap_{TAG}.csv", index=False)
    pd.DataFrame(funnel).to_csv(OUT / f"event_shorts2_funnel_{TAG}.csv", index=False)
    (OUT / f"event_shorts2_gate_{TAG}.md").write_text("\n".join(gates), encoding="utf-8")
    print(pd.DataFrame(over).to_string(index=False))


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "run"
    if cmd == "fetch":
        fetch(*argv[1:2])
    else:
        {"clean": clean, "check": check, "run": run}[cmd]()


if __name__ == "__main__":
    main(sys.argv[1:])
