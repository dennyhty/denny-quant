"""幣安公告現貨下架後做空的影子紀錄（只記錄，不下單、不推播）：python delist_shadow.py --out site

規則固定（reports/signals/prereg_delist_strict_20261223.md）：公告「Binance Will Delist …」（整個幣下架）發布 5 分鐘後的
下一根 1 分 K 開盤做空該幣的 USDT 永續；止損 +30%（1 分高價碰到，跳空用開盤價）；最多 7 天，合約結算前 1 小時平倉。
R = 30%；扣手續費 0.10%、進場滑價 0.50%、一般出場 0.25%、止損 1.00%、實際資金費率（抓不到時 funding=null）。
只記 START 之後的公告。每次都從 K 線重算未結束的單，中間漏跑幾次不影響結果；first_seen 是第一次看到公告的時間，用來估實際來不來得及。
公告提到換幣／改名的標 swap=true，仍然記錄，統計時不算。

輸出 <out>/data/shadow/delist.json：{"updated", "summary", "trades"}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

START = 1_798_070_400_000  # 2026-12-24 00:00 UTC
MIN, HOUR, HOLD = 60_000, 3_600_000, 7 * 86_400_000
DELAY, STOP = 5 * MIN, 0.30
FEE, SLIP_IN, SLIP_OUT, SLIP_STOP = 0.0010, 0.0050, 0.0025, 0.0100
CMS = "/bapi/composite/v1/public/cms/article"
TITLE, SKIP = r"Binance (?:Will Delist|Announced the First)", r"Margin Pairs|Options|UAH"


def coins(title: str) -> list[str]:
    """現貨下架公告標題裡的幣；不是這類公告回傳 []。"""
    if not re.match(TITLE, title) or re.search(SKIP, title):
        return []
    return re.findall(r"\b[A-Z0-9]{1,10}\b", title.split("Delist", 1)[1].split(" on 20")[0])


def perp(coin: str, info: dict[str, dict]) -> str | None:
    """幣 -> 正在交易的加密幣 USDT 永續（有的合約名稱帶 1000）。"""
    for s in (coin + "USDT", "1000" + coin + "USDT"):
        x = info.get(s)
        if x and x.get("contractType") == "PERPETUAL" and x.get("underlyingType") == "COIN" and x.get("status") == "TRADING":
            return s
    return None


def track(e: dict, rows: list[list], delivery: int, now: int) -> dict:
    """rows = 進場時間起的 1 分 K（幣安格式）；delivery = 合約結算時間。更新並回傳這筆。"""
    bars = [(int(r[0]), float(r[1]), float(r[2])) for r in rows if int(r[0]) + MIN <= now]
    if not bars:
        return e
    t0, entry = bars[0][0], bars[0][1]
    end, stop = min(t0 + HOLD, delivery - HOUR), entry * (1 + STOP)
    e = e | {"entry_time": t0, "entry": entry, "stop": stop, "planned_exit": end}
    if end - t0 < HOUR:
        return e | {"status": "SKIPPED", "reason": "合約太快關閉"}
    for i, (t, o, h) in enumerate(bars):
        if t >= end:
            return e | {"status": "CLOSED", "exit_time": t, "exit": o, "reason": "time"}
        if h >= stop:
            return e | {"status": "CLOSED", "exit_time": t, "exit": max(stop, o) if i else stop, "reason": "stop"}
    return e | {"status": "OPEN", "exit_time": bars[-1][0], "exit": bars[-1][1], "reason": None}


def result(e: dict, funding: list[dict] | None) -> dict:
    """funding = 持有期間的資金費率（正值空單收錢）；None = 抓不到。"""
    f = None if funding is None else sum(float(x["fundingRate"]) for x in funding
                                         if e["entry_time"] < int(x["fundingTime"]) <= e["exit_time"])
    x = e["exit"] / e["entry"]
    cost = FEE + SLIP_IN + (SLIP_STOP if e["reason"] == "stop" else SLIP_OUT) * x
    return e | {"funding": f, "r": (1 - x + (f or 0.0) - cost) / STOP}


def summarize(trades: list[dict]) -> dict:
    done = [t for t in trades if t["status"] == "CLOSED" and not t["swap"]]
    r = [t["r"] for t in done]
    return {"announcements": len({t["release"] for t in done}), "closed": len(r), "open": sum(t["status"] == "OPEN" for t in trades),
            "win_rate": sum(x > 0 for x in r) / len(r) if r else None, "mean_r": sum(r) / len(r) if r else None,
            "missing_funding": sum(t.get("funding") is None for t in done)}


def article(api, code: str) -> str:
    """公告純文字（內文是巢狀 JSON，取出 text 節點；不是的話去掉 HTML 標籤）。"""
    raw = api._get(CMS + "/detail/query", {"articleCode": code})["data"].get("body") or ""
    texts = re.findall(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    return " ".join(texts) if texts else re.sub(r"<[^>]+>", " ", raw)


def new_events(api, info: dict[str, dict], seen: set[str], now: int) -> list[dict]:
    """START 之後、還沒記過的現貨下架公告 × 有永續合約的幣。"""
    cat = api._get(CMS + "/list/query", {"type": 1, "catalogId": 161, "pageNo": 1, "pageSize": 50})["data"]["catalogs"]
    out = []
    for a in cat[0]["articles"]:
        if a["releaseDate"] < START:
            continue
        syms = [s for s in (perp(c, info) for c in coins(a["title"])) if s and f"{s}|{a['releaseDate']}" not in seen]
        if not syms:
            continue
        body = article(api, a["code"])
        # 30 天內已先公告合約下架的：新公告多半一發布就禁止開新倉，而且不是第一次公告，照規則不算
        prior = " ".join(article(api, b["code"]) for b in cat[0]["articles"] if "Futures" in b["title"]
                         and re.search("delist", b["title"], re.I) and 0 < a["releaseDate"] - b["releaseDate"] < 30 * 24 * HOUR)
        syms = [s for s in syms if not re.search(rf"\b{s}\b", prior)]
        swap = bool(re.search(r"support the .{0,80}(?:swap|rebrand|migrat|redenom)", re.sub(r"not\W+support", "", body, flags=re.I), re.I))
        out += [{"id": f"{s}|{a['releaseDate']}", "symbol": s, "release": a["releaseDate"], "title": a["title"], "code": a["code"],
                 "swap": swap, "first_seen": now, "status": "PENDING"} for s in syms]
    return out


def klines(api, symbol: str, start: int, now: int) -> list[list]:
    rows: list[list] = []
    while start < now:
        got = api._get("/fapi/v1/klines", {"symbol": symbol, "interval": "1m", "startTime": start, "limit": 1500})
        rows += got
        if len(got) < 1500 or int(got[-1][0]) > rows[0][0] + HOLD:
            break
        start = int(got[-1][0]) + MIN
    return rows


def update(previous: list[dict], api, now: int) -> list[dict]:
    info = {s["symbol"]: s for s in api._get("/fapi/v1/exchangeInfo")["symbols"]}
    book = {t["id"]: t for t in previous}
    book |= {e["id"]: e for e in new_events(api, info, set(book), now)}
    for k, e in book.items():
        if e["status"] in ("CLOSED", "SKIPPED") or now < e["release"] + DELAY + 2 * MIN:
            continue
        s = e["symbol"]
        try:
            start = -(-(e["release"] + DELAY) // MIN) * MIN
            delivery = int(info[s]["deliveryDate"]) if s in info else e["planned_exit"] + HOUR
            e = track(e, klines(api, s, start, now), delivery, now)
        except Exception as ex:  # 單一幣抓不到：保留上一份，下次再算
            print(f"{s} K 線抓不到：{ex}", file=sys.stderr)
            continue
        if e["status"] in ("OPEN", "CLOSED"):
            try:
                f = api._get("/fapi/v1/fundingRate", {"symbol": s, "startTime": e["entry_time"], "limit": 1000})
            except Exception as ex:
                print(f"{s} 資金費率抓不到：{ex}", file=sys.stderr)
                f = None
            e = result(e, f)
        book[k] = e
    return sorted(book.values(), key=lambda t: (t["release"], t["symbol"]))


def main() -> int:
    from denny_quant.binance_public import BinancePublic
    p = argparse.ArgumentParser(description="公告下架做空影子紀錄（只記錄不下單）")
    p.add_argument("--out", default="site")
    p.add_argument("--previous", help="上一次的 shadow/delist.json")
    a = p.parse_args()
    prev = json.loads(Path(a.previous).read_text())["trades"] if a.previous else []
    now = int(time.time() * 1000)
    trades = update(prev, BinancePublic(), now)
    out = Path(a.out) / "data" / "shadow" / "delist.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"updated": now, "summary": summarize(trades), "trades": trades}, ensure_ascii=False, allow_nan=False))
    print(f"下架做空影子紀錄：{summarize(trades)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
