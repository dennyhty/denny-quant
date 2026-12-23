"""新上架合約做空的影子紀錄（只記錄，不下單、不推播）：python new_listing_shadow.py --out site

規則和實盤「新幣做空」（denny_quant/signals/new_listing.py）相同，用真實 K 線和估計成本記，拿來對照實盤的成交：
上架後第 6 根 4H K 線收盤做空，止損 +30%（最高價碰到，跳空用開盤價）、止盈 −30%（同一根都碰到算止損），滿 42 根 4H 收盤出場。R = 30%；扣手續費、滑價每邊 0.15%、實際資金費率（抓不到時 funding=null，r 不含資金費）。
只記 START 之後的進場，不補舊單。只收加密幣（exchangeInfo 的 underlyingType = COIN），排除美股、ETF、商品。
每次都從 K 線重算未結束的單，中間漏跑幾次也不影響結果。

輸出 <out>/data/shadow/new_listing.json：{"updated", "summary", "trades"}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from denny_quant.signals.new_listing import BAR_MS as BAR, HOLD, STOP, TP, WAIT, is_new_coin

START = 1_798_070_400_000  # 2026-12-24 00:00 UTC
COST = 0.0010 + 2 * 0.0015


def new_coins(symbols: list[dict], now: int) -> dict[str, int]:
    """還在觀察期內的新加密幣永續：代號 → 上架時間。"""
    oldest = now - (WAIT + HOLD + 12) * BAR  # 多留 2 天，中間漏跑也補得到
    return {s["symbol"]: int(s["onboardDate"]) for s in symbols if is_new_coin(s, oldest, now)}


def track(symbol: str, rows: list[list], now: int) -> dict | None:
    """rows = 上架起的 4H K 線（幣安格式）。還沒滿 1 天或進場早於 START 回傳 None。"""
    bars = [(int(r[0]), *map(float, r[1:5])) for r in rows if int(r[0]) + BAR <= now]
    if len(bars) < WAIT or bars[WAIT - 1][0] + BAR < START:
        return None
    t0, entry = bars[WAIT - 1][0] + BAR, bars[WAIT - 1][4]
    e = {"id": f"{symbol}|{t0}", "symbol": symbol, "entry_time": t0, "entry": entry, "stop": entry * (1 + STOP), "tp": entry * (1 - TP)}
    held = bars[WAIT:WAIT + HOLD]
    for i, (t, o, h, low, c) in enumerate(held, 1):
        if h >= e["stop"]:
            return e | {"status": "CLOSED", "exit_time": t + BAR, "exit": max(e["stop"], o), "reason": "stop"}
        if low <= e["tp"]:
            return e | {"status": "CLOSED", "exit_time": t + BAR, "exit": e["tp"], "reason": "tp"}
        if i == HOLD:
            return e | {"status": "CLOSED", "exit_time": t + BAR, "exit": c, "reason": "time"}
    return e | {"status": "OPEN", "exit_time": held[-1][0] + BAR if held else t0, "exit": held[-1][4] if held else entry,
                "reason": None}


def result(e: dict, funding: list[dict] | None) -> dict:
    """funding = 持有期間的資金費率（正值空單收錢）；None = 抓不到。"""
    f = None if funding is None else sum(float(x["fundingRate"]) for x in funding
                                         if e["entry_time"] < int(x["fundingTime"]) <= e["exit_time"])
    return e | {"funding": f, "r": (1 - e["exit"] / e["entry"] + (f or 0.0) - COST) / STOP}


def summarize(trades: list[dict]) -> dict:
    r = [t["r"] for t in trades if t["status"] == "CLOSED"]
    return {"closed": len(r), "open": len(trades) - len(r), "win_rate": sum(x > 0 for x in r) / len(r) if r else None,
            "mean_r": sum(r) / len(r) if r else None, "missing_funding": sum(t["funding"] is None for t in trades)}


def update(previous: list[dict], api, now: int) -> list[dict]:
    book = {t["id"]: t for t in previous}
    done = {t["symbol"] for t in previous if t["status"] == "CLOSED"}
    todo = dict.fromkeys(t["symbol"] for t in previous if t["status"] == "OPEN")
    todo |= dict.fromkeys(new_coins(api._get("/fapi/v1/exchangeInfo")["symbols"], now))
    for s in todo:
        if s in done:
            continue
        try:
            e = track(s, api._get("/fapi/v1/klines", {"symbol": s, "interval": "4h", "startTime": 0, "limit": 60}), now)
        except Exception as ex:  # 單一幣抓不到：保留上一份，下次再算
            print(f"{s} K 線抓不到：{ex}", file=sys.stderr)
            continue
        if e is None:
            continue
        try:
            f = api._get("/fapi/v1/fundingRate", {"symbol": s, "startTime": e["entry_time"], "limit": 1000})
        except Exception as ex:
            print(f"{s} 資金費率抓不到：{ex}", file=sys.stderr)
            f = None
        book[e["id"]] = result(e, f)
    return sorted(book.values(), key=lambda t: t["entry_time"])


def main() -> int:
    from denny_quant.binance_public import BinancePublic
    p = argparse.ArgumentParser(description="新上架做空影子紀錄（只記錄不下單）")
    p.add_argument("--out", default="site")
    p.add_argument("--previous", help="上一次的 shadow/new_listing.json")
    a = p.parse_args()
    prev = json.loads(Path(a.previous).read_text())["trades"] if a.previous else []
    now = int(time.time() * 1000)
    trades = update(prev, BinancePublic(), now)
    out = Path(a.out) / "data" / "shadow" / "new_listing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"updated": now, "summary": summarize(trades), "trades": trades}, ensure_ascii=False,
                              allow_nan=False))
    print(f"新上架影子紀錄：{summarize(trades)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
