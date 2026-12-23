"""第三個實盤策略「新幣做空」：幣安新上架的加密幣 USDT 永續，上架滿 1 天做空。

規則和 research/new_listing_tp.py 的「跌 30%」一致（659 個幣，2020-03 ~ 2026-10）：

- 進場：上架後第 6 根 4H K 線收盤（從上架那根起算，滿 1 天）做空，市價。
- 止損：進場價 +30%。止盈：進場價 −30%，全部平倉（1R）。
- 進場後第 42 根 4H 收盤（7 天）還沒出場就市價平倉。
- 只做加密幣（exchangeInfo 的 contractType = PERPETUAL、underlyingType = COIN）：美股、ETF、商品合約不做；欄位缺了也不做。

不登記在 REGISTRY：它看的是「上架第幾根」，截斷過的 K 線（一般掃描、圖表用的）會誤判，只能從 find_signals 的專用路徑進來。

  python -m denny_quant.signals.new_listing     列出目前觀察期內的新幣和被排除的合約（只讀公開行情，不下單）
"""

from __future__ import annotations

import pandas as pd

from .strategy import SHORT, Signal

NAME = "new_listing"
INTERVAL = "4H"
BAR_MS = 4 * 3_600_000
WAIT, HOLD = 6, 42
STOP, TP = 0.30, 0.30
LOOKBACK_MS = 4 * 86_400_000  # onboardDate 可能是預定時間、和實際開始交易差一點：先抓寬一點，再用 K 線根數確認


def is_new_coin(s: dict, since: int, now: int) -> bool:
    """exchangeInfo 的一個 symbol 是不是 since 之後上架、正在交易的加密幣 USDT 永續。"""
    return (s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("underlyingType") == "COIN"
            and s.get("status") == "TRADING" and since <= int(s.get("onboardDate") or 0) <= now)


def candidates(info: dict, now: int) -> list[str]:
    return sorted(s["symbol"] for s in info.get("symbols", []) if is_new_coin(s, now - LOOKBACK_MS, now))


def signal_at(symbol: str, df: pd.DataFrame, close: pd.Timestamp) -> Signal | None:
    """df：上架起的 4H K 線（抓的根數要多於 WAIT + 1，舊幣才不會被誤認）。第 WAIT 根剛好在 close 收盤才有訊號。"""
    bar = pd.Timedelta(milliseconds=BAR_MS)
    closed = df[df["time"] + bar <= close]
    if len(closed) != WAIT or closed["time"].iloc[-1] + bar != close:
        return None
    px = float(closed["close"].iloc[-1])
    if not px > 0:
        return None
    return Signal(symbol, INTERVAL, SHORT, close, px, px * (1 + STOP), [px * (1 - TP)], NAME,
                  {"reason": "新上架滿 1 天"},
                  {"portions": [1.0], "max_bars": HOLD, "bar_ms": BAR_MS, "market": True})


def main() -> None:
    import time
    from ..trader.binance import MAINNET, BinanceFutures
    info, now = BinanceFutures(MAINNET).exchange_info(), int(time.time() * 1000)
    new = [s for s in info["symbols"] if s.get("quoteAsset") == "USDT" and int(s.get("onboardDate") or 0) >= now - 10 * 86_400_000]
    for s in sorted(new, key=lambda s: s["onboardDate"]):
        ok = "會做" if is_new_coin(s, 0, now) else "不做"
        print(f"{ok}  {s['symbol']:<16} 上架 {pd.Timestamp(s['onboardDate'], unit='ms'):%Y-%m-%d %H:%M} UTC  "
              f"{s.get('contractType')} / {s.get('underlyingType')} / {s.get('status')}")
    print(f"近 10 天上架 {len(new)} 個；「會做」的在上架滿 1 天時做空")


if __name__ == "__main__":
    main()
