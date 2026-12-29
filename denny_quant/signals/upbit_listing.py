"""第五個實盤策略「Upbit 開盤做空」：幣在韓國 Upbit 開韓元（KRW）市場後 60 分鐘，做空它的幣安 USDT 永續。

規則 = 事先登記的 K1（prereg_upbit_listing_20261229.md，報告 reports/signals/report_events_xsec_20261229.md，120 筆／85 週）：

- 事件時間 T0 = 該幣 `KRW-X` 市場第一根 1 分 K 的時間。實盤輪詢 Upbit `/v1/market/all`，出現沒看過的 KRW 市場就去查它的第一根 1 分 K。
- T0 + 60 分鐘市價做空，止損 +30%（1R），沒有止盈，最多抱 7 天；合約會被結算的話，結算前 1 小時平倉。1 倍。
- 條件：幣安已有該幣的加密幣 USDT 永續且上架滿 14 天（避開新幣做空的單）、不是穩定幣或包裝幣、T0 前 30 天內沒有幣安現貨下架公告、
  離最晚平倉時間至少 2 小時。每個幣只做一次。

這策略照舊門檻不過（t 2.62，門檻 2.69，14 組裡最好的一組）；Denny 2026-12-29 把過關門檻改成新規則（放錯機率上限 2.5%）；照新規則 K1 勉強過關（照舊規則 t 2.62 < 2.69 不過），所以不算例外。

實盤另外的保護（只會少做，不會多做）：Upbit 讀不到或回應格式不對就不開倉（推播警報）；T0 查不準（K 線太多頁）、T0 離現在太久、
第一次啟動前就已經存在的市場一律不做；幣安下架公告清單讀不到時不開倉（等到過了追單期限就放棄）。

不登記在 REGISTRY：它看的是 Upbit 的市場清單不是 K 線，由 trader/bot.py 的 poll_upbit 直接呼叫。

  python -m denny_quant.signals.upbit_listing     檢查 Upbit 讀得到、列出最近開的 KRW 市場（只讀公開資料，不下單）
"""

from __future__ import annotations

import re
import time

import pandas as pd
import requests

from .strategy import SHORT, Signal

NAME = "upbit_listing"
INTERVAL = "4H"  # 只是紀錄和網站顯示用的欄位（這個策略不看 K 線）
MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000
DELAY, HOLD, STOP = 60 * MIN, 7 * DAY, 0.30
LATE = 30 * MIN        # T0 + 60 分鐘過後超過這麼久才處理到就不追（規格容許最多晚 60 分鐘，這裡更保守）
MIN_AGE = 14 * DAY     # 幣安合約上架至少這麼久
PRIOR = 30 * DAY       # T0 前這麼久內有現貨下架公告的幣不做
MIN_LEFT = 2 * HOUR    # 離最晚平倉時間至少這麼久
GIVE_UP = DAY          # 市場出現後超過這麼久還沒有任何 K 線：放棄
BASE = "https://api.upbit.com"
MIN_MARKETS = 100      # 韓元市場目前約 300 個；少於這個數字代表回應不對
STABLE_WRAP = {"USDT", "USDC", "FDUSD", "TUSD", "BUSD", "USD1", "USDP", "EUR", "AEUR", "WBTC", "WBETH", "BETH", "WBNB", "RWUSD",
               "USDE", "PAXG", "XAUT"}  # 和回測 research/events_xsec.py 相同


class FormatError(RuntimeError):
    """Upbit 回應的格式和預期不同：不能拿來下單。"""


class TooOld(FormatError):
    """K 線翻了好幾頁還沒到底：這個市場不是剛開的（下架後重新上架、清單暫時缺漏），不做。"""


def perp(base: str, info: dict[str, dict], t0: int) -> str | None:
    """幣 -> 正在交易、T0 時已上架滿 14 天的加密幣 USDT 永續（X、1000X、1000000X，照回測的順序取第一個）。"""
    for p in ("", "1000", "1000000"):
        x = info.get(f"{p}{base}USDT")
        if (x and x.get("contractType") == "PERPETUAL" and x.get("underlyingType") == "COIN" and x.get("status") == "TRADING"
                and 0 < int(x.get("onboardDate") or 0) <= t0 - MIN_AGE):
            return x["symbol"]
    return None


def delisted_before(base: str, t0: int, articles: list[dict], ds) -> bool:
    """T0 前 30 天內有沒有包含這個幣的現貨下架公告（標題格式沒見過但看起來像下架的，也當作有，寧可少做）。"""
    for a in articles:
        if not (t0 - PRIOR < a["release"] <= t0):
            continue
        cs = ds.strict_coins(a["title"])
        if cs is None or base in cs or base in ds.coins(a["title"]):
            return True
    return False


def signal(symbol: str, price: float, t0: int, exit_at: int) -> Signal:
    # 時間用「T0 + 60 分鐘」而不是現在：同一個事件的單子 id 固定，不會因為重跑變成另一張
    t = pd.Timestamp((t0 + DELAY) // 1000, unit="s", tz="UTC")
    return Signal(symbol, INTERVAL, SHORT, t, price, price * (1 + STOP), [], NAME, {"reason": "Upbit 韓元市場開盤", "t0": t0},
                  {"portions": [], "market": True, "exit_at": exit_at, "exit_text": "到了最晚平倉時間（7 天，或合約結算前 1 小時）"})


def _ms(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)


class Feed:
    """Upbit 公開行情（不用金鑰）。格式和預期不同就丟 FormatError，絕不猜。"""

    def __init__(self, base: str = BASE, timeout: float = 10.0, session: requests.Session | None = None):
        self.base, self.timeout = base, timeout
        self.session = session or requests.Session()

    def _get(self, path: str, params: dict):
        r = self.session.get(self.base + path, params=params, timeout=self.timeout, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            raise RuntimeError(f"Upbit HTTP {r.status_code}")
        try:
            return r.json()
        except ValueError as e:
            raise FormatError("Upbit 回應不是 JSON") from e

    def krw_bases(self) -> set[str]:
        """目前所有韓元市場的幣代號。"""
        data = self._get("/v1/market/all", {"isDetails": "false"})
        try:
            ms = [x["market"] for x in data]
            ok = isinstance(data, list) and all(isinstance(m, str) and re.fullmatch(r"[A-Z0-9]{2,6}-[A-Z0-9]{1,15}", m) for m in ms)
        except (KeyError, TypeError) as e:
            raise FormatError(f"Upbit 市場清單格式不對：{type(e).__name__}") from e
        out = {m.split("-", 1)[1] for m in ms if m.startswith("KRW-")} if ok else set()
        if not ok or len(out) < MIN_MARKETS:
            raise FormatError(f"Upbit 市場清單格式不對或韓元市場少於 {MIN_MARKETS} 個（{len(out)}）")
        return out

    def first_candle(self, base: str, now: int, pages: int = 3) -> int | None:
        """KRW-X 第一根 1 分 K 的時間（毫秒）；還沒有任何 K 線回傳 None；翻 pages 頁還沒到底（市場太舊）丟 FormatError。"""
        to, best = None, None
        for _ in range(pages):
            params = {"market": f"KRW-{base}", "count": 200}
            if to:
                params["to"] = to
            c = self._get("/v1/candles/minutes/1", params)
            try:
                if not isinstance(c, list):
                    raise TypeError("not a list")
                if not c:
                    break
                ts = [_ms(x["candle_date_time_utc"]) for x in c]
            except (KeyError, TypeError, ValueError) as e:
                raise FormatError(f"Upbit K 線格式不對：{type(e).__name__}") from e
            best = min(ts)
            if len(c) < 200:
                break
            to = pd.Timestamp(best, unit="ms").strftime("%Y-%m-%dT%H:%M:%S")
            time.sleep(0.15)
        else:
            raise TooOld("Upbit K 線翻了好幾頁還沒到底，查不準開盤時間")
        if best is not None and best > now + 5 * MIN:
            raise FormatError("Upbit K 線時間比現在還晚")
        return best


def main() -> None:
    from . import delist_short as ds
    from ..trader.binance import MAINNET, BinanceFutures
    now, feed = int(time.time() * 1000), Feed()
    bases = feed.krw_bases()
    info = {s["symbol"]: s for s in BinanceFutures(MAINNET).exchange_info()["symbols"]}
    print(f"Upbit 讀得到：{len(bases)} 個韓元市場")
    try:
        arts = ds.Feed().articles(now)
    except Exception as e:
        arts = []
        print(f"幣安下架公告讀不到（{e}），下面「30 天內有下架公告」不準")
    rows = []
    for b in sorted(bases):
        try:
            rows.append((feed.first_candle(b, now, pages=1) or 0, b))
        except FormatError:
            continue  # 超過 200 分鐘的舊市場
        time.sleep(0.15)
    print(f"近 200 分鐘內有開盤的韓元市場：{len(rows)} 個")
    for t0, b in sorted(rows):
        sym = perp(b, info, t0)
        note = "穩定幣／包裝幣，不做" if b in STABLE_WRAP else "幣安沒有滿 14 天的永續，不做" if not sym else "30 天內有現貨下架公告，不做" if delisted_before(b, t0, arts, ds) else "會做"
        print(f"{pd.Timestamp(t0, unit='ms'):%Y-%m-%d %H:%M} UTC  KRW-{b:<8} {sym or '-':<14} {note}")


if __name__ == "__main__":
    main()
