"""第四個實盤策略「下架做空」：幣安公告某個幣整個現貨下架後，做空它的 USDT 永續。

規則和 research/delist_short.py 的「現貨下架、延遲 5 分鐘、抱 7 天」一致（67 筆、25 則公告，2024-02 ~ 2026-10）：

- 公告「Binance Will Delist A, B on 日期」發布 5 分鐘後市價做空，每個幣一次。
- 止損：進場價 +30%。沒有止盈。
- 最多抱 7 天；合約會被結算的話，結算前 1 小時市價平倉。
- 不做：公告支援換幣／改名的、30 天內合約已先公告下架的、不是交易中的加密幣永續、離平倉時間不到 1 小時的。

實盤另外的保護（只會少做，不會多做）：標題要完全符合固定格式，內文要有每個幣的「(代號)」和「停止所有交易對」那句；
對不上就不猜，推播警報。公告清單的格式變了也丟 FormatError，一樣不開倉。

不登記在 REGISTRY：它看的是公告不是 K 線，由 trader/bot.py 的 poll_delist 直接呼叫。影子紀錄 delist_shadow.py 用同一份規則。

  python -m denny_quant.signals.delist_short     列出最近的現貨下架公告和會不會做（只讀公開資料，不下單）
"""

from __future__ import annotations

import re
import time

import pandas as pd
import requests

from .strategy import SHORT, Signal

NAME = "delist_short"
INTERVAL = "4H"  # 只是紀錄和網站顯示用的欄位（這個策略不看 K 線）
MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000
HOLD, DELAY, STOP = 7 * DAY, 5 * MIN, 0.30
LATE = HOUR            # 公告後超過這麼久才處理到就不追（回測晚 60 分鐘進場仍有 +0.313R，再晚沒測過）
PRIOR = 30 * DAY
STALE = 60 * DAY       # 清單最新一則比這還舊：清單大概沒在更新了（2022 年以來最長空檔 27 天）
CMS = "/bapi/composite/v1/public/cms/article"
CATALOG = 161          # 公告分類「Delisting」
BASE = "https://www.binance.com"

TITLE, SKIP = r"Binance (?:Will Delist|Announced the First)", r"Margin Pairs|Options|UAH"
_LIST = r"[A-Z0-9]{1,10}(?:(?:, and | and | & |, )[A-Z0-9]{1,10})*"
EXACT = re.compile(rf"Binance (?:Will Delist|Announced .{{0,80}} and Will Delist) {_LIST} on \d{{4}}-\d{{2}}-\d{{2}}")
# 同一個分類裡常見、和「整個幣現貨下架」無關的公告
OTHER = re.compile(r"Futures|Margin|Options|Loan|Staking|Leveraged|Earn|UAH|Removal|Trading Pair|Suspension|Perpetual|Contract|Vote to", re.I)
CEASE = re.compile(r"cease trading on all (?:spot )?trading pairs", re.I)
SWAP = re.compile(r"support the .{0,80}(?:swap|rebrand|migrat|redenom)", re.I)
_TIME = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s*\(UTC\)"
SETTLE = re.compile(r"automatic settlement on .{0,200}?\bat\s+" + _TIME)
NO_OPEN = re.compile(r"not\s+allowed\s+to open new positions.{0,160}?starting from\s+" + _TIME)


class FormatError(RuntimeError):
    """公告清單或內文的格式和預期不同：不能拿來下單。"""


def coins(title: str) -> list[str]:
    """現貨下架公告標題裡的幣；不是這類公告回傳 []。"""
    if not re.match(TITLE, title) or re.search(SKIP, title):
        return []
    return re.findall(r"\b[A-Z0-9]{1,10}\b", title.split("Delist", 1)[1].split(" on 20")[0])


def strict_coins(title: str) -> list[str] | None:
    """實盤用：標題完全符合固定格式才回傳幣；看起來像下架某個幣、但格式沒見過回傳 None（要警報）；無關的公告回傳 []。"""
    title = title.strip()
    if EXACT.fullmatch(title):
        # 「Announced the First Batch of Vote to Delist Results and Will Delist A, B」：幣在最後一個 Delist 後面
        return re.findall(r"[A-Z0-9]+", re.sub(r" and |&", " ", title.rsplit("Will Delist", 1)[1].rsplit(" on ", 1)[0]))
    if re.match(TITLE, title):
        return [] if re.search(SKIP, title) else None
    return None if re.search(r"\bdelist", title, re.I) and not OTHER.search(title) else []


def perp(coin: str, info: dict[str, dict]) -> str | None:
    """幣 -> 正在交易的加密幣 USDT 永續（有的合約名稱帶 1000）。"""
    for s in (coin + "USDT", "1000" + coin + "USDT"):
        x = info.get(s)
        if x and x.get("contractType") == "PERPETUAL" and x.get("underlyingType") == "COIN" and x.get("status") == "TRADING":
            return s
    return None


def plain(raw: str) -> str:
    """公告純文字（內文是巢狀 JSON，取出 text 節點；不是的話去掉 HTML 標籤）。"""
    texts = re.findall(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    return " ".join(texts) if texts else re.sub(r"<[^>]+>", " ", raw)


def is_swap(body: str) -> bool:
    """公告支援換幣／改名（「不支援」的不算）。"""
    return bool(SWAP.search(re.sub(r"not\W+support", "", body, flags=re.I)))


def is_futures_delist(title: str) -> bool:
    return "Futures" in title and bool(re.search("delist", title, re.I))


def times(pattern: re.Pattern, body: str) -> list[int]:
    return [int(pd.Timestamp(x, tz="UTC").timestamp() * 1000) for x in pattern.findall(re.sub(r"\s+", " ", body))]


def exit_time(entry: int, deliveries) -> int:
    """最晚平倉時間（毫秒）：進場後 7 天，或最早的合約結算時間前 1 小時。沒有排定結算的 deliveryDate 是 2100 年，不影響。"""
    return min([entry + HOLD] + [int(d) - HOUR for d in deliveries if d and int(d) > 0])


def body_problem(coin_list: list[str], body: str) -> str:
    """內文和標題對不對得上；對得上回空字串。"""
    if not CEASE.search(re.sub(r"\s+", " ", body)):
        return "內文沒有「停止所有交易對」"
    miss = [c for c in coin_list if f"({c})" not in body]
    return f"內文找不到 {'、'.join(miss)}" if miss else ""


def signal(symbol: str, price: float, release: int, now: int, exit_at: int) -> Signal:
    # 時間用「公告 + 5 分鐘」而不是現在：同一則公告的單子 id 固定，不會因為重跑變成另一張
    t = pd.Timestamp((release + DELAY) // 1000, unit="s", tz="UTC")
    return Signal(symbol, INTERVAL, SHORT, t, price, price * (1 + STOP), [], NAME, {"reason": "公告現貨下架", "release": release},
                  {"portions": [], "market": True, "exit_at": exit_at, "exit_text": "到了最晚平倉時間（7 天，或合約結算前 1 小時）"})


class Feed:
    """幣安公告清單和內文（公開資料、不用金鑰）。格式和預期不同就丟 FormatError，絕不猜。"""

    def __init__(self, base: str = BASE, timeout: float = 10.0, session: requests.Session | None = None):
        self.base, self.timeout = base, timeout
        self.session = session or requests.Session()

    def _get(self, path: str, params: dict) -> dict:
        r = self.session.get(self.base + CMS + path, params=params, timeout=self.timeout,
                             headers={"User-Agent": "Mozilla/5.0", "lang": "en"})
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        try:
            data = r.json()
            ok = data["code"] == "000000" and isinstance(data["data"], dict)
        except (ValueError, KeyError, TypeError) as e:
            raise FormatError(f"公告回應格式不對：{type(e).__name__}") from e
        if not ok:
            raise FormatError("公告回應格式不對")
        return data["data"]

    def articles(self, now: int) -> list[dict]:
        """最新 50 則下架公告 [{title, release, code}]。"""
        data = self._get("/list/query", {"type": 1, "catalogId": CATALOG, "pageNo": 1, "pageSize": 50})
        try:
            cat = next(c for c in data["catalogs"] if c["catalogId"] == CATALOG)
            out = [{"title": a["title"], "release": a["releaseDate"], "code": a["code"]} for a in cat["articles"]]
        except (KeyError, TypeError, StopIteration) as e:
            raise FormatError(f"公告清單格式不對：{type(e).__name__}") from e
        if not out or not all(isinstance(a["title"], str) and isinstance(a["code"], str) and a["code"]
                              and type(a["release"]) is int and 1_500_000_000_000 < a["release"] < now + DAY for a in out):
            raise FormatError("公告清單是空的，或標題、時間的格式不對")
        if max(a["release"] for a in out) < now - STALE:
            raise FormatError("公告清單超過 60 天沒有新公告，可能已經不更新")
        if sum(bool(re.search(r"delist|remov|notice", a["title"], re.I)) for a in out) < len(out) / 2:
            raise FormatError("公告標題不是預期的英文格式")
        return out

    def body(self, code: str) -> str:
        raw = self._get("/detail/query", {"articleCode": code}).get("body")
        text = plain(raw) if isinstance(raw, str) else ""
        if len(text) < 200:
            raise FormatError("公告內文是空的或格式不對")
        return text


def main() -> None:
    from ..trader.binance import BinanceFutures
    now, feed = int(time.time() * 1000), Feed()
    info = {s["symbol"]: s for s in BinanceFutures(BASE).exchange_info()["symbols"]}
    arts = feed.articles(now)
    print(f"公告清單正常：{len(arts)} 則，最新 {pd.Timestamp(max(a['release'] for a in arts), unit='ms'):%Y-%m-%d %H:%M} UTC")
    for a in arts:
        cs = strict_coins(a["title"])
        if cs == []:
            continue
        body = feed.body(a["code"])
        note = "標題格式沒見過，不做" if cs is None else body_problem(cs, body) or ("支援換幣，不做" if is_swap(body) else "")
        print(f"{pd.Timestamp(a['release'], unit='ms'):%Y-%m-%d %H:%M} {a['title'][:70]}  目前的合約：{[perp(c, info) for c in cs or []]} {note}")


if __name__ == "__main__":
    main()
