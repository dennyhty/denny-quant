"""穩定幣脫鉤通知（只通知，不下單）：幣安現貨的美元穩定幣對 USDT 跌到 0.97 以下（低於 1 超過 3%）就推 Telegram。

為什麼只通知：回測 39 筆、獲利幾乎全來自 6 次大脫鉤，次數太少沒過關（papers-products 研究、PR #152），
所以不自動下單，由 Denny 看了原因自己決定買不買。

「原因」只放查得到的事實，不猜：
1. 同時偏離 1 的其他穩定幣（多個一起偏離 = 整個市場的事；只有一個 = 這個幣自己的事，但不知道是什麼事）。
2. 最近 7 天幣安「最新消息」和「下架」公告標題裡提到這個幣的（不一定是原因，只是可能相關，請點開看）。
3. BTC 現貨 24 小時漲跌（看是不是整個市場在恐慌）。
查不到公告就明講「程式查不到可靠原因」，不編。
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

SPOT = "https://api.binance.com"
CMS = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
CATALOGS = {49: "最新消息", 161: "下架"}   # 不看 93（活動）：它常常只是「持有 USDC 瓜分獎勵」之類的促銷，會誤導
STABLES = ("USDC", "FDUSD", "USD1", "USDE", "PYUSD", "TUSD", "RLUSD", "USDS", "BFUSD", "XUSD")
ALERT_BELOW = 0.97      # 低於 1 超過 3%
RECOVER_ABOVE = 0.985   # 回到這之上才算結束，之後再跌破才會再通知（避免在 0.97 附近來回洗版）
WORSE_BY = 0.03         # 已通知過後，再跌 3 個點（例如 0.95 → 0.92）再推一次更新
CONFIRM = 2             # 連續幾次輪詢都低於門檻才通知：單一筆壞報價不會嚇到人
PEER_BELOW = 0.995      # 其他穩定幣低於這個價算「同時偏離」
NEWS_DAYS = 7
SITE_ERR_AFTER = 1800   # 連續抓不到價格超過這麼久（秒）推一次「監控壞了」


def fetch_prices(session=requests) -> dict[str, float]:
    """用買賣盤中間價，不用最後成交價：冷門的對可能很久沒成交，一筆怪單會讓「最後成交價」連續兩次都低於門檻。
    已下架的對買賣盤是 0，會被丟掉。"""
    r = session.get(f"{SPOT}/api/v3/ticker/bookTicker", timeout=15)
    r.raise_for_status()
    data = r.json()
    want = {f"{s}USDT": s for s in STABLES}
    out = {}
    for d in data:
        if d["symbol"] in want:
            bid, ask = float(d["bidPrice"]), float(d["askPrice"])
            if bid > 0 and ask > 0:
                out[want[d["symbol"]]] = (bid + ask) / 2
    if not any(0.5 < p < 1.5 for p in out.values()):
        raise ValueError("穩定幣報價全部不見或離譜，不當真")
    return out


def fetch_btc_24h(session=requests) -> float | None:
    try:
        r = session.get(f"{SPOT}/api/v3/ticker/24hr", params={"symbol": "BTCUSDT"}, timeout=15)
        r.raise_for_status()
        return float(r.json()["priceChangePercent"])
    except Exception:
        return None


def fetch_news(now_ms: int, session=requests) -> list[dict] | None:
    """最近 NEWS_DAYS 天的公告 [{title, catalog, release}]；抓不到回 None（和「沒有公告」不一樣）。"""
    out = []
    try:
        for cid, name in CATALOGS.items():
            r = session.get(CMS, params={"type": 1, "catalogId": cid, "pageNo": 1, "pageSize": 50}, timeout=15,
                            headers={"User-Agent": "Mozilla/5.0", "lang": "en"})
            r.raise_for_status()
            cat = next(c for c in r.json()["data"]["catalogs"] if c["catalogId"] == cid)
            out += [{"title": a["title"], "catalog": name, "release": a["releaseDate"]} for a in cat["articles"]
                    if a["releaseDate"] >= now_ms - NEWS_DAYS * 86_400_000]
    except Exception:
        return None
    return out


def mentions(coin: str, news: list[dict]) -> list[dict]:
    pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(coin)}(?![A-Za-z0-9])", re.I if len(coin) > 3 else 0)
    return [n for n in news if pat.search(n["title"])]


def reason_lines(coin: str, prices: dict[str, float], news: list[dict] | None, btc24: float | None) -> list[str]:
    lines = []
    peers = sorted((c for c, p in prices.items() if c != coin and p < PEER_BELOW), key=lambda c: prices[c])
    if peers:
        lines.append("同時偏離的其他穩定幣：" + "、".join(f"{c} {prices[c]:.4f}" for c in peers) + "（多個一起 = 可能是整個市場的事）")
    else:
        lines.append("其他穩定幣都在 0.995 以上：只有這一個幣出事，不是整個市場（原因程式不知道）")
    if btc24 is not None:
        lines.append(f"BTC 24 小時 {btc24:+.1f}%" + ("（市場在大跌）" if btc24 <= -8 else ""))
    if news is None:
        lines.append("幣安公告這次抓不到，請自己看公告")
    else:
        hit = mentions(coin, news)
        if hit:
            lines.append(f"最近 {NEWS_DAYS} 天幣安公告提到 {coin}（不一定是原因，請點開看）：")
            lines += [f"・[{n['catalog']}] {n['title']}" for n in sorted(hit, key=lambda n: -n["release"])[:3]]
        else:
            lines.append(f"最近 {NEWS_DAYS} 天幣安公告沒有提到 {coin}")
    lines.append("結論：程式查不到可靠的原因，請看發行方公告和推特再決定（參考：回測獲利幾乎都來自大脫鉤，但 UST 那種沒回來的會賠光）")
    return lines


def message(coin: str, price: float, prices: dict, news, btc24, update_from: float | None = None) -> str:
    head = (f"⚠️ 穩定幣脫鉤：{coin}/USDT {price:.4f}（低於 1 {100 * (1 - price):.1f}%）" if update_from is None
            else f"⚠️ 脫鉤更深：{coin}/USDT {update_from:.4f} → {price:.4f}（低於 1 {100 * (1 - price):.1f}%）")
    return "\n".join([head, *reason_lines(coin, prices, news, btc24), "只通知，程式不會下單。"])


class Monitor:
    """每次 step() 看一次價格，回傳要送的訊息。狀態存檔，重開機不會重複通知。"""

    def __init__(self, state_path: Path | None = None):
        self.path = state_path
        self.state: dict = {"alerted": {}, "below": {}}
        if state_path and state_path.exists():
            try:
                self.state = json.loads(state_path.read_text())
            except ValueError:
                pass  # 壞檔就當沒有：最壞情況是重複通知一次

    def _save(self) -> None:
        if self.path:
            try:  # 存不了檔（磁碟滿、權限）不能讓通知跟著失效；最壞是重開機後重複通知
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.state))
            except OSError as e:
                print(f"穩定幣脫鉤監控存不了狀態檔：{type(e).__name__}")

    def step(self, prices: dict[str, float], now_ms: int, get_news=lambda: None, get_btc=lambda: None):
        """回傳 [(幣, 訊息)]。呼叫端送成功後要呼叫 confirm_sent(幣, 價格)，送失敗就不呼叫，下一輪會再試。"""
        out = []
        for coin, p in prices.items():
            if not 0 < p < 1.5:
                continue  # 離譜報價（壞資料）不理
            alerted = self.state["alerted"].get(coin)
            if p >= RECOVER_ABOVE:
                self.state["below"].pop(coin, None)
                if alerted:  # 不在這裡清 alerted：送成功後 confirm_sent 才清，送失敗下一輪再試
                    out.append((coin, f"✅ {coin}/USDT 回到 {p:.4f}，脫鉤結束（只通知，程式沒有下單）", None))
                continue
            if alerted:
                if p >= alerted["price"] - WORSE_BY:
                    self.state["below"].pop(coin, None)
                    continue  # 通知過了，沒有比上次更糟 3 個點
            elif p >= ALERT_BELOW:
                self.state["below"].pop(coin, None)
                continue
            n = self.state["below"].get(coin, 0) + 1
            self.state["below"][coin] = n
            if n < CONFIRM:
                continue
            out.append((coin, message(coin, p, prices, get_news(), get_btc(), alerted["price"] if alerted else None), p))
        self._save()
        return out

    def confirm_sent(self, coin: str, price: float | None, now_ms: int) -> None:
        if price is None:  # 回復通知送成功
            self.state["alerted"].pop(coin, None)
            self._save()
            return
        self.state["alerted"][coin] = {"price": price, "time": now_ms}
        self.state["below"].pop(coin, None)
        self._save()


def send_strict(text: str, token: str, chat_id: str) -> bool:
    """送 Telegram：任何錯誤（含逾時）都算沒送到，下一輪重送。罕見又重要的通知，重複一則比漏掉好。"""
    import urllib.parse
    import urllib.request
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = urllib.parse.urlencode({"chat_id": chat_id, "text": text, "disable_web_page_preview": "true"}).encode()
    for _ in range(3):
        try:
            urllib.request.urlopen(url, body, timeout=20).read()
            return True
        except Exception as e:  # 只印類型，不印含 token 的網址
            print(f"Telegram 送出失敗：{type(e).__name__} {getattr(e, 'code', '')}")
            time.sleep(3)
    return False


def run(token: str, chat_id: str, state_path: Path, poll: float = 60.0, once: bool = False) -> None:
    mon, err_since, err_sent = Monitor(state_path), None, False
    while True:
        now = int(time.time() * 1000)
        try:
            prices = fetch_prices()
            for coin, text, price in mon.step(prices, now, lambda: fetch_news(now), fetch_btc_24h):
                if send_strict(text, token, chat_id):
                    mon.confirm_sent(coin, price, now)
            if err_sent:
                send_strict("✅ 穩定幣脫鉤監控恢復正常", token, chat_id)
            err_since, err_sent = None, False  # 整輪成功才算恢復
        except Exception as e:  # 不要因為一次失敗就掛掉；錯誤訊息只印類型
            print(f"穩定幣脫鉤監控這輪失敗：{type(e).__name__}")
            err_since = err_since or time.time()
            if not err_sent and time.time() - err_since > SITE_ERR_AFTER:
                err_sent = send_strict("⚠️ 穩定幣脫鉤監控超過 30 分鐘出錯（抓不到幣安價格或其他錯誤），這段時間不會收到脫鉤通知", token, chat_id)
        if once:
            return
        time.sleep(poll)
