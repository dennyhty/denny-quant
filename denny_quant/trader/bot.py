"""自動交易主程式：每根 2H / 4H（維加斯、新幣做空）和 1D（日線吞沒）收盤後找新訊號、開倉；平時管理已開的倉位。
下架做空（signals/delist_short.py）不看收盤：每分鐘看一次幣安公告，現貨下架公告滿 5 分鐘就市價做空（poll_delist）。

兩個策略（Denny 2026-11-23 起）：
- vegas_trend：2H、4H，掛單在訊號收盤價、逾時改市價，止盈 1R/3R/5R（下面的規則）。
- engulf_1d：日線 EMA8/20 剛交叉 + 吞沒 K，GTC 限價單掛在吞沒 K 實體一半，最多等到訊號收盤後 3 天，沒成交就取消
  （不追市價）；成交後掛止損（1.5 ATR，從掛單價算）和單一 1R 止盈（平一半）；2026-12-06 起（W2）TP1 後剩下一半的止損移到保本、
  沒有止盈單，TP1 之後第一根收盤的日線收盤跌回（空單漲回）EMA20 就市價平倉；60 根日線沒結束也市價平倉。
  （舊規則 1R 全平的單，訊號裡沒有 ema_exit，照舊處理）
  和維加斯各自獨立（同幣同向兩邊都可以有單，在幣安上合成同一個倉位，各用自己的數量）。

進場（和網站的實盤維加斯一樣）：
- 只看剛收盤那一根的訊號；程式停機期間錯過的舊訊號不補做。
- 同一個幣、同一個週期一次只做一張；2H 和 4H 可以同時各有一張，同方向也可以（Denny 2026-10-20 決定，和網站一致）。
- 每筆風險 = 權益 × --risk（預設 0.3%，回撤減半時 × 0.5），最小下單量造成的實際風險超過 1% 就不做。

出場（和回測的 tracker 一樣）：止損 1.5 ATR（1R）；TP 1R / 3R / 5R 各平 1/4；TP1 後止損移到保本
（進場價 + 來回手續費）、TP2 後移到 TP1；TP3 後最後 1/4 用 3 ATR 追蹤止損（TP3 觸及當下就從 TP3 價起算，
之後每根 K 線收盤時更新，和 tracker 一樣只往有利方向移）。
維加斯沒有時間出場（只有日線吞沒、新幣做空、下架做空有最長持有時間）。

- paper：PaperBroker 直接用 tracker 算結果，和回測完全一致，只記帳。
- testnet / live：LiveBroker 開倉後馬上在交易所掛止損（這張單的數量）和三個止盈（各 1/4），
  之後每分鐘（--poll）查各條件單的狀態判斷哪個 TP 成交了，再移動止損。程式停了，交易所上的止損還在。
  有帳戶推播（stream.py）時，成交事件會馬上叫醒這個輪詢，推播正常時輪詢間隔放寬到 --poll-stream。
  價位以實際成交價為準（止損距離照訊號的比例），所以 1R 的大小和訊號一致。
  平倉時盡量用交易所的成交明細算損益（帳本 pnl_source = fills），對不上就用觸發價估算（estimate）。
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from dataclasses import dataclass, field, replace
from functools import partial
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .. import indicators as ind
from ..binance_history import binance_symbols
from ..signals import delist_short, get, new_listing, upbit_listing
from ..signals.strategy import LONG, Signal
from ..signals.tracker import breakeven, track
from ..universe import TOP100, binance_perp_for, monthly_top
from .binance import (DEAD, NOT_FOUND, NOT_TRADING, POST_ONLY_REJECT, BinanceError, BinanceFutures, OrderUnknown,
                      UnreadableReply, clean_id)
from .risk import RiskRules, can_open, risk_multiplier
from .sizing import Filters, floor_to, fmt, parse_filters, plan_size, split

BAR = {"2H": pd.Timedelta(hours=2), "4H": pd.Timedelta(hours=4), "1D": pd.Timedelta(days=1)}
VEGAS, ENGULF, NEW_LISTING, DELIST, UPBIT = "vegas_trend", "engulf_1d", new_listing.NAME, delist_short.NAME, upbit_listing.NAME
# 要掃描的（策略, 週期），同一個時間點多個都有訊號時照這個順序（2H 先做）
SLOTS = ((VEGAS, "2H"), (VEGAS, "4H"), (ENGULF, "1D"), (NEW_LISTING, new_listing.INTERVAL))
STRATEGY_TEXT = {ENGULF: "日線吞沒", NEW_LISTING: "新幣做空", DELIST: "下架做空", UPBIT: "Upbit 開盤做空"}  # 推播文字裡取代週期的名稱；維加斯沒列，照舊顯示 2H / 4H
NEW_LISTING_LATE = 1800.0  # 新幣做空：收盤後超過幾秒才掃到（程式剛重啟、斷線）就不追，回測是收盤當下進場
DELIST_POLL = 60.0           # 下架做空：多久看一次幣安公告（秒）；公告滿 5 分鐘那一刻另外會準時醒來
UPBIT_POLL = 60.0            # Upbit 開盤做空：多久看一次 Upbit 的韓元市場清單（秒）；T0 + 60 分鐘那一刻另外會準時醒來
DELIST_REFRESH = 600.0       # 下架做空：持倉期間多久重查一次合約結算時間（秒）
KLINE_LIMIT = 1500  # 幣安單次 K 線上限；持倉沒有時間上限，抓的根數要夠涵蓋持倉期間
LABEL = {"paper": "幣安紙上交易", "testnet": "幣安測試網", "live": "幣安實盤"}
AUDIT_EVERY = 3600.0  # 多久比對一次交易所倉位和程式記錄（秒）；一次只用一個 positions 請求
OUTAGE_GRACE = 600.0  # 連續失敗超過幾秒才推警報（短暫斷線不吵人）
RETRY_PAUSE = 5.0     # 掃描時抓不到 K 線的幣，等幾秒再補抓一次
SCAN_BUDGET = 240.0   # 一次收盤掃描最多抓幾秒的 K 線（平常幾秒就好）；K 線全部逾時的時候，剩下的幣不再一個一個等
SCAN_MANAGE_EVERY = 15.0  # 掃描超過幾秒還沒好，中間就先管理一次持倉（之後每隔這麼久一次）
KLINE_BACKOFF = 60.0  # 持倉管理查 K 線逾時後，幾秒內其他持倉不再查（每張單都等逾時會拖住止損的處理）
BACKUPS_KEEP = 7      # 狀態檔每天備份一份，留幾份
DEBOUNCE = 1.0        # 推播叫醒後等一下再跑：一批事件只跑一輪，幣安那邊也已經查得到
STREAM_GAP = 3.0      # 推播觸發的兩輪之間至少隔幾秒（事件很多時不要一直打 API）
ENTRY_LOOKUP_GRACE = 30.0  # 進場單送出後這幾秒內查無此單還不能當成「沒有下成」（幣安可能還沒建好）
ENTERING_ALERT_AFTER = 600.0  # 進場單送出後這麼久還查不出結果：推播提醒，之後每 ENTERING_ALERT_EVERY 秒再提醒
ENTERING_ALERT_EVERY = 3600.0
LOST_ORDER_AGE = 3 * 86_400.0  # 已取消或過期、沒有成交、建立超過 3 天的單，幣安查不到（-2013）
SETTLE_OMIT_GAP = 300.0  # 倉位清單整個漏了這個合約（沒有明寫 0）：兩次確認至少隔幾秒，才可能當成已結算
PARTIAL_GRACE = 60.0  # 限價進場部分成交後最多再等幾秒（這段時間倉位還沒有止損）
URGENT_RETRY = (5.0, 10.0, 20.0, 40.0)  # 有倉位沒止損、或該平的沒平掉：幾秒後再試（之後每 60 秒），不等一般輪詢
SHARED_TP_TRIES = 3    # 補掛止盈被同幣同向另一張單的平倉單擋住（-2022）：最多連續快速重試幾次，之後推播、每小時再試
HEALTH_CHECK = 5.0    # 等待時多久重看一次推播是否健康（斷了要馬上改回短的輪詢間隔）


@dataclass
class Config:
    mode: str = "paper"
    risk: float = 0.0025  # 這裡的預設只有測試在用；實際跑的是 binance_trader.py 的 --risk（預設 0.3%，2026-11-20 起的實盤設定）
    max_risk: float = 0.01
    leverage: int = 5
    fee: float = 0.0005
    paper_equity: float = 100.0
    rules: RiskRules = field(default_factory=RiskRules)
    state_dir: Path = Path("trader_state")
    coins: list[str] = field(default_factory=lambda: list(TOP100))
    # True：每月從 CoinMarketCap 更新市值前 100 名（取代 coins），名單存在 state_dir/universe.json。
    # binance_trader.py 預設開啟；測試和 --fixed-coins 用上面固定的 coins
    auto_coins: bool = False
    bars: int = 1000
    poll: float = 60.0         # 持倉管理多久看一次（秒）；止損、止盈掛在交易所，這裡只負責追蹤和記帳
    poll_stream: float = 300.0  # 即時推送健康時多久輪詢一次（成交會叫醒主迴圈，這只是保險）
    scan_delay: float = 15.0   # 收盤後等幾秒再掃描（紙上和測試網錯開，免得同一秒打光 IP 的額度）
    paper_check: float = 300.0  # 紙上交易每張單多久重算一次（用的是 K 線，晚一點算結果一樣）
    # 流動性門檻：訊號當下近 30 天日均成交額（USDT）低於這個數字就不做；0 = 不設門檻。
    # 研究（report_vegas_improve_20261115.md）：5,000 萬 U 以下的幣扣成本後幾乎不賺，2026 年的虧損幾乎都在這些幣
    # 2026-11-21 Denny 決定門檻降到 3,000 萬（binance_trader.py 預設）：訊號多約 25%，每筆 R 略低（report_universe_buckets_20261120.md 補充）
    min_adv: float = 0.0
    # 日線吞沒（engulf_1d）：開關和自己的流動性門檻（0 = 不設；--min-adv 只管維加斯）
    engulf: bool = True
    engulf_min_adv: float = 0.0
    # 新幣做空（signals/new_listing.py）：不看幣池、成交額、資金費率。binance_trader.py 預設開，--no-new-listing 關掉
    new_listing: bool = False
    # 下架做空（signals/delist_short.py）：看幣安公告，不看 K 線、幣池、成交額、資金費率。binance_trader.py 在測試網和實盤預設開，
    # --no-delist-short 關掉；紙上交易不做（用 delist_shadow.py 的影子紀錄）
    delist_short: bool = False
    # Upbit 開盤做空（signals/upbit_listing.py）：看 Upbit 韓元市場清單，不看 K 線、幣池、成交額、資金費率。binance_trader.py 在測試網和實盤預設開，
    # --no-upbit-short 關掉；紙上交易不做
    upbit_short: bool = False
    # 維加斯空單：最近一次已結算的資金費率為負就不做（空單擁擠、容易被軋）。
    # 2026-12-29 起真的讀「已結算」的費率（/fapi/v1/fundingRate）；之前讀的是 premiumIndex 的預估值，和回測不是同一個數字。
    # 研究（report_funding_rs_20261201.md，事後發現）：負費率空單約 +0.01R、其他空單約 +0.33R，t -4.9；
    # 2026-12-01 Denny 決定實盤直接加。binance_trader.py 預設開，--allow-neg-funding-short 關掉。查不到費率照做
    skip_neg_funding_short: bool = False
    # 全市場：幣池裡資金費率為負的幣占比 >= 這個數字時，所有維加斯空單都不做（空單普遍擁擠，容易整體軋空）；0 = 不設。
    # 研究（report_funding_breadth_20261201.md，事先登記 S30）：被擋的空單 +0.05R、留下的 +0.45R，t -3.56，樣本內外都成立。
    # 2026-12-01 Denny 決定上線（預設 0.30），2026-12-04 Denny 改 0.40（參數高原夏普 1.70 → 1.73，看過結果才選，不算新試驗）。幣池少於 20 個幣有費率、或查不到時不擋
    market_neg_funding_max: float = 0.0
    # 掛單（maker）：進場改掛限價單在訊號收盤價（只掛單，逾時沒成交完改市價追），止盈改掛限價單。
    # 研究：成本吃掉一半的優勢；訊號收盤後價格 98% 會回到收盤價，掛單每筆約省 0.03R
    maker_entry: bool = False
    maker_tp: bool = False
    entry_wait: float = 600.0  # 限價進場最多等幾秒，之後取消、剩下的改市價
    # 資金上限（USDT）：實盤 / 測試網算倉位時，權益最多當作這個數字（帳戶多放的錢不動用）；None = 不設。紙上交易不看這個
    max_equity: float | None = None
    # 逐倉保證金自動補：強平價比止損近時補保證金，讓強平價落在止損外（止損價的 1%）。False = 不補；每次最多補 margin_topup_cap USDT
    margin_topup: bool = True
    margin_topup_cap: float = 5.0


def bar_close(now: pd.Timestamp, interval: str) -> pd.Timestamp:
    """now 之前最近一次 interval 收盤的時間（從 00:00 UTC 起算，和幣安 K 線一致）。"""
    return now.floor(BAR[interval])


def daily_turnover(df: pd.DataFrame, interval: str, days: int = 30) -> float | None:
    """近 days 天（已收盤 K 線）的日均成交額（USDT），用 成交量 × 收盤價 加總，和研究的算法一樣。
    上架不滿 days 天：有幾根算幾根、照樣除以 days（研究 vegas_params.py 的 rolling(min_periods=1 天) 也是這樣），
    所以新幣的數字偏低、比較容易被門檻擋掉。以前不滿 days 天回 None，門檻就整個沒作用（2H 上架 21 ~ 30 天的幣）。
    連 1 天都不到才回 None。"""
    n = int(pd.Timedelta(days=days) / BAR[interval])
    if len(df) < int(pd.Timedelta(days=1) / BAR[interval]):
        return None
    tail = df.iloc[-n:]
    return float((tail["volume"] * tail["close"]).sum() / days)


def slot_key(strategy: str, interval: str) -> str:
    """狀態檔 processed 的鍵：維加斯沿用週期名（"2H"），舊狀態檔照樣能讀；其他策略加上策略名。"""
    return interval if strategy == VEGAS else f"{strategy}|{interval}"


def _slot(strategy: str, interval: str) -> str:
    return STRATEGY_TEXT.get(strategy, interval)


def _pslot(pos: dict) -> str:
    return _slot(pos.get("strategy", VEGAS), pos["interval"])


def pos_id(sig: Signal) -> str:
    """持倉 id。維加斯維持舊格式（舊狀態檔的單照樣對得上），其他策略後面加策略名，不會和維加斯撞。"""
    base = f"{sig.symbol}|{sig.interval}|{sig.side}|{int(sig.time.timestamp())}"
    return base if sig.strategy == VEGAS else f"{base}|{sig.strategy}"


def _portions(sig: Signal) -> tuple:
    """每個止盈平多少。沒寫是維加斯的 1/4 × 3；空的清單 = 沒有止盈（下架做空）。"""
    p = sig.exit.get("portions")
    return (0.25, 0.25, 0.25) if p is None else tuple(p)


class PlannedExit(RuntimeError):
    """要移止損但價格已越過新價位（-2021），照計畫改市價平倉：不是故障，推播不寫「管理失敗」。
    done=False：還沒平完，但交易所上有止損、幾秒後會再平。流程和其他錯誤一樣（下一輪結算或重試）。"""

    def __init__(self, text: str, done: bool):
        super().__init__(text)
        self.done = done


class PartialClose(RuntimeError):
    """市價平倉只成交一部分（盤口太薄）。"""


# 價位 / 數量不合單位時幣安回的錯誤：-4014 價格單位、-1111 小數位數、-1013 規格檢查、-4023 數量單位、-4004 低於最小數量。
# 列多了無妨：重抓規格後單位真的變了才會重送
RULE_CODES = (-4014, -1111, -1013, -4023, -4004)


def fetch_filters(client) -> dict[str, Filters]:
    """重抓合約規格；沒有單位的（回應缺欄位）不要，免得蓋掉原本能用的。"""
    return {k: f for k, f in parse_filters(client.exchange_info()).items() if f.step > 0 and f.tick > 0}


def _warn(pos: dict, msg: str) -> None:
    """記一則這輪結束要推播的提醒；同一輪有兩則時都要留。"""
    old = pos.get("warn") or ""
    if msg not in old:  # 一直失敗的話每輪都會來一次，同一句只留一次
        pos["warn"] = f"{old}；{msg}" if old else msg


def signal_from(d: dict) -> Signal:
    return Signal(d["symbol"], d["interval"], d["side"], pd.Timestamp(d["time"], unit="ms", tz="UTC"),
                  d["price"], d["sl"], list(d["tps"]), d["strategy"], d.get("info") or {}, d.get("exit") or {})


class StateCorrupt(RuntimeError):
    """狀態檔壞了而且找不到能用的備份：不能用空狀態開始（已開的倉位會變成沒人管）。"""


def _utc_day() -> str:
    return time.strftime("%Y%m%d", time.gmtime())


def _read_state(path: Path) -> dict:
    """讀狀態檔；不是 JSON 或格式不對就丟 ValueError（UnicodeDecodeError、JSONDecodeError 都是它的子類）。"""
    data = json.loads(path.read_text())
    if not (isinstance(data, dict) and isinstance(data.get("positions", {}), dict)
            and isinstance(data.get("ledger", []), list)):
        raise ValueError("狀態檔格式不對")
    return data


def _write_atomic(path: Path, text: str) -> None:
    """先寫暫存檔、fsync 後才改名：當機或斷電時不會留下寫到一半的檔案。"""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class Store:
    """狀態檔：持倉、已平倉紀錄、每個週期處理到哪根 K 線。每次改完立刻寫檔（先寫暫存檔再改名）。

    壞掉的狀態檔會改名保留（.corrupt-時間），改用最新的備份（.bak-YYYYMMDD，每天第一次存檔時寫一份，留 7 份）；
    發生了什麼放在 notices，由 Trader 啟動時推播。都讀不了就丟 StateCorrupt（原檔不動）。"""

    def __init__(self, path: Path):
        self.path = path
        self.notices: list[str] = []
        self._last: str | None = None  # 上一次寫進去的內容：沒變就不重寫
        self._backup_day = ""
        try:
            data = _read_state(path)
        except FileNotFoundError as e:
            # 有備份卻沒有正式檔：不是第一次啟動（例如還原到一半，壞檔改名後、第一次存檔前又被停掉），不能用空狀態開始
            data = self._recover(e, missing=True) if self.backups() else {}
        except (ValueError, OSError) as e:
            data = self._recover(e)
        self.positions: dict[str, dict] = data.get("positions", {})
        self.ledger: list[dict] = data.get("ledger", [])
        self.processed: dict[str, int] = data.get("processed", {})
        self.setup: list[str] = data.get("setup", [])
        self.leverage: dict[str, int] = data.get("leverage", {})
        # 資金費率過濾掉的單（id -> {kind, text, time}）：網站拿去在訊號上標「資金費率過濾・實盤不做」，只留最近 300 筆
        self.skipped: dict[str, dict] = data.get("skipped", {})
        # 下架做空：since = 第一次啟動的時間（更早的公告不做），seen = 處理過的幣 -> 公告時間（每個幣只做一次，下單前就先記）
        self.delist: dict = data.get("delist") or {}
        # Upbit 開盤做空：known = 看過的韓元市場（第一次啟動時的全部，之後新出現的才算事件）、pending = 還在等 T0 + 60 分鐘的、seen = 處理過的幣安合約
        self.upbit: dict = data.get("upbit") or {}
        self.pool: list[str] = data.get("pool", [])  # 實盤掃描的幣（網站拿去標「不在實盤幣池」）
        # 進場單送出前先記在這裡（id -> {signal, tag, qty, t}），結果確定後拿掉。程式在中途被停掉、或送單結果不明時，
        # 之後用訂單 id 查回來接手；沒有這筆的話重啟會把同一個訊號再買一次，或留下沒人管的倉位
        self.entering: dict[str, dict] = data.get("entering") or {}
        # 上次改用備份開始的時間（毫秒）：在這之前的訊號可能已經做過、只是備份裡沒有，開倉前要先問交易所（見 Trader._done_before_recovery）
        self.recovered: int = int(time.time() * 1000) if self.notices else int(data.get("recovered") or 0)

    def backups(self) -> list[Path]:
        """備份檔，新的在前（檔名帶日期，字串排序就是時間順序）。"""
        return sorted(self.path.parent.glob(self.path.name + ".bak-*"), reverse=True)

    def _recover(self, err: Exception, missing: bool = False) -> dict:
        what = "不見了" if missing else f"壞了（{err}）"
        for bak in self.backups():
            try:
                data = _read_state(bak)
            except (ValueError, OSError):
                continue
            saved = ""
            if not missing:
                kept = self.path.with_name(f"{self.path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")
                self.path.replace(kept)  # 壞檔留著給人看，不覆蓋
                saved = f"，已改名保留為 {kept.name}"
            self.notices.append(
                f"狀態檔 {self.path.name} {what}{saved}，改用備份 {bak.name} 開始。"
                f"備份是那一天第一次存檔時的內容，之後開的倉、平的倉可能不在裡面，請到幣安核對倉位和掛單")
            return data
        raise StateCorrupt(f"狀態檔 {self.path} {what}，也沒有能用的備份"
                           f"（{self.path.name}.bak-*）。不能用空狀態開始，否則已開的倉位會沒人管；原檔沒動，請人工處理")

    def save(self) -> None:
        text = json.dumps({"positions": self.positions, "ledger": self.ledger,
                           "processed": self.processed, "setup": self.setup,
                           "leverage": self.leverage, "skipped": self.skipped, "delist": self.delist, "upbit": self.upbit, "pool": self.pool,
                           **({"recovered": self.recovered} if self.recovered else {}),
                           **({"entering": self.entering} if self.entering else {})}, ensure_ascii=False, indent=1)
        if text == self._last:  # 每分鐘每張單都存一次，沒變就不必重寫
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.path, text)
        self._last = text
        self._daily_backup(text)

    def _daily_backup(self, text: str) -> None:
        day = _utc_day()
        if day == self._backup_day:
            return
        try:
            bak = self.path.with_name(f"{self.path.name}.bak-{day}")
            if not bak.exists():
                _write_atomic(bak, text)
            for old in self.backups()[BACKUPS_KEEP:]:
                old.unlink(missing_ok=True)
            self._backup_day = day
        except OSError as e:  # 備份失敗不能影響交易，明天再試
            print("狀態檔備份失敗:", e, flush=True)


def _trade_url(pos_id: str) -> str:
    from signal_telegram import trade_url  # 放在函式裡：和下面送 Telegram 一樣用到才載入
    return trade_url(pos_id)


class Notifier:
    """推播：呼叫時只放進佇列，由一條背景執行緒照順序送 Telegram（send 每則要睡 1.1 秒、Telegram 慢時一則可能卡 20 秒，
    不能拖住交易迴圈）。stdout 照舊馬上印；sink（測試用）照舊同步。結束前用 flush() 等佇列送完（有上限）。"""
    MAX_QUEUE = 200
    FLUSH_WAIT = 30.0

    def __init__(self, prefix: str, token: str = "", chat_id: str = "", sink=None, alerts_only: bool = False):
        self.prefix, self.token, self.chat_id = prefix, token, chat_id
        # alerts_only：一般通知（進場、止盈、平倉…）只印紀錄、不送 Telegram；只有 alert() 送出的警報照送（測試網用）
        self.alerts_only = alerts_only
        self.sink = sink  # 測試用：收集訊息
        self.links: list[tuple[str, str]] = []  # 測試用：（訊息, 持倉 id），只有帶 link 的
        self._q: queue.Queue = queue.Queue(self.MAX_QUEUE)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._atexit = False

    def __call__(self, text: str, alert: bool = False, link: str | None = None) -> None:
        """link：持倉 id。有的話 Telegram 結尾放那張單的網址（網站會直接打開那張單），沒有的放網站首頁。"""
        msg = f"［{self.prefix}］{text}"
        print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)
        if self.sink is not None:
            self.sink.append(msg)
            if link:
                self.links.append((msg, link))
        elif self.token and self.chat_id and (alert or not self.alerts_only):
            self._enqueue((msg, _trade_url(link)) if link else msg)

    def alert(self, text: str) -> None:
        self(text, alert=True)

    def _enqueue(self, msg) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._worker, name="notifier", daemon=True)
                self._thread.start()
            if not self._atexit:
                atexit.register(self.flush)
                self._atexit = True
        try:
            self._q.put_nowait(msg)
        except queue.Full:  # Telegram 長時間不通：丟掉新的，stdout 紀錄還在
            print("Telegram 佇列已滿，訊息只留在紀錄", flush=True)

    def _worker(self) -> None:
        while True:
            msg = self._q.get()
            try:
                from signal_telegram import send
                send([msg], self.token, self.chat_id)
            except Exception as e:  # 推播失敗不影響交易，也不能讓執行緒死掉
                print("Telegram 失敗:", e, flush=True)
            finally:
                self._q.task_done()

    def flush(self, timeout: float | None = None) -> bool:
        """等佇列送完，最多等 timeout 秒（預設 FLUSH_WAIT）。回傳是否送完。"""
        deadline = time.monotonic() + (self.FLUSH_WAIT if timeout is None else timeout)
        while self._q.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.05)
        return self._q.unfinished_tasks == 0


class Outage:
    """連續失敗超過 grace 秒才推一次警報，恢復時推一次「已恢復」（含中斷多久）；同一段中斷不重複推。
    Telegram 不在幣安上，所以幣安封鎖期間也推得出去。"""

    def __init__(self, label: str, notify, grace: float = OUTAGE_GRACE):
        self.label, self.grace = label, grace
        self.notify = getattr(notify, "alert", notify)  # 警報走 alert()：測試網只推警報時照送
        self.since: float | None = None
        self.reason = ""
        self.alerted = False

    def fail(self, reason: str, now: float) -> None:
        if self.since is None:
            self.since = now
        self.reason = reason
        if not self.alerted and now - self.since >= self.grace:
            self.alerted = True
            self.notify(f"警報：交易程式{self.label}已超過 {self.grace / 60:.0f} 分鐘"
                        f"（{time.strftime('%H:%M', time.gmtime(self.since))} UTC 起）：{reason}")

    def ok(self, now: float) -> None:
        if self.since is not None and self.alerted:
            mins = int((now - self.since) // 60)
            dur = f"{mins // 60} 小時 {mins % 60} 分鐘" if mins >= 60 else f"{mins} 分鐘"
            self.notify(f"已恢復：{self.label}，中斷了 {dur}")
        self.since, self.reason, self.alerted = None, "", False


def _clean_err(e) -> str:
    """錯誤文字拿掉網址參數（時間戳、簽章）和物件位址：每次都不同，會讓「同樣的錯誤只推一次」失效，簽章也不該進推播。"""
    return re.sub(r" at 0x[0-9a-fA-F]+", "", re.sub(r"(/[\w/.-]+)\?[^\s)'\"]+", r"\1", str(e)))


def _pair(sym: str) -> str:
    return sym.replace("USDT", "/USDT")


def _side_text(side: str) -> str:
    return "做多" if side == LONG else "做空"


class Trader:
    def __init__(self, cfg: Config, data: BinanceFutures, broker, notify: Notifier, filters: dict[str, Filters],
                 stream=None, announcements=None, upbit_feed=None):
        self.cfg = cfg
        self.stream = stream      # 帳戶推播（stream.UserStream）：只用來叫醒主迴圈；None = 只輪詢
        self.data = data          # 行情（正式站）
        self.broker = broker
        self.notify = notify
        self.filters = filters    # 下單的那個交易所（測試網 / 正式站）有的合約
        try:
            self.store = Store(cfg.state_dir / f"{cfg.mode}.json")
        except StateCorrupt as e:
            self._abort_corrupt(e)
        if hasattr(broker, "checkpoint"):
            broker.checkpoint = self._checkpoint
        if hasattr(broker, "filters"):
            broker.filters = filters  # 同一份：下單被拒時重抓的規格，之後的進場也用
        self._audit_at = 0.0  # 上次比對倉位的時間（秒）
        self._clock = time.time  # 測試可以換掉
        self._wait = lambda ev, t: ev.wait(t)  # 等推播事件（測試換成假的，不真的睡）
        self._sleep = time.sleep
        self._idle_ev = threading.Event()      # 沒有推播時拿來等的（永遠不會被設）
        self._poll = cfg.poll
        self._last_pass = 0.0
        self._urgent = 0  # 連續幾輪有倉位要趕快重試（見 _needs_retry）
        self._stream_announced = False
        self._stream_out = Outage("即時推送", notify)
        self._manage_out = Outage("無法管理持倉", notify)
        self._loop_out = Outage("主迴圈無法正常執行", notify)
        self.announcements = announcements or (delist_short.Feed() if cfg.delist_short or cfg.upbit_short else None)
        self.upbit_feed = upbit_feed or (upbit_listing.Feed() if cfg.upbit_short else None)
        self._upbit_out = Outage("讀不到或看不懂 Upbit 市場清單，Upbit 開盤做空暫停開新倉（已開的倉位照常管理）", notify)
        self._upbit_next = 0.0      # 下一次看 Upbit 的時間（Unix 秒）
        self._upbit_ready = False   # 啟動後成功讀過 Upbit（印一行紀錄用）
        self._delist_out = Outage("讀不到或看不懂幣安下架公告，下架做空暫停開新倉（已開的倉位照常管理）", notify)
        self._delist_next = 0.0     # 下一次看公告的時間（Unix 秒）
        self._delist_refresh = 0.0  # 上次重查合約結算時間
        self._delist_ready = False  # 啟動後成功讀過公告（印一行紀錄用）
        self.last_loop: float | None = None
        self.last_manage_ok: float | None = None
        off = {n for n, on in ((ENGULF, cfg.engulf), (NEW_LISTING, cfg.new_listing)) if not on}
        self.slots = [(n, iv) for n, iv in SLOTS if n not in off]
        self.strategies = {n: get(n) for n, _ in self.slots if n != NEW_LISTING}
        self.symbols = {}
        self._coins_month: str | None = None
        self._coins_warned: str | None = None
        self._breadth: tuple[float, float | None, int] | None = None  # (查詢時間, 負費率占比, 幣數)
        if cfg.auto_coins:
            self.refresh_coins(announce=False)
        else:
            self._set_coins(cfg.coins)

    def _set_coins(self, coins: list[str]) -> None:
        listed = set(self.filters)
        self.symbols = {}
        for coin in coins:
            sym = binance_perp_for(coin, listed)
            if sym and sym not in self.symbols:
                self.symbols[sym] = coin
        self.store.pool = sorted(self.symbols)

    def refresh_coins(self, announce: bool = True) -> None:
        """每月更新要掃描的幣（市值前 100 名）。已經有的持倉不受影響，照常管理到出場。"""
        path = self.cfg.state_dir / "universe.json"
        try:
            cached = json.loads(path.read_text())
        except (OSError, ValueError):
            cached = None
        rec = monthly_top(cached, now=datetime.fromtimestamp(self._clock(), timezone.utc))
        if rec["status"] == "fresh":
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")  # 測試網和實盤共用這個檔
                tmp.write_text(json.dumps({k: rec[k] for k in ("month", "coins", "fetched_at")}, ensure_ascii=False))
                os.replace(tmp, path)
            except OSError as e:
                print(f"幣種名單存不了：{e}", flush=True)
        if rec["status"] in ("stale", "fallback"):
            month = datetime.fromtimestamp(self._clock(), timezone.utc).strftime("%Y-%m")
            if self._coins_warned != month:
                self._coins_warned = month
                what = f"沿用 {rec['month']} 的名單" if rec["status"] == "stale" else "用內建的備用名單"
                self.notify(f"市值前 100 名抓不到（{rec.get('error')}），{what}，之後會再試")
        if rec["month"] == self._coins_month and self.symbols:
            return
        old = set(self.symbols)
        self._set_coins(rec["coins"])
        self._coins_month = rec["month"]
        if announce and old:
            new = set(self.symbols)
            add, gone = sorted(new - old), sorted(old - new)
            if add or gone:
                names = lambda xs: "、".join(_pair(x) for x in xs) or "無"
                self.notify(f"幣種名單每月更新（市值前 100 名，{len(new)} 個）：新增 {names(add)}；"
                            f"移除 {names(gone)}（已有的持倉照常管理）")

    def _checkpoint(self) -> None:
        """下單 / 撤單請求送出前存檔。存不了（磁碟滿）只印出來：不能因此不送保護用的單。"""
        try:
            self.store.save()
        except Exception as e:
            print("送單前存檔失敗:", e, flush=True)

    def _abort_corrupt(self, err: StateCorrupt) -> None:
        """狀態檔壞了又沒備份：推播後結束。systemd 每 30 秒重開一次，同一個壞檔只推一次（記在 .alerted）。"""
        path = self.cfg.state_dir / f"{self.cfg.mode}.json"
        mark = path.with_name(path.name + ".alerted")
        try:
            stamp = str(path.stat().st_mtime_ns) if path.exists() else "missing"
            seen = mark.exists() and mark.read_text() == stamp
        except OSError:
            stamp, seen = "", False
        if seen:
            print(f"啟動中止：{err}", flush=True)
        else:
            self.notify(f"啟動中止：{err}")
            try:
                mark.write_text(stamp)
            except OSError:
                pass
        getattr(self.notify, "flush", lambda: None)()
        raise SystemExit(f"啟動中止：{err}") from err

    # ---------- 進場 ----------
    def paused(self) -> bool:
        """pause 檔暫停所有模式，pause-<mode>（pause-live、pause-testnet）只暫停那個模式。"""
        d = self.cfg.state_dir
        return (d / "pause").exists() or (d / f"pause-{self.cfg.mode}").exists()

    def due(self, now: pd.Timestamp) -> list[str]:
        """這次要處理的（策略, 週期）的 processed 鍵（維加斯就是週期名）：收盤時間比上次處理的新。
        第一次啟動只記下時間、不開單（避免開到舊訊號）。"""
        out = []
        for name, iv in self.slots:
            key = slot_key(name, iv)
            t = int(bar_close(now, iv).timestamp() * 1000)
            last = self.store.processed.get(key)
            if last is None:
                self.store.processed[key] = t
            elif t > last:
                out.append(key)
        self.store.save()
        return out

    def find_signals(self, interval: str, close: pd.Timestamp, strategy: str = VEGAS) -> list[Signal]:
        if self.cfg.auto_coins:
            self.refresh_coins()
        give_up = self._clock() + SCAN_BUDGET
        def one(sym):
            if self._clock() > give_up:
                return None
            try:
                df = self.data.klines(sym, interval, self.cfg.bars)
            except Exception as e:
                print(f"{sym} {interval} K 線失敗: {e}", flush=True)
                return None  # None = 抓不到（和「沒訊號」的 [] 分開）
            closed = df[df["time"] + BAR[interval] <= close].reset_index(drop=True)
            if len(closed) < 250 or closed["time"].iloc[-1] + BAR[interval] != close:
                return []
            sigs = [s for s in self.strategies[strategy].scan(closed, sym, interval, start=len(closed) - 1)
                    if s.time == close]
            if sigs:
                adv = daily_turnover(closed, interval)
                for s in sigs:
                    s.info = {**(s.info or {}), "adv_usdt": adv}
            return sigs
        def scan(syms):
            with ThreadPoolExecutor(4) as ex:
                jobs = [ex.submit(one, x) for x in syms]
                while wait_futures(jobs, timeout=SCAN_MANAGE_EVERY).not_done:  # 正常幾秒就抓完，不會走到這裡
                    self._manage_in_scan()
                return [(x, j.result()) for x, j in zip(syms, jobs)]
        res = scan(list(self.symbols))
        failed = [sym for sym, r in res if r is None]
        if failed and self._clock() <= give_up:  # 抓不到的幣補抓一次，不然這根的訊號就永遠漏掉了
            time.sleep(RETRY_PAUSE)
            retry = dict(scan(failed))
            res = [(sym, retry.get(sym, r)) for sym, r in res]
            failed = [sym for sym, r in res if r is None]
        if failed:  # 還是抓不到：這根照樣記成已處理（不無限重掃），但要讓人知道漏了誰
            names = "、".join(_pair(x) for x in failed[:5]) + ("…" if len(failed) > 5 else "")
            self.notify(f"{_slot(strategy, interval)} 掃描有 {len(failed)} 個幣抓不到 K 線，這根的訊號可能漏掉：{names}")
        found = [s for _, batch in res for s in batch or []]
        return sorted(found, key=lambda s: s.symbol)

    def _manage_in_scan(self) -> None:
        """掃描卡住（K 線逾時）時先管理持倉：補止損、移保本不能等掃描。和平常的管理在同一條執行緒，不會同時跑兩份；
        掃描的執行緒只抓 K 線，不碰持倉記錄。出錯不能讓掃描中斷。"""
        try:
            self.step_manage(pd.Timestamp(self._clock(), unit="s", tz="UTC"))
        except Exception as e:
            print("本輪失敗（掃描中的持倉管理）:", _clean_err(e), flush=True)

    def find_new_listings(self, close: pd.Timestamp) -> list[Signal]:
        """剛好上架滿 1 天的新幣。名單看正式站的 exchangeInfo；抓不到就丟例外，下一輪再試（這根還沒記成已處理）。"""
        syms = new_listing.candidates(self.data.exchange_info(), int(close.timestamp() * 1000))
        sigs, failed = [], []
        managed = self._clock()
        for sym in syms:
            for attempt in (0, 1):
                if self._clock() - managed > SCAN_MANAGE_EVERY:
                    self._manage_in_scan()
                    managed = self._clock()
                try:
                    sig = new_listing.signal_at(sym, self.data.klines(sym, new_listing.INTERVAL, 12), close)
                except Exception as e:
                    print(f"{sym} 新幣 K 線失敗: {e}", flush=True)
                    if attempt:
                        failed.append(sym)
                    else:
                        self._sleep(RETRY_PAUSE)
                    continue
                if sig:
                    sigs.append(sig)
                break
        if failed:
            self.notify(f"新幣做空掃描有 {len(failed)} 個幣抓不到 K 線，可能漏掉：{'、'.join(map(_pair, failed[:5]))}")
        if not sigs:
            return []
        late = self._clock() - close.timestamp()
        if late > NEW_LISTING_LATE:
            for sig in sigs:
                self._mark_skip(sig, "late", f"晚了 {late / 60:.0f} 分鐘才掃到")
            self.notify(f"新幣做空：{'、'.join(_pair(s.symbol) for s in sigs)} 晚了 {late / 60:.0f} 分鐘才掃到，不追")
            return []
        # 新幣是程式啟動之後才上架的：下單規格要重抓（從下單的那個交易所，測試網可能還沒有這個幣）
        self.filters.update(parse_filters((getattr(self.broker, "client", None) or self.data).exchange_info()))
        out = []
        for sig in sigs:
            if sig.symbol in self.filters:
                out.append(sig)
            else:
                self._mark_skip(sig, "unlisted", "下單的交易所沒有這個合約")
                self.notify(f"{_pair(sig.symbol)} 新幣做空，不做：{LABEL.get(self.cfg.mode, self.cfg.mode)}沒有這個合約",
                            link=pos_id(sig))
        return out

    # ---------- 下架做空 ----------
    def poll_delist(self) -> None:
        """看一次幣安公告（idle 等待時約每分鐘一次，不必等整輪持倉管理）。任何錯誤都不影響其他策略；
        讀不到、格式變了就不開倉，超過 10 分鐘推播警報。"""
        t = self._clock()
        self._delist_next = t + DELIST_POLL
        try:
            self._delist_scan(int(t * 1000))
        except Exception as e:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), f"下架公告這次沒處理完，稍後再試：{e}", flush=True)
            self._delist_out.fail(str(e), self._clock())
        else:
            self._delist_out.ok(self._clock())

    def _delist_scan(self, now: int) -> None:
        book = self.store.delist
        arts = self.announcements.articles(now)
        if not self._delist_ready:
            self._delist_ready = True
            print(time.strftime("%Y-%m-%d %H:%M:%S"), f"下架公告讀取正常：{len(arts)} 則，最新一則 "
                  f"{pd.Timestamp(max(a['release'] for a in arts), unit='ms'):%Y-%m-%d %H:%M} UTC", flush=True)
        if "since" not in book:  # 第一次啟動：在這之前的公告一律不做
            book.update({"since": now, "seen": {}, "done": []})
            self.store.save()
        error = None
        for a in sorted(arts, key=lambda a: a["release"]):
            if a["release"] <= book["since"] or a["code"] in book["done"]:
                continue
            coins = delist_short.strict_coins(a["title"])
            if coins == []:  # 合約、槓桿、交易對之類的公告
                continue
            due = a["release"] + delist_short.DELAY
            if coins and now < due:
                self._delist_next = min(self._delist_next, due / 1000)
                continue
            try:
                self._delist_notice(a, coins, arts, now)
            except Exception as e:  # 還沒記成處理過：下一次再試，直到超過 60 分鐘；其他公告照常處理
                error = error or e
        if error:
            raise error

    def _delist_notice(self, a: dict, coins: list[str] | None, arts: list[dict], now: int) -> None:
        """處理一則滿 5 分鐘的現貨下架公告。所有查詢都成功才記成處理過，記完才下單：重啟或出錯都不會重複開倉。"""
        ds, book = delist_short, self.store.delist
        head = f"幣安公告下架（{a['title'][:80]}）"

        def done(text: str = "") -> None:
            book["done"] = (book["done"] + [a["code"]])[-200:]
            self.store.save()
            if text:
                self.notify(f"{head}：{text}")

        if coins is None:
            return done("標題格式沒見過，下架做空不猜是哪個幣、不開倉，請自己看一下公告")
        late = now - a["release"]
        if late > ds.LATE:
            return done(f"公告後 {late / ds.MIN:.0f} 分鐘才處理到，不追")
        body = self.announcements.body(a["code"])
        why = ds.body_problem(coins, body)
        if why:
            return done(f"{why}，和預期的格式不同，下架做空不開倉，請自己看一下公告")
        if ds.is_swap(body):
            return done("公告支援換幣／改名，照規則不做")
        # 30 天內合約已先公告下架的幣不做（和回測一樣；這種合約多半也禁止開新倉）
        prior = " ".join(self.announcements.body(b["code"]) for b in arts
                         if ds.is_futures_delist(b["title"]) and 0 < a["release"] - b["release"] < ds.PRIOR)
        info = {s["symbol"]: s for s in self.data.exchange_info()["symbols"]}
        client = getattr(self.broker, "client", None) or self.data
        venue_info = info if client is self.data else {s["symbol"]: s for s in client.exchange_info()["symbols"]}
        filters = parse_filters({"symbols": list(venue_info.values())})
        settle = ds.times(ds.SETTLE, body)
        ban = min(ds.times(ds.NO_OPEN, body), default=None)
        plans, skips = [], []
        for c in coins:
            sym = ds.perp(c, info)
            if not sym:
                skips.append(f"{c} 沒有交易中的合約")
            elif sym in book["seen"]:
                skips.append(f"{c} 已經處理過")
            elif re.search(rf"\b{sym}\b", prior):
                skips.append(f"{c} 合約 30 天內已先公告下架")
            elif sym not in filters:
                skips.append(f"{c} 在{LABEL.get(self.cfg.mode, self.cfg.mode)}沒有這個合約")
            elif ban is not None and now >= ban:
                skips.append(f"{c} 合約已禁止開新倉")
            else:
                exit_at = ds.exit_time(now, [info[sym].get("deliveryDate"), venue_info[sym].get("deliveryDate"), *settle])
                if exit_at - now < ds.HOUR:
                    skips.append(f"{c} 合約太快結算")
                else:
                    plans.append(ds.signal(sym, self.data.price(sym), a["release"], now, exit_at))
        for sig in plans:
            book["seen"][sig.symbol] = a["release"]
        done(f"做空 {'、'.join(_pair(s.symbol) for s in plans) or '無'}" + (f"；不做：{'；'.join(skips)}" if skips else ""))
        self.filters.update({s.symbol: filters[s.symbol] for s in plans})
        for sig in plans:
            try:
                self.try_open(sig)
            except Exception as e:  # 已經記成處理過，不會重試：一定要讓人知道
                self.notify(f"{_pair(sig.symbol)} 下架做空開倉流程出錯，不會重試，請到幣安確認有沒有倉位：{e}",
                            link=pos_id(sig))

    # ---------- Upbit 開盤做空 ----------
    def poll_upbit(self) -> None:
        """看一次 Upbit 的韓元市場清單（idle 等待時約每分鐘一次）。任何錯誤都不影響其他策略；
        讀不到、格式不對就不開倉，超過 10 分鐘推播警報。"""
        t = self._clock()
        self._upbit_next = t + UPBIT_POLL
        try:
            self._upbit_scan(int(t * 1000))
        except Exception as e:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), f"Upbit 市場清單這次沒處理完，稍後再試：{e}", flush=True)
            self._upbit_out.fail(str(e), self._clock())
        else:
            self._upbit_out.ok(self._clock())

    def _upbit_scan(self, now: int) -> None:
        ub, book = upbit_listing, self.store.upbit
        bases = self.upbit_feed.krw_bases()
        if not self._upbit_ready:
            self._upbit_ready = True
            print(time.strftime("%Y-%m-%d %H:%M:%S"), f"Upbit 市場清單讀取正常：{len(bases)} 個韓元市場", flush=True)
        if "known" not in book:  # 第一次啟動：現有的市場一律不做，之後新出現的才算
            book.update({"since": now, "known": sorted(bases), "pending": {}, "seen": {}})
            self.store.save()
            return
        new = sorted(bases - set(book["known"]))
        if new:  # 先記起來再處理：重啟不會把同一個市場當成又一個新事件
            book["known"] = sorted(set(book["known"]) | bases)
            book["pending"].update({b: {"seen": now} for b in new})
            self.store.save()
        error = None
        for base, st in sorted(book["pending"].items(), key=lambda kv: kv[1]["seen"]):
            try:
                self._upbit_event(base, st, now)
            except Exception as e:  # 還沒記成處理過：下一次再試，直到過了追單期限；其他市場照常處理
                error = error or e
        if error:
            raise error

    def _upbit_event(self, base: str, st: dict, now: int) -> None:
        """一個新出現的韓元市場：查第一根 1 分 K 當 T0，T0 + 60 分鐘市價做空。所有查詢都成功才記成處理過，記完才下單。"""
        ub, ds, book = upbit_listing, delist_short, self.store.upbit
        head = f"Upbit 新開韓元市場 {base}"

        def done(text: str = "") -> None:
            book["pending"].pop(base, None)
            self.store.save()
            if text:
                self.notify(f"{head}：{text}")

        if "t0" not in st:
            try:
                t0 = self.upbit_feed.first_candle(base, now)
            except ub.TooOld:  # 不是剛開的市場（例如下架後重新上架、清單暫時缺漏）：只算這個市場不做，不算 Upbit 故障
                return done("不是剛開的市場（第一根 K 線太舊），不做")
            except Exception as e:  # 同一個市場一直查不到（例如列出後又被撤掉，K 線回 404）：超過 24 小時就放棄，免得永遠卡在待處理、一直報故障
                if now - st["seen"] > ub.GIVE_UP:
                    return done(f"超過 24 小時一直查不到第一根 K 線（{e}），放棄")
                raise
            if t0 is None:  # 市場列出來了但還沒開始交易
                if now - st["seen"] > ub.GIVE_UP:
                    return done("列出來超過 24 小時還沒有成交，放棄")
                return
            st["t0"] = t0
            self.store.save()
        t0, due = st["t0"], st["t0"] + ub.DELAY
        if now < due:
            self._upbit_next = min(self._upbit_next, due / 1000)
            return
        if now - due > ub.LATE:
            return done(f"開盤時間 {time.strftime('%m-%d %H:%M', time.gmtime(t0 / 1000))} UTC，已過了 {(now - due) / ub.MIN:.0f} 分鐘才處理到，不追")
        if base in ub.STABLE_WRAP:
            return done("穩定幣或包裝幣，不做")
        info = {s["symbol"]: s for s in self.data.exchange_info()["symbols"]}
        sym = ub.perp(base, info, t0)
        if not sym:
            return done("幣安沒有上架滿 14 天的交易中永續合約，不做")
        arts = self.announcements.articles(now)  # 讀不到就丟錯誤，下次再試（寧可不做，不能漏掉這條規則）
        if min(a["release"] for a in arts) > t0 - ub.PRIOR:
            return done("幣安下架公告清單沒有涵蓋到開盤前 30 天，查不了「有沒有下架公告」，不做")
        if ub.delisted_before(base, t0, arts, ds):
            return done("開盤前 30 天內有幣安現貨下架公告，不做")
        if sym in book["seen"]:
            return done("這個合約已經處理過")
        client = getattr(self.broker, "client", None) or self.data
        venue_info = info if client is self.data else {s["symbol"]: s for s in client.exchange_info()["symbols"]}
        filters = parse_filters({"symbols": list(venue_info.values())})
        if sym not in filters:
            return done(f"在{LABEL.get(self.cfg.mode, self.cfg.mode)}沒有 {_pair(sym)} 這個合約，不做")
        exit_at = ds.exit_time(now, [info[sym].get("deliveryDate"), venue_info[sym].get("deliveryDate")])
        if exit_at - now < ub.MIN_LEFT:
            return done(f"{_pair(sym)} 合約太快結算，不做")
        sig = ub.signal(sym, self.data.price(sym), t0, exit_at)
        book["seen"][sym] = t0
        done(f"T0 {time.strftime('%m-%d %H:%M', time.gmtime(t0 / 1000))} UTC，做空 {_pair(sym)}")
        self.filters[sym] = filters[sym]
        try:
            self.try_open(sig)
        except Exception as e:  # 已經記成處理過，不會重試：一定要讓人知道
            self.notify(f"{_pair(sym)} Upbit 開盤做空開倉流程出錯，不會重試，請到幣安確認有沒有倉位：{e}", link=pos_id(sig))

    def step_delist_exits(self, now: pd.Timestamp) -> None:
        """下架做空的持倉：定期重查合約結算時間（公告後才排定或提前都可能），平倉時間只會往前改、不會往後延。"""
        held = [p for p in self.store.positions.values() if p.get("strategy") in (DELIST, UPBIT)]
        t = self._clock()
        if not held or t - self._delist_refresh < DELIST_REFRESH:
            return
        client = getattr(self.broker, "client", None) or self.data
        info = {s["symbol"]: s for s in client.exchange_info()["symbols"]}
        self._delist_refresh = t
        for p in held:
            exit_at = delist_short.exit_time(p["opened"], [(info.get(p["symbol"]) or {}).get("deliveryDate")])
            if exit_at < p.get("exit_at", 1 << 62):
                p["exit_at"] = exit_at
                self.notify(f"{_pair(p['symbol'])} {_pslot(p)}：合約結算時間有變，最晚平倉時間改成 "
                            f"{time.strftime('%m-%d %H:%M', time.gmtime(exit_at / 1000))} UTC", link=p["id"])
        self.store.save()

    def blocked(self, sig: Signal) -> str:
        for p in self.store.positions.values():
            if p["symbol"] != sig.symbol:
                continue
            if p["interval"] == sig.interval and p.get("strategy", VEGAS) == sig.strategy:
                return f"{_pair(sig.symbol)} {_slot(sig.strategy, sig.interval)} 已有{_side_text(p['side'])}單"
        for rec in self.store.entering.values():  # 進場單送出後還沒確定結果的：也算占著這個位置
            old = rec["signal"]
            if old["symbol"] == sig.symbol and old["interval"] == sig.interval and old.get("strategy", VEGAS) == sig.strategy:
                return f"{_pair(sig.symbol)} {_slot(sig.strategy, sig.interval)} 有一張進場單還在確認結果"
        return ""

    def _resolve_entering(self) -> int:
        """進場單送出後沒有記到結果（程式被停掉、送單結果不明）：用訂單 id 到交易所查，查到就接手管理。回傳接手了幾張。"""
        adopted = 0
        adopt = getattr(self.broker, "adopt_entry", None)
        for pid, rec in list(self.store.entering.items()):
            sig = signal_from(rec["signal"])
            if adopt is None:
                self.store.entering.pop(pid)
                continue
            # 合約規格用送單當時記下的：幣安把合約改成結算中、暫停交易後 filters 裡就沒有它，倉位卻可能還在；
            # 送單後規格才改的話，數量也不合新單位（掛止損被拒時由 _adopt_rules 換成新的）
            f = Filters(step=rec["step"], min_qty=0.0, max_qty=1e18, tick=rec["tick"], min_notional=0.0)
            head = f"{_pair(sig.symbol)} {_slot(sig.strategy, sig.interval)} {_side_text(sig.side)}"
            try:
                past = float(rec.get("t") or 0) * 1000 < self.store.recovered and self.broker.finished_entry(rec, sig, self.store)
                if past:  # 備份裡的舊記錄，那張單後來多半已經結束：不接手、不送任何單
                    self.store.entering.pop(pid)
                    self.store.save()
                    self.notify(f"{head}：{past}", link=pid)
                    continue
                # 剛送出的單幾秒內查不到還不能斷定沒下成（馬上重啟也一樣：時間記在存檔裡）
                fresh = time.time() - float(rec.get("t") or 0) < ENTRY_LOOKUP_GRACE
                state, pos = adopt(rec, sig, f, fresh)
            except Exception as e:
                print(time.strftime("%Y-%m-%d %H:%M:%S"), f"{head}：進場單的結果還查不到，幾秒後再查（{_clean_err(e)}）", flush=True)
                if isinstance(e, BinanceError) and e.status == 418:
                    return adopted
                continue
            if state == "wait":
                continue
            self.store.entering.pop(pid)
            if state == "pos":
                adopted += 1
                pos["base_usdt"], pos["risk_mult"] = rec.get("base_usdt"), rec.get("risk_mult", 1.0)
                self.store.positions[pos["id"]] = pos
                self.store.save()
                what = "限價進場單" if pos.get("pending") else f"已成交 {pos['qty']} @ {pos['entry']:.6g}"
                then = ("" if pos.get("pending") else "；成交太少分不出止盈，平掉不做" if pos.get("abandon")
                        else "，止損和止盈馬上補齊")
                self.notify(f"{head}：用訂單編號查到上次送出的進場單（{what}），接手管理{then}", link=pid)
            else:
                self.store.save()
                if rec.get("unknown"):
                    self.notify(f"{head}：已確認上次結果不明的進場單沒有下成（交易所查無此單），這張不做", link=pid)
                elif sig.strategy in (NEW_LISTING, DELIST, UPBIT):  # 這幾種不會重掃補回來
                    self.notify(f"{head}：上次的進場單沒有送到交易所（程式當時被停掉），這張不做", link=pid)
                else:
                    print(time.strftime("%Y-%m-%d %H:%M:%S"), f"{head}：上次的進場單沒有送到交易所", flush=True)
        return adopted

    def _nag_entering(self) -> None:
        """進場單的結果一直查不出來：送出 10 分鐘後推播，之後每小時一次，直到查清楚。只提醒，不送任何單。"""
        now = time.time()
        for pid, rec in self.store.entering.items():
            age = now - float(rec.get("t") or 0)
            if age < ENTERING_ALERT_AFTER or now - float(rec.get("nag_at") or 0) < ENTERING_ALERT_EVERY:
                continue
            rec["nag_at"] = now
            self._checkpoint()  # 重啟後不馬上再推一次
            sig = signal_from(rec["signal"])
            self.notify(f"{_pair(sig.symbol)} {_slot(sig.strategy, sig.interval)} {_side_text(sig.side)}：進場單送出 "
                        f"{age / 60:.0f} 分鐘了還查不出結果（注意）。交易所上可能有 {sig.symbol} {sig.side} 的倉位或掛單卻沒有止損，"
                        f"請到幣安檢查（client id {rec['tag']}l / {rec['tag']}e）；程式會繼續查", link=pid)

    def step_entries(self, now: pd.Timestamp) -> None:
        if self._resolve_entering():  # 剛接手的單可能沒有止損：先管理（補止損），不等整輪掃描
            self.step_manage(now)
        by_key = {slot_key(n, iv): (n, iv) for n, iv in self.slots}
        for key in self.due(now):
            name, iv = by_key[key]
            close = bar_close(now, iv)
            sigs = self.find_new_listings(close) if name == NEW_LISTING else self.find_signals(iv, close, name)
            # 沒訊號也印一行，看紀錄就知道每根收盤都有掃（不推 Telegram）
            print(time.strftime("%Y-%m-%d %H:%M:%S"),
                  f"{_slot(name, iv)} 收盤 {close:%m-%d %H:%M} UTC 掃描完成：{len(sigs)} 個訊號，持倉 {len(self.store.positions)} 張",
                  flush=True)
            for sig in sigs:
                self.try_open(sig)
            if any(not r.get("unknown") for r in self.store.entering.values()):
                continue  # 重啟前送出的進場單還在確認：先不記「已處理」，確認沒下成的話下一輪重掃才補得回來
            self.store.processed[key] = int(close.timestamp() * 1000)
            self.store.save()

    def market_neg_funding(self) -> tuple[float | None, int]:
        """幣池裡最近一次已結算的資金費率為負的比例（5 分鐘內重用）。查不到或不到 20 個幣回 (None, 幣數)。"""
        now = time.time()
        if self._breadth is None or now - self._breadth[0] > 300:
            try:
                rates = self.data.funding_rates()
                vals = [rates[s] for s in self.symbols if s in rates]
                share = (sum(v < 0 for v in vals) / len(vals)) if len(vals) >= 20 else None
                self._breadth = (now, share, len(vals))
            except Exception as e:  # 查不到不擋單；失敗也記 60 秒，同一輪好幾張空單不會各自再翻好幾頁（端點有次數限制）
                print(time.strftime("%Y-%m-%d %H:%M:%S"), f"全市場資金費率查詢失敗，照做（{e}）", flush=True)
                # 用查完的時間記：逾時一次就要幾十秒，用查詢前的時間記的話 60 秒一下就過了（壓力測試找到的）
                self._breadth = (time.time() - 240, None, 0)
        return self._breadth[1], self._breadth[2]

    def _mark_skip(self, sig: Signal, kind: str, text: str) -> None:
        """記下沒開單的原因（kind：dup 已有持倉、adv 成交額、funding 單幣資金費率、breadth 全市場資金費率、
        paused 暫停、cap 持倉上限、size 下單量、balance 讀不到餘額），網站依 kind 標在訊號旁。"""
        self.store.skipped[pos_id(sig)] = {"kind": kind, "text": text, "time": int(time.time() * 1000)}
        for k in list(self.store.skipped)[:-300]:
            del self.store.skipped[k]
        self.store.save()

    def _rules_changed(self, e: Exception, symbol: str, used: Filters) -> bool:
        """進場單因為價格 / 數量單位被明確拒絕（沒有成交）：重抓規格，真的變了才回 True。"""
        if not (isinstance(e, BinanceError) and e.code in RULE_CODES and hasattr(self.broker, "fresh_rules")):
            return False
        try:
            self.broker.fresh_rules(symbol)
        except BinanceError:  # 被封、被限流
            return False
        return self.filters[symbol] != used

    def try_open(self, sig: Signal, again: bool = False) -> None:
        pid = pos_id(sig)
        # 同一個訊號已經處理過（進場單還在確認、已經是持倉、或已經平倉結案）：重掃到也不再做，也不推「不做」。
        # 重啟後、或有進場單還在確認時，同一根 K 線會重掃
        if pid in self.store.entering or pid in self.store.positions or any(x.get("id") == pid for x in self.store.ledger[-200:]):
            return
        head = f"{_pair(sig.symbol)} {_slot(sig.strategy, sig.interval)} {_side_text(sig.side)}訊號 @ {sig.price:.6g}"
        reason = self.blocked(sig)
        kind = "dup" if reason else ""
        adv = (sig.info or {}).get("adv_usdt")
        min_adv = {ENGULF: self.cfg.engulf_min_adv, NEW_LISTING: 0.0, DELIST: 0.0, UPBIT: 0.0}.get(sig.strategy, self.cfg.min_adv)
        if not reason and min_adv > 0 and adv is not None and adv < min_adv:
            reason = f"近 30 天日均成交額 {adv / 1e4:,.0f} 萬 U，低於門檻 {min_adv / 1e4:,.0f} 萬 U"
            kind = "adv"
        if not reason and self.cfg.skip_neg_funding_short and sig.strategy == VEGAS and sig.side != LONG:
            try:
                rate = self.data.last_funding_rate(sig.symbol)
            except Exception as e:  # 查不到不擋單（和研究一樣，缺資料的單照做），只印紀錄
                print(time.strftime("%Y-%m-%d %H:%M:%S"), f"{head}：資金費率查詢失敗，照做（{e}）", flush=True)
                rate = None
            if rate is not None and rate < 0:
                reason = f"資金費率 {rate * 100:.4f}% 為負（空單擁擠）"
                kind = "funding"
        if not reason and self.cfg.market_neg_funding_max > 0 and sig.strategy == VEGAS and sig.side != LONG:
            share, n = self.market_neg_funding()
            if share is not None and share >= self.cfg.market_neg_funding_max:
                reason = (f"全市場 {share:.0%} 的幣資金費率為負（{n} 個幣，門檻 {self.cfg.market_neg_funding_max:.0%}），"
                          f"空單普遍擁擠")
                kind = "breadth"
        if not reason and self.paused():
            reason = f"已暫停開新倉（pause 或 pause-{self.cfg.mode} 檔存在）"
            kind = "paused"
        # 進場中（結果還沒確定）的也占名額：可能已經成交
        if not reason and not can_open(len(self.store.positions) + len(self.store.entering), self.cfg.rules):
            reason = f"同時持倉已達上限 {self.cfg.rules.max_open} 張"
            kind = "cap"
        if reason:
            self._mark_skip(sig, kind, reason)
            self.notify(f"{head}，不做：{reason}", link=pos_id(sig))
            return
        mult = risk_multiplier(self.store.ledger, self.cfg.rules)
        try:
            equity = self.broker.equity(self.store)
        except Exception as e:  # 讀不到餘額也不能讓整輪掃描中斷（沒存「已處理」會每 30 秒重掃一次）
            self._mark_skip(sig, "balance", f"讀不到帳戶餘額（{e}）")
            self.notify(f"{head}，不做：讀不到帳戶餘額（{e}）", link=pos_id(sig))
            return
        f = rules = self.filters[sig.symbol]
        if sig.strategy in (NEW_LISTING, DELIST, UPBIT):  # 倉位約 5 U，剛好在最小名目金額：留 5%，收盤到下單之間跌一點才不會被拒（-4164）
            f = replace(f, min_notional=f.min_notional * 1.05)
        size, why = plan_size(equity, self.cfg.risk * mult, sig.price, sig.sl, f,
                              _portions(sig), self.cfg.max_risk)
        if size is None:
            self._mark_skip(sig, "size", why)
            self.notify(f"{head}，不做：{why}", link=pos_id(sig))
            return
        track = hasattr(self.broker, "adopt_entry")
        past = self._done_before_recovery(sig) if track else ""
        if past and past != "live":
            self._mark_skip(sig, "dup", past)
            self.notify(f"{head}，不做：{past}", link=pos_id(sig))
            return
        if track:  # 送單前先存「進場中」：程式在送單後、記下持倉前被停掉，重啟後才查得回來（見 _resolve_entering）
            self.store.entering[pos_id(sig)] = {"signal": sig.to_dict(), "tag": client_tag(sig), "t": time.time(),
                                                "qty": size.steps * f.step, "base_usdt": equity * self.cfg.risk,
                                                "risk_mult": mult, "step": f.step, "tick": f.tick}
            self._checkpoint()
        if past == "live":  # 備份之後送出的進場單還掛著：不再送，下一輪用訂單編號查回來接手（見 _resolve_entering）
            return
        try:
            pos = self.broker.open(sig, size, self.filters[sig.symbol], self.store)
        except EntryUnknown as e:  # 不能說成「開倉失敗」：交易所上可能真的有倉位
            follow = ""
            if track:  # 留著「進場中」：之後每輪用訂單編號查，查到就接手、掛止損
                self.store.entering[pos_id(sig)]["unknown"] = True
                self._checkpoint()
                follow = "；程式會繼續用訂單編號追查，查到就接手管理並掛止損"
            self.notify(f"{head}，下單結果不明（注意）：{e}{follow}", link=pos_id(sig))
            return
        except Exception as e:
            self.store.entering.pop(pos_id(sig), None)
            self._checkpoint()
            if not again and self._rules_changed(e, sig.symbol, rules):  # 合約規格改了：照新單位重算數量，再做一次
                print(f"{sig.symbol} 合約規格改了，照新的重新下單（{e}）", flush=True)
                return self.try_open(sig, again=True)
            self.notify(f"{head}，開倉失敗：{e}", link=pos_id(sig))
            return
        self.store.entering.pop(pos_id(sig), None)
        if pos is None:
            self._checkpoint()
            return
        pos["base_usdt"] = equity * self.cfg.risk
        pos["risk_mult"] = mult
        self.store.positions[pos["id"]] = pos
        self.store.save()
        if pos.get("entry_fail"):
            self.notify(f"{head}，已進場 {pos['qty']} @ {pos['entry']:.6g}，但{pos.pop('entry_fail')}", link=pos_id(sig))
            self.store.save()
            return
        extra = "（風險減半）" if mult < 1 else ""
        extra += f"（最小下單量，實際風險 {size.risk_frac:.2%}）" if size.bumped else ""
        if pos.get("pending") and pos["pending"].get("resting"):
            p = pos["pending"]
            self.notify(f"{head}，已掛限價單 {p['qty']} @ {p['price']:.6g}，止損 {sig.sl:.6g}，"
                        f"3 天內沒成交就取消（不追市價）{extra}", link=pos["id"])
        elif pos.get("pending"):
            p = pos["pending"]
            self.notify(f"{head}，已掛限價單 {p['qty']} @ {p['price']:.6g}，"
                        f"{self.cfg.entry_wait / 60:.0f} 分鐘內沒成交完的部分改市價{extra}", link=pos["id"])
        else:
            tps = f"TP {' / '.join(f'{t:.6g}' for t in pos['tps'])}" if pos["tps"] else "沒有止盈"
            if sig.strategy in (DELIST, UPBIT) and pos.get("exit_at"):
                tps += f"，最晚 {time.strftime('%m-%d %H:%M', time.gmtime(pos['exit_at'] / 1000))} UTC 平倉"
            self.notify(f"{head}，已開倉 {pos['qty']} @ {pos['entry']:.6g}，止損 {pos['stop']:.6g}，{tps}{extra}", link=pos_id(sig))
        if pos.get("warn"):  # 例如槓桿調不下來
            self.notify(f"{_pair(pos['symbol'])} {_pslot(pos)}：{pos.pop('warn')}", link=pos["id"])
            self.store.save()
        if not pos.get("pending"):  # 已成交（限價進場還在等的，成交後由 step_manage 補）
            self._liq_buffer(pos)

    def _done_before_recovery(self, sig: Signal) -> str:
        """改用備份開始之後，備份那天做過的訊號會再出現一次：開倉前先問交易所。平常（沒有用過備份、或之後的新訊號）不多打請求。
        回傳 "" 沒做過；"live" 進場單還掛著；其他文字 = 不做的原因。查詢失敗往外丟：沒查清楚不開倉，下一輪重掃再查。"""
        if not self.store.recovered or sig.time.timestamp() * 1000 > self.store.recovered:
            return ""
        return self.broker.past_entry(sig, self.store)

    def _liq_buffer(self, pos: dict) -> None:
        try:
            self.broker.ensure_liq_buffer(self.store, self.notify, pos["symbol"], pos["side"])
        except Exception as e:  # 補保證金是額外的保護，出錯不能讓開倉、管理流程失敗
            print(f"{pos['symbol']} 檢查強平價失敗: {e}", flush=True)

    # ---------- 持倉管理 ----------
    def _ban_text(self, t: float, e: Exception | None = None) -> str:
        """被幣安封鎖的說明（含解封時間）；沒被封回空字串。banned_until 在下單 / 查詢用的那個用戶端上。"""
        until = getattr(getattr(self.broker, "client", None), "banned_until", 0.0)
        if until > t:
            return f"被幣安封鎖（HTTP 418），預計 {time.strftime('%H:%M', time.gmtime(until))} UTC 解封"
        return f"被幣安封鎖（HTTP 418）：{e}" if e is not None else ""

    def _manage_ok(self, t: float) -> None:
        self.last_manage_ok = t
        self._manage_out.ok(t)

    @staticmethod
    def _needs_retry(pos: dict) -> bool:
        """這張單不能等下一次一般輪詢（即時推送正常時是 5 分鐘）：止損該移、該平卻沒做成，
        或交易所上沒有止損，或已經平掉、只差結算。限價進場還在等成交的不算。"""
        if pos.get("pending"):  # 已經取消、但市價補單或平倉沒做完：可能有沒止損的倉位
            return bool(pos["pending"].get("canceled") or pos["pending"].get("partial_at"))  # 部分成交：倉位沒止損，最多等 PARTIAL_GRACE
        if "remaining" not in pos:  # 紙上交易沒有 remaining
            return False
        return (any(pos.get(k) for k in ("close_retry", "stale_stops", "stale_filled", "stop_try", "pending_tp", "tp_short",
                                              "tp_try", "pending_close", "stop_check", "recheck", "settle_seen")) or pos.get("stop_want") is not None or pos.get("stop_id") is None
                or pos["remaining"] <= pos["step"] / 2
                # 被同幣同向另一張單多平、數量剛扣掉：止損還是舊的（太大），打到會再平到別張單
                or pos.get("stop_qty", 0.0) > pos["remaining"] + pos["step"] / 2)

    @staticmethod
    def _naked(pos: dict) -> bool:
        """交易所上有倉位、但程式沒有掛著的止損（限價進場：已經看到部分成交）。"""
        p = pos.get("pending")
        if p:
            if p.get("canceled"):
                return float(p["canceled"].get("executedQty") or 0) > 0
            return bool(p.get("partial_at"))
        return "remaining" in pos and pos.get("stop_id") is None and pos["remaining"] > pos["step"] / 2

    def step_manage(self, now: pd.Timestamp) -> None:
        try:
            self._manage_all(now)
        finally:
            urgent = any(self._needs_retry(p) for p in self.store.positions.values()) or bool(self.store.entering)
            self._urgent = self._urgent + 1 if urgent else 0

    def _manage_all(self, now: pd.Timestamp) -> None:
        t = self._clock()
        if self.store.entering:
            try:
                self._resolve_entering()
            except Exception as e:  # 不能擋住持倉管理
                print("查進場單結果失敗:", _clean_err(e), flush=True)
            self._nag_entering()
        if not self.store.positions:
            ban = self._ban_text(t)  # 沒持倉也要看：被封時開不了新倉，過了十分鐘要讓人知道
            if ban:
                self._manage_out.fail(ban, t)
            else:
                self._manage_ok(t)
            return
        self.broker.begin_step()
        failed = ""  # 這輪第一個管理失敗的原因
        unsaved: list[Exception] = []

        def save() -> None:  # 存檔失敗（磁碟滿）不能讓後面的持倉沒人管：全部管理完再往外丟
            try:
                self.store.save()
            except Exception as e:
                unsaved.append(e)

        for pid in list(self.store.positions):
            pos = self.store.positions[pid]
            # 同幣同方向的其他單：在交易所上是同一個倉位，這張單的單子多平時要從它們扣
            siblings = [p for q, p in self.store.positions.items()
                        if q != pid and p["symbol"] == pos["symbol"] and p["side"] == pos["side"]]
            was_pending = bool(pos.get("pending"))
            try:
                result = self.broker.manage(pos, now, partial(self.notify, link=pid), siblings)
            except Exception as e:
                if isinstance(e, BinanceError) and e.status == 418:  # 被封：其餘持倉也一樣會失敗，這輪就到這裡
                    print(f"持倉管理暫停：{e}", flush=True)
                    for q, p in self.store.positions.items():  # 排在後面的這輪輪不到，沒有止損的也要一起說
                        if not self._naked(p):
                            continue
                        part = "限價進場已成交一部分，這部分" if p.get("pending") else ""
                        msg = f"{_pair(p['symbol'])} {_pslot(p)} {part}目前沒有止損，又被幣安暫時封鎖，解封後才能處理，請留意"
                        if p.get("last_error") != msg:
                            p["last_error"] = msg
                            self.notify(msg, link=q)
                    save()
                    self._manage_out.fail(self._ban_text(t, e), t)
                    if unsaved:  # 存檔失敗也要讓人知道
                        raise unsaved[-1]
                    return
                planned = isinstance(e, PlannedExit)
                # 連線錯誤的文字帶整串網址（時間戳、簽章每次不同）：拿掉，不然「同樣的錯誤只推一次」比不出來，簽章也不該進推播
                msg = f"{_pair(pos['symbol'])} {_pslot(pos)}{'：' if planned else ' 管理失敗：'}{_clean_err(e)}"
                if isinstance(e, BinanceError) and pos.get("remaining") is not None:  # 紙上交易沒有 remaining
                    msg += f"（程式記錄剩 {pos.get('remaining'):g}，止損 {pos.get('stop'):.6g}）"
                if not (planned and e.done):  # 已經平完就不算這輪失敗；沒平完的要算，卡太久才會提醒
                    failed = failed or msg
                if pos.get("last_error") != msg:  # 同樣的錯誤只推一次
                    pos["last_error"] = msg
                    self.notify(msg, link=pid)
                save()
                continue
            if pos.get("warn"):
                self.notify(f"{_pair(pos['symbol'])} {_pslot(pos)}：{pos.pop('warn')}", link=pid)
            if was_pending and not pos.get("pending") and not pos.get("drop") and result is None:
                self._liq_buffer(pos)  # 限價進場剛成交完：強平價離止損夠不夠遠
            pos.pop("last_error", None)  # 這輪沒出錯，之後同樣的錯誤再出現要再通知一次
            if pos.get("drop"):  # 限價進場沒做成（沒成交、或成交後就平掉了）：不記帳本
                del self.store.positions[pid]
                save()
                continue
            if result is not None:  # 已平倉：result 是實現損益（USDT）
                r = result / pos["base_usdt"] if pos.get("base_usdt") else 0.0
                row = {"id": pid, "symbol": pos["symbol"], "interval": pos["interval"],
                       "side": pos["side"], "opened": pos["opened"], "strategy": pos.get("strategy", VEGAS),
                       "closed": int(now.timestamp() * 1000), "pnl": result, "r": r,
                       "pnl_source": pos.get("pnl_source", "estimate")}
                if "pnl_est" in pos:  # 用成交明細算的，也留著估算值方便對照
                    row["pnl_est"] = pos["pnl_est"]
                if pos.get("settled"):  # 不是程式平的：交易所結算了合約。price_estimated = 結算價是估的
                    row.update(pos["settled"])
                self.store.ledger.append(row)
                del self.store.positions[pid]
                cum = sum(x["r"] for x in self.store.ledger)
                self.notify(f"{_pair(pos['symbol'])} {_pslot(pos)} {_side_text(pos['side'])}已平倉："
                            f"{result:+.4f} USDT（{r:+.2f}R），累計 {cum:+.2f}R", link=pid)
            save()
        if failed:
            self._manage_out.fail(failed, t)
        else:
            self._manage_ok(t)
        if unsaved:
            raise unsaved[-1]

    def step_audit(self, now: pd.Timestamp) -> None:
        """大約每小時比對一次交易所倉位：比程式記錄多（例如下單結果不明、其實成交了）就提醒，同一個差異只提醒一次。"""
        if now.timestamp() - self._audit_at < AUDIT_EVERY:
            return
        self._audit_at = now.timestamp()
        try:  # 幣安會改價格單位、數量單位：新的進場要用現在的規格（已有的持倉等下單被拒才換，見 _adopt_rules）
            self.filters.update(fetch_filters(getattr(self.broker, "client", None) or self.data))
        except Exception as e:  # 抓不到就用原本的
            print("更新合約規格失敗:", _clean_err(e), flush=True)
        try:
            self.broker.audit(self.store, self.notify)
        except Exception as e:  # 查不到就下一小時再查，不影響交易
            print("倉位比對失敗:", e, flush=True)

    def heartbeat_path(self) -> Path:
        return self.cfg.state_dir / f"{self.cfg.mode}.heartbeat.json"

    def write_heartbeat(self) -> None:
        """每輪寫一次：最後一輪的時間、最後一次完整管理成功的時間、目前的問題。給 trader_feed 和網站看程式還活著沒。"""
        problems = [o.reason for o in (self._manage_out, self._loop_out) if o.since is not None]
        ms = lambda x: None if x is None else int(x * 1000)
        body = json.dumps({"last_loop": ms(self.last_loop), "last_manage_ok": ms(self.last_manage_ok),
                           "problem": "；".join(problems) or None, "stream": self.stream_state(),
                           "stream_last_event": ms(getattr(self.stream, "last_event", None))},
                          ensure_ascii=False)
        try:
            self.cfg.state_dir.mkdir(parents=True, exist_ok=True)
            _write_atomic(self.heartbeat_path(), body)
        except OSError as e:  # 寫不出心跳不能影響交易
            print("心跳檔寫入失敗:", e, flush=True)

    def run_once(self, now: pd.Timestamp) -> None:
        """一輪：掃描、管理、比對各自獨立，前面出錯不會害後面的持倉管理被跳過。"""
        steps = []
        # 收盤後等一下再抓 K 線，幣安的最後一根才會是完整的
        if (now - bar_close(now, "2H")) >= pd.Timedelta(seconds=self.cfg.scan_delay):
            steps.append(("掃描", self.step_entries))
        # 平倉時間要在持倉管理之前更新，這輪就會照新的時間平倉
        steps += [("合約結算時間", self.step_delist_exits), ("持倉管理", self.step_manage), ("倉位比對", self.step_audit)]
        errors = []
        for name, fn in steps:
            try:
                fn(now)
            except Exception as e:  # 網路斷線之類，下一輪再試
                print(f"本輪失敗（{name}）:", e, flush=True)
                errors.append(f"{name}失敗：{e}")
        t = self._clock()
        if errors:
            self._loop_out.fail("；".join(errors), t)
        else:
            self._loop_out.ok(t)
        self.last_loop = t
        self._watch_stream(t)
        self.write_heartbeat()

    # ---------- 即時推送 ----------
    def stream_state(self) -> str:
        """healthy（連著且證明過）/ connected（連著但還沒收到帳戶事件）/ down / off（沒開或沒裝套件）。"""
        return "off" if self.stream is None else self.stream.state

    def _watch_stream(self, t: float) -> None:
        """第一次確認可用推一次；確認過之後不健康超過 10 分鐘推一次警報、恢復推一次（重連迴圈不洗版）。"""
        s = self.stream
        if s is None or not s.enabled:
            return
        if s.healthy:
            if not self._stream_announced:
                self._stream_announced = True
                self.notify(f"即時推送已啟用：成交、止損止盈觸發會馬上處理，沒有事件時每 {self.cfg.poll_stream:.0f} 秒輪詢一次")
            self._stream_out.ok(t)
        elif self._stream_announced:
            self._stream_out.fail(f"中斷（{s.last_error or s.state}），持倉管理改回每 {self._poll:.0f} 秒輪詢，"
                                  f"止損止盈照常掛在交易所", t)

    def next_scan(self, t: float) -> float:
        """下一次收盤掃描的時間（Unix 秒）：2H 收盤 + scan_delay（4H 收盤一定也是 2H 收盤）。"""
        period = BAR["2H"].total_seconds()
        nxt = t - t % period + self.cfg.scan_delay
        while nxt <= t:
            nxt += period
        return nxt

    def idle(self, poll: float) -> str:
        """等到下一輪：推播叫醒（"event"）、輪詢間隔到或收盤掃描時間到（"poll"），哪個先到。
        推播健康時輪詢間隔用 poll_stream，否則照舊用 poll。"""
        started = self._clock()
        wake = self.stream.wake if self.stream is not None else self._idle_ev
        while True:
            now = self._clock()
            healthy = self.stream is not None and self.stream.healthy
            period = self.cfg.poll_stream if healthy else poll
            if self._urgent:
                period = min(period, URGENT_RETRY[self._urgent - 1] if self._urgent <= len(URGENT_RETRY) else 60.0)
            deadline = min(started + period, self.next_scan(now))
            if now >= deadline:
                return "poll"
            wait = min(deadline - now, HEALTH_CHECK)
            if self.cfg.delist_short:
                if now >= self._delist_next:  # 看公告不必跑整輪；跑完回來重算時間
                    self.poll_delist()
                    if any(self._needs_retry(p) for p in self.store.positions.values()):  # 剛開的單沒掛上止損
                        self._urgent = max(self._urgent, 1)
                    continue
                wait = min(wait, self._delist_next - now)
            if self.cfg.upbit_short:
                if now >= self._upbit_next:
                    self.poll_upbit()
                    if any(self._needs_retry(p) for p in self.store.positions.values()):
                        self._urgent = max(self._urgent, 1)
                    continue
                wait = min(wait, self._upbit_next - now)
            if self._wait(wake, wait):
                break
        # 一批事件（例如止盈成交帶出好幾個事件）只跑一輪；離上一輪太近就等到滿 STREAM_GAP 秒
        self._sleep(max(DEBOUNCE, self._last_pass + STREAM_GAP - self._clock()))
        wake.clear()  # 清在跑之前：跑的時候又來的事件會再叫醒一次
        return "event"

    def run(self, poll: float | None = None, once: bool = False) -> None:
        poll = self.cfg.poll if poll is None else poll
        self.notify(f"啟動：{len(self.symbols)} 個幣，持倉 {len(self.store.positions)} 張")
        for text in self.store.notices:  # 狀態檔壞了、改用備份
            self.notify(text)
        try:  # 上次送出、沒記到結果的進場單先查回來（啟動比對才不會把它當成「多出來的倉位」），並馬上補止損
            if self._resolve_entering():
                self.step_manage(pd.Timestamp.now(tz="UTC"))
        except Exception as e:
            print("查進場單結果失敗:", _clean_err(e), flush=True)
        try:
            self.broker.reconcile(self.store, self.notify)
        except Exception as e:  # 啟動檢查出錯不能讓程式當掉重開（每次重開都會推播一次「啟動」）
            print("啟動檢查失敗:", e, flush=True)
        self._audit_at = pd.Timestamp.now(tz="UTC").timestamp()  # 啟動檢查剛比對過
        self.store.save()
        self._poll = poll
        streaming = self.stream is not None and not once  # 單次模式不必開推播
        if streaming:
            self.stream.start()
        try:
            while True:
                self._last_pass = self._clock()
                self.run_once(pd.Timestamp.now(tz="UTC"))
                if once:
                    getattr(self.notify, "flush", lambda: None)()  # 單次模式：等推播送完再結束
                    return
                self.idle(poll)
        finally:
            if streaming:
                self.stream.stop()


# ---------- 紙上交易 ----------
class PaperBroker:
    """不下單：開倉價 = 訊號收盤價，出場用 tracker 逐根 K 線算（和回測一樣）。"""

    def __init__(self, data: BinanceFutures, cfg: Config):
        self.data, self.cfg = data, cfg

    def equity(self, store: Store) -> float:
        return self.cfg.paper_equity + sum(x["pnl"] for x in store.ledger)

    def reconcile(self, store: Store, notify) -> None:
        pass

    def audit(self, store: Store, notify) -> None:
        pass

    def ensure_liq_buffer(self, store: Store, notify, symbol: str | None = None, side: str | None = None) -> None:
        pass

    def begin_step(self) -> None:
        pass

    def open(self, sig: Signal, size, f: Filters, store: Store) -> dict:
        qty = size.steps * f.step
        pos = {"id": pos_id(sig), "strategy": sig.strategy,
               "symbol": sig.symbol, "interval": sig.interval, "side": sig.side,
               "signal": sig.to_dict(), "qty": fmt(qty, f.step), "qty_f": qty,
               "entry": sig.price, "stop": sig.sl, "tps": list(sig.tps),
               "risk_usdt": qty * abs(sig.price - sig.sl), "events": 0,
               "opened": int(sig.time.timestamp() * 1000)}
        if sig.exit.get("limit"):  # 限價進場：碰到掛單價才算成交（tracker 判斷），沒成交就取消
            pos["pending"] = {"resting": True, "price": sig.price, "qty": pos["qty"], "qty_f": qty,
                              "deadline": _limit_deadline(sig)}
        return pos

    def manage(self, pos: dict, now: pd.Timestamp, notify, siblings=()) -> float | None:
        if now.timestamp() - pos.get("checked", 0) < self.cfg.paper_check:
            return None  # 用 K 線重算，隔幾分鐘算結果一樣，不必每輪都抓
        pos["checked"] = now.timestamp()
        sig = signal_from(pos["signal"])
        df = self.data.klines(sig.symbol, sig.interval, KLINE_LIMIT)
        res = track(sig, df[df["time"] <= now], self.cfg.fee)
        for e in res.events[pos["events"]:]:
            if e.kind in ("FILLED", "EXPIRED", "TP1", "TP2", "TP3", "STOP_MOVED", "TRAIL_MOVED"):
                notify(f"{_pair(sig.symbol)} {_slot(sig.strategy, sig.interval)} {_side_text(sig.side)}：{e.text}")
        pos["events"] = len(res.events)
        pos["stop"] = res.stop
        if res.status == "PENDING":
            return None
        if res.status == "EXPIRED":  # 沒成交：不記帳本
            pos["drop"] = True
            return None
        if pos.get("pending"):  # 成交了
            pos.pop("pending")
            pos["opened"] = int(res.filled_at.timestamp() * 1000)
        if res.status == "CLOSED":
            return res.realized_r * pos["risk_usdt"]
        return None


# ---------- 測試網 / 實盤 ----------
def _limit_deadline(sig: Signal) -> float:
    """限價進場最晚等到什麼時候（Unix 秒）：訊號收盤後 fill_bars 根（日線吞沒 = 3 天）。"""
    return sig.time.timestamp() + int(sig.exit.get("fill_bars") or 0) * float(sig.exit.get("bar_ms") or 0) / 1000


def client_tag(sig: Signal) -> str:
    """掛單用的 client id 前綴。幣安要求同一帳戶內不能重複，所以要帶幣名（同一根 K 線常有好幾個幣同時出訊號）；
    只能用 [.A-Za-z0-9:/_-]，最長 36 字元，後面還要接 e / s12 / t1 等尾巴。
    幣名不是純英數字（例如 币安人生USDT）或太長就改用幣名的雜湊。"""
    name = sig.symbol
    if not re.fullmatch(r"[A-Za-z0-9]+", name) or len(name) > 14:
        name = hashlib.md5(sig.symbol.encode()).hexdigest()[:10]
    return f"{ {VEGAS: 'v', NEW_LISTING: 'n', DELIST: 'd', UPBIT: 'u'}.get(sig.strategy, 'g')}{sig.interval}{int(sig.time.timestamp())}{sig.side[0]}{name}"


class EntryUnknown(RuntimeError):
    """進場市價單送出後不知道有沒有成交：交易所上可能有沒有止損的倉位，要明確推播，不能當成開倉失敗。"""


def _max_leverage(price: float, sl: float, cap: int) -> int:
    """止損越遠槓桿越低，讓強平價離進場至少是止損距離的 2 倍（槓桿 ≤ 1 / (2 × 止損%)），最多 cap。"""
    stop_pct = abs(price - sl) / price
    return max(1, min(cap, int(1 / (2 * stop_pct)) if stop_pct > 0 else cap))


class _SaveFirst:
    """包在下單用戶端外面：每個會改變交易所狀態的請求送出前，先把目前的記錄存檔。
    「要平倉」「要掛新止損」這些記號原本只在記憶體，程式在送單後、存檔前被停掉的話，重啟後不知道送過，會再送一次
    （市價平倉送兩次會平到同幣同向的另一張單）。存檔失敗不能擋住送單（可能是保護用的止損）。"""
    SENDS = frozenset({"market_order", "entry_market_order", "limit_order", "cancel_order", "conditional_order", "cancel_conditional"})

    def __init__(self, client, broker):
        self.__dict__["_client"], self.__dict__["_broker"] = client, broker

    def __getattr__(self, name):
        fn = getattr(self._client, name)
        if name not in self.SENDS:
            return fn

        def send(*args, **kw):
            save = self._broker.checkpoint
            if save is not None:
                save()
            return fn(*args, **kw)
        return send

    def __setattr__(self, name, value):
        setattr(self._client, name, value)


class LiveBroker:
    """同一個幣同方向可能同時有 2H 和 4H 兩張單，在幣安上會合成同一個倉位（雙向持倉只有一個 LONG / SHORT），
    所以每張單的止損、止盈都用自己的數量掛，成交與否看各自條件單的狀態，不看合併後的持倉數量。
    損益優先用這張單自己的訂單（orderId）的成交明細算，對不上時用觸發價估算（成交價 × 數量，扣來回手續費）。"""

    FILLED = ("TRIGGERED", "FINISHED")

    def __init__(self, client: BinanceFutures, data: BinanceFutures, cfg: Config):
        self.client, self.data, self.cfg = _SaveFirst(client, self), data, cfg
        self.checkpoint = None  # Trader 設成存檔函式：每個下單 / 撤單請求送出前先存檔（見 _SaveFirst）
        self._algo: dict = {}   # status() 最後查到的已觸發條件單（看觸發後實際成交多少用）
        self._short: dict[tuple, float] = {}  # 已經提醒過的「交易所比記錄少」
        self._siblings = None  # manage 期間：同幣同向的其他單；None = 不在 manage 裡，不知道有沒有
        self._open: dict[str, set] | None = None    # 這一輪掛著的條件單（止損、舊的市價止盈）
        self._orders: dict[str, set] | None = None  # 這一輪掛著的一般訂單（限價止盈）
        self._topup_err: set = set()  # 補保證金失敗過的 (幣, 方向, 錯誤)：同樣的錯誤只推一次
        self._topup_capped: dict = {}  # 補到單次上限還不夠的 (幣, 方向) -> 當時的單：同一批單不重複補，有新的單才再檢查
        self._kline_fail: tuple[float, str] | None = None  # 上次查 K 線斷線 / 逾時（時間, 錯誤）
        self._extra: dict[tuple, float] = {}  # 已經提醒過的「交易所比記錄多」：同一個差異只推一次
        self.filters: dict[str, Filters] = {}  # Trader 設成它自己那一份
        self._rules: tuple[float, dict] = (0.0, {})  # (到什麼時候不重抓, 上次抓到的規格)

    # ---------- 合約規格在持倉期間改變 ----------
    def fresh_rules(self, symbol: str) -> Filters | None:
        """現在的合約規格；抓不到回 None（呼叫的人照原本被拒的流程走）。抓失敗 60 秒內不再試，不能一直拖住持倉管理。
        被封、被限流要往外丟：那不是「規格沒變」，不能接著去撤舊止損。"""
        if time.time() >= self._rules[0]:
            try:
                got, wait = fetch_filters(self.client), 5
                self.filters.update(got)
            except Exception as e:
                if isinstance(e, BinanceError) and e.status in (418, 429):
                    raise
                print(f"{symbol} 重抓合約規格失敗: {_clean_err(e)}", flush=True)
                got, wait = {}, 60
            self._rules = (time.time() + wait, got)
        return self._rules[1].get(symbol)

    def _adopt_rules(self, pos: dict, e: BinanceError, strict: bool = True) -> bool:
        """這張單的減倉單因為單位被拒：重抓規格，真的變了就換成新單位並回 True（呼叫的人重送一次），否則回 False。
        剩下的整個不到新的最小數量時不換（換了會被當成已經平掉）：strict 丟一般例外，move_stop 就不會去撤還掛著的舊止損。"""
        if e.code not in RULE_CODES:
            return False
        f = self.fresh_rules(pos["symbol"])
        if f is None:
            return False
        # 先看最小數量：可能只改了它、單位沒變
        if floor_to(pos["remaining"], f.step) < max(f.step, f.min_qty) - 1e-12:
            if not strict:
                return False
            raise RuntimeError(f"幣安把最小下單量改成 {max(f.step, f.min_qty):g}，這張只剩 {pos['remaining']:g}，"
                               f"程式沒辦法掛新止損也平不掉，請到幣安手動處理（已掛著的止損不動）") from e
        if (f.step, f.tick) == (pos["step"], pos["tick"]):
            return False
        _warn(pos, f"幣安改了合約規格（價格單位 {pos['tick']:g} → {f.tick:g}，數量單位 {pos['step']:g} → {f.step:g}），"
                   f"掛單改用新單位，止損往保護的方向取整")
        pos["step"], pos["tick"], pos["new_rules"] = f.step, f.tick, True
        return True

    def _shave(self, pos: dict) -> None:
        """換過規格的單：不足一個新數量單位的零頭掛不了止損也平不掉，從剩餘數量拿掉並推播，請人手動平。不算進損益。
        規格改之前掛的止盈照舊數量成交，每次都可能再多出零頭：累積滿一個單位、而且確定還在交易所上，就加回來一起保護。
        所以每張單不管理的零頭一定少於一個單位。"""
        if not pos.get("new_rules"):
            return
        step, old = pos["step"], pos.get("dust", 0.0)
        whole = lambda x: float(fmt(floor_to(x, step), step))
        left = whole(pos["remaining"])
        if old and whole(pos["remaining"] + old) > left:
            left = max(left, whole(pos["remaining"] + min(old, self._dust_there(pos))))
        dust = pos["remaining"] + old - left
        if abs(pos["remaining"] - left) <= 1e-9:
            return
        pos["remaining"], pos["dust"] = left, max(0.0, dust)
        if dust > 1e-9:
            _warn(pos, f"有 {dust:.6g} 不足新的數量單位 {step:g}，掛不了止損也平不掉，程式不再管理這個零頭"
                       f"（沒有止損、不算進損益），請到幣安手動平掉")

    def _dust_there(self, pos: dict) -> float:
        """之前拿掉的零頭還有多少在交易所上（可能已經手動平掉）：倉位扣掉同方向所有單的記錄。不確定就當作沒有。"""
        if self._siblings is None or any(s.get("pending") for s in self._siblings):
            return 0.0
        try:
            live = self.client.positions().get((pos["symbol"], pos["side"]), 0.0)
        except Exception as e:
            print(f"{pos['symbol']} 查倉位失敗: {_clean_err(e)}", flush=True)
            return 0.0
        return max(0.0, live - pos["remaining"] - sum(p["remaining"] + p.get("dust", 0.0) for p in self._siblings))

    def _tp_qty(self, pos: dict, n: int) -> float:
        """第 n 個止盈要掛多少。換過規格的單：取整到新單位，至少一個單位，但不超過扣掉前面止盈後剩下的；不夠分回 0。"""
        q = pos["slices"][n]
        if not pos.get("new_rules"):
            return q
        step = pos["step"]
        ahead = sum(x for m, x in enumerate(pos["slices"][:n]) if m >= pos["tps_hit"] and str(m) not in pos.get("tp_early", {}))
        return max(0.0, min(max(step, floor_to(q, step)), floor_to(pos["remaining"] - ahead, step)))

    @staticmethod
    def _stop_px(pos: dict, price: float) -> str:
        """止損價的字串。換過規格的單往保護的方向取整（做多往上、做空往下）：新單位可能很粗，四捨五入會讓虧損變大。"""
        tick = pos["tick"]
        if pos.get("new_rules"):
            price = -floor_to(-price, tick) if pos["side"] == LONG else floor_to(price, tick)
        return fmt(price, tick)

    def equity(self, store: Store) -> float:
        bal = self.client.balance_usdt()
        cap = self.cfg.max_equity
        return min(bal, cap) if cap is not None else bal

    def begin_step(self) -> None:
        self._open = None  # 每輪重抓一次掛單（所有幣一次抓完，不是每個幣打一個請求）
        self._orders = None

    def open_ids(self, symbol: str) -> set:
        if self._open is None:
            got: dict = {}  # 抓成功才存：查詢失敗時留著空的，這輪其他持倉會以為止損都不見了、各補掛一張
            for o in self.client.open_conditionals():
                got.setdefault(o.get("symbol"), set()).add(o.get("algoId"))
            self._open = got
        return self._open.setdefault(symbol, set())

    def order_ids(self, symbol: str) -> set:
        """掛著的一般訂單 id（限價止盈）。有需要才抓，一輪一次、所有幣一個請求。"""
        if self._orders is None:
            got: dict = {}  # 同 open_ids：抓成功才存
            for o in self.client.open_orders():
                got.setdefault(o.get("symbol"), set()).add(o.get("orderId"))
            self._orders = got
        return self._orders.setdefault(symbol, set())

    def _is_open(self, pos: dict, oid, kind: str = "algo") -> bool:
        return oid is not None and oid in (self.order_ids(pos["symbol"]) if kind == "limit" else self.open_ids(pos["symbol"]))

    @staticmethod
    def _lookup(fn, *args) -> dict | None:
        """查單；幣安回 -2013（查無此單）時回 None。已取消、沒成交、建立超過 3 天的單幣安就查不到了，
        這不是錯誤，是「單子不在了」：當成錯誤往外丟的話這張持倉每輪都會卡住，止損 / 止盈也不會補掛。"""
        try:
            return fn(*args)
        except BinanceError as e:
            if e.code != NOT_FOUND:
                raise
            return None

    def _replace_tp(self, pos: dict, n: int, name: str, notify) -> float | None:
        """止盈單不見了（被取消、過期、查無此單）：用這一份還沒平的數量補掛同一個價位。
        價格已經越過止盈價（掛條件單會被 -2021 拒絕）：這一份直接市價平掉，回傳成交價，由 manage 照「止盈成交」處理
        （TP3 之後接著追蹤止損）。交易所上已經沒有倉位（-2022）：照目前價格把剩下的記帳，manage 隨後結算。
        其他失敗不往外丟（不能擋住止損的檢查），同樣的錯誤只推一次，一小時後再試。"""
        pos.pop("tp_short", None)
        qty = min(self._tp_qty(pos, n), pos["remaining"])
        if qty <= pos["step"] / 2:
            return None
        retry = pos.setdefault("tp_retry", {})
        t = time.time()
        if t - retry.get(str(n), 0) < 3600:
            return None
        ver = pos.setdefault("tp_version", {})
        v = ver.get(str(n), 0) + 1
        ver[str(n)] = v
        tp, d = pos["tps"][n], (1 if pos["side"] == LONG else -1)
        try:
            if not self._make_room(pos, n, name, notify):
                pos["tp_short"] = True
                return None
            qty = min(self._tp_qty(pos, n), pos["remaining"])
            if qty <= pos["step"] / 2:  # 撤單時才發現已經成交完了
                return None
            px = self.client.price(pos["symbol"])
            if d * (px - tp) >= 0:  # 價格已經越過止盈價：這一份照「止盈觸及」直接市價平掉
                return self._tp_at_market(pos, n, qty, v, px)
            cid = f"{pos['tag']}t{n + 1}r{v}"
            pos.setdefault("tp_try_at", {})[str(n)] = t
            pos.setdefault("tp_try", {})[str(n)] = cid  # 結果不明時留著，下一輪先查單（見 _adopt_tps）
            if pos.get("tp_kind") == "limit":
                r = self.client.limit_order(pos["symbol"], pos["close_side"], pos["side"], fmt(qty, pos["step"]),
                                            fmt(tp, pos["tick"]), cid, tif="GTC")
                new = r.get("orderId")
                self.order_ids(pos["symbol"]).add(new)
            else:
                r = self.client.conditional_order(pos["symbol"], pos["close_side"], pos["side"], "TAKE_PROFIT_MARKET",
                                                  fmt(tp, pos["tick"]), quantity=fmt(qty, pos["step"]),
                                                  client_id=cid)
                new = r.get("algoId")
                self.open_ids(pos["symbol"]).add(new)
            pos["tp_try"].pop(str(n), None)
        except BinanceError as e:
            pos.get("tp_try", {}).pop(str(n), None)
            if e.code == -2021:  # 查價後到下單之間價格剛好越過止盈價
                try:
                    return self._tp_at_market(pos, n, qty, v, self.client.price(pos["symbol"]))
                except BinanceError as e2:
                    e = e2
            if self._adopt_rules(pos, e, strict=False):  # 合約規格改了：照新單位重掛
                return self._replace_tp(pos, n, name, notify)
            if e.code == -2022 and self._flat(pos):  # 交易所上已經沒有這個倉位：剩下的照目前價格記帳
                pos["tp_ids"][n] = None
                self._close_rest(pos, f"t{n + 1}f{v}")
                notify(f"{name}：TP{n + 1} 止盈單不見了，交易所上也已經沒有這個倉位，照目前價格記帳")
                return None
            # 同幣同向還有別張單（例如剛止損、止盈還沒撤）：它掛著的平倉單佔滿了合併倉位，這張就掛不上（2026-12-27 實盤 UNI）。
            # 那些單多半這一輪就會撤掉，幾秒後再試、先不推播；試了 SHARED_TP_TRIES 次還不行才照一般失敗處理
            tries = pos.setdefault("tp_shared", {})
            if e.code == -2022 and self._siblings and tries.get(str(n), 0) < SHARED_TP_TRIES:
                tries[str(n)] = tries.get(str(n), 0) + 1
                pos["tp_short"] = True
                print(f"{pos['symbol']} TP{n + 1} 補掛被拒（同方向另一張單的平倉單還掛著），幾秒後再試: {e}", flush=True)
                return None
            soon = e.code == -4131  # 盤口暫時太薄：幾秒後再試，其他被拒的原因每小時再試
            if soon:
                pos["tp_short"] = True
            else:
                retry[str(n)] = t
            print(f"{pos['symbol']} TP{n + 1} 補掛失敗: {e}", flush=True)
            msg = f"{name}：TP{n + 1} 止盈單不見了，補掛失敗（{e}），{'幾秒後' if soon else '每小時'}再試；止損照常"
            fails = pos.setdefault("tp_fail_msg", {})
            if fails.get(str(n)) != str(e):  # 同樣的錯誤只推一次
                fails[str(n)] = str(e)
                notify(msg)
            return None
        retry.pop(str(n), None)
        pos.get("tp_fail_msg", {}).pop(str(n), None)
        pos.get("tp_shared", {}).pop(str(n), None)
        pos["slices"][n] = qty
        pos["tp_ids"][n] = new
        notify(f"{name}：TP{n + 1} 止盈單不見了，已補掛在 {tp:.6g}（數量 {qty:g}）")
        return None

    def _make_room(self, pos: dict, n: int, name: str, notify) -> bool:
        """這張單被同幣同向另一張單多平過，剩下的比還掛著的止盈合計少：TP n 會一直被 -2022 拒絕。
        從最遠的止盈開始撤，撤到 TP n 掛得上為止；撤掉的輪到它時會用剩下的數量再補掛。平常數量夠，不送任何請求。
        回傳 False = 還沒撤乾淨、或撤之前剛好成交了：這輪先不掛，幾秒後再看。"""
        if pos.get("tp_kind") != "limit":
            return True
        for m in range(len(pos["tp_ids"]) - 1, n, -1):
            live = [k for k in range(n + 1, len(pos["tp_ids"])) if pos["tp_ids"][k] is not None and str(k) not in pos.get("tp_early", {})]
            if sum(pos["slices"][k] for k in [n, *live]) <= pos["remaining"] + pos["step"] / 2:
                break
            if m not in live:
                continue
            o = self.client.cancel_order(pos["symbol"], pos["tp_ids"][m])
            st = str(o.get("status") or "").upper()
            if st in ("NEW", "PARTIALLY_FILLED", "FILLED"):  # 還沒撤掉；或剛好全部成交：_book_early_tps 會記帳
                self.order_ids(pos["symbol"]).discard(pos["tp_ids"][m])  # 下面查狀態時直接問交易所
                return False
            self.order_ids(pos["symbol"]).discard(pos["tp_ids"][m])
            done = float(o.get("executedQty") or 0)
            self._book_gone(pos, m, (done, float(o.get("avgPrice") or 0)) if done > pos["step"] / 2 else None)
            pos["tp_ids"][m] = None
            notify(f"{name}：剩下的數量不夠掛全部的止盈，先撤掉 TP{m + 1} 讓 TP{n + 1} 掛得上，輪到它時再補掛")
        return True

    def _book_gone(self, pos: dict, n: int, gone: tuple | None) -> None:
        """限價止盈被取消 / 過期前已部分成交：那部分照實記帳一次，之後不再看這張單（留著 id 會每輪重複記）。
        比這張單剩下的還多的部分可能平到同幣同向另一張單，交給 _settle_stale。"""
        if not gone:
            return
        done, px = gone
        px = px or pos["tps"][n]
        own = min(done, pos["remaining"])
        if own > pos["step"] / 2:
            pos["fills"].append([own, px])
            pos["remaining"] = max(0.0, pos["remaining"] - own)
        if done - own > pos["step"] / 2:
            pos.setdefault("stale_filled", []).append([done - own, px, None])
        pos["slices"][n] = max(0.0, pos["slices"][n] - done)
        pos.setdefault("close_orders", []).append(pos["tp_ids"][n])
        pos["tp_ids"][n] = None

    def _adopt_tps(self, pos: dict) -> None:
        """掛止盈時結果不明的：查得到就接手，不會再補掛一張變成兩張。
        剛送出的查無此單還不能斷定沒掛上：寬限內留著 tp_try，不補掛；過了寬限再看一次掛單清單。"""
        for k, cid in list((pos.get("tp_try") or {}).items()):
            if pos.get("tp_kind") == "limit":
                o, key = self._lookup(self.client.order, pos["symbol"], cid), "orderId"
            else:
                o, key = self._lookup(self.client.algo_order_by_client, cid), "algoId"
            if o is not None and o.get(key):
                pos["tp_ids"][int(k)] = o[key]
            elif (pos.get("tp_try_at") or {}).get(k) is not None:
                if time.time() - pos["tp_try_at"][k] < ENTRY_LOOKUP_GRACE:
                    continue
                lst, name = ((self.client.open_orders, "clientOrderId") if key == "orderId"
                             else (self.client.open_conditionals, "clientAlgoId"))
                pos["tp_ids"][int(k)] = next((x.get(key) for x in lst(pos["symbol"]) if x.get(name) == clean_id(cid)), None)
            pos["tp_try"].pop(k)
            pos.get("tp_try_at", {}).pop(k, None)

    def _tp_at_market(self, pos: dict, n: int, qty: float, v: int, px: float) -> float | None:
        """價格已越過止盈價：市價平掉這一份。回傳成交價 = 這個止盈算觸及（記帳由 manage 的止盈迴圈照 slices[n] 做）；
        回傳 None = 還沒完成，幾秒後再試。送單前先記 pending_tp：結果不明時下一輪先查單，不會重複平。"""
        cid = f"{pos['tag']}t{n + 1}m{v}"
        pos["pending_tp"], pos["pending_tp_at"] = [n, cid], time.time()
        pos["slices"][n], pos["tp_ids"][n] = qty, None
        try:
            r = self.client.market_order(pos["symbol"], pos["close_side"], pos["side"], fmt(qty, pos["step"]), cid)
        except OrderUnknown:
            pos["pending_tp_at"] = time.time()
            raise
        except BinanceError:  # 明確被拒：沒有這張單
            pos.pop("pending_tp", None)
            raise
        if str(r.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):  # 還沒有最後結果：留著 pending_tp，下一輪查
            raise RuntimeError(f"TP{n + 1} 的市價單還沒有結果，幾秒後再查")
        pos.pop("pending_tp", None)
        pos.setdefault("tp_retry", {}).pop(str(n), None)
        pos.get("tp_fail_msg", {}).pop(str(n), None)
        return self._book_tp_market(pos, n, r, px)

    def _book_tp_market(self, pos: dict, n: int, r: dict, px: float) -> float | None:
        """照市價單實際成交的數量記。盤口太薄只成交一部分時：
        後面還有要留的部分 → 這個止盈算觸及（止損照常往上移），沒平掉的併入剩下的倉位，由止損 / 追蹤 / EMA 出場；
        這個止盈本來就要全平 → 先記成交的，剩下的幾秒後再平。"""
        qty = pos["slices"][n]
        done = float(r["executedQty"]) if r.get("executedQty") not in (None, "") else qty
        price = float(r.get("avgPrice") or 0) or px
        half = pos["step"] / 2
        if done <= half:  # 一點都沒成交
            pos["tp_short"] = True
            return None
        if r.get("orderId"):
            pos.setdefault("close_orders", []).append(r["orderId"])
        if qty - done <= half:
            return price
        if pos["remaining"] - qty > half:
            pos["slices"][n] = done
            _warn(pos, f"TP{n + 1} 市價只平掉 {done:g}（原本 {qty:g}），沒平掉的 {qty - done:g} 併入剩下的倉位，止損一起保護")
            return price
        pos["fills"].append([done, price])
        pos["remaining"] = max(0.0, pos["remaining"] - done)
        pos["slices"][n] = qty - done
        pos["tp_short"] = True
        return None

    def _resolve_tp(self, pos: dict) -> float | None:
        """上一次止盈市價單結果不明：先查清楚。成交了就照實際數量記，回傳值和 _tp_at_market 一樣。"""
        n, cid = pos["pending_tp"]
        o = self._lookup(self.client.order, pos["symbol"], cid)
        if o is None:
            o = self._unknown_result(pos, pos.get("pending_tp_at"), pos["slices"][n], f"TP{n + 1} 的市價單")
        if o is None:  # 沒有下成
            pos.pop("pending_tp", None)
            return None
        if str(o.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):
            raise RuntimeError(f"TP{n + 1} 的市價單還沒有結果，幾秒後再查")
        px = float(o.get("avgPrice") or 0) or self.client.price(pos["symbol"])
        pos.pop("pending_tp", None)
        return self._book_tp_market(pos, n, o, px)

    def tp_status(self, pos: dict, oid) -> tuple[str, float]:
        """止盈單的狀態，和 status() 一樣的回傳。限價止盈：全部成交才算 filled，部分成交還是 open
        （部分成交的數量在取消時由 _cancel_tps 記帳）。"""
        self._gone_fill = self._short_fill = None  # 一定要先清：留著會記到別張單上
        if pos.get("tp_kind") != "limit":
            return self.status(pos, oid)
        if oid is None:
            return "gone", 0.0
        if oid in self.order_ids(pos["symbol"]):
            return "open", 0.0
        o = self._lookup(self.client.order_by_id, pos["symbol"], oid)
        if o is None:  # 查無此單：已取消、沒成交又超過 3 天的單幣安就查不到了（有成交的一定查得到）
            return "gone", 0.0
        st = str(o.get("status") or "").upper()
        done = float(o.get("executedQty") or 0)
        if st not in ("FILLED", "NEW", "PARTIALLY_FILLED") and done > pos["step"] / 2:
            self._gone_fill = (done, float(o.get("avgPrice") or 0))  # 取消前成交了一部分：補掛時要記帳
        if st == "FILLED":
            ids = pos.setdefault("close_orders", [])
            if oid not in ids:
                ids.append(oid)
            # 同幣同向還有別張單的平倉單掛著時，幣安會把超過倉位的止盈單自動縮小：狀態是 FILLED，成交量卻比掛的少
            # （2026-12-22 PAXG：掛 0.007 只成交 0.002）。記下實際成交量，由 manage 照實際的記、剩下的補平
            if done > 0:
                self._short_fill = done
            return "filled", float(o.get("avgPrice") or 0)
        return ("open" if st in ("NEW", "PARTIALLY_FILLED") else "gone"), 0.0

    def status(self, pos: dict, oid) -> tuple[str, float]:
        """條件單的狀態：("open" / "filled" / "pending" / "gone", 成交價)。
        pending 是剛觸發、幣安還在送出市價單（TRIGGERING）：這時掛單清單裡已經沒有它，但還不算成交也不是不見，下一輪再看。"""
        if oid is None:
            return "gone", 0.0
        if oid in self.open_ids(pos["symbol"]):
            return "open", 0.0
        o = self._lookup(self.client.algo_order, oid)
        if o is None:  # 查無此單（-2013）：和已取消一樣當作不見了，交給補掛流程，不能讓整張單卡住
            pos["last_algo_status"] = "查無此單"
            return "gone", 0.0
        st = str(o.get("algoStatus") or "").upper()
        price = float(o.get("actualPrice") or 0) or float(o.get("triggerPrice") or 0)
        pos["last_algo_status"] = st  # 補掛時寫進推播，之後才查得出止損單是怎麼不見的
        if st in self.FILLED:
            self._algo = o
            # 觸發後實際送出的市價單 id：平倉時用它查成交明細算損益（不用另外打請求）
            aid = o.get("actualOrderId")
            if aid:
                ids = pos.setdefault("close_orders", [])
                if aid not in ids:
                    ids.append(aid)
            return "filled", price
        if st == "NEW":  # 掛單清單漏了它（清單慢幾秒），但單子還活著：不能當成不見再補一張，舊的會變成沒人管的止損
            self.open_ids(pos["symbol"]).add(oid)  # 這輪稍後平倉時 _cancel_orders 只撤清單裡有的，要補進去才撤得到
            return "open", 0.0
        return ("pending" if st == "TRIGGERING" else "gone"), price

    def _triggered_qty(self, pos: dict, o: dict):
        """條件單觸發後送出的市價單實際成交多少。盤口太薄時市價單可能只成交一部分就結束，不能照掛單數量當成全部成交。
        回傳數量；"pending" = 市價單還沒有最後結果；None = 查不到明確數字（照舊當作全部成交）。"""
        aid = o.get("actualOrderId")
        r = self._lookup(self.client.order_by_id, pos["symbol"], aid) if aid else None
        if r is not None:
            if str(r.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):
                return "pending"
            if r.get("executedQty") not in (None, ""):
                return float(r["executedQty"])
        if o.get("actualQty") not in (None, ""):
            return float(o["actualQty"])
        return None

    def ensure_setup(self, symbol: str, store: Store, leverage: int) -> str:
        """雙向持倉、逐倉；設好槓桿。回傳要推播的警告（沒有就是空字串）。

        槓桿是整個幣共用的（LONG、SHORT 和 2H、4H 都一樣），所以目標 = 這張單止損距離允許的倍數，
        和這個幣其他還開著的單允許的倍數，取最小：絕不調到比任何一張開著的單允許的還高（會讓它強平價比止損近）；
        能調低就調低。和目前設定不同才送請求（沒有其他倉位時也會調回較高、但仍在允許範圍內的倍數）。
        逐倉有倉位時幣安不准調低槓桿（-4161）：沿用目前的槓桿照樣開倉，回傳警告，不讓整筆進場失敗。"""
        if "*hedge" not in store.setup:
            if not self.client.hedge_mode():
                self.client.set_hedge_mode()
            store.setup.append("*hedge")
        if symbol not in store.setup:
            self.client.set_isolated(symbol)
            store.setup.append(symbol)
        for p in store.positions.values():
            if p["symbol"] == symbol:
                s = p["signal"]
                leverage = min(leverage, _max_leverage(s["price"], s["sl"], self.cfg.leverage))
        cur, warn = store.leverage.get(symbol), ""
        if cur != leverage:
            try:
                self.client.set_leverage(symbol, leverage)
                store.leverage[symbol] = leverage
            except BinanceError as e:
                if e.code != -4161 or cur is None:
                    raise
                if cur > leverage:
                    warn = (f"槓桿應降到 {leverage} 倍，但這個幣已有逐倉倉位，幣安不准調低（-4161），"
                            f"沿用 {cur} 倍開倉：強平價會比止損距離要求的近，"
                            f"{'程式會自動補逐倉保證金把強平價推到止損外' if self.cfg.margin_topup else '請留意'}")
        store.save()
        return warn

    def leverage_for(self, sig: Signal) -> int:
        """止損越遠槓桿越低，讓強平價離進場至少是止損距離的 2 倍（槓桿 ≤ 1 / (2 × 止損%)），最多 cfg.leverage。"""
        return _max_leverage(sig.price, sig.sl, self.cfg.leverage)

    def _check_extra(self, store: Store, live: dict, notify) -> None:
        """交易所有、狀態檔沒有的數量只提醒，不碰。同一個 (幣, 方向, 數量) 只提醒一次，數量變了或消失後再出現才再推。"""
        expected: dict[tuple, float] = {}
        tol: dict[tuple, float] = {}
        for p in store.positions.values():
            key = (p["symbol"], p["side"])
            # 限價進場還在等：最多會成交到掛單的數量，不算多出來的
            expected[key] = expected.get(key, 0.0) + (p["pending"]["qty_f"] if p.get("pending") else p["remaining"])
            tol[key] = min(tol.get(key, 1.0), p["step"] / 2)  # 剩餘數量是浮點數相減，差半個單位以內不算
        seen = {}
        for key, amt in live.items():
            if amt > expected.get(key, 0.0) + tol.get(key, 1e-9):
                seen[key] = amt
                if self._extra.get(key) != amt:
                    notify(f"注意：{_pair(key[0])} {key[1]} 有 {amt}，比這個程式記錄的多，多出來的不會管理")
        self._extra = seen

    def _check_short(self, store: Store, live: dict, notify) -> None:
        """交易所上的倉位比記錄少（手動平過一部分，或被同方向另一張單多平了）：只提醒，不自己改記錄。
        不提醒的話，之後這張單出場時會照記錄的數量平，多的會平到同幣同向的另一張單。同一個差異只推一次。"""
        groups: dict[tuple, list] = {}
        for p in store.positions.values():
            groups.setdefault((p["symbol"], p["side"]), []).append(p)
        seen = {}
        for key, group in groups.items():
            if any(p.get("pending") or "remaining" not in p for p in group):
                continue
            want = sum(p["remaining"] for p in group)
            if live.get(key, 0.0) >= want - group[0]["step"] / 2:
                continue
            try:  # 粗看有少才細查（要扣掉掛著的止盈已成交的部分、排除剛成交還沒處理的）
                short = self._shortfall(group)
            except Exception as e:
                print(f"{key[0]} 比對倉位失敗: {e}", flush=True)
                continue
            if short is None or short <= group[0]["step"] / 2:
                continue
            seen[key] = round(short, 9)
            if self._short.get(key) != seen[key]:
                notify(f"注意：{_pair(key[0])} {key[1]} 交易所上的倉位比這個程式記錄的少 {short:g}"
                       f"（可能手動平過，或被同方向另一張單多平），請到幣安核對；不處理的話出場時會多平到別張單")
        self._short = seen

    def audit(self, store: Store, notify) -> None:
        """定期比對（Trader 大約每小時叫一次）：一個 positions 請求，再檢查各倉位強平價離止損夠不夠遠。"""
        live = self.client.positions()
        self._check_extra(store, live, notify)
        self._check_short(store, live, notify)
        self.ensure_liq_buffer(store, notify)

    def ensure_liq_buffer(self, store: Store, notify, symbol: str | None = None, side: str | None = None) -> None:
        """強平價要在這個幣、這個方向最遠的止損之外（再多留止損價 1%）；不夠就補逐倉保證金。
        最遠的止損 = 做多取最低、做空取最高（同幣同方向在交易所是同一個倉位）。每次最多補 cfg.margin_topup_cap USDT，
        補不完會推播說還是不夠。查不到強平價（0）就跳過。出錯只印出來並推播一次，不影響主迴圈。"""
        if not self.cfg.margin_topup:
            return
        stops: dict[tuple, list] = {}
        ids: dict[tuple, set] = {}
        for p in store.positions.values():
            if p.get("pending") or p.get("remaining", 1) <= 0 or (symbol and p["symbol"] != symbol) or (side and p["side"] != side):
                continue
            stops.setdefault((p["symbol"], p["side"]), []).append(p["stop"])
            ids.setdefault((p["symbol"], p["side"]), set()).add(p.get("id"))
        if not stops:
            return
        try:
            risk = self.client.position_risk()
        except BinanceError as e:
            print(f"查強平價失敗: {e}", flush=True)
            return
        for (sym, sd), lst in stops.items():
            info = risk.get((sym, sd))
            if not info or not info.get("liq") or not math.isfinite(info["liq"]) or info["liq"] <= 0:
                continue
            long = sd == "LONG"
            stop = min(lst) if long else max(lst)
            target = stop * (0.99 if long else 1.01)
            liq = info["liq"]
            if (liq <= target) if long else (liq >= target):
                self._topup_capped.pop((sym, sd), None)
                continue  # 強平價已經在止損外
            if ids[sym, sd] <= self._topup_capped.get((sym, sd), set()):
                continue  # 上次已補到單次上限還不夠：不每小時一直補，等人處理（開了新的單、強平價回到止損外後才會再補）
            amount = max(0.01, math.ceil(abs(liq - target) * info["amt"] * 1.1 * 100 - 1e-9) / 100)
            cap = self.cfg.margin_topup_cap
            short = amount > cap
            if short:
                amount = cap
            pair, side_text = _pair(sym), _side_text(sd)
            try:
                self.client.add_position_margin(sym, sd, amount)
            except Exception as e:  # 結果不明（逾時）也在這裡：一個幣出錯不能讓其他幣這小時都不檢查
                err = _clean_err(e)
                key = (sym, sd, err)
                if key not in self._topup_err:
                    self._topup_err.add(key)
                    print(f"{sym} {sd} 補保證金失敗: {err}", flush=True)
                    notify(f"{pair} {side_text}：強平價 {liq:.6g} 比止損 {stop:.6g} 近，補逐倉保證金失敗：{err}")
                continue
            try:  # 補完再查一次只是為了推播；查不到不能說成補失敗，不然下小時會再補一次
                new = self.client.position_risk().get((sym, sd), {}).get("liq") or 0
            except Exception:
                new = 0
            now_txt = f"（新強平價約 {new:.6g}）" if new else ""
            msg = f"{pair} {side_text}：強平價 {liq:.6g} 比止損 {stop:.6g} 近，已補逐倉保證金 {amount:.2f} U{now_txt}"
            if short:
                self._topup_capped[sym, sd] = ids[sym, sd]
                msg += f"；單次上限 {cap:g} U，強平價仍比止損近，請自行評估要不要再補"
            notify(msg)

    def reconcile(self, store: Store, notify) -> None:
        """啟動時比對：交易所有、狀態檔沒有的倉位只提醒，不碰；舊版狀態檔的單補上新欄位。"""
        self.begin_step()
        migrated = [p for p in store.positions.values() if "remaining" not in p and not p.get("pending")]
        for p in migrated:
            # 2026-10-20 以前開的單：沒有 remaining / fills，止損是「全部平倉」。補上欄位，止損改成用自己的數量
            p["remaining"] = max(0.0, p["qty_f"] - sum(p["slices"][:p["tps_hit"]]))
            p["fills"] = [[p["slices"][n], p["tps"][n]] for n in range(p["tps_hit"])]
        self._check_extra(store, self.client.positions(), notify)
        for pos in migrated:
            try:
                if self.status(pos, pos.get("stop_id"))[0] == "open" and pos["remaining"] > pos["step"] / 2:
                    self.move_stop(pos, pos["stop"])
            except Exception as e:  # 啟動時不能因為一張單出錯就整個程式當掉，之後每輪管理會再處理
                print(f"{pos['symbol']} 啟動時移止損失敗: {e}", flush=True)
        for pos in store.positions.values():
            if pos.get("pending"):  # 限價進場還沒成交完，本來就還沒有止損
                continue
            # 平倉或止損結果不明、進場還沒收尾：交給 manage 先查單，再補止損和止盈
            if any(pos.get(k) for k in ("pending_close", "stop_unknown", "need_tps", "stop_try", "pending_tp")):
                continue
            try:
                if self.status(pos, pos.get("stop_id"))[0] == "gone":
                    pos["stop_version"] = pos.get("stop_version", 0) + 1
                    pos["stop_id"] = self._place_stop(pos, pos["stop"], pos["stop_version"])
                    notify(f"{_pair(pos['symbol'])} 止損單不見了，已補掛在 {pos['stop']:.6g}")
            except Exception as e:  # 補不上的（例如倉位已經不在）交給每輪的 manage() 處理，啟動不能因此當掉
                print(f"{pos['symbol']} 啟動時補掛止損失敗，交給管理迴圈: {e}", flush=True)

    def open(self, sig: Signal, size, f: Filters, store: Store) -> dict | None:
        """開倉。cfg.maker_entry：先在訊號收盤價掛只掛單的限價單，回傳 pending 的單（還沒有止損、止盈），
        之後由 manage() 等成交、逾時改市價、成交後才掛止損和止盈。掛不上（價格已經比訊號價好，幣安拒絕只掛單）就直接市價。"""
        warn = self.ensure_setup(sig.symbol, store, self.leverage_for(sig))
        d = sig.direction
        ps = sig.side  # 雙向持倉：LONG / SHORT
        buy = "BUY" if d > 0 else "SELL"
        tag = client_tag(sig)
        qty = fmt(size.steps * f.step, f.step)
        resting = bool(sig.exit.get("limit"))  # 日線吞沒：一般限價單（GTC）放著等，不追市價
        if resting or (self.cfg.maker_entry and not sig.exit.get("market")):  # 新幣做空一律市價（和回測一樣收盤就進）
            # 做多往下、做空往上取到價格單位，掛的價格不會比訊號價差
            ticks = sig.price / f.tick
            px = (math.floor(ticks + 1e-9) if d > 0 else math.ceil(ticks - 1e-9)) * f.tick
            cid = f"{tag}l"
            try:
                o = self.client.limit_order(sig.symbol, buy, ps, qty, fmt(px, f.tick), cid,
                                            tif="GTC" if resting else "GTX")
            except BinanceError as e:
                if e.code != POST_ONLY_REJECT or resting:
                    raise
                o = None
            except OrderUnknown as e:
                raise EntryUnknown(f"{e}。交易所上可能有 {sig.symbol} {ps} 的限價進場單或倉位，"
                                   f"請到幣安檢查（client id {cid}）") from e
            st = str((o or {}).get("status") or "").upper()
            if resting and o is not None and st in DEAD and float(o.get("executedQty") or 0) <= 0:
                raise RuntimeError(f"限價單被幣安取消或拒絕（{st}）")
            if o is not None and not (st in DEAD and float(o.get("executedQty") or 0) <= 0):
                pos = self._new_pos(sig, f, tag, px, warn)
                pos["pending"] = {"order": o.get("orderId"), "cid": cid, "price": px, "qty": qty,
                                  "qty_f": float(qty), "deadline": time.time() + self.cfg.entry_wait}
                if resting:
                    pos["pending"].update({"resting": True, "deadline": _limit_deadline(sig)})
                if st == "FILLED":  # 掛上去就成交了（很少見）：直接掛止損止盈
                    self._finish_entry(pos, o, sig, f, None)
                return pos
            # 只掛單被拒：價格已經比訊號價好，直接市價進場
        cid = f"{tag}e"
        try:
            order = self._entry_market(sig.symbol, buy, ps, qty, cid)
        except OrderUnknown as e:
            raise EntryUnknown(f"{e}。{self._unknown_text(sig.symbol, ps, cid)}") from e
        for _ in range(3):  # 查單時可能還沒成交完：等到最後結果，才知道實際數量
            if str(order.get("status") or "").upper() not in ("NEW", "PARTIALLY_FILLED"):
                break
            time.sleep(1)
            try:
                order = self.client.order(sig.symbol, cid)
            except Exception as e:
                print(f"{sig.symbol} 查市價進場單失敗: {e}", flush=True)
        filled = float(order.get("executedQty") or 0)
        entry = float(order.get("avgPrice") or 0)
        if filled <= 0 and str(order.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):  # 查價失敗不能蓋掉這個
            raise EntryUnknown(f"市價單狀態 {order.get('status')}。{self._unknown_text(sig.symbol, ps, cid)}")
        if not entry:
            try:
                entry = self.client.price(sig.symbol)
            except Exception as e:  # 已經成交了：不能因為查價失敗就丟下倉位，先用訊號價算止損
                if filled <= 0:
                    raise
                print(f"{sig.symbol} 查價失敗，進場價先用訊號價: {e}", flush=True)
                entry = sig.price
        if filled <= 0:
            if str(order.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):  # 查單時還沒成交完
                raise EntryUnknown(f"市價單狀態 {order.get('status')}。{self._unknown_text(sig.symbol, ps, cid)}")
            raise RuntimeError(f"市價單沒有成交：{order}")
        pos = self._new_pos(sig, f, tag, entry, warn)
        if int(round(filled / f.step)) < len(_portions(sig)) + 1 \
                and str(order.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):
            raise EntryUnknown(f"市價單還沒成交完（{filled:g}）。{self._unknown_text(sig.symbol, ps, cid)}")
        if int(round(filled / f.step)) < len(_portions(sig)) + 1:  # 盤口太薄只成交幾個最小單位：分不出止盈，平掉
            try:
                self._abandon(pos, sig, filled, entry, [order.get("orderId")])
            except Exception as e:  # 沒平完：留在記錄裡，由 manage 繼續平
                pos["entry_fail"] = str(e)
                return pos
            raise RuntimeError(f"市價單只成交 {filled:g}，數量太少分不出止盈，已平掉")
        self._arm(pos, sig, f, filled, entry, [order.get("orderId")])
        return pos

    def _entry_market(self, symbol: str, side: str, ps: str, qty: str, cid: str) -> dict:
        """進場的市價單：結果不明時不重送（見 BinanceFutures.entry_market_order），之後用訂單編號追查。"""
        send = getattr(self.client, "entry_market_order", None) or self.client.market_order
        return send(symbol, side, ps, qty, cid)

    def adopt_entry(self, rec: dict, sig: Signal, f: Filters, fresh: bool = False) -> tuple[str, dict | None]:
        """用訂單編號查上次送出、沒記到結果的進場單。回傳 ("pos", 持倉記錄)：查到了，交給 manage 接著做；
        ("wait", None)：還沒有最後結果，或剛送出還不能斷定；("none", None)：確定沒有下成。查詢失敗往外丟。
        這裡不送任何新單：止損、止盈可能在程式被停掉前已經掛上、甚至已經成交，只留記號讓 manage 先查再補。"""
        tag, sym = rec["tag"], sig.symbol

        def state(o):
            return str((o or {}).get("status") or "").upper(), float((o or {}).get("executedQty") or 0)

        lim = self._lookup(self.client.order, sym, f"{tag}l")
        mkt = self._lookup(self.client.order, sym, f"{tag}e")
        lst, ldone = state(lim)
        mst, mdone = state(mkt)
        if "NEW" in (lst, mst) or "PARTIALLY_FILLED" in (lst, mst) or (lim is not None and lst in DEAD and ldone > 0
                                                                      and mkt is None):
            if lim is None or mst in ("NEW", "PARTIALLY_FILLED"):
                return "wait", None  # 市價單還在成交
            # 限價單還掛著，或取消前成交了一部分：照一般的限價進場接著做（逾時取消、剩下的改市價都在 manage_pending）
            ticks = sig.price / f.tick
            px = float(lim.get("price") or 0) or (math.floor(ticks + 1e-9) if sig.direction > 0 else math.ceil(ticks - 1e-9)) * f.tick
            total = float(lim.get("origQty") or 0) or float(rec.get("qty") or 0)
            pos = self._new_pos(sig, f, tag, px, "")
            pos["pending"] = {"order": lim.get("orderId"), "cid": f"{tag}l", "price": px, "qty": fmt(total, f.step),
                              "qty_f": total, "deadline": float(rec.get("t") or 0) + self.cfg.entry_wait}
            if sig.exit.get("limit"):
                pos["pending"].update({"resting": True, "deadline": _limit_deadline(sig)})
            return "pos", pos
        parts = [(q, float(o.get("avgPrice") or 0) or sig.price, o.get("orderId"))
                 for o, q in ((lim, ldone), (mkt, mdone)) if o is not None and q > 0]
        if not parts:
            return ("wait" if fresh else "none"), None  # fresh：剛送出，查不到可能只是幣安還沒建好
        qty = sum(q for q, _, _ in parts)
        entry = sum(q * p for q, p, _ in parts) / qty
        ids = [i for _, _, i in parts]
        pos = self._new_pos(sig, f, tag, entry, "")
        if ldone > 0:
            pos["maker_qty"] = ldone
        if int(round(qty / f.step)) < len(_portions(sig)) + 1:  # 成交太少分不出止盈：平掉不做（沒平完由 manage 接著平）
            try:
                self._abandon(pos, sig, qty, entry, ids)
            except Exception as e:
                print(f"{sym} 成交太少的進場單還沒平完: {_clean_err(e)}", flush=True)
            return "pos", pos
        self._prime(pos, sig, f, qty, entry, ids)
        pos["stop_id"] = None
        pos["pending_close"] = f"{tag}x"  # 進場後止損掛不上時送過的市價平倉：manage 先查（_resolve_close），查無就清掉
        pos["tp_ids"] = [None] * len(pos["tps"])
        if self.cfg.maker_tp:
            pos["tp_kind"] = "limit"
        stop = self._lookup(self.client.algo_order_by_client, f"{tag}s0")
        if stop is None or not stop.get("algoId"):
            # 止損沒有送出過：止盈也一定還沒掛。和「進場後止損沒掛上」同一個狀態，manage 補止損後一起掛止盈
            pos["need_tps"] = pos["close_retry"] = True
        else:
            # 止損送出過（可能已觸發）：manage 用編號接手；止盈逐張先查，查不到的才補
            pos["stop_unknown"] = f"{tag}s0"
            pos["tp_try"] = {str(n): f"{tag}t{n + 1}" for n in range(len(pos["tps"]))}
        return "pos", pos

    def finished_entry(self, rec: dict, sig: Signal, store: Store) -> str:
        """備份還原出來的「進場中」記錄：回傳不能接手的原因，"" = 可以照 adopt_entry 處理。只查，不送任何單；查詢失敗往外丟。
        進場成交過不代表倉位還在（可能早就平掉，交易所上的數量是別張單的）。要進場單還掛著，
        或交易所比記錄多出至少這張的數量、而且它自己的第一張止損還掛著，才接手。"""
        tag, sym = rec["tag"], sig.symbol
        found = [o for o in (self._lookup(self.client.order, sym, f"{tag}{k}") for k in "le") if o]
        if any(str(o.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED") for o in found):
            return ""
        done = sum(float(o.get("executedQty") or 0) for o in found)
        if done <= 0:  # 沒有成交過：adopt_entry 會說沒有下成（或剛送出，再等一下）
            return ""
        key = (sym, sig.side)
        known = sum(p["pending"]["qty_f"] if p.get("pending") else p.get("remaining", 0.0)
                    for p in store.positions.values() if (p["symbol"], p["side"]) == key)
        have = self.client.positions().get(key, 0.0)
        if have >= known + done - rec["step"] / 2:
            stop = self._lookup(self.client.algo_order_by_client, f"{tag}s0")
            if str((stop or {}).get("algoStatus") or "").upper() == "NEW":
                return ""
        return (f"狀態檔是從備份還原的，裡面這張進場單（成交 {done:g}）不能確認倉位還在：交易所上這個方向有 {have:g}，"
                f"其他單的記錄合計 {known:g}。程式不接手、不掛單，請到幣安核對倉位和止損")

    def past_entry(self, sig: Signal, store: Store) -> str:
        """這個訊號以前是不是已經送過進場單（狀態檔從備份還原，記錄裡沒有）。只查，不送任何單。回傳見 Trader._done_before_recovery。"""
        found = [o for o in (self._lookup(self.client.order, sig.symbol, f"{client_tag(sig)}{k}") for k in "le") if o]
        if any(str(o.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED") for o in found):
            return "live"
        if found:
            return "狀態檔是從備份還原的，交易所上查到這個訊號已經送過進場單，不重複開倉；倉位如果還在，請自己到幣安看止損止盈"
        key = (sig.symbol, sig.side)
        mine = [p for p in store.positions.values() if (p["symbol"], p["side"]) == key]
        known = sum(p["pending"]["qty_f"] if p.get("pending") else p.get("remaining", 0.0) for p in mine)
        have = self.client.positions().get(key, 0.0)
        if have > known + max([p["step"] / 2 for p in mine], default=1e-9):
            return f"狀態檔是從備份還原的，交易所上這個方向有 {have:g}，比記錄的多，可能已經開過，不重複開倉；請到幣安核對"
        return ""

    @staticmethod
    def _unknown_text(symbol: str, ps: str, cid: str) -> str:
        return (f"交易所上可能有 {symbol} {ps} 的倉位卻沒有止損，請馬上到幣安檢查"
                f"（client id {cid}）；每小時的倉位比對發現多出來的數量也會再提醒")

    def _new_pos(self, sig: Signal, f: Filters, tag: str, entry: float, warn: str) -> dict:
        """還沒成交的單：數量 0，價位先用 entry 算（限價進場時是掛單價），成交後由 _arm() 用實際成交價重算。"""
        d = sig.direction
        risk = abs(sig.price - sig.sl) / sig.price * entry
        r_mult = [abs(t - sig.price) / abs(sig.price - sig.sl) for t in sig.tps]
        pos = {"id": pos_id(sig), "strategy": sig.strategy,
               "symbol": sig.symbol, "interval": sig.interval, "side": sig.side, "signal": sig.to_dict(),
               "qty": fmt(0, f.step), "qty_f": 0.0, "remaining": 0.0, "fills": [],
               "step": f.step, "tick": f.tick, "slices": [],
               "entry": entry, "stop": entry - d * risk, "tps": [entry + d * k * risk for k in r_mult],
               "risk_usdt": 0.0, "tps_hit": 0, "trail_from": None,
               "opened": int(time.time() * 1000), "close_side": "SELL" if d > 0 else "BUY", "tag": tag,
               "entry_orders": [], "close_orders": [], "tp_ids": []}
        if warn:
            pos["warn"] = warn
        return pos

    def _arm(self, pos: dict, sig: Signal, f: Filters, qty: float, entry: float, order_ids: list) -> None:
        """成交後：價位以實際成交價重算（止損距離照訊號的比例），掛止損和三個止盈。
        掛不上止損就馬上平掉這張單；連平倉都沒成功時設 pos["entry_fail"]（要推播的說明），這張單照樣交給 manage。"""
        self._prime(pos, sig, f, qty, entry, order_ids)
        stop, tag = pos["stop"], pos["tag"]
        # 送單前先把記錄改成「已成交、止損和止盈還沒掛」（送單前會存檔）：程式在這之後被停掉，重啟後 manage 會先用編號查
        # 止損（可能已掛上、甚至已觸發）再補，不會把成交過的進場再布置一次（重掛的止盈會馬上成交、已止損的虧損沒記帳）
        pos.pop("pending", None)
        pos.update({"stop_id": None, "stop_unknown": f"{tag}s0", "need_tps": True, "close_retry": True,
                    "tp_ids": [None] * len(pos["tps"])})
        if self.cfg.maker_tp:
            pos["tp_kind"] = "limit"
        try:
            pos["stop_id"] = self._place_stop(pos, stop, 0)
        except Exception as e:
            pos["stop_id"] = None
            if isinstance(e, BinanceError):  # 明確被拒：沒有這張止損。結果不明、斷線的留著 stop_unknown，之後先查（見 _resolve_stop）
                pos.pop("stop_unknown", None)
            try:
                self._close_rest(pos, "x")
            except Exception as e2:
                # 平倉也沒成功（被拒、只成交一部分、結果不明）：倉位可能還在而且沒有止損。
                # 不能丟例外（呼叫端會放棄這張單）：留在記錄裡，由 manage 幾秒後先查平倉結果，再補掛止損或平掉
                pos["close_retry"] = True
                pos["need_tps"] = True  # 之後止損補得上，止盈也要一起掛
                pos["entry_fail"] = (f"止損掛單失敗（{e}），市價平倉沒有完成（{e2}）；還剩 {pos['remaining']:g}，"
                                     f"目前沒有止損！請留意，幾秒後自動重試")
                return
            if pos.get("stop_unknown"):  # 倉位平了，但止損單可能還掛著：留到查清楚、取消後才結算
                pos["entry_fail"] = f"止損掛單結果不明（{e}），已市價平倉；確認沒有留下止損單後結算"
                return
            raise RuntimeError(f"止損掛單失敗，已市價平倉：{e}")
        for k in ("stop_unknown", "need_tps", "close_retry"):
            pos.pop(k, None)
        self._place_tps(pos)

    def _prime(self, pos: dict, sig: Signal, f: Filters, qty: float, entry: float, order_ids: list) -> None:
        """成交後的記錄：價位以實際成交價重算、分好止盈的數量、算好出場時間。不送任何單。"""
        d = sig.direction
        ps = sig.side
        risk = abs(sig.price - sig.sl) / sig.price * entry
        r_mult = [abs(t - sig.price) / abs(sig.price - sig.sl) for t in sig.tps]
        stop = entry - d * risk
        tps = [entry + d * k * risk for k in r_mult]
        steps = int(round(qty / f.step))
        portions = _portions(sig)
        pos.update({"qty": fmt(qty, f.step), "qty_f": qty, "remaining": qty, "fills": [],
                    "slices": [k * f.step for k in split(steps, portions)], "entry": entry, "stop": stop, "tps": tps,
                    "be": breakeven(Signal(sig.symbol, sig.interval, sig.side, sig.time, entry, stop, tps, ""),
                                    self.cfg.fee),
                    "trail": float(sig.exit.get("trail") or 0) / sig.price * entry,
                    "risk_usdt": qty * risk,
                    "entry_orders": [x for x in order_ids if x is not None]})
        pos["entry_order"] = pos["entry_orders"][0] if pos["entry_orders"] else None
        if sig.exit.get("exit_at"):  # 下架做空：訊號直接給平倉時間（之後 step_delist_exits 只會往前改）
            pos["exit_at"] = int(sig.exit["exit_at"])
        elif sig.exit.get("max_bars"):
            # 成交那根日線之後第 max_bars 根收盤（= 成交日 + max_bars + 1 天的 00:00 UTC）還沒出場就市價平倉，和研究的 60 根一樣
            bar_ms = int(sig.exit.get("bar_ms") or 86_400_000)
            n = int(sig.exit["max_bars"])
            pos["exit_at"] = ((int(time.time() * 1000) // bar_ms + n + 1) * bar_ms if sig.exit.get("limit")
                              else int(sig.time.timestamp() * 1000) + n * bar_ms)  # 收盤市價進場（新幣做空）：從訊號收盤算

    def _place_tps(self, pos: dict) -> None:
        """掛全部止盈。掛不上的記 None，之後由 manage 補。"""
        tag, sell, symbol = pos["tag"], pos["close_side"], pos["symbol"]
        todo = list(zip(pos["tps"], pos["slices"][:3]))
        pos["tp_ids"] = [None] * len(todo)
        if self.cfg.maker_tp:
            pos["tp_kind"] = "limit"
        for n, (tp, _) in enumerate(todo):
            # 送之前先記 tp_try（送單前會存檔）：結果不明、或程式在中途被停掉，之後補掛前都會先用編號查
            tries = pos.setdefault("tp_try", {})
            tries[str(n)] = f"{tag}t{n + 1}"
            pos.setdefault("tp_try_at", {})[str(n)] = time.time()

            def send():
                q = self._tp_qty(pos, n)
                if q <= 0:  # 換過規格、數量不夠分：輪到它時由 manage 用剩下的補
                    return {}
                pos["slices"][n] = q
                qty, px = fmt(q, pos["step"]), fmt(tp, pos["tick"])
                if self.cfg.maker_tp:
                    return self.client.limit_order(symbol, sell, pos["side"], qty, px, f"{tag}t{n + 1}", tif="GTC")
                return self.client.conditional_order(symbol, sell, pos["side"], "TAKE_PROFIT_MARKET", px,
                                                     quantity=qty, client_id=f"{tag}t{n + 1}")
            try:
                try:
                    r = send()
                except BinanceError as e:
                    if not self._adopt_rules(pos, e, strict=False):
                        raise
                    r = send()  # 合約規格改了：照新單位重送一次
                if self.cfg.maker_tp:
                    pos["tp_ids"][n] = r.get("orderId")
                    if self._orders is not None:
                        self._orders.setdefault(symbol, set()).add(r.get("orderId"))
                else:
                    pos["tp_ids"][n] = r.get("algoId")
                tries.pop(str(n), None)
            except Exception as e:
                if isinstance(e, BinanceError):  # 明確被拒：沒有這張單。結果不明的留著 tp_try
                    tries.pop(str(n), None)
                print(f"{symbol} TP{n + 1} 掛單失敗: {e}", flush=True)
        if not pos.get("tp_try"):
            pos.pop("tp_try", None)

    def _abandon(self, pos: dict, sig: Signal, qty: float, entry: float, order_ids: list) -> None:
        """成交太少、分不出止盈：市價平掉不做。沒平完就丟例外，但這張單已經是一般持倉（時間到、要平掉）：
        有止損保護，由 manage 幾秒後先查上一張平倉單的結果再繼續平，平完才從記錄拿掉、不記帳本。"""
        risk = abs(sig.price - sig.sl) / sig.price * entry
        pos.update({"qty": fmt(qty, pos["step"]), "qty_f": qty, "remaining": qty, "fills": [], "slices": [], "tps": [],
                    "tp_ids": [], "entry": entry, "stop": entry - sig.direction * risk, "stop_id": None, "trail": 0.0,
                    "risk_usdt": qty * risk, "entry_orders": [x for x in order_ids if x is not None],
                    "exit_at": 1, "abandon": True})
        pos["pending_close"] = f"{pos['tag']}x"  # 送之前先查：可能是上次送過、結果不明的
        pos.pop("pending", None)
        self._exit_market(pos, "x", "成交太少、分不出止盈")

    def _finish_entry(self, pos: dict, o: dict, sig: Signal, f: Filters, chase: dict | None) -> None:
        """限價進場結束（全部成交，或逾時取消後剩下的已市價補上）：合併成交、掛止損止盈，拿掉 pending。"""
        parts = []
        lim = float(o.get("executedQty") or 0)
        if lim > 0:
            parts.append((lim, float(o.get("avgPrice") or 0) or pos["pending"]["price"], o.get("orderId")))
        if chase:
            q = float(chase.get("executedQty") or 0)
            if q > 0:
                parts.append((q, float(chase.get("avgPrice") or 0) or self.client.price(sig.symbol), chase.get("orderId")))
        qty = sum(q for q, _, _ in parts)
        entry = sum(q * p for q, p, _ in parts) / qty
        pos["maker_qty"] = lim
        self._arm(pos, sig, f, qty, entry, [i for _, _, i in parts])
        pos.pop("pending", None)

    def _entry_vanished(self, pos: dict) -> bool:
        """限價進場單查無此單（-2013）時，能不能當作「已取消、沒有成交」放掉。
        幣安只有「已取消或過期、沒有成交、建立超過 3 天」的單查不到，所以要同時符合：夠久了（日線吞沒：等待的 3 天已到期）、
        掛單清單裡也沒有它、交易所上這個方向的倉位和其他單的記錄剛好對得上。還不夠久回 False；對不上就丟例外，留著、推播。"""
        p, now_t = pos["pending"], time.time()
        old = now_t - pos["opened"] / 1000 >= LOST_ORDER_AGE or (p.get("resting") and now_t >= p["deadline"])
        if not old or self._siblings is None:
            return False
        if any(o.get("orderId") == p["order"] for o in self.client.open_orders(pos["symbol"])):
            return False
        live = self.client.positions().get((pos["symbol"], pos["side"]), 0.0)
        known = sum(float(s.get("remaining") or 0) for s in self._siblings)
        if abs(live - known) > pos["step"] / 2:
            raise RuntimeError(f"限價進場單查無此單，交易所上這個方向有 {live:g}、其他單的記錄合計 {known:g}，對不起來："
                               f"可能其實成交了而沒有止損，請到幣安檢查；這張先留著，不自動處理")
        return True

    def manage_pending(self, pos: dict, notify) -> None:
        """限價進場還沒結束：成交了就掛止損止盈；逾時就取消，剩下的市價補上。
        沒成交任何數量、市價又下不了（例如剩下的不到最小名目金額）就放棄這張單（pos["drop"]）。"""
        p = pos["pending"]
        sig = signal_from(pos["signal"])
        f = Filters(step=pos["step"], min_qty=0.0, max_qty=1e18, tick=pos["tick"], min_notional=0.0)
        name = f"{_pair(pos['symbol'])} {_pslot(pos)} {_side_text(pos['side'])}"
        if p.get("canceled"):  # 上一輪已經取消、市價補單沒完成：用取消時的結果接著做
            o = p["canceled"]
        else:
            try:
                o = self.client.order_by_id(pos["symbol"], p["order"])
            except BinanceError as e:
                if e.code != NOT_FOUND or not self._entry_vanished(pos):
                    raise
                pos["drop"] = True
                notify(f"{name}：限價單 {p['price']:.6g} 沒有成交（已取消或過期，交易所已查不到），這張不做")
                return
            st = str(o.get("status") or "").upper()
            now_t = time.time()
            if st == "PARTIALLY_FILLED":
                # 已經有倉位但還沒掛止損：最多再等 PARTIAL_GRACE 秒（通常幾秒內就會成交完），之後剩下的改市價、掛上止損
                p.setdefault("partial_at", now_t)
            if (st in ("NEW", "PARTIALLY_FILLED") and now_t < p["deadline"]
                    and now_t - p.get("partial_at", now_t) < PARTIAL_GRACE):
                return
            if st in ("NEW", "PARTIALLY_FILLED"):
                o = self.client.cancel_order(pos["symbol"], p["order"])  # 回傳取消前成交了多少
                st = str(o.get("status") or "").upper()
                if st in ("NEW", "PARTIALLY_FILLED"):  # 取消還沒生效：下一輪再看
                    return
            p["canceled"] = {k: o.get(k) for k in ("orderId", "status", "executedQty", "avgPrice")}
        done = float(o.get("executedQty") or 0)
        rest_steps = int(round((p["qty_f"] - done) / pos["step"]))
        chase = None
        if rest_steps > 0 and p.get("resting"):  # 日線吞沒：不追市價，沒成交的部分就取消
            if done <= 0:
                pos["drop"] = True
                notify(f"{name}：限價單 {p['price']:.6g} 沒有成交（已取消），這張不做")
                return
        elif rest_steps > 0:
            buy = "BUY" if sig.direction > 0 else "SELL"
            # 上一輪可能送過、結果不明：先查單，不重複下單。查詢失敗要往外丟（下一輪再查），不能當成「市價下不了」而放棄
            chase = self._lookup(self.client.order, pos["symbol"], f"{pos['tag']}e")
            unread = p.get("chase_unread")  # 送出後回 200 但讀不出來的時間：很可能成交了只是還查不到，不再送第二次
            if chase is None and unread:
                if time.time() - unread < ENTRY_LOOKUP_GRACE:
                    raise EntryUnknown(f"進場的市價補單回應讀不出來，還查不到結果。"
                                       f"{self._unknown_text(pos['symbol'], pos['side'], pos['tag'] + 'e')}")
                if done <= 0:
                    pos["drop"] = True
                    notify(f"{name}：限價單 {p['price']:.6g} 沒有成交，改市價的單也查無此單，這張不做")
                    return
            try:
                if chase is None and not unread:
                    chase = self._entry_market(pos["symbol"], buy, pos["side"],
                                               fmt(rest_steps * pos["step"], pos["step"]), f"{pos['tag']}e")
            except OrderUnknown as e:
                if isinstance(e, UnreadableReply):
                    p["chase_unread"] = time.time()
                raise EntryUnknown(f"{e}。{self._unknown_text(pos['symbol'], pos['side'], pos['tag'] + 'e')}") from e
            except BinanceError as e:
                if done <= 0:
                    pos["drop"] = True
                    notify(f"{name}：限價單 {p['price']:.6g} 沒有成交，改市價也下不了（{e}），這張不做")
                    return
                print(f"{pos['symbol']} 限價進場剩下的改市價失敗，用已成交的 {done:g} 繼續: {e}", flush=True)
        if str((chase or {}).get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):
            raise RuntimeError("進場的市價補單還沒有結果，幾秒後再查")
        total = done + float((chase or {}).get("executedQty") or 0)
        steps = int(round(total / pos["step"]))
        portions = _portions(sig)
        if steps < len(portions) + 1:  # 數量太少分不出三個止盈和最後追蹤的部分：平掉不做
            if total > pos["step"] / 2:
                q = float((chase or {}).get("executedQty") or 0)
                px = (done * (float(o.get("avgPrice") or 0) or p["price"])
                      + q * (float((chase or {}).get("avgPrice") or 0) or p["price"])) / total
                self._abandon(pos, sig, total, px, [x.get("orderId") for x in (o, chase or {})])
            pos["drop"] = True
            notify(f"{name}：限價單只成交 {done:g}，數量太少分不出止盈，已平掉、這張不做")
            return
        try:
            self._finish_entry(pos, o, sig, f, chase)
        except Exception as e:  # 止損掛不上：_arm 已經市價平掉（或平倉也失敗，訊息裡會講）。不能留著 pending 下一輪再做一次
            if pos["qty_f"] <= 0:  # 還沒走到掛止損（例如查成交價失敗）：倉位還在，不能放棄，下一輪接著做
                raise
            # 已經成交又平掉：真的有虧損，下一輪照一般平倉結算、記進帳本
            notify(f"{name}：進場成交後{e}")
            return
        if pos.get("entry_fail"):
            notify(f"{name}：進場成交後{pos.pop('entry_fail')}")
            return
        how = ("全部掛單成交" if rest_steps <= 0 else f"掛單成交 {done:g}，其餘取消") if p.get("resting") else \
            ("全部掛單成交" if rest_steps <= 0 else f"掛單成交 {done:g}，其餘沒有補上" if chase is None
             else f"掛單成交 {done:g}，其餘市價")
        notify(f"{name}：進場 {pos['qty']} @ {pos['entry']:.6g}（{how}），止損 {pos['stop']:.6g}，"
               f"TP {' / '.join(f'{t:.6g}' for t in pos['tps'])}")

    def _place_stop(self, pos: dict, price: float, version):
        """止損用這張單剩下的數量掛（雙向持倉下 SELL+LONG / BUY+SHORT 只會減倉，不會反向開倉）。
        掛上去的數量記在 stop_qty：止損成交時用來判斷有沒有多平到同幣同向另一張單的數量。"""
        self._stop_tried = True
        cid = f"{pos['tag']}s{version}"
        if pos.get("new_rules") and floor_to(pos["remaining"], pos["step"]) <= 0:
            raise RuntimeError(f"剩下的 {pos['remaining']:g} 不足一個數量單位，掛不了止損")  # 下一輪 manage 當零頭處理
        self._shave(pos)
        qty = pos["remaining"]
        try:
            try:
                r = self._send_stop(pos, price, qty, cid)
            except BinanceError as e:
                if not self._adopt_rules(pos, e):
                    raise
                self._shave(pos)  # 合約規格改了：照新單位重送一次，舊止損這時還掛著
                qty = pos["remaining"]
                r = self._send_stop(pos, price, qty, cid)
        except BinanceError as e:
            if e.code != -2022:
                raise
            # 止損數量比交易所上的倉位大（記錄的剩餘數量和實際倉位對不上）：先用實際倉位掛，保住保護，並推播數字
            live = self.client.positions().get((pos["symbol"], pos["side"]), 0.0)
            if pos.get("new_rules"):
                live = floor_to(live, pos["step"])
            if live <= pos["step"] / 2 or live >= qty:
                raise
            _warn(pos, f"交易所上只有 {live:g}，程式記錄剩 {qty:g}，止損先用 {live:g} 掛")
            r = self._send_stop(pos, price, live, f"{pos['tag']}s{version}c")
            qty = live
        pos["stop_qty"] = float(fmt(qty, pos["step"]))
        if self._open is not None:
            self._open.setdefault(pos["symbol"], set()).add(r.get("algoId"))  # 這一輪的掛單快取也要有新止損
        return r.get("algoId")

    def _send_stop(self, pos: dict, price: float, qty: float, cid: str) -> dict:
        """送出一張止損。結果不明時把內容記在 stop_try：同一個 id 再送時幣安用戶端會查回前一張，
        價位、數量都一樣才能當成掛好了；內容不同就先把前一張找出來列入待撤，再用新的 id 掛。
        一定先查再送：直接重送被拒（-2021、-2022、被封）時，會以為前一張也不存在。"""
        want = [cid, self._stop_px(pos, price), fmt(qty, pos["step"])]
        last = pos.get("stop_try")
        if last:
            o = self._find_stop_try(last)
            if o is not None and last[:3] == want:  # 上次其實掛上了（已觸發也算，下一輪看狀態記帳）
                pos.pop("stop_try")
                return o
            self._retire_stop_try(pos, o)
        n = pos.get("stop_seq", 0)
        pos["stop_try"] = [*want, n]
        try:
            r = self.client.conditional_order(pos["symbol"], pos["close_side"], pos["side"], "STOP_MARKET", want[1],
                                              quantity=want[2], client_id=cid + (f"n{n}" if n else ""))
        except BinanceError:  # 明確被拒：沒有這張單
            pos.pop("stop_try", None)
            raise
        pos.pop("stop_try", None)
        return r

    def _find_stop_try(self, last: list) -> dict | None:
        """查結果不明的那張止損；沒掛上、已取消都回 None。查詢失敗不是「止損被拒」，不能讓 move_stop 拿去平倉。"""
        try:
            o = self._lookup(self.client.algo_order_by_client, last[0] + (f"n{last[3]}" if last[3] else ""))
        except BinanceError as e:
            if e.status == 418:
                raise
            raise RuntimeError(f"查不到上一張止損的結果，幾秒後再試（{e}）") from e
        if o is None or not o.get("algoId") or str(o.get("algoStatus") or "").upper() in DEAD:
            return None
        return o

    def _retire_stop_try(self, pos: dict, o: dict | None) -> None:
        """掛上了就列入待撤；之後的止損一律換新 id，不會查回這張。"""
        last = pos.pop("stop_try")
        if o is not None:
            self._add_stale(pos, o["algoId"], float(last[2]))
        pos["stop_seq"] = last[3] + 1

    def _resolve_stop_try(self, pos: dict) -> None:
        """這張單要結案了：結果不明的止損查清楚，掛上了就列入待撤。"""
        if pos.get("stop_try"):
            self._retire_stop_try(pos, self._find_stop_try(pos["stop_try"]))

    @staticmethod
    def _add_stale(pos: dict, oid, qty: float) -> None:
        if oid and oid != pos.get("stop_id") and all(x[0] != oid for x in pos.get("stale_stops", [])):
            pos.setdefault("stale_stops", []).append([oid, qty])

    def _drop_stale(self, pos: dict) -> None:
        """撤掉已經被新止損取代、但上次沒撤成的舊止損（平常沒有，不多打請求）。撤不掉的留著，每輪再試。
        撤之前已經成交的記在 stale_filled，由 _settle_stale 記帳。"""
        for x in list(pos.get("stale_stops") or []):
            try:
                self.client.cancel_conditional(x[0])
                o = self._lookup(self.client.algo_order, x[0])  # 已觸發的單撤單也不會報錯，要看狀態才知道
            except Exception as e:
                if isinstance(e, BinanceError) and e.status == 418:
                    raise
                print(f"{pos['symbol']} 舊止損 {x[0]} 還沒撤掉: {e}", flush=True)
                continue
            st = str((o or {}).get("algoStatus") or "").upper()
            if st in ("NEW", "TRIGGERING"):  # 還沒撤掉 / 剛觸發：下一輪再看
                continue
            got = None
            if st in self.FILLED:
                try:
                    got = self._triggered_qty(pos, o)
                except Exception as e:
                    if isinstance(e, BinanceError) and e.status == 418:
                        raise
                    print(f"{pos['symbol']} 舊止損 {x[0]} 的成交量還查不到: {e}", flush=True)
                    continue
                if got == "pending":
                    continue
            pos["stale_stops"].remove(x)
            if self._open is not None:
                self._open.get(pos["symbol"], set()).discard(x[0])
            if st in self.FILLED:
                price = float(o.get("actualPrice") or 0) or float(o.get("triggerPrice") or 0)
                pos.setdefault("stale_filled", []).append([x[1] if got is None else min(got, x[1]), price,
                                                           o.get("actualOrderId")])
        if not pos.get("stale_stops"):
            pos.pop("stale_stops", None)

    def _late_fills(self, pos: dict) -> None:
        """這張單已經平掉、但止損或止盈沒撤成，之後又成交：全部算多平的，交給 _settle_stale 看有沒有平到別張單。"""
        late = pos.setdefault("stale_filled", [])
        if pos.get("stop_id") is not None and not pos.get("stop_booked"):
            st, price = self.status(pos, pos["stop_id"])
            if st == "filled":
                late.append([pos.get("stop_qty", 0.0), price, None])
                pos["stop_booked"] = True
        for m in range(pos["tps_hit"], len(pos.get("tp_ids") or [])):
            if pos["tp_ids"][m] is None or str(m) in pos.get("tp_early", {}):
                continue
            st, price = self.tp_status(pos, pos["tp_ids"][m])
            done, self._short_fill = getattr(self, "_short_fill", None), None
            if st == "filled":
                late.append([done or pos["slices"][m], price or pos["tps"][m], None])
                pos.setdefault("tp_early", {})[str(m)] = price or pos["tps"][m]

    def _book_early_tps(self, pos: dict, name: str, notify) -> None:
        """前面的止盈還沒成交（單子不見了、補掛失敗），後面的卻先成交了：先照實記帳，不然記錄的數量會比交易所多。
        觸及和移止損等輪到它時再做。"""
        for m in range(pos["tps_hit"] + 1, len(pos["tps"])):
            early = pos.get("tp_early", {})
            if str(m) in early or m >= len(pos["tp_ids"]) or pos["tp_ids"][m] is None:
                continue
            self._short_fill = None
            st, price = self.tp_status(pos, pos["tp_ids"][m])
            done, self._short_fill = self._short_fill, None
            if st == "gone":
                self._book_gone(pos, m, self._gone_fill)
                pos["tp_ids"][m] = None
            if st != "filled":
                continue
            q = min(pos["slices"][m] if done is None else done, pos["remaining"])
            pos["fills"].append([q, price or pos["tps"][m]])
            pos["remaining"] = max(0.0, pos["remaining"] - q)
            pos.setdefault("tp_early", {})[str(m)] = price or pos["tps"][m]
            notify(f"{name}：TP{m + 1} 比前面的止盈先成交（{q:g}），已照實記帳")

    def _settle_stale(self, pos: dict, stop_filled: bool, siblings) -> None:
        """舊止損在撤掉之前就成交了：這張單還有剩就算它的，超出的看有沒有平到同幣同向的另一張單。"""
        for qty, price, oid in pos.pop("stale_filled", []):
            own = 0.0 if stop_filled else min(qty, pos["remaining"])
            if own > pos["step"] / 2:
                pos["fills"].append([own, price])
                pos["remaining"] = max(0.0, pos["remaining"] - own)
                if oid:
                    pos.setdefault("close_orders", []).append(oid)
            if qty - own > pos["step"] / 2 and siblings:
                self._absorb_excess(pos, qty - own, price, siblings)

    def _close_rest(self, pos: dict, reason: str) -> None:
        """市價平掉這張單剩下的數量，並記下成交。"""
        if pos["remaining"] <= pos["step"] / 2:
            return
        self._shave(pos)
        if pos["remaining"] <= 0:
            return
        n = pos.get("close_n", 0)  # 前面有幾張平倉單只成交一部分：每張用不同的 id，查單才不會查到舊的
        cid = f"{pos['tag']}{reason}" + (f"c{n}" if n else "")
        # 上一次送同一個 id 沒有確定結果（例如中途出錯）：先查單，免得已經平過又再平一次（會平到同幣同向另一張單）
        kw = {"check_first": True} if pos.get("pending_close") == cid else {}
        before = pos.get("pending_close_at") if kw else None
        pos["pending_close"], pos["pending_close_at"] = cid, time.time()
        try:
            r = self.client.market_order(pos["symbol"], pos["close_side"], pos["side"],
                                         fmt(pos["remaining"], pos["step"]), cid, **kw)
        except OrderUnknown:  # 寬限從結果不明那一刻算（見 _unknown_result）
            pos["pending_close_at"] = time.time()
            raise
        except BinanceError as e:
            pos["pending_close_at"] = before  # 這次沒有送成：只剩上一次（如果有）不明
            if e.code in RULE_CODES:  # 明確被拒：沒有這張單
                pos.pop("pending_close", None)
            if self._adopt_rules(pos, e):  # 合約規格改了：照新單位重送（剛被明確拒絕，沒有這張單）
                pos.pop("pending_close", None)
                return self._close_rest(pos, reason)
            if e.code != -2022 or not self._flat(pos):  # -2022：倉位已經不在，沒東西可平
                if not kw and 400 <= e.status < 500 and e.status != 418:
                    pos.pop("pending_close", None)  # 幣安明確拒絕（例如 -4131）：沒有這張單，重試時不必先查
                if e.code != -2022 or not self._write_off(pos):
                    raise
                pos.pop("pending_close", None)
                pos["close_n"] = n + 1
                return self._close_rest(pos, reason)  # 只平交易所上真的還有的數量
            r = {}  # 被別的單平掉了（止損或止盈已成交）：照目前價格記帳
        if str(r.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):  # 還沒有最後結果：留著 pending_close，下一輪查
            raise RuntimeError("市價平倉單還沒有結果，幾秒後再查")
        done = float(r["executedQty"]) if r.get("executedQty") not in (None, "") else pos["remaining"]
        if pos["remaining"] - done > pos["step"] / 2:
            # 盤口太薄時市價單可能只成交一部分就結束：只記成交的，剩下的還在交易所上，不能當成全平
            if done > pos["step"] / 2:
                pos["fills"].append([done, float(r.get("avgPrice") or 0) or self.client.price(pos["symbol"])])
                pos["remaining"] -= done
                if r.get("orderId"):
                    pos.setdefault("close_orders", []).append(r["orderId"])
            if done > pos["step"] / 2 or str(r.get("status") or "").upper() in DEAD:
                pos.pop("pending_close", None)
                pos["close_n"] = n + 1
            raise PartialClose(f"市價平倉只成交 {done:g}，還剩 {pos['remaining']:g}")
        price = float(r.get("avgPrice") or 0) or self.client.price(pos["symbol"])  # 查價失敗時 pending_close 要留著
        pos.pop("pending_close", None)
        pos.pop("close_retry", None)
        pos["fills"].append([pos["remaining"], price])
        pos["remaining"] = 0.0
        if r.get("orderId"):
            pos.setdefault("close_orders", []).append(r["orderId"])

    def _write_off(self, pos: dict) -> bool:
        """平倉數量比交易所上的倉位大（例如手動平過一部分）：記錄改成實際數量，少的照目前價格記帳，不然永遠平不掉。
        止盈先撤（部分成交的先照實記）。分不清是誰的時候回 False，下一輪再看。"""
        if self._siblings is None:  # 不在 manage 裡（剛進場）：不知道有沒有別張單
            return False
        pos.pop("pending_close", None)  # 剛被 -2022 拒絕：沒有這張單
        before = pos["remaining"]
        self._cancel_tps(pos)
        if before - pos["remaining"] > pos["step"] / 2:
            return True
        short = self._shortfall([pos, *self._siblings])
        gone = min(short or 0.0, pos["remaining"])
        if gone <= pos["step"] / 2:
            return False
        pos["fills"].append([gone, self.client.price(pos["symbol"])])
        pos["remaining"] = max(0.0, pos["remaining"] - gone)
        pos.pop("recheck", None)
        _warn(pos, f"平倉時交易所上的倉位比記錄少 {gone:g}（可能手動平過），少的照目前價格估算，請核對")
        return True

    def _unknown_result(self, pos: dict, at: float | None, qty: float, what: str) -> dict | None:
        """市價平倉單（要平 qty）結果不明、用編號又查無此單。at = 送出 / 結果不明的時間，舊狀態檔沒有就照舊當作沒下成。
        寬限內只等，不重送；過了寬限用交易所的倉位判斷。回傳 None = 沒有成交，可以重送；dict = 成交了，照它記帳；
        還分不清、查詢失敗都丟例外（幾秒後再看）：重送會平到同幣同向的另一張單。"""
        if at is None:
            return None
        wait = RuntimeError(f"{what}送出後還查不到結果，可能已經成交；先不重送，幾秒後再查")
        fresh = time.time() - at < ENTRY_LOOKUP_GRACE
        # 寬限內平常只等；沒有止損的平倉單才先看倉位，數量都還在就先掛回止損
        naked = bool(pos.get("pending_close")) and pos.get("stop_id") is None and not pos.get("stop_unknown")
        if fresh and not naked:
            raise wait
        short = self._missing(pos)
        half = pos["step"] / 2
        if short == "stop":  # 止損也成交了：照止損記帳，不會再送。兩張都成交的話多平的是別張單，記下來對
            if any(not s.get("pending") for s in self._siblings):
                pos.setdefault("recheck", []).append([qty, pos["stop"], _pslot(pos)])
            return None
        if short is not None and short <= half and pos.get("pending_close") and pos.get("stop_id") is None:
            self._backup_stop(pos)
        if fresh or short is None:
            raise wait
        gone = min(short, qty, pos["remaining"])
        if gone <= half:
            return None
        hit = self._find_fill(pos, gone, at)
        if hit:
            _warn(pos, f"{what}用編號查不到，成交明細裡找到它：平掉 {gone:g} @ {hit[0]:.6g}")
            return {"executedQty": gone, "avgPrice": hit[0], "orderId": hit[1]}
        px = self.client.price(pos["symbol"])
        pos.setdefault("settled", {})["price_estimated"] = True
        _warn(pos, f"{what}用編號查不到，但交易所上的倉位已經少了 {gone:g}：當作已成交、不重送，"
                   f"照目前價格 {px:.6g} 估算記帳，請核對")
        return {"executedQty": gone, "avgPrice": px}

    def _missing(self, pos: dict):
        """交易所上的倉位比「結果不明的這張平倉單沒有成交」時該有的少多少。"stop" = 這張單的止損成交了；None = 還分不清。"""
        if self._siblings is None:
            return None
        self.begin_step()
        self._resolve_stop(pos)
        last = pos.get("stop_try")
        if last:
            o = self._find_stop_try(last)
            if o is not None and str(o.get("algoStatus") or "").upper() != "NEW":  # 已觸發：下面對帳
                self._retire_stop_try(pos, o)
        self._drop_stale(pos)
        if pos.get("stale_stops"):
            return None
        self._settle_stale(pos, False, self._siblings)
        before = self._own_state(pos)
        if before is None or before == "stop":
            return before
        sibs = [s for s in self._siblings if s.get("pending") or s["remaining"] > s["step"] / 2]
        unknown, amounts = [], 0.0
        for s in sibs:  # 別張單也有結果不明的平倉單：兩張不能互相等，但只有全部成交、全部沒成交才分得清
            if s.get("pending_tp"):
                cid, at, q = s["pending_tp"][1], s.get("pending_tp_at"), s["slices"][s["pending_tp"][0]]
            elif s.get("pending_close"):
                cid, at, q = s["pending_close"], s.get("pending_close_at"), s["remaining"]
            else:
                continue
            if at is None or time.time() - at < ENTRY_LOOKUP_GRACE or self._lookup(self.client.order, s["symbol"], cid) is not None:
                return None  # 輪到它時會查清楚
            unknown.append(s)
            amounts += q
        if sibs:
            rest = self._shortfall(sibs, unknown)
        else:
            rest = -self.client.positions().get((pos["symbol"], pos["side"]), 0.0)
        self.begin_step()
        if rest is None or self._own_state(pos) != before:  # 查倉位的同時止盈、止損剛好成交：下一輪再看
            return None
        short = pos["remaining"] - before + rest
        if unknown and pos["step"] / 2 < short:
            mine = pos["slices"][pos["pending_tp"][0]] if pos.get("pending_tp") else pos["remaining"] - before
            if short < mine + amounts - pos["step"] / 2:
                return None
        return short

    def _own_state(self, pos: dict):
        """這張單掛著的止盈已經成交、還沒記帳的數量；"stop" = 止損成交了；None = 剛觸發還沒有結果。"""
        st = self.status(pos, pos.get("stop_id"))[0]
        if st in ("filled", "pending"):
            return "stop" if st == "filled" else None
        if st == "gone":
            pos["stop_id"] = None
        done = 0.0
        for m, oid in enumerate(pos.get("tp_ids") or []):
            if oid is None or m < pos["tps_hit"] or str(m) in pos.get("tp_early", {}):
                continue
            if pos.get("tp_kind") == "limit":
                done += float((self._lookup(self.client.order_by_id, pos["symbol"], oid) or {}).get("executedQty") or 0)
                continue
            st = self.status(pos, oid)[0]
            got = self._triggered_qty(pos, self._algo) if st == "filled" else 0.0
            if "pending" in (st, got):
                return None
            done += pos["slices"][m] if got is None else got
        return done

    def _find_fill(self, pos: dict, qty: float, at: float) -> tuple | None:
        """成交明細裡 at 前後、程式不認得、數量剛好 qty 的那張平倉單：（均價, 訂單 id）。找不到或不只一張回 None。"""
        try:
            rows = self.client.recent_trades(pos["symbol"])
        except Exception as e:
            if isinstance(e, BinanceError) and e.status == 418:
                raise
            print(f"{pos['symbol']} 查成交明細失敗，成交價改用估算: {_clean_err(e)}", flush=True)
            return None
        known = {str(x) for s in (pos, *self._siblings) for x in s.get("close_orders") or []}
        orders: dict = {}
        for t in rows or []:
            if (t.get("side") == pos["close_side"] and t.get("positionSide") == pos["side"]
                    and int(t.get("time") or 0) >= (at - 60) * 1000 and str(t.get("orderId")) not in known):
                orders.setdefault(t["orderId"], []).append((float(t["qty"]), float(t["price"])))
        hits = [(sum(q * p for q, p in v) / sum(q for q, _ in v), k) for k, v in orders.items()
                if abs(sum(q for q, _ in v) - qty) <= pos["step"] / 2]
        return hits[0] if len(hits) == 1 else None

    def _shortfall(self, group: list, unsure=()) -> float | None:
        """同幣同向這幾張單的記錄，合計比交易所多多少。有哪張單可能剛成交、還沒處理時回 None：數字還不能拿來分配。
        unsure：這幾張的市價平倉單結果不明，照「沒有成交」算（只給 _missing 用）。
        先查倉位再重抓掛單：查倉位之前成交的，掛單清單裡一定已經沒有它。"""
        group = [s for s in group if s.get("pending") or s["remaining"] > s["step"] / 2]
        if not group:
            return 0.0
        want = 0.0
        for s in group:  # 限價進場還沒結束（日線吞沒可能掛很久）：只算已經成交的。要在查倉位之前查，中間剛好成交才不會多算
            if s.get("pending"):
                if s["pending"].get("canceled"):
                    return None
                want += float(self.client.order_by_id(s["symbol"], s["pending"]["order"]).get("executedQty") or 0)
        live = self.client.positions().get((group[0]["symbol"], group[0]["side"]), 0.0)
        self.begin_step()
        for s in group:
            if s.get("pending"):
                continue
            if any(s.get(k) for k in ("stop_unknown", "stop_try", "stale_stops", "stale_filled", "tp_try")):
                return None
            if (s.get("pending_close") or s.get("pending_tp")) and not any(s is u for u in unsure):
                return None
            if s.get("stop_id") is not None and not self._is_open(s, s["stop_id"]):
                return None
            want += s["remaining"]
            for m, oid in enumerate(s.get("tp_ids") or []):
                if oid is None or m < s["tps_hit"] or str(m) in s.get("tp_early", {}):
                    continue
                if not self._is_open(s, oid, s.get("tp_kind", "algo")):
                    return None
                if s.get("tp_kind") == "limit":  # 還掛著的止盈已成交的部分：取消或全部成交時才記，這裡先扣
                    want -= float(self.client.order_by_id(s["symbol"], oid).get("executedQty") or 0)
        return want - live

    def _resolve_close(self, pos: dict) -> None:
        """上一次平倉單結果不明：先查清楚成交多少再做別的事。不查就掛止損或再平，同幣同向還有別張單時會平到它。"""
        cid = pos.get("pending_close")
        if not cid:
            return
        o = self._lookup(self.client.order, pos["symbol"], cid)
        if o is None:
            o = self._unknown_result(pos, pos.get("pending_close_at"), pos["remaining"], "上一張市價平倉單")
        if o is None:  # 沒有下成
            pos.pop("pending_close", None)
            return
        done = min(float(o.get("executedQty") or 0), pos["remaining"])
        if str(o.get("status") or "").upper() in ("NEW", "PARTIALLY_FILLED"):
            pos["close_retry"] = True
            raise RuntimeError("上一張市價平倉單還沒有結果，幾秒後再查")
        if done > pos["step"] / 2:
            pos["fills"].append([done, float(o.get("avgPrice") or 0) or self.client.price(pos["symbol"])])
            pos["remaining"] = max(0.0, pos["remaining"] - done)
            if o.get("orderId"):
                pos.setdefault("close_orders", []).append(o["orderId"])
        pos.pop("pending_close", None)
        pos["close_n"] = pos.get("close_n", 0) + 1

    def _resolve_stop(self, pos: dict) -> None:
        """進場時第一張止損結果不明：查得到就接手（之後照一般止損管理或取消），免得再掛一張變成兩張。"""
        cid = pos.get("stop_unknown")
        if not cid:
            return
        t = pos.get("stop_try")  # 實際送出的 id（數量改小重掛時多一個 c）和數量
        if t:
            cid = t[0] + (f"n{t[3]}" if t[3] else "")
        o = self._lookup(self.client.algo_order_by_client, cid)
        if o is not None and o.get("algoId"):
            pos["stop_id"], pos["stop_qty"] = o["algoId"], float(t[2]) if t else pos["qty_f"]
        pos.pop("stop_unknown", None)
        pos.pop("stop_try", None)

    def _klines(self, pos: dict, limit: int) -> pd.DataFrame:
        """持倉管理用的 K 線。斷線、逾時（一次要等將近一分鐘）之後 KLINE_BACKOFF 秒內直接當作失敗，不讓每張單各等一次。"""
        if self._kline_fail and 0 <= time.time() - self._kline_fail[0] < KLINE_BACKOFF:
            raise RuntimeError(f"K 線查詢失敗，稍後再查（{self._kline_fail[1]}）")
        try:
            df = self.client.klines(pos["symbol"], pos["interval"], limit)
        except BinanceError:  # 幣安有回應：只是這個幣或這次的問題
            raise
        except Exception as e:
            self._kline_fail = (time.time(), _clean_err(e))
            raise RuntimeError(f"K 線查詢失敗，稍後再查（{self._kline_fail[1]}）") from e
        self._kline_fail = None
        return df

    def _ema_exit_due(self, pos: dict, now: pd.Timestamp) -> bool:
        """W2 出場（signal.exit["ema_exit"] = EMA 週期，只有新規則的日線吞沒才有）：TP1 觸及之後，
        第一根收完的日線（含 TP1 那一天）收盤跌回（空單漲回）EMA 就該平掉剩下的。
        每根日線收盤只查一次；TP1 那天用 K 線高低點判斷（程式晚一點才發現 TP1 成交時，不能拿 TP1 之前收完的那根來算）。"""
        n = int((pos.get("signal", {}).get("exit") or {}).get("ema_exit") or 0)
        if not n or pos["tps_hit"] < 1 or not pos.get("exit_at"):
            return False
        bar = BAR[pos["interval"]]
        last_close = int(bar_close(now, pos["interval"]).timestamp() * 1000)
        if pos.get("ema_checked") == last_close:
            return False
        ex = pos["signal"]["exit"]
        fill = pd.Timestamp(pos["exit_at"] - (int(ex.get("max_bars") or 0) + 1) * int(ex.get("bar_ms") or 86_400_000),
                            unit="ms", tz="UTC")
        d = 1 if pos["side"] == LONG else -1
        df = self._klines(pos, KLINE_LIMIT)
        df = df[df["time"] + bar <= now].reset_index(drop=True)  # 只留收完的日線
        if df.empty:
            return False
        e = ind.ema(df["close"], n)
        tp = pos["tps"][0]
        ext = df["high"] if d > 0 else df["low"]
        hit = df[(df["time"] >= fill) & ((ext - tp) * d >= -pos["tick"])]
        if hit.empty:  # 收完的日線裡還沒有 TP1 那天（TP1 在還沒收完的這根）：這根收盤後再查
            return False
        i = hit.index[0]
        due = any(d * (df["close"][j] - e[j]) < 0 for j in df.index[df.index >= i])
        # 該平的話不記，平倉失敗下一輪還會再試；剛收盤時幣安可能還沒給最新那根，也不能記成查過了，下一輪再查
        if not due and df["time"].iloc[-1] + bar == bar_close(now, pos["interval"]):
            pos["ema_checked"] = last_close
        return due

    def _flat(self, pos: dict) -> bool:
        """交易所上這個幣這一邊已經沒有倉位。"""
        return self.client.positions().get((pos["symbol"], pos["side"]), 0.0) <= pos["step"] / 2 + pos.get("dust", 0.0)

    def _backup_stop(self, pos: dict) -> bool:
        """市價平倉沒成功、交易所上又沒有止損：把止損掛回 pos["stop"]，不能讓倉位沒有保護。掛不回去回 False。"""
        n = pos.get("backup_n", 0) + 1  # client id 不能重複；結果不明時不換號，下次同一個 id 會查到已掛上的那張
        try:
            pos["stop_id"] = self._place_stop(pos, pos["stop"], f"{pos.get('stop_version', 0)}b{n}")
        except Exception as e:
            pos["stop_id"] = None
            print(f"{pos['symbol']} 止損掛不回 {pos['stop']:.6g}: {e}", flush=True)
            return False
        pos["backup_n"] = n
        return True

    def _close_failed(self, pos: dict, why: str, e: Exception, protected: bool):
        """該市價平倉卻沒平成：回傳要往外丟的例外，寫明現在有沒有止損。418 原樣丟（整輪要停）。"""
        pos["close_retry"] = True
        if isinstance(e, BinanceError) and e.status == 418:
            return e
        now = f"止損暫時留在 {pos['stop']:.6g}" if protected else "目前沒有止損！請留意"
        return RuntimeError(f"{why}，市價平倉沒有完成（{e}）；還剩 {pos['remaining']:g}，{now}，幾秒後自動重試")

    def _exit_market(self, pos: dict, reason: str, why: str) -> None:
        """時間出場、EMA 出場：先撤止盈，市價平掉剩下的；止損留到平倉成功後才由 finish 撤，平不掉時倉位才有保護。"""
        pos["close_retry"] = True  # 中途斷線也要幾秒後重試
        self._cancel_tps(pos)
        for n in range(pos["tps_hit"], len(pos.get("tp_ids") or [])):  # 撤單前剛好成交的：下一輪先記帳再平，不然會多平到別張單
            oid = pos["tp_ids"][n]
            if oid is None or str(n) in pos.get("tp_early", {}):
                continue
            if self.tp_status(pos, oid)[0] != "gone":
                raise RuntimeError(f"TP{n + 1} 撤單前剛好成交，先記帳，幾秒後再平剩下的")
            pos["tp_ids"][n] = None
        # 結果不明的止損可能已經掛上、甚至成交了：先查清楚，不然市價平掉的會是同幣同向另一張單的數量
        self._resolve_stop_try(pos)
        self._drop_stale(pos)
        self._settle_stale(pos, False, self._siblings)
        try:
            self._close_rest(pos, reason)
        except Exception as e:
            protected = pos.get("stop_id") is not None or self._backup_stop(pos)
            raise self._close_failed(pos, why, e, protected) from e

    def move_stop(self, pos: dict, price: float) -> None:
        """先掛新止損再取消舊的；掛不上時先取消再掛；還是不行就市價平掉。
        價格已越過新止損（-2021）時再掛也沒用：舊止損留著，平倉成功後才取消（2026-12-24 測試網 UNI：
        先撤了舊止損，市價平倉又被 -4131 拒絕，倉位 5 分鐘沒有止損）。
        沒平成時 stop / stop_id 維持交易所上實際的樣子，想移到的價位記在 stop_want，之後每輪再試。"""
        version = pos.get("stop_version", 0) + 1
        old, old_qty = pos.get("stop_id"), pos.get("stop_qty", pos["remaining"])
        pos["stop_want"] = price  # 做完才清掉：中途斷線、出錯，下一輪會照這個價位重做
        try:
            new = self._place_stop(pos, price, version)
        except BinanceError as e:
            # 被封、被限流、合約停止交易都不是這個價位掛不上：舊止損留著，下一輪再移
            if e.status in (418, 429) or e.code in NOT_TRADING:
                raise
            if e.code == -4004 and old:  # 數量小於最小下單量：撤了舊的，新止損和市價平倉一樣會被拒
                raise RuntimeError(f"剩下的 {pos['remaining']:g} 小於幣安的最小下單量，止損移不到 {price:.6g} 也平不掉，"
                                   f"舊止損留在 {pos['stop']:.6g}，請到幣安手動處理（{e}）") from e
            err, new = e, None
            if e.code != -2021:
                if old:
                    self._retire_stop(pos, old, old_qty)
                    if any(x[0] == old for x in pos.get("stale_stops", [])):  # 沒撤掉：照舊留著它，下一輪再移
                        pos["stale_stops"] = [x for x in pos["stale_stops"] if x[0] != old]
                        pos["stop_id"] = old
                        raise RuntimeError(f"舊止損還沒撤掉，幾秒後再移（{e}）") from e
                    old = None
                    if pos.get("stale_filled"):  # 舊止損在撤單前成交了：先對帳，不能再掛或再平同樣的數量
                        raise RuntimeError("舊止損在撤單前成交了，幾秒後對帳再處理") from e
                try:
                    new = self._place_stop(pos, price, version)
                except BinanceError as e2:
                    err = e2
            if new is None:
                try:
                    self._close_rest(pos, f"m{version}")
                except Exception as e3:
                    protected = bool(old) or self._backup_stop(pos)
                    why = f"價格已越過要移到的止損 {price:.6g}" if err.code == -2021 else f"止損移不到 {price:.6g}（{err}）"
                    out = self._close_failed(pos, why, e3, protected)
                    thin = isinstance(e3, PartialClose) or getattr(e3, "code", None) == -4131  # 盤口太薄；其他原因仍是故障
                    if err.code == -2021 and protected and thin:
                        out = PlannedExit(str(out), done=False)
                    raise out from e3
                pos["stop"], pos["stop_version"] = price, version
                pos.pop("stop_want", None)
                if old:  # 平倉前舊止損可能剛好先成交：撤完看最後狀態，成交了就是多平，下一輪對帳
                    self._retire_stop(pos, old, old_qty)
                pos["stop_id"] = None
                if err.code == -2021:
                    raise PlannedExit(f"價格已越過要移到的止損 {price:.6g}，已直接市價平掉剩下的", done=True)
                raise RuntimeError(f"止損移不上去，已市價平倉：{err}")
        # 新止損一掛上就記錄：記錄永遠等於交易所上最新的那張。舊的撤不掉就列入待撤，每輪再撤
        pos["stop_id"], pos["stop"], pos["stop_version"] = new, price, version
        pos.pop("stop_want", None)
        pos.pop("close_retry", None)
        if old and old != new:
            # 先列入待撤再撤：程式在中途被停掉也不會忘了它；撤之前剛好成交的也查得出來（_drop_stale 會看最後狀態）
            self._add_stale(pos, old, old_qty)
            self._drop_stale(pos)

    def _retire_stop(self, pos: dict, oid, qty: float) -> None:
        """撤掉目前這張止損並看它的最後狀態。撤之前已成交的記在 stale_filled；沒撤掉的留在 stale_stops。"""
        pos["stop_id"] = None
        self._add_stale(pos, oid, qty)
        self._drop_stale(pos)

    def pnl(self, pos: dict) -> float:
        """估算：觸發價（或幣安回的成交價）× 數量，手續費照 cfg.fee 算。"""
        d = 1 if pos["side"] == LONG else -1
        gross = sum(d * (p - pos["entry"]) * q for q, p in pos["fills"])
        fees = self.cfg.fee * (pos["entry"] * pos["qty_f"] + sum(p * q for q, p in pos["fills"]))
        return gross - fees

    def fills_pnl(self, pos: dict) -> float | None:
        """用這張單自己的訂單（進場單 + 各個止損 / 止盈 / 市價平倉觸發的訂單）的成交明細算實現損益，扣實際手續費。
        不用 realizedPnl 欄位：同幣同向兩張單合成一個倉位時，幣安是用合併後的平均開倉價算的，不是這張單的。
        任何一點對不上（缺訂單 id、進出數量和這張單的數量不符、手續費不是 USDT、請求失敗）就回 None，改用估算。"""
        entry_ids = [x for x in (pos.get("entry_orders") or [pos.get("entry_order")]) if x is not None]
        closes = list(dict.fromkeys(pos.get("close_orders") or []))
        if not entry_ids or not closes:
            return None
        try:
            ent = [t for oid in entry_ids for t in self.client.order_trades(pos["symbol"], oid)]
            out = [t for oid in closes for t in self.client.order_trades(pos["symbol"], oid)]
        except Exception as e:
            print(f"{pos['symbol']} 查成交明細失敗，損益改用估算: {e}", flush=True)
            return None
        rows = ent + out
        if not ent or any(str(t.get("commissionAsset") or "USDT") != "USDT" for t in rows):
            return None
        if any(t.get("positionSide", pos["side"]) != pos["side"] for t in rows):
            return None
        eq = sum(float(t["qty"]) for t in ent)
        cq = sum(float(t["qty"]) for t in out)
        tol = pos["step"] / 2
        # 出場數量多於這張單（例如止損多平到另一張單）或少於（有一部分是別的方式平掉的）：歸屬不可靠
        if abs(eq - pos["qty_f"]) > tol or abs(cq - pos["qty_f"]) > tol:
            return None
        d = 1 if pos["side"] == LONG else -1
        entry_px = sum(float(t["price"]) * float(t["qty"]) for t in ent) / eq
        gross = sum(d * (float(t["price"]) - entry_px) * float(t["qty"]) for t in out)
        return gross - sum(float(t.get("commission") or 0) for t in rows)

    def _cancel_orders(self, pos: dict) -> None:
        """取消這張單還掛著的止損、止盈，並從這一輪的掛單快取拿掉（之後查狀態會直接問交易所，不會誤判成還掛著）。"""
        self._cancel_tps(pos)
        self._resolve_stop_try(pos)  # 還沒平掉時不查：重掛同一張時自然會接手，不用撤掉再掛
        self._drop_stale(pos)
        if pos.get("stale_stops") or pos.get("stale_filled"):  # 沒清乾淨就結案的話，留下的止損會平到別張單
            raise RuntimeError("舊止損還沒處理完，幾秒後再試")
        ids = self.open_ids(pos["symbol"])
        oid = pos.get("stop_id")
        if oid and oid in ids:
            # 撤掉後要看它的最後狀態：這一輪開始後才成交的話（平倉的同時止損剛好觸發），這張單其實被平了兩次，
            # 多平的是同幣同向另一張單的數量，要記下來（下一輪 _settle_stale 會對倉位、從那張單扣）
            self._retire_stop(pos, oid, pos.get("stop_qty") or 0.0)
            ids.discard(oid)
            if pos.get("stale_stops") or pos.get("stale_filled"):
                raise PlannedExit("出場的同時止損也剛好觸發（或還沒撤掉），幾秒後對帳結算", done=False)

    def _cancel_tps(self, pos: dict) -> None:
        """取消還沒成交的止盈。限價止盈若取消前已部分成交，那部分記進 fills、從剩餘數量扣掉
        （之後全部成交的止盈照常由 manage 的止盈迴圈記帳，這裡不重複記）。"""
        self._adopt_tps(pos)
        if pos.get("tp_try"):  # 可能掛上了只是還查不到：現在平倉結案的話，留下的止盈會平到別張單
            raise RuntimeError("剛掛的止盈還查不到結果，幾秒後再撤")
        tps = list(pos.get("tp_ids") or [])
        if not any(tps):  # 沒有止盈：不必查掛單，查詢失敗會擋住平倉
            return
        if pos.get("tp_kind") != "limit":
            ids = self.open_ids(pos["symbol"])
            for oid in tps:
                if oid and oid in ids:
                    self.client.cancel_conditional(oid)
                    ids.discard(oid)
            return
        ids = self.order_ids(pos["symbol"])
        for n, oid in enumerate(tps):
            if not oid or n < pos["tps_hit"] or str(n) in pos.get("tp_early", {}):
                continue
            if oid not in ids:  # 已經不在掛單清單：交易所自己取消的也可能先成交了一部分
                if self.tp_status(pos, oid)[0] == "gone":
                    self._book_gone(pos, n, self._gone_fill)
                    pos["tp_ids"][n] = None
                continue
            o = self.client.cancel_order(pos["symbol"], oid)
            st = str(o.get("status") or "").upper()
            if st in ("NEW", "PARTIALLY_FILLED"):
                raise RuntimeError(f"TP{n + 1} 還沒撤掉，幾秒後再試")
            ids.discard(oid)
            if st == "FILLED":
                continue  # 取消前剛好全部成交：留給止盈迴圈
            done = float(o.get("executedQty") or 0)
            self._book_gone(pos, n, (done, float(o.get("avgPrice") or 0)) if done > pos["step"] / 2 else None)
            pos["tp_ids"][n] = None

    def finish(self, pos: dict) -> float:
        self._cancel_orders(pos)
        return self._realized(pos)

    def _realized(self, pos: dict) -> float:
        est = self.pnl(pos)
        real = self.fills_pnl(pos)
        if real is None:
            pos["pnl_source"] = "estimate"
            return est
        pos["pnl_source"], pos["pnl_est"] = "fills", est
        return real

    # ---------- 合約被交易所結算 / 下架 ----------
    def _book_settled(self, pos: dict, err: Exception, notify, siblings) -> float:
        """管理時出錯：如果是「合約已停止交易 / 不存在」，而且連續兩輪查到交易所上這一邊真的沒有倉位，就照結算結案，回傳損益。
        不是這種錯就原樣丟回去；倉位還在、查不到、回應是空的都不結案，只提醒一次（文字固定），之後照重試間隔再看。"""
        e = err
        for _ in range(8):  # 原因可能包了幾層；限制層數，例外互相指來指去時不會卡死
            if e is None or (isinstance(e, BinanceError) and e.code in NOT_TRADING):
                break
            e = e.__cause__
        else:
            e = None
        if e is None or pos.get("pending"):  # 限價進場還沒結束的不知道成交多少，不能在這裡結案
            raise err
        try:
            amt = self.client.position_amount(pos["symbol"], pos["side"])
        except Exception as e2:
            if isinstance(e2, BinanceError) and e2.status == 418:
                raise
            print(f"{pos['symbol']} 合約停止交易，倉位查不到: {_clean_err(e2)}", flush=True)
            amt = None
        omitted = amt is None and self._settled_by_omission(pos)
        if omitted == "wait":
            raise RuntimeError(f"交易所說這個合約已停止交易或不存在（{e.code}），倉位清單裡也沒有這個合約，可能已經結算；"
                               f"還不能確定，先不結案、不撤止損，請到幣安核對，程式會繼續確認") from err
        if not omitted and (amt is None or amt > 0):
            pos.pop("settle_seen", None)
            pos.pop("settle_omit_at", None)
            raise RuntimeError(f"交易所說這個合約已停止交易或不存在（{e.code}），下不了單，但還不能確認倉位已經結算，先不結案；"
                               f"可能沒有止損，請到幣安核對，程式會繼續重試") from err
        if not omitted and not pos.get("settle_seen"):
            pos["settle_seen"] = True
            raise PlannedExit(f"交易所說這個合約已停止交易或不存在（{e.code}），交易所上也沒有倉位了，再確認一次就照結算結案",
                              done=False) from err
        try:
            self._cancel_orders(pos)  # 止盈在結算前成交過一部分的先照實記
        except BinanceError as e2:
            if e2.code not in NOT_TRADING:
                raise
            print(f"{pos['symbol']} 合約已結算，撤單被拒（沒有掛單可撤）: {e2}", flush=True)
        left = pos["remaining"]
        if left > pos["step"] / 2:
            px, how, est = self._settle_price(pos, siblings)
            pos["fills"].append([left, px])
            pos["remaining"] = 0.0
            pos["settled"] = {"close_reason": "settled", "price_estimated": est}
            notify(f"{_pair(pos['symbol'])} {_pslot(pos)} {_side_text(pos['side'])}：合約已被交易所結算（{e.code}），"
                   f"交易所上已經沒有倉位，剩下的 {left:g} 照{how} {px:.6g} 記帳{'（估算，請到幣安核對）' if est else ''}")
        for k in ("pending_close", "stop_want", "stop_unknown", "close_retry", "settle_seen", "settle_omit_at"):
            pos.pop(k, None)
        return self._realized(pos)

    def _settled_by_omission(self, pos: dict):
        """倉位清單漏了這個合約（沒有明寫 0）：可能是下架後拿掉了，也可能只是回應不完整。
        exchangeInfo 也說它不在或不是交易中、隔 SETTLE_OMIT_GAP 秒以上再確認一次、而且這張單的止損都已經不在交易所上，才回 True。
        止損還掛著就不能結案（結案會撤掉它）。"wait" = 還要再確認；False = 不是這種情況。"""
        try:
            rows = self.client.position_symbols()
            info = {x["symbol"]: x.get("status") for x in self.client.exchange_info().get("symbols") or []}
        except Exception as e:
            if isinstance(e, BinanceError) and e.status == 418:
                raise
            print(f"{pos['symbol']} 確認合約是否結算失敗: {_clean_err(e)}", flush=True)
            return False
        if not rows or pos["symbol"] in rows or not info or info.get(pos["symbol"]) == "TRADING":
            return False
        seen = pos.setdefault("settle_omit_at", time.time())
        if time.time() - seen < SETTLE_OMIT_GAP or pos.get("stop_try") or pos.get("stop_unknown"):
            return "wait"
        self.begin_step()
        stops = [pos.get("stop_id"), *(x[0] for x in pos.get("stale_stops") or [])]
        return "wait" if any(self.status(pos, x)[0] != "gone" for x in stops) else True

    def _settle_price(self, pos: dict, siblings) -> tuple[float, str, bool]:
        """結算價（價格, 來源說明, 是不是估算）。先找成交明細裡程式不認得的平倉成交，數量要剛好等於同幣同向這幾張單剩下的合計；
        對不上就用標記價格、最新成交價估。幣安明確說沒有才換下一個來源；斷線、逾時往外丟，下一輪再查，不拿差的價格充數。"""
        def ask(fn):
            try:
                return fn(pos["symbol"])
            except BinanceError as e:
                if not 400 <= e.status < 500 or e.status in (418, 429):
                    raise
                return None
        if pos.get("settle_fill"):  # 同方向另一張單結案時已經查到
            return pos["settle_fill"], "結算的成交價", False
        group = [pos, *(s for s in siblings if not s.get("pending"))]
        known = {str(x) for s in group for x in s.get("close_orders") or []}
        since = max(s.get("alive_at") or s["opened"] for s in group) - 60_000  # 多留一分鐘：兩邊時鐘可能差一點
        rows = [t for t in ask(self.client.recent_trades) or []
                if t.get("side") == pos["close_side"] and t.get("positionSide") == pos["side"]
                and int(t.get("time") or 0) >= since and str(t.get("orderId")) not in known]
        qty = sum(float(t["qty"]) for t in rows)
        if rows and abs(qty - sum(s["remaining"] for s in group)) <= pos["step"] / 2:
            px = sum(float(t["qty"]) * float(t["price"]) for t in rows) / qty
            for s in group[1:]:
                s["settle_fill"] = px
            pos.setdefault("close_orders", []).extend(dict.fromkeys(t["orderId"] for t in rows))
            return px, "結算的成交價", False
        for fn, how in ((self.client.mark_price, "標記價格"), (self.client.price, "最新成交價")):
            px = ask(fn)
            if px and px > 0:
                return px, how, True
        return pos["stop"], "止損價（查不到任何市價）", True

    def _absorb_excess(self, pos: dict, extra: float, price: float, siblings) -> None:
        """這張單的止損 / 止盈一共平掉的比它自己剩下的多 extra（止損是用 TP 成交前的數量掛的，或止損成交後
        剩下的止盈也成交了）。只有一個倉位時幣安會把超出的部分擋掉或只平到倉位為止；但同幣同向還有別張單時，
        合併倉位夠大，多出來的就會平到別張單。幣安實際怎麼做沒有驗證過，所以兩種都處理：
        用 positions 看合併倉位，比其他單記錄的少才從它們扣（照這張單的止損成交價記帳），否則不動。"""
        others = [s for s in siblings if not s.get("pending") and s["remaining"] > s["step"] / 2]
        if not others:
            return
        # 其他單可能也剛成交、還沒處理：倉位變少不一定是被多平，不自己猜，等它們處理完再對（_recheck）
        try:
            short = self._shortfall([*others, *(s for s in siblings if s.get("pending"))])
        except Exception as e:
            print(f"{pos['symbol']} 查倉位失敗: {e}", flush=True)
            short = None
        if short is None:
            others[0].setdefault("recheck", []).append([extra, price, _pslot(pos)])
            return
        self._deduct(others, min(extra, short), price, _pslot(pos))

    @staticmethod
    def _deduct(group: list, short: float, price: float, slot: str) -> None:
        """被同幣同向的 slot 單多平了 short：從 group 依序扣掉並記帳。"""
        for s in group:
            if s.get("pending"):
                continue
            take = min(short, s["remaining"])
            if take <= s["step"] / 2:  # 交易所沒有多平（超出的部分被擋掉）
                continue
            s["fills"].append([take, price])
            s["remaining"] = max(0.0, s["remaining"] - take)
            short -= take
            s.pop("tp_retry", None)  # 數量變了：止盈之前因為數量不對掛不上的，馬上再試
            _warn(s, f"同方向的 {slot} 單出場時多平了 {take:g}，已從這張單扣掉、照 {price:.6g} 記帳，止損數量跟著改小")

    def _recheck(self, pos: dict, siblings) -> None:
        """上次分不清有沒有被別張單多平：現在每張單都處理完了就對一次。"""
        group = [pos, *siblings]
        short = self._shortfall(group)
        if short is None:
            return
        for extra, price, slot in pos.pop("recheck"):
            take = min(extra, short)
            self._deduct(group, take, price, slot)
            short -= max(0.0, take)

    def manage(self, pos: dict, now: pd.Timestamp, notify, siblings=()) -> float | None:
        """管理一張單。做到一半出錯（查單、補止盈失敗）而止損又不見了時，出錯前還沒輪到補止損的話先補上再往外丟。"""
        self._stop_tried, self._siblings = False, siblings
        try:
            try:
                out = self._manage(pos, now, notify, siblings)
                pos.pop("settle_seen", None)
                pos.pop("settle_omit_at", None)
            except Exception as e:  # 合約被交易所結算 / 下架了就照結算結案；其他錯誤原樣往外丟
                out = self._book_settled(pos, e, notify, siblings)
            if pos.get("recheck"):
                if out is None:
                    self._recheck(pos, siblings)
                else:  # 這張單結束了：交給還在的那張
                    for s in [s for s in siblings if not s.get("pending")][:1]:
                        s.setdefault("recheck", []).extend(pos.pop("recheck"))
            if out is not None and pos.get("abandon"):
                pos["drop"] = True
                notify(f"{_pair(pos['symbol'])} {_pslot(pos)} {_side_text(pos['side'])}：成交太少的 {pos['qty']} 已平掉"
                       f"（{out:+.4f} USDT），這張不做")
                return None
            return out
        except Exception as e:
            if (not self._stop_tried and not pos.get("pending") and pos.get("stop_id") is None
                    and pos["remaining"] > pos["step"] / 2 and not pos.get("pending_close") and not pos.get("stop_unknown")
                    and not (isinstance(e, BinanceError) and e.status == 418)):
                self._backup_stop(pos)
            raise
        finally:
            self._siblings = None

    def _manage(self, pos: dict, now: pd.Timestamp, notify, siblings=()) -> float | None:
        if pos.get("pending"):  # 限價進場還沒結束
            self.manage_pending(pos, notify)
            return None
        name = f"{_pair(pos['symbol'])} {_pslot(pos)} {_side_text(pos['side'])}"
        self._resolve_close(pos)
        self._resolve_stop(pos)
        self._drop_stale(pos)
        if pos["remaining"] <= pos["step"] / 2:  # 上一輪已經平掉（例如移止損失敗時市價平倉）
            self._late_fills(pos)
            self._settle_stale(pos, True, siblings)
            return self.finish(pos)
        st, stop_price = self.status(pos, pos.get("stop_id"))
        if st == "pending":  # 止損剛觸發，等下一輪看成交結果
            return None
        if st == "open" and time.time() * 1000 - pos.get("alive_at", 0) > 600_000:  # 結算時分辨哪些成交是之後才有的，十分鐘記一次就夠
            pos["alive_at"] = int(time.time() * 1000)
        if st == "filled":
            pos["stop_check"] = True  # 下面的查詢失敗或還沒有結果時：幾秒後就再看，不等一般輪詢（這張單的止盈還掛著）
            got = self._triggered_qty(pos, self._algo)
            if got == "pending":
                return None
            if got is not None and pos["remaining"] - got > pos["step"] / 2:
                # 成交的比這張單剩下的少：可能只是倉位本來就比較小（止盈同一輪成交、幣安把單縮小），
                # 也可能是盤口太薄沒平完。看交易所上是不是真的還有這張單的數量，有才當成沒平完
                live = self.client.positions().get((pos["symbol"], pos["side"]), 0.0)
                # 同方向別張單只算止損還掛著的：它的止損也剛觸發的話，記錄的剩餘數量已經不準
                others = sum(s["remaining"] for s in siblings
                             if not s.get("pending") and self._is_open(s, s.get("stop_id")))
                if live - others > pos["step"] / 2:
                    if got > pos["step"] / 2:
                        pos.setdefault("stale_filled", []).append([got, stop_price or pos["stop"], None])
                    pos["last_algo_status"] = f"{pos.get('last_algo_status')}，觸發後只成交 {got:g}"
                    notify(f"{name}：止損觸發了，但市價單只成交 {got:g}（掛 {pos.get('stop_qty', pos['remaining']):g}），"
                           f"交易所上還有倉位，重新保護剩下的")
                    st = "gone"
            pos.pop("stop_check", None)
        stop_filled = st == "filled"
        self._settle_stale(pos, stop_filled, siblings)
        if not stop_filled and pos["remaining"] < pos["step"] * (1 - 1e-6):  # 只剩不足一個單位（換過規格才會）
            self._shave(pos)
        if pos["remaining"] <= pos["step"] / 2:
            return self.finish(pos)
        stop_price = stop_price or pos["stop"]
        if stop_filled:
            # 止損成交了：先取消剩下的止盈（越早越好，同幣同向另一張單的倉位還在，留著的止盈會平到它），
            # 再處理上一輪之後成交的止盈，最後才記止損：止損是用當時的數量掛的，實際只平到剩下的部分
            self._cancel_orders(pos)
        # 止損單不見了（不是成交）：先處理止盈成交再補掛。止盈成交後倉位變小，
        # 用舊的剩餘數量補掛會被幣安以 -2022 拒絕；止盈的處理會順便用新的剩餘數量重掛止損。
        stop_missing, stop_version = st == "gone", pos.get("stop_version", 0)
        if stop_missing:
            pos["stop_id"] = None  # 記錄要和交易所一致：沒掛回去之前都算沒有止損（會幾秒後重試、推播寫明）
        placed = pos.get("stop_qty", pos["remaining"])  # 舊狀態檔沒有 stop_qty：止損是用目前剩餘數量掛的
        try:
            self._adopt_tps(pos)
        except Exception as e:  # 查不到不能擋住止損的處理；沒查清楚的那個止盈這輪先不補掛
            if isinstance(e, BinanceError) and e.status == 418:
                raise
            print(f"{pos['symbol']} 查止盈單失敗，下一輪再查: {e}", flush=True)
        d = 1 if pos["side"] == LONG else -1
        n_tps = len(pos["tps"])  # 維加斯 3 個；日線吞沒只有 1 個（1R 全平）
        while pos["tps_hit"] < n_tps:
            n = pos["tps_hit"]
            self._short_fill = None
            settled = self._resolve_tp(pos) if pos.get("pending_tp") else None
            if str(n) in pos.get("tp_early", {}):  # 這個止盈之前就先成交、記過帳了：只剩觸及和移止損
                settled, pos["slices"][n] = pos["tp_early"][str(n)], 0.0
            st, price = ("filled", settled) if settled is not None else self.tp_status(pos, pos["tp_ids"][n])
            done, self._short_fill = self._short_fill, None
            if st == "gone":  # 不會再成交：記掉部分成交，之後不用再查這張
                self._book_gone(pos, n, self._gone_fill)
                pos["tp_ids"][n] = None
            if st == "filled" and done is not None and pos["slices"][n] - done > pos["step"] / 2:
                # 止盈只平了一部分：先照實際成交記帳，剩下的當作止盈單不見了，下面補平 / 補掛（止損已成交就不用補）
                pos["fills"].append([done, price or pos["tps"][n]])
                pos["remaining"] = max(0.0, pos["remaining"] - done)
                pos["slices"][n] -= done
                pos["tp_ids"][n] = None
                notify(f"{name}：TP{n + 1} 只成交 {done:g}，還差 {pos['slices'][n]:g}，補平剩下的")
                if stop_filled:
                    break
                st = "gone"
            if st == "pending" and stop_filled:  # 止盈也剛觸發：等它有結果再一起結算
                return None
            if st == "gone" and str(n) in (pos.get("tp_try") or {}):
                break
            if st == "gone" and not stop_filled and not pos.get("close_retry"):  # 止盈單不見了（被取消或查無此單）：補掛，不然這份永遠不會出場
                px = self._replace_tp(pos, n, name, notify)
                if px is None:
                    break
                st, price = "filled", px  # 價格已越過止盈價、已市價平掉這一份：照止盈成交處理（移止損 / 開始追蹤）
            if st != "filled":
                break
            q = pos["slices"][n]
            over = q - pos["remaining"]
            if over > pos["step"] / 2:  # 止盈單的數量比這張單剩下的多（之前被另一張單多平過）：多的看是不是平到別張單
                q = pos["remaining"]
                self._absorb_excess(pos, over, price or pos["tps"][n], siblings)
            if q > 0:
                pos["fills"].append([q, price or pos["tps"][n]])
            pos["remaining"] = max(0.0, pos["remaining"] - q)
            if not stop_filled:
                self._shave(pos)
            pos["tps_hit"] += 1
            notify(f"{name}：TP{n + 1} 觸及 {pos['tps'][n]:.6g}")
            if stop_filled or pos["remaining"] <= pos["step"] / 2:  # 止損已經成交 / 已經全平：不必再移止損
                continue
            if n == 0:
                self.move_stop(pos, pos["be"])
                notify(f"{name}：保護止損設於 {pos['be']:.6g}")
            elif n == 1:
                self.move_stop(pos, pos["tps"][0])
                notify(f"{name}：保護止損設於 {pos['tps'][0]:.6g}")
            else:
                pos["trail_from"] = int(now.timestamp() * 1000)
                # 和 tracker 一樣 TP3 那根就開始追蹤：最有利價至少到過 TP3，止損 = TP3 往回 trail，只往有利方向移；
                # 這根收盤後再用整根 K 線的最高 / 最低價更新。同時把數量改成最後剩下的那一份
                ts = pos["tps"][2] - d * pos["trail"]
                if pos["trail"] > 0 and d * (ts - pos["stop"]) > pos["tick"]:
                    self.move_stop(pos, ts)
                    notify(f"{name}：追蹤止損移到 {ts:.6g}")
                else:
                    self.move_stop(pos, pos["stop"])
        self._book_early_tps(pos, name, notify)
        if stop_filled:
            pos["stop_booked"] = True
            extra = placed - pos["remaining"]
            if pos["remaining"] > 0:
                pos["fills"].append([pos["remaining"], stop_price])
            pos["remaining"] = 0.0
            if extra > pos["step"] / 2 and siblings:
                self._absorb_excess(pos, extra, stop_price, siblings)
            return self.finish(pos)
        if pos["remaining"] <= pos["step"] / 2:
            return self.finish(pos)
        if pos.get("exit_at") and now.timestamp() * 1000 >= pos["exit_at"]:
            # 時間出場（日線吞沒，成交後 60 根日線）：撤止盈、市價平掉剩下的，成功後馬上撤止損
            self._exit_market(pos, "z", "持倉時間到")
            if pos.get("abandon"):  # 推播在 manage
                return self.finish(pos)
            ex = pos["signal"]["exit"]
            notify(f"{name}：{ex.get('exit_text') or '持倉已滿 %s 根 K 線' % ex.get('max_bars', '')}，已市價平倉")
            return self.finish(pos)
        kline_err = None
        try:
            ema_exit = self._ema_exit_due(pos, now)
        except Exception as e:  # 查不到日線不能擋住下面的移保本、補止損；做完再往外丟
            if isinstance(e, BinanceError) and e.status == 418:
                raise
            kline_err, ema_exit = e, False
        if ema_exit:
            # W2：TP1 之後日線收盤跌回（空單漲回）EMA20：市價平掉剩下的，成功後馬上撤止損
            self._exit_market(pos, "e", "日線收盤觸發出場")
            notify(f"{name}：日線收盤{'跌破' if d > 0 else '漲回'} EMA{pos['signal']['exit']['ema_exit']}，已市價平掉剩下的一半")
            return self.finish(pos)
        # 止盈成交後移止損那一步若中途失敗（例如斷線），tps_hit 已經加上去、止損卻還在舊價位：每輪補移到該在的位置
        want = pos["be"] if pos["tps_hit"] == 1 else pos["tps"][0] if pos["tps_hit"] == 2 else None
        redo = pos.get("stop_want")  # 上次該移沒移成（連市價平倉也失敗，或中途斷線）
        want = want if redo is None else redo
        if not stop_missing and want is not None and (redo is not None or d * (want - pos["stop"]) > pos["tick"]):
            self.move_stop(pos, want)
            notify(f"{name}：保護止損設於 {want:.6g}")
        if (not stop_missing and pos.get("stop_qty") is not None
                and pos["stop_qty"] > pos["remaining"] + pos["step"] / 2):
            # 數量被同幣同向另一張單多平而扣掉了：止損改成用新的剩餘數量掛
            self.move_stop(pos, pos["stop"])
        if stop_missing and pos.get("stop_version", 0) == stop_version:  # 止盈沒有順便重掛
            why = f"（交易所狀態 {pos.get('last_algo_status') or '查無'}）"
            pos["stop_version"] = stop_version + 1
            try:
                # id 加 r：結果不明時下一輪用同一個 id 查回來，又不會和之後移止損的 id 撞在一起
                pos["stop_id"] = self._place_stop(pos, pos["stop"], f"{pos['stop_version']}r")
            except Exception as e:
                if not isinstance(e, BinanceError):  # 結果不明、斷線
                    pos["stop_version"] = stop_version
                    raise
                if e.code == -2021:  # 止損價已經被價格越過，掛不上去
                    pos["stop_id"] = None
                    try:
                        self._close_rest(pos, f"m{pos['stop_version']}")
                    except Exception as e2:
                        pos["stop_version"] = stop_version  # 下一輪用同一個 id：上次結果不明時才查得到，不會重複平倉
                        raise self._close_failed(pos, f"止損單不見了{why}，價格已越過 {pos['stop']:.6g}", e2, False) from e2
                    notify(f"{name}：止損單不見了{why}，而且價格已越過 {pos['stop']:.6g}，已市價平倉")
                    return self.finish(pos)
                if e.code == -2022 and self._flat(pos):  # 倉位已經不在交易所
                    pos["stop_id"] = None
                    self._close_rest(pos, f"m{pos['stop_version']}")
                    notify(f"{name}：止損單不見了{why}，交易所上已經沒有這個倉位，照目前價格記帳")
                    return self.finish(pos)
                pos["stop_version"] = stop_version
                if pos.get("need_tps") and e.status != 418:  # 進場後止損一直掛不上：和進場當下一樣，平掉
                    try:
                        self._close_rest(pos, "x")
                    except Exception as e2:
                        raise self._close_failed(pos, f"止損還是掛不上（{e}）", e2, False) from e2
                    notify(f"{name}：止損還是掛不上（{e}），已市價平倉")
                    return self.finish(pos)
                raise
            pos.pop("close_retry", None)
            if not pos.get("need_tps"):
                notify(f"{name}：止損單不見了{why}，已補掛在 {pos['stop']:.6g}")
        if pos.get("need_tps"):  # 進場時止損沒掛好、也沒平掉的單：走到這裡表示有止損了，掛止盈、照原計畫繼續
            left = pos["remaining"]
            steps, portions = int(round(left / pos["step"])), _portions(signal_from(pos["signal"]))
            if steps > len(portions):  # 中間可能已平掉一部分：剩下的重新照原比例分
                pos["slices"] = [k * pos["step"] for k in split(steps, portions)]
            else:
                for n, q in enumerate(pos["slices"]):
                    pos["slices"][n] = min(q, left)
                    left = max(0.0, left - q)
            pos.pop("need_tps")  # 先拿掉再掛（送單前會存檔）：中途被停掉時，重啟後照 tp_try 逐張查，不會整組再掛一次
            self._place_tps(pos)
            pos.pop("close_retry", None)
            notify(f"{name}：止損已掛在 {pos['stop']:.6g}（還有 {pos['remaining']:g}）"
                   f"{'，止盈也處理好了' if pos['tps'] else ''}，照原計畫繼續")
        bar = BAR[pos["interval"]]
        if pos["tps_hit"] >= 3 and pos["trail"] > 0:
            # 追蹤止損：TP3 那根 K 線起的最高價（做多）/ 最低價（做空）往回 3 ATR，每根收盤後更新
            last_close = int(bar_close(now, pos["interval"]).timestamp() * 1000)
            if pos.get("trail_checked") != last_close:
                start = pd.Timestamp(pos["trail_from"], unit="ms", tz="UTC").floor(bar)
                need = int((now - start) / bar) + 20
                df = self._klines(pos, min(KLINE_LIMIT, need))
                seg = df[(df["time"] >= start) & (df["time"] + bar <= now)]
                if len(seg):
                    ext = float(seg["high"].max() if d > 0 else seg["low"].min())
                    ts = ext - d * pos["trail"]
                    if d * (ts - pos["stop"]) > pos["tick"]:
                        self.move_stop(pos, ts)
                        notify(f"{name}：追蹤止損移到 {ts:.6g}")
                if len(df) and (df["time"] + bar == bar_close(now, pos["interval"])).any():  # 還沒有剛收完的那根：下一輪再查
                    pos["trail_checked"] = last_close
        if kline_err is not None:
            raise kline_err
        return None
