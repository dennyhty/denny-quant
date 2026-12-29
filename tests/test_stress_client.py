"""HTTP 層壓力測試：真的 BinanceFutures + LiveBroker + Trader，底下接一個假的幣安（只換掉 requests session 和時鐘）。
不連任何真的交易所、不讀金鑰。時間是假的：time.sleep 只撥時鐘，所以每個測試都很快、結果固定。

看三件事：下單結果不明 / 回應壞掉時會不會重複下單或留下沒止損的倉位；被封 / 限流時怎麼停；交易所給錯或缺資料時怎麼辦。
失敗的測試 = 現在的程式真的有這個問題（見各測試的說明）。
"""
import json
import threading
import time

import pandas as pd
import pytest
import requests

from denny_quant.signals.strategy import LONG, SHORT, Signal
from denny_quant.trader.binance import BAN_MARGIN, BinanceError, BinanceFutures, OrderUnknown
from denny_quant.trader.bot import Config, LiveBroker, Notifier, PaperBroker, Trader
from denny_quant.trader.risk import RiskRules
from denny_quant.trader.sizing import Filters, parse_filters, plan_size

T0 = pd.Timestamp("2026-10-19 08:00", tz="UTC")
LONG_KEY = ("XUSDT", "LONG")


def reply(status, body="", headers=None):
    """真的 requests.Response：.json() 對空內容 / HTML / 截斷的 JSON 的反應和正式環境一樣。"""
    r = requests.Response()
    r.status_code = status
    r._content = (body if isinstance(body, str) else json.dumps(body)).encode()
    r.headers.update(headers or {})
    return r


def err(code, msg="x", status=400):
    return reply(status, {"code": code, "msg": msg})


HTML = "<html><head><title>ERROR: The request could not be satisfied</title></head></html>"


class Lost:
    """請求有送到、也執行了，但回應換成 what（例外或另一個回應）。"""

    def __init__(self, what):
        self.what = what


class FakeBinance:
    """requests session 的替身，內含一個很小的幣安（雙向持倉）。
    fault(method, path, params)：回 None 正常；回 Response / 例外 = 沒有執行；回 Lost(...) = 執行了但回應壞掉。"""

    def __init__(self, clock, symbols=("XUSDT",), px=100.0):
        self.clock, self.symbols = clock, list(symbols)
        self.px = {s: px for s in symbols}
        self.tick, self.step = "0.01", "0.001"
        self.status = {s: "TRADING" for s in symbols}
        self.pos, self.orders, self.algo, self.trades = {}, {}, {}, {}
        self.calls, self.fault, self.next = [], None, 100
        self.not_indexed = 0.0    # 新單幾秒後才查得到（GET order / algoOrder 先回 -2013）
        self.algo_list_lag = 0.0  # 新條件單幾秒後才出現在 openAlgoOrders
        self.balance = [{"asset": "USDT", "balance": "1000", "crossUnPnl": "0"}]
        self.klines = lambda sym, q: []
        self.funding = lambda q: []
        self.lock = threading.RLock()

    # ---------- 傳輸 ----------
    def request(self, method, url, params=None, headers=None, timeout=None):
        path, q = "/" + url.split("/", 3)[3], dict(params or {})
        with self.lock:
            self.calls.append((self.clock.now, method, path, q))
            f = self.fault(method, path, q) if self.fault else None
            if isinstance(f, Exception):
                if isinstance(f, requests.Timeout):
                    self.clock.now += timeout
                raise f
            if isinstance(f, requests.Response):
                return f
            r = self.handle(method, path, q)
            r = r if isinstance(r, requests.Response) else reply(200, r)
            if isinstance(f, Lost):
                if isinstance(f.what, Exception):
                    raise f.what
                return f.what
            return r

    def sent(self, method, part):
        return [c for c in self.calls if c[1] == method and part in c[2]]

    def live(self, sym="XUSDT", side="LONG"):
        return round(self.pos.get((sym, side), 0.0), 9)

    def stops(self, sym="XUSDT"):
        return [o for o in self.algo.values() if o["symbol"] == sym and o["type"] == "STOP_MARKET" and o["algoStatus"] == "NEW"]

    # ---------- 撮合 ----------
    def fill(self, o, qty, price):
        opening = (o["side"] == "BUY") == (o["positionSide"] == "LONG")
        k = (o["symbol"], o["positionSide"])
        self.pos[k] = self.pos.get(k, 0.0) + (qty if opening else -qty)
        o["executedQty"] = str(round(float(o["executedQty"]) + qty, 9))
        o["avgPrice"] = str(price)
        o["status"] = "FILLED" if float(o["executedQty"]) >= float(o["origQty"]) - 1e-9 else "PARTIALLY_FILLED"
        self.trades.setdefault(o["orderId"], []).append(
            {"orderId": o["orderId"], "qty": str(qty), "price": str(price), "positionSide": o["positionSide"],
             "commission": "0", "commissionAsset": "USDT"})

    def trigger(self, a, qty=None, status="FINISHED"):
        """條件單觸發 → 送出市價單。qty：市價單實際成交多少（預設全部；盤口太薄時會少，剩下的過期）。"""
        o = self.new_order({"symbol": a["symbol"], "side": a["side"], "positionSide": a["positionSide"],
                            "quantity": a["quantity"], "newClientOrderId": f"trig{a['algoId']}"})
        done = min(float(a["quantity"]) if qty is None else qty, self.live(a["symbol"], a["positionSide"]))
        self.fill(o, done, float(a["triggerPrice"]))
        if done < float(a["quantity"]) - 1e-9:
            o["status"] = "EXPIRED"
        a.update(algoStatus=status, actualOrderId=o["orderId"], actualPrice=a["triggerPrice"], actualQty=str(done))

    def new_order(self, q):
        self.next += 1
        self.orders[self.next] = o = {"orderId": self.next, "symbol": q["symbol"], "side": q["side"], "positionSide": q["positionSide"],
                                      "origQty": q["quantity"], "price": q.get("price"), "clientOrderId": q["newClientOrderId"],
                                      "status": "NEW", "executedQty": "0", "avgPrice": "0", "at": self.clock.now}
        return o

    def bad_order(self, q, price):
        """幣安對價位、數量單位、合約狀態、只減倉的檢查。"""
        mult = lambda x, unit: abs(float(x) / float(unit) - round(float(x) / float(unit))) < 1e-6
        if self.status[q["symbol"]] != "TRADING":
            return err(-4108, "Symbol is on delivering or delivered or settling or closed or pre-trading.")
        if not mult(q["quantity"], self.step):
            return err(-1111, "Precision is over the maximum defined for this asset.")
        if price is not None and not mult(price, self.tick):
            return err(-4014, "Price not increased by tick size.")
        if (q["side"] == "BUY") != (q["positionSide"] == "LONG") \
                and float(q["quantity"]) > self.live(q["symbol"], q["positionSide"]) + 1e-9:
            return err(-2022, "ReduceOnly Order is rejected.")
        return None

    # ---------- 端點 ----------
    def handle(self, method, path, q):
        key, sym = (method, path.split("/", 3)[3]), q.get("symbol")
        if key == ("GET", "time"):
            return {"serverTime": int(self.clock.now * 1000)}
        if key == ("GET", "exchangeInfo"):
            return {"symbols": [{"symbol": s, "status": self.status[s], "contractType": "PERPETUAL", "quoteAsset": "USDT", "filters": [
                {"filterType": "LOT_SIZE", "stepSize": self.step, "minQty": self.step, "maxQty": "1000000"},
                {"filterType": "MARKET_LOT_SIZE", "stepSize": self.step, "minQty": self.step, "maxQty": "1000000"},
                {"filterType": "PRICE_FILTER", "tickSize": self.tick},
                {"filterType": "MIN_NOTIONAL", "notional": "5"}]} for s in self.symbols]}
        if key == ("GET", "ticker/price"):
            return {"symbol": sym, "price": str(self.px[sym])} if self.status[sym] == "TRADING" else err(-1121, "Invalid symbol.")
        if key == ("GET", "premiumIndex"):
            return {"symbol": sym, "markPrice": str(self.px[sym])} if self.status[sym] == "TRADING" else err(-1121, "Invalid symbol.")
        if key == ("GET", "klines"):
            return self.klines(sym, q)
        if key == ("GET", "fundingRate"):
            return self.funding(q)
        if key == ("GET", "balance"):
            return self.balance
        if key == ("GET", "positionRisk"):  # v2：每個合約兩邊都列，沒有倉位的是 0.000
            return [{"symbol": s, "positionSide": side, "positionAmt": f"{self.live(s, side) * (1 if side == 'LONG' else -1):.3f}",
                     "liquidationPrice": "0", "entryPrice": "0", "isolatedMargin": "0"}
                    for s in self.symbols for side in ("LONG", "SHORT")]
        if key == ("GET", "positionSide/dual"):
            return {"dualSidePosition": True}
        if key in (("POST", "leverage"), ("POST", "marginType")):
            return {"code": 200, "msg": "success"}
        if key == ("GET", "userTrades"):
            return self.trades.get(q.get("orderId"), [])
        if path.endswith("/openOrders"):
            return [o for o in self.orders.values() if o["status"] in ("NEW", "PARTIALLY_FILLED")]
        if path.endswith("/openAlgoOrders"):
            return [a for a in self.algo.values() if a["algoStatus"] == "NEW" and self.clock.now - a["at"] >= self.algo_list_lag]
        if path.endswith("/algoOrder"):
            return self.algo_order(method, q)
        if path.endswith("/order"):
            return self.order(method, q)
        raise AssertionError(f"沒模擬的端點 {method} {path}")

    def order(self, method, q):
        if method == "POST":
            bad = self.bad_order(q, q.get("price"))
            if bad is not None:
                return bad
            if any(o["clientOrderId"] == q["newClientOrderId"] and o["status"] in ("NEW", "PARTIALLY_FILLED") for o in self.orders.values()):
                return err(-4116, "ClientOrderId is duplicated.")
            o = self.new_order(q)
            if q["type"] == "MARKET" and not getattr(self, "slow_match", False):
                self.fill(o, float(q["quantity"]), self.px[q["symbol"]])
            return o
        hits = [o for o in self.orders.values() if o["orderId"] == q.get("orderId") or o["clientOrderId"] == q.get("origClientOrderId")]
        if not hits or self.clock.now - hits[-1]["at"] < self.not_indexed:
            return err(-2013, "Order does not exist.") if method == "GET" else err(-2011, "Unknown order sent.")
        o = hits[-1]
        if method == "DELETE":
            if o["status"] not in ("NEW", "PARTIALLY_FILLED"):
                return err(-2011, "Unknown order sent.")
            o["status"] = "CANCELED"
        return o

    def algo_order(self, method, q):
        if method == "POST":
            bad = self.bad_order(q, q["triggerPrice"])
            if bad is not None:
                return bad
            up = (q["type"] == "STOP_MARKET") == (q["side"] == "BUY")  # 往上碰到才觸發
            gap = float(q["triggerPrice"]) - self.px[q["symbol"]]
            if (gap <= 0) if up else (gap >= 0):
                return err(-2021, "Order would immediately trigger.")
            if any(a["clientAlgoId"] == q["clientAlgoId"] and a["algoStatus"] == "NEW" for a in self.algo.values()):
                return err(-4116, "ClientOrderId is duplicated.")
            self.next += 1
            self.algo[self.next] = {**q, "algoId": self.next, "algoStatus": "NEW", "at": self.clock.now}
            return self.algo[self.next]
        hits = [a for a in self.algo.values() if a["algoId"] == q.get("algoId") or a["clientAlgoId"] == q.get("clientAlgoId")]
        if not hits or self.clock.now - hits[-1]["at"] < self.not_indexed:
            return err(-2013, "Order does not exist.")
        if method == "DELETE":
            if hits[-1]["algoStatus"] != "NEW":
                return err(-2011, "Unknown order sent.")
            hits[-1]["algoStatus"] = "CANCELED"
        return hits[-1]


class Clock:
    def __init__(self):
        self.now, self.slept = T0.timestamp() + 20, 0.0
        self.lock = threading.Lock()

    def sleep(self, s):
        with self.lock:
            self.now += max(0.0, s)
            self.slept += max(0.0, s)


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(time, "time", lambda: c.now)
    monkeypatch.setattr(time, "sleep", c.sleep)
    return c


def client(ex, **kw):
    return BinanceFutures(key="k", secret="s", session=ex, stream_session=ex, **kw)


def setup(tmp_path, clock, symbols=("XUSDT",), maker=False, **kw):
    """和 binance_trader.py 實盤一樣：行情和下單各一個用戶端（同一個 IP、同一個假交易所）。"""
    ex = FakeBinance(clock, symbols)
    cfg = Config(mode="live", state_dir=tmp_path, coins=[s[:-4] for s in symbols], maker_entry=maker, maker_tp=maker,
                 engulf=False, margin_topup=False, **kw)
    venue, data, sink = client(ex, ban_file=tmp_path / "live.ban"), BinanceFutures(session=ex), []
    tr = Trader(cfg, data, LiveBroker(venue, data, cfg), Notifier("test", sink=sink), parse_filters(venue.exchange_info()))
    ex.calls.clear()
    return tr, ex, sink


def signal(side=LONG, sym="XUSDT", price=100.0, risk=4.0, interval="2H"):
    d = 1 if side == LONG else -1
    return Signal(sym, interval, side, T0, price, price - d * risk, [price + d * k * risk for k in (1, 3, 5)], "vegas_trend",
                  {"atr": risk / 1.5}, {"portions": [0.25] * 3, "trail": 8.0, "trail_atr": 3})


def manage(tr, clock, rounds=1, gap=60):
    for _ in range(rounds):
        clock.now += gap
        tr.step_manage(pd.Timestamp(clock.now, unit="s", tz="UTC"))


def once(method, part, what, when=lambda q: True):
    """只在第一次符合的請求出錯。"""
    left = [what]

    def f(m, path, q):
        return left.pop() if left and m == method and path.endswith(part) and when(q) else None
    return f


def protected(ex, sym="XUSDT"):
    """掛著的止損總數量夠不夠蓋住交易所上的倉位。"""
    return sum(float(o["quantity"]) for o in ex.stops(sym)) >= ex.live(sym) - 1e-9


# ====================================================================
# 下單結果不明
# ====================================================================
def test_market_entry_not_doubled_when_lookup_lags(tmp_path, clock):
    """市價進場成交了、連線被重置；1 秒後查單幣安還沒索引到（-2013），3 秒後才查得到。
    已成交的市價單 client id 可以重用，幣安不會擋：重送 = 兩倍倉位，其中一半沒有止損、程式也不知道。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.not_indexed = 3.0
    ex.fault = once("POST", "/order", Lost(requests.ConnectionError("Connection reset by peer")))
    tr.try_open(signal())
    assert ex.live() == pytest.approx(0.625), (ex.live(), sink)
    assert protected(ex)


def test_market_entry_duplicate_id_on_resend_is_not_reported_as_failed(tmp_path, clock):
    """撮合塞車：第一張市價單還在 NEW、還查不到（-2013）；重送被擋（-4116 = 那張單存在），之後成交。
    限價單、條件單遇到 -4116 會查單，市價單卻當成「開倉失敗」：倉位沒止損，推播還說沒開成。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.not_indexed, ex.slow_match = 3.0, True
    ex.fault = once("POST", "/order", Lost(reply(503, {"code": -1007, "msg": "Timeout waiting for response from backend server."})))
    tr.try_open(signal())
    (o,) = ex.orders.values()
    ex.fill(o, float(o["origQty"]), 100.0)
    ex.slow_match = False
    manage(tr, clock, 3)
    assert protected(ex) or any("結果不明" in m for m in sink), sink
    assert not any("開倉失敗" in m for m in sink), sink


@pytest.mark.parametrize("body", ["", HTML, '{"orderId": 101, "status": "FIL'], ids=["empty", "html", "truncated"])
def test_unreadable_200_on_market_entry_is_unknown_not_failed(tmp_path, clock, body):
    """市價單成交了，但 200 的內容是空的 / HTML / 截斷：看不懂 = 結果不明，要查單；不能當成「沒有成交」。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.fault = once("POST", "/order", Lost(reply(200, body)))
    tr.try_open(signal())
    manage(tr, clock, 2)
    assert ex.live() == 0 or protected(ex) or any("結果不明" in m for m in sink), (ex.live(), sink)


def test_unreadable_200_on_stop_does_not_leave_two_stops(tmp_path, clock):
    """止損掛上了但 200 的內容是空的：之後補掛時不能留下一張程式不知道的止損（會平到下一張同方向的單）。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.fault = once("POST", "/algoOrder", Lost(reply(200, "")), lambda q: q["type"] == "STOP_MARKET")
    tr.try_open(signal())
    manage(tr, clock, 2)
    (pos,) = tr.store.positions.values()
    assert [o["algoId"] for o in ex.stops()] == [pos["stop_id"]], ex.stops()


@pytest.mark.parametrize("maker", [False, True], ids=["market", "limit"])
def test_entry_with_unknown_result_is_protected_once_network_is_back(tmp_path, clock, maker):
    """進場單送到了，但回應和之後約一分鐘的查單全都失敗；網路恢復後，程式要自己查清楚：補止損或撤單。
    現在只推播一次就放手：限價單留在盤口，之後成交就是沒有止損的倉位，每小時比對也只提醒、不處理。"""
    tr, ex, sink = setup(tmp_path, clock, maker=maker)

    def down(m, path, q):
        if path.endswith("/order"):
            return Lost(requests.ReadTimeout("x")) if m == "POST" else requests.ReadTimeout("x")
    ex.fault = down
    tr.try_open(signal())
    ex.fault = None
    assert any("結果不明" in m for m in sink)
    for o in ex.orders.values():
        if o["status"] == "NEW":
            clock.now += 60
            ex.fill(o, float(o["origQty"]), 100.0)
    for _ in range(3):
        clock.now += 3601
        now = pd.Timestamp(clock.now, unit="s", tz="UTC")
        tr.step_manage(now)
        tr.step_audit(now)
    assert protected(ex), (ex.live(), ex.stops(), sink)


def test_stop_post_reset_with_index_lag_ends_with_one_stop(tmp_path, clock):
    tr, ex, sink = setup(tmp_path, clock)
    ex.not_indexed = 0.5
    ex.fault = once("POST", "/algoOrder", Lost(requests.ConnectionError("reset")))
    tr.try_open(signal())
    manage(tr, clock, 2)
    assert len(ex.stops()) == 1 and protected(ex), sink


def test_1021_resyncs_and_resends_safely(clock):
    """-1021：幣安還沒執行就拒絕了。對時後用新的時間戳和簽名重送，只成交一張。"""
    ex = FakeBinance(clock)
    ex.fault = once("POST", "/order", err(-1021, "Timestamp for this request is outside of the recvWindow."))
    c = client(ex)
    c._offset = -60_000
    c.market_order("XUSDT", "BUY", "LONG", "1", "v1")
    assert ex.live() == 1.0
    a, b = [x[3] for x in ex.sent("POST", "/order")]
    assert b["timestamp"] - a["timestamp"] == 60_000 and a["signature"] != b["signature"]
    assert a["newClientOrderId"] == b["newClientOrderId"]


def test_1021_every_time_gives_up_after_three(clock):
    ex = FakeBinance(clock)
    ex.fault = lambda m, p, q: err(-1021) if p.endswith("/order") else None
    with pytest.raises(BinanceError) as e:
        client(ex).market_order("XUSDT", "BUY", "LONG", "1", "v1")
    assert e.value.code == -1021 and len(ex.sent("POST", "/order")) == 3 and ex.live() == 0


@pytest.mark.parametrize("resp", [err(-1008, "Server is currently overloaded", 503), reply(503, HTML), reply(500, "")],
                         ids=["-1008", "html503", "empty500"])
def test_order_5xx_not_executed_is_resent_once(clock, resp):
    ex = FakeBinance(clock)
    ex.fault = once("POST", "/order", resp)
    client(ex).market_order("XUSDT", "BUY", "LONG", "1", "v1")
    assert ex.live() == 1.0 and len(ex.sent("POST", "/order")) == 2


def test_403_waf_page_on_order_is_an_explicit_rejection(clock):
    ex = FakeBinance(clock)
    ex.fault = lambda m, p, q: reply(403, HTML)
    with pytest.raises(BinanceError) as e:
        client(ex).market_order("XUSDT", "BUY", "LONG", "1", "v1")
    assert e.value.status == 403 and e.value.code is None and len(ex.calls) == 1


# ====================================================================
# 限流 / 封鎖
# ====================================================================
@pytest.mark.parametrize("ra", [None, "0", "7", "Wed, 21 Oct 2026 07:28:00 GMT", "3600"])
def test_429_retry_after_variants(clock, ra):
    ex = FakeBinance(clock)
    ex.fault = once("GET", "/positionRisk", reply(429, err(-1003)._content.decode(), {} if ra is None else {"Retry-After": ra}))
    assert client(ex).positions() == {} and clock.slept <= 30 and len(ex.calls) == 2


def test_ban_lifecycle_across_restart(clock, tmp_path):
    f = tmp_path / "sub" / "live.ban"
    ex = FakeBinance(clock)
    ex.fault = lambda m, p, q: reply(418, err(-1003)._content.decode(), {"Retry-After": "259200"})  # 3 天
    c = client(ex, ban_file=f)
    with pytest.raises(BinanceError):
        c.positions()
    end = clock.now + 259200 + BAN_MARGIN
    ex.fault = None
    c2 = client(ex, ban_file=f)       # 重開
    assert c2.banned_until == pytest.approx(end)
    clock.now = end - 1
    for fn in (c2.positions, c2.sync_time, c2.new_listen_key, lambda: c2.market_order("XUSDT", "BUY", "LONG", "1", "v1")):
        with pytest.raises(BinanceError):
            fn()
    assert len(ex.calls) == 1
    clock.now = end + 1
    assert c2.positions() == {} and len(ex.calls) == 2


@pytest.mark.parametrize("text", ["", "garbage", "nan", "17"])
def test_corrupt_ban_file_does_not_block_or_crash(clock, tmp_path, text):
    (tmp_path / "b").write_text(text)
    assert client(FakeBinance(clock), ban_file=tmp_path / "b").positions() == {}


def test_ban_on_klines_does_not_block_a_protective_stop(tmp_path, clock):
    """行情用戶端被 418：下單用的是另一個用戶端，止損照樣送得出去（幣安若整個 IP 都封，它自己會再收到一次 418）。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    ex.fault = lambda m, p, q: reply(418, "", {"Retry-After": "7200"}) if p.endswith("/klines") else None
    with pytest.raises(BinanceError):
        tr.data.klines("XUSDT", "2H")
    ex.algo[pos["stop_id"]]["algoStatus"] = "CANCELED"
    manage(tr, clock)
    assert protected(ex) and pos["stop_id"] in ex.algo


def test_ban_right_after_entry_alerts_and_recovers(tmp_path, clock):
    """進場成交後馬上被封：止損、平倉都送不出去。要說清楚沒有止損，解封後第一輪就補上。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.fault = lambda m, p, q: reply(418, "", {"Retry-After": "3600"}) if p.endswith("/algoOrder") else None
    tr.try_open(signal())
    assert ex.live() == pytest.approx(0.625) and any("沒有止損" in m for m in sink), sink
    ex.fault, n = None, len(ex.calls)
    manage(tr, clock, 3)
    assert len(ex.calls) == n and any("又被幣安暫時封鎖" in m for m in sink)
    clock.now += 3600 + BAN_MARGIN
    manage(tr, clock)
    assert protected(ex) and ex.stops(), sink


def test_kline_outage_does_not_stall_position_management(tmp_path, clock):
    """K 線端點全部逾時（其他端點正常）：84 個幣 × 3 次 × 15 秒 ÷ 4 條執行緒，再整批重抓一次。
    掃描和持倉管理在同一條迴圈，這段時間止損不見了不會補、部分成交的限價單沒有止損、TP1 後不會移保本。"""
    syms = [f"C{i}USDT" for i in range(84)]
    tr, ex, _ = setup(tmp_path, clock, syms)
    tr.symbols = {s: s for s in syms}
    ex.fault = lambda m, p, q: requests.ReadTimeout("x") if p.endswith("/klines") else None
    before = clock.now
    tr.find_signals("2H", T0)
    stall = (clock.now - before) / 4 / 60  # 假時鐘把四條執行緒的等待全加起來
    assert stall <= 5, f"持倉管理停擺約 {stall:.0f} 分鐘"


# ====================================================================
# 錯的 / 缺的帳戶資料
# ====================================================================
def test_new_stop_missing_from_open_list_is_not_duplicated(tmp_path, clock):
    """openAlgoOrders 晚幾秒才列出剛掛的止損（或那次回應漏了它），單獨查那張單是 NEW（還活著）。
    status() 只認 TRIGGERING / TRIGGERED / FINISHED，NEW 也當成不見：再掛一張，舊的那張從此沒有人管。"""
    tr, ex, sink = setup(tmp_path, clock, maker=False)
    tr.try_open(signal())
    ex.algo_list_lag = 5.0
    manage(tr, clock, 1, gap=1.5)   # 推播叫醒，約 1 秒後就跑
    manage(tr, clock, 2)
    (pos,) = tr.store.positions.values()
    assert [o["algoId"] for o in ex.stops()] == [pos["stop_id"]], ([o["algoId"] for o in ex.stops()], sink)


def test_orphan_stop_after_trade_ends(tmp_path, clock):
    """上一個問題的後果：單子已經平倉結案，交易所上還留著一張止損，會平到之後同幣同向的單。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    ex.fault = once("GET", "/openAlgoOrders", reply(200, []))   # 一次漏列
    manage(tr, clock, 2)
    (pos,) = tr.store.positions.values()
    ex.trigger(ex.algo[pos["stop_id"]])
    manage(tr, clock, 2)
    assert not tr.store.positions and ex.live() == 0
    assert ex.stops() == [], sink


@pytest.mark.parametrize("filled", [0.0, 0.25])
def test_triggered_stop_that_did_not_fully_fill_keeps_protection(tmp_path, clock, filled):
    """止損觸發了，但送出的市價單只成交一部分就過期（急跌、盤口太薄；程式自己的市價平倉也處理這種情況）。
    條件單狀態一樣是 FINISHED（幣安文件：觸發的單成交「或取消」）。要看實際成交多少，不能整張記成已平倉。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    ex.px["XUSDT"] = 97.0
    ex.trigger(ex.algo[pos["stop_id"]], qty=filled)
    manage(tr, clock, 3)
    assert ex.live() == 0 or (tr.store.positions and protected(ex)), (ex.live(), len(tr.store.positions), sink)


@pytest.mark.parametrize("body", [[], [{"symbol": "YUSDT", "positionSide": "LONG", "positionAmt": "0.000"}]], ids=["empty", "missing"])
def test_empty_position_list_does_not_close_the_books(tmp_path, clock, body):
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    ex.fault = lambda m, p, q: reply(200, body) if p.endswith("/positionRisk") else None
    now = pd.Timestamp(clock.now, unit="s", tz="UTC")
    tr.broker.reconcile(tr.store, tr.notify)
    manage(tr, clock, 3)
    tr.step_audit(now)
    assert len(tr.store.positions) == 1 and len(ex.stops()) == 1 and ex.live() == pytest.approx(0.625)


def test_positions_parsing(clock):
    ex = FakeBinance(clock)
    ex.fault = lambda m, p, q: reply(200, [
        {"symbol": "XUSDT", "positionSide": "LONG", "positionAmt": "0.500"}, {"symbol": "XUSDT", "positionSide": "SHORT", "positionAmt": "-0.300"},
        {"symbol": "YUSDT", "positionSide": "LONG", "positionAmt": "0.000"}, {"symbol": "ZUSDT", "positionSide": "LONG"}])
    assert client(ex).positions() == {("XUSDT", "LONG"): 0.5, ("XUSDT", "SHORT"): 0.3}


@pytest.mark.parametrize("body", ["", HTML], ids=["empty", "html"])
def test_unreadable_position_list_raises_not_flat(clock, body):
    ex = FakeBinance(clock)
    ex.fault = lambda m, p, q: reply(200, body)
    with pytest.raises(Exception):
        client(ex).positions()


@pytest.mark.parametrize("bal", [[], [{"asset": "BNB", "balance": "3"}], [{"asset": "USDT", "balance": "0", "crossUnPnl": "0"}],
                                 [{"asset": "USDT", "balance": "5", "crossUnPnl": "-9"}]], ids=["none", "no_usdt", "zero", "negative"])
def test_no_balance_means_no_order(tmp_path, clock, bal):
    tr, ex, sink = setup(tmp_path, clock)
    ex.balance = bal
    tr.try_open(signal())
    assert not ex.orders and not tr.store.positions and "不做" in sink[-1]


def test_one_broken_coin_does_not_stop_the_others(tmp_path, clock):
    tr, ex, sink = setup(tmp_path, clock, ("XUSDT", "YUSDT"))
    tr.try_open(signal())
    tr.try_open(signal(sym="YUSDT"))
    x, y = tr.store.positions.values()
    for p in (x, y):
        ex.algo[p["stop_id"]]["algoStatus"] = "CANCELED"
    ex.fault = lambda m, p, q: reply(200, HTML) if q.get("algoId") == x["stop_id"] and m == "GET" else \
        err(-1111) if m == "POST" and q.get("symbol") == "XUSDT" else None
    manage(tr, clock)
    assert protected(ex, "YUSDT") and len(tr.store.positions) == 2


def test_paper_kline_error_does_not_skip_other_positions(tmp_path, clock):
    """紙上交易（沒有真錢）：K 線回 BinanceError 時，組錯誤訊息的 f"{None:g}" 自己又出錯，其他持倉整輪都沒管到。"""
    ex = FakeBinance(clock, ("XUSDT", "YUSDT"))
    data, sink = BinanceFutures(session=ex), []
    cfg = Config(mode="paper", state_dir=tmp_path, coins=["X", "Y"], engulf=False)
    tr = Trader(cfg, data, PaperBroker(data, cfg), Notifier("t", sink=sink), parse_filters(data.exchange_info()))
    tr.try_open(signal())
    tr.try_open(signal(sym="YUSDT"))
    ex.fault = lambda m, p, q: err(-1121, "Invalid symbol.") if q.get("symbol") == "XUSDT" else None
    ex.klines = lambda s, q: [[int(T0.timestamp() * 1000), "100", "101", "99", "100", "1"]]
    manage(tr, clock)
    assert any(c[3].get("symbol") == "YUSDT" and c[2].endswith("/klines") for c in ex.calls)


# ====================================================================
# 合約規格改變、下架
# ====================================================================
def test_coarser_tick_does_not_close_the_runner(tmp_path, clock):
    """開倉後幣安把價格單位從 0.01 改成 0.1（常有的公告）。TP1 後移保本，價位不合單位被拒（-4014）：
    現在會撤掉舊止損、再把剩下的 3/4 市價平掉。應該重抓規格、照新單位取整再掛。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.px["XUSDT"] = 100.03                     # 保本價 100.13：合 0.01、不合 0.1
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    ex.tick, ex.px["XUSDT"] = "0.1", 104.1
    ex.trigger(ex.algo[pos["tp_ids"][0]])
    left = ex.live()
    manage(tr, clock, 2)
    assert ex.live() == pytest.approx(left), sink
    assert protected(ex)


def test_coarser_step_does_not_leave_a_naked_position(tmp_path, clock):
    """數量單位從 0.001 改成 0.01：新止損、市價平倉、掛回止損全部 -1111，而舊止損已經先撤掉了 → 倉位一直沒有止損。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    ex.px["XUSDT"] = 104.0
    ex.trigger(ex.algo[pos["tp_ids"][0]])
    ex.step = "0.01"
    manage(tr, clock, 5)
    assert ex.live() == 0 or ex.stops(), (ex.live(), sink[-2:])


def test_new_tick_is_used_for_new_entries(tmp_path, clock):
    """規格只在啟動時抓一次：改了價格單位以後，這個幣的限價進場會一直被拒，直到程式重啟。"""
    tr, ex, sink = setup(tmp_path, clock, maker=True)
    ex.tick = "0.1"
    clock.now += 86400
    tr.try_open(signal(price=100.03))
    assert tr.store.positions, sink


def test_settled_contract_position_is_booked(tmp_path, clock):
    """持倉的合約下架結算：倉位歸零、掛單失效，之後對這個合約的請求都被拒（不是 -2022）。要結案，不能永遠留著每分鐘出錯。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    ex.pos.clear()
    ex.status["XUSDT"] = "SETTLING"
    for a in ex.algo.values():
        a["algoStatus"] = "EXPIRED"
    manage(tr, clock, 10)
    assert not tr.store.positions, sink


def test_symbol_no_longer_trading_is_not_opened(tmp_path, clock):
    tr, ex, sink = setup(tmp_path, clock)
    ex.status["XUSDT"] = "SETTLING"
    tr.try_open(signal())
    assert not tr.store.positions and not ex.orders and "開倉失敗" in sink[-1]
    assert parse_filters(tr.broker.client.exchange_info()) == {}


# ====================================================================
# K 線
# ====================================================================
def bars(n=400, end=T0, **over):
    ms = int(end.timestamp() * 1000)
    return [[ms - (n - i) * 7_200_000, "100", "101", "99", str(100 + i % 3), over.get("vol", "10"), 0] for i in range(n)]


@pytest.mark.parametrize("bad", [
    [], bars(100), bars() + [bars()[-1]], bars()[:200] + bars()[230:], bars(vol="0"), {"msg": "x"}, "",
    [r[:5] + [None] for r in bars()], [[r[0], "100", "100", "100", "100", "0"] for r in bars()], [r[:3] for r in bars()]],
    ids=["empty", "short", "dup", "gap", "zero_vol", "dict", "blank", "null_vol", "flat", "short_rows"])
def test_bad_klines_of_one_coin_never_break_the_scan(tmp_path, clock, bad):
    tr, ex, sink = setup(tmp_path, clock, ("XUSDT", "YUSDT"))
    ex.klines = lambda s, q: (reply(200, bad) if isinstance(bad, str) else bad) if s == "XUSDT" else bars()
    seen = []

    class Strat:
        def scan(self, df, sym, interval, start):
            seen.append((sym, df["time"].iloc[-1]))
            return tr_scan(df, sym, interval, start=start)
    tr_scan = tr.strategies["vegas_trend"].scan
    tr.strategies["vegas_trend"] = Strat()
    tr.find_signals("2H", T0)
    assert ("YUSDT", T0 - pd.Timedelta(hours=2)) in seen


def test_unclosed_bar_is_never_used(tmp_path, clock):
    tr, ex, _ = setup(tmp_path, clock)
    ex.klines = lambda s, q: bars() + [[int(T0.timestamp() * 1000), "100", "999", "1", "999", "5", 0]]
    last = []
    tr.strategies["vegas_trend"].scan = lambda df, *a, **k: last.append(df["close"].iloc[-1]) or []
    tr.find_signals("2H", T0)
    assert last and last[0] < 200


# ====================================================================
# PR 132：已結算資金費率
# ====================================================================
def fund(sym, hours, rate, now):
    return {"symbol": sym, "fundingTime": int((now - hours * 3600) * 1000), "fundingRate": rate}


@pytest.mark.parametrize("rows", [
    [], {}, "", HTML, [{}], [{"symbol": "XUSDT"}], [{"symbol": "XUSDT", "fundingTime": None, "fundingRate": "-0.1"}],
    [{"symbol": "XUSDT", "fundingTime": 1, "fundingRate": "-0.1"}], [None], ["x"],
    [{"symbol": "XUSDT", "fundingTime": 1792396800000, "fundingRate": ""}], [{"symbol": "XUSDT", "fundingTime": 1792396800000, "fundingRate": None}]])
@pytest.mark.parametrize("status", [200, 400, 503])
def test_bad_funding_reply_never_blocks_a_short(tmp_path, clock, rows, status):
    tr, ex, sink = setup(tmp_path, clock, skip_neg_funding_short=True, market_neg_funding_max=0.4)
    ex.funding = lambda q: reply(status, rows)
    tr.try_open(signal(SHORT))
    assert len(tr.store.positions) == 1 and ex.live("XUSDT", "SHORT") > 0, sink


def test_long_never_asks_for_funding(tmp_path, clock):
    tr, ex, _ = setup(tmp_path, clock, skip_neg_funding_short=True, market_neg_funding_max=0.4)
    tr.try_open(signal())
    assert tr.store.positions and not ex.sent("GET", "/fundingRate")


def test_funding_rates_mixed_intervals_unordered_and_dirty(clock):
    """1h / 4h / 8h 結算混在一起、順序打亂、夾雜一筆空費率和略為超前的時間：每個幣取最新一筆。"""
    ex, now = FakeBinance(clock), clock.now
    rows = [fund("H1", h, f"{0.001 * h - 0.0025:.4f}", now) for h in range(1, 10)] + [fund("H4", 1, "0.1", now), fund("H4", 5, "-0.1", now),
            fund("H8", 7.9, "-0.3", now), fund("H8", 0.1, "", now), fund("F", -0.001, "0.2", now), fund("OLD", 25, "-1", now)]
    ex.funding = lambda q: rows[::-1]
    assert client(ex).funding_rates() == {"H1": -0.0015, "H4": 0.1, "H8": -0.3, "F": 0.2}


def test_funding_pages_stop_even_if_server_ignores_end_time(clock):
    ex, now = FakeBinance(clock), clock.now
    ex.funding = lambda q: [fund(f"C{i}", i * 0.001, "0.1", now) for i in range(1000)]
    with pytest.raises(RuntimeError):
        client(ex).funding_rates()
    assert len(ex.calls) == 2


def test_funding_failure_is_cached_even_when_it_was_a_timeout(tmp_path, clock):
    """PR 132 說「失敗記 60 秒」，但起算時間是查詢之前：逾時重試本身要 48 秒，下一張空單先查自己的費率又過 48 秒，
    暫存早就過期，每張空單都重查一次全市場。同一輪空單越多，後面的進場和持倉管理被拖得越久。"""
    tr, ex, _ = setup(tmp_path, clock, skip_neg_funding_short=True, market_neg_funding_max=0.4)
    ex.fault = lambda m, p, q: requests.ReadTimeout("x") if p.endswith("/fundingRate") else None
    for _ in range(4):
        try:
            tr.data.last_funding_rate("XUSDT")
        except requests.RequestException:
            pass
        tr.market_neg_funding()
    whole = [c for c in ex.sent("GET", "/fundingRate") if "symbol" not in c[3]]
    assert len(whole) <= 6, f"4 張空單查了 {len(whole) // 3} 次全市場"  # 384 秒內，60 秒的暫存至少要省掉一半


# ====================================================================
# 倉位大小
# ====================================================================
@pytest.mark.parametrize("eq,price,stop", [(0, 100, 96), (-5, 100, 96), (1000, 0, 4), (1000, 100, 100), (1e-9, 100, 96)])
def test_plan_size_refuses_impossible_inputs(eq, price, stop):
    assert plan_size(eq, 0.003, price, stop, Filters(0.001, 0.001, 1e6, 0.01, 5.0))[0] is None


@pytest.mark.parametrize("eq,price,stop,step", [(1e9, 100, 99.99, 0.001), (300, 1e-6, 0.9e-6, 1.0), (300, 1e5, 9.9e4, 0.001), (300, 3.0, 2.0, 1.0)])
def test_plan_size_stays_inside_risk_and_max_qty(eq, price, stop, step):
    size, _ = plan_size(eq, 0.003, price, stop, Filters(step, step, 1e8, 1e-9, 5.0))
    if size:
        assert size.steps * step <= 1e8 and size.risk_frac <= 0.01 + 1e-9
        assert sum(size.slices) == size.steps and min(size.slices) >= 1


# ====================================================================
# 200 但讀不出來：不重送、查單讀不出來也不能當成「沒有成交」
# ====================================================================
@pytest.mark.parametrize("executed", [True, False])
def test_unreadable_200_never_resends_a_market_entry(tmp_path, clock, executed):
    """查單一直慢 20 秒（-2013）：不管其實有沒有成交，市價進場只送一次；成交的話查到後接手。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.not_indexed = 20.0
    ex.fault = once("POST", "/order", Lost(reply(200, HTML)) if executed else reply(200, HTML))
    tr.try_open(signal())
    assert any("結果不明" in m for m in sink) and not any("開倉失敗" in m for m in sink)
    manage(tr, clock, 3)
    entries = [c for c in ex.sent("POST", "/order") if c[3]["type"] == "MARKET"]
    assert len(entries) == 1 and not tr.store.entering
    assert ex.live() == (pytest.approx(0.625) if executed else 0) and protected(ex)


@pytest.mark.parametrize("executed", [True, False])
def test_unreadable_200_on_the_chase_order_is_not_resent(tmp_path, clock, executed):
    """限價進場成交一部分，剩下改市價時回 200 但讀不出來、20 秒內查不到：不能再送一次市價單。
    沒成交的那種，30 秒後放掉剩下的，用已成交的部分掛止損。"""
    tr, ex, sink = setup(tmp_path, clock, maker=True)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    ex.fill(ex.orders[pos["pending"]["order"]], 0.3, 100.0)
    ex.not_indexed = 20.0
    ex.fault = once("POST", "/order", Lost(reply(200, "")) if executed else reply(200, ""), lambda q: q["type"] == "MARKET")
    pos["pending"]["deadline"] = 0
    manage(tr, clock, 1, gap=25)
    manage(tr, clock, 12, gap=5)
    assert len([c for c in ex.sent("POST", "/order") if c[3]["type"] == "MARKET"]) == 1
    (pos,) = tr.store.positions.values()
    assert not pos.get("pending") and protected(ex)
    assert pos["remaining"] == pytest.approx(ex.live()) == pytest.approx(0.625 if executed else 0.3)


def test_503_on_market_order_still_resends_a_close_but_unreadable_200_does_not(clock):
    """平倉的市價單：503 又查無此單會重送（原本的行為不變）；200 但讀不出來就不重送，原樣交給上層當作已成交。"""
    for fault, posts in ((reply(503, ""), 2), (reply(200, ""), 1)):
        ex = FakeBinance(clock)
        ex.pos[LONG_KEY] = 1.0
        ex.fault = once("POST", "/order", fault)
        try:
            client(ex).market_order("XUSDT", "SELL", "LONG", "0.5", "c1")
        except OrderUnknown:
            assert posts == 1
        assert len(ex.sent("POST", "/order")) == posts


def test_unreadable_200_that_did_not_place_the_stop_is_resent(tmp_path, clock):
    """條件單沒掛上、只回了一頁 HTML：查無此單就馬上重送（重複的 id 幣安會擋），不能讓倉位多等。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.fault = once("POST", "/algoOrder", reply(200, HTML))
    tr.try_open(signal())
    assert protected(ex) and len(ex.stops()) == 1


@pytest.mark.parametrize("body", ["", HTML])
def test_unreadable_lookup_does_not_drop_or_double_an_entry(tmp_path, clock, body):
    """查單、撤單回 200 但讀不出來：不能當成「沒有成交」而放掉結果不明的進場單，或把已成交的限價單再市價買一次。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.fault = lambda m, path, q: (Lost(reply(200, body)) if m == "POST" else reply(200, body)) if path.endswith("/order") else None
    tr.try_open(signal())
    manage(tr, clock, 5)
    assert tr.store.entering and not any("沒有下成" in m for m in sink)
    ex.fault = None
    manage(tr, clock, 2)
    assert not tr.store.entering and tr.store.positions and protected(ex)

    tr, ex, sink = setup(tmp_path / "b", clock, maker=True)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    pos["pending"]["deadline"] = 0
    ex.fill(ex.orders[pos["pending"]["order"]], 0.3, 100.0)
    ex.fault = lambda m, path, q: (Lost(reply(200, body)) if m == "DELETE" else reply(200, body)) \
        if path.endswith("/order") and m != "POST" else None
    manage(tr, clock, 3)
    assert ex.live() == pytest.approx(0.3)
    ex.fault = None
    manage(tr, clock, 2)
    assert ex.live() == pytest.approx(0.625) and protected(ex)


# ====================================================================
# 進場結果一直查不出來：提醒、占名額
# ====================================================================
def test_entry_that_stays_unknown_is_reported_after_10_minutes_then_hourly(tmp_path, clock):
    tr, ex, sink = setup(tmp_path, clock)
    ex.fault = lambda m, path, q: (Lost(requests.ReadTimeout("x")) if m == "POST" else requests.ReadTimeout("x")) \
        if path.endswith("/order") else None
    tr.try_open(signal())
    said = lambda: [m for m in sink if "還查不出結果" in m]
    sent = len(ex.sent("POST", ""))
    t0 = tr.store.entering[next(iter(tr.store.entering))]["t"]
    while clock.now < t0 + 480:
        manage(tr, clock)
    assert not said()
    while clock.now < t0 + 780:
        manage(tr, clock)
    assert len(said()) == 1 and "XUSDT" in said()[0]
    while clock.now < t0 + 600 + 2 * 3600 + 600:
        manage(tr, clock)
    assert len(said()) == 3 and len(ex.sent("POST", "")) == sent   # 只提醒，不送任何單
    ex.fault = None
    manage(tr, clock, 3)
    assert not tr.store.entering and protected(ex)
    clock.now += 7200
    manage(tr, clock, 3)
    assert len(said()) == 3


def test_unknown_entry_counts_towards_the_position_cap(tmp_path, clock):
    tr, ex, sink = setup(tmp_path, clock, symbols=("XUSDT", "YUSDT", "ZUSDT"), rules=RiskRules(max_open=2))
    ex.fault = lambda m, path, q: (Lost(requests.ReadTimeout("x")) if m == "POST" else requests.ReadTimeout("x")) \
        if path.endswith("/order") and "X" in q["symbol"] else None
    tr.try_open(signal())
    assert len(tr.store.entering) == 1
    tr.try_open(signal(sym="YUSDT"))
    assert ex.live("YUSDT") > 0                                   # 還有一個名額
    tr.try_open(signal(sym="ZUSDT"))
    assert ex.live("ZUSDT") == 0 and any("上限" in m for m in sink)
