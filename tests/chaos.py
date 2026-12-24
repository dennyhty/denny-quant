"""故障模擬交易所：行為照 BinanceFutures 用戶端（重複 id 查回原單、撤單對已觸發的單不報錯），可以隨機出錯。
給 test_stop_tp_faults.py 用。"""
import random

from test_trader import FakeExchange, make_signal, make_trader

from denny_quant.trader.binance import BinanceError, OrderUnknown
from denny_quant.trader.bot import Config, LiveBroker

KEY = ("XUSDT", "LONG")


class Chaos(FakeExchange):
    """rate：每個會改變狀態的請求出錯的機率。plan：指定第一次遇到某個動作時的錯（{"cancel": ["503"]}），用完就正常。"""

    def __init__(self, price=100.0, seed=0, rate=0.0):
        super().__init__(price)
        self.rng, self.rate, self.plan, self.cids = random.Random(seed), rate, {}, {}
        self.log = []

    def _fault(self, act, kinds):
        q = self.plan.get(act)
        if q:
            return q.pop(0)
        return self.rng.choice(kinds) if self.rng.random() < self.rate else None

    # 條件單
    def conditional_order(self, symbol, side, ps, kind, trigger, quantity=None, client_id=None):
        if client_id in self.cids:
            oid = self.cids[client_id]
            if oid in self.algo or self.done[oid]["algoStatus"] != "CANCELED":
                return {"algoId": oid}
            raise BinanceError(400, -4116, "ClientOrderId is duplicated.")
        act = "stop" if kind == "STOP_MARKET" else "tp"
        f = self._fault(act, ["503", "lost", "reject"])
        if f == "503":
            raise OrderUnknown("503，沒有下成")
        if f == "reject":
            raise BinanceError(400, -1111, "rejected")
        d = 1 if ps == "LONG" else -1
        past = d * (self.px - float(trigger)) <= 0 if act == "stop" else d * (self.px - float(trigger)) >= 0
        if past:
            raise BinanceError(400, -2021, "Order would immediately trigger.")
        r = super().conditional_order(symbol, side, ps, kind, trigger, quantity, client_id)
        self.cids[client_id] = r["algoId"]
        self.log.append(("place", act, client_id, float(trigger), float(quantity)))
        if f == "lost":
            raise OrderUnknown("逾時，其實下成了")
        return r

    def algo_order_by_client(self, cid):
        if cid not in self.cids:
            raise BinanceError(400, -2013, "Order does not exist.")
        return {**self.algo_order(self.cids[cid]), "algoId": self.cids[cid]}

    def algo_order(self, oid):
        if oid in self.algo:
            return {"algoId": oid, "algoStatus": "NEW", "triggerPrice": str(self.algo[oid]["trigger"])}
        return super().algo_order(oid)

    def cancel_conditional(self, oid):
        f = self._fault("cancel", ["503", "lost"])
        if f == "503":
            raise BinanceError(503, None, "Service Unavailable")
        super().cancel_conditional(oid)
        if f == "lost":
            raise BinanceError(503, None, "已撤，但沒收到回應")

    # 限價止盈
    def limit_order(self, symbol, side, ps, quantity, price, client_id, tif="GTX"):
        for oid, o in getattr(self, "orders", {}).items():     # 掛著的同 id：用戶端會查回來；已成交的 id 可以重用
            if o["cid"] == client_id and o["status"] == "NEW":
                return self._view(oid)
        f = self._fault("tp", ["503", "lost", "reject"])
        if f == "503":
            raise OrderUnknown("503，沒有下成")
        if f == "reject":
            raise BinanceError(400, -1111, "rejected")
        r = super().limit_order(symbol, side, ps, quantity, price, client_id, tif)
        d = 1 if ps == "LONG" else -1
        if d * (self.px - float(price)) >= 0:
            self.fill_limit(r["orderId"])
        if f == "lost":
            raise OrderUnknown("逾時，其實下成了")
        return self._view(r["orderId"])

    def order(self, symbol, client_id):
        for oid, o in getattr(self, "orders", {}).items():
            if o["cid"] == client_id:
                return self._view(oid)
        return super().order(symbol, client_id)

    def cancel_order(self, symbol, oid):
        f = self._fault("cancel_tp", ["503", "lost"])
        if f == "503":
            raise BinanceError(503, None, "Service Unavailable")
        r = super().cancel_order(symbol, oid)
        if f == "lost":
            raise BinanceError(503, None, "已撤，但沒收到回應")
        return r

    # 市價單
    def market_order(self, symbol, side, ps, quantity, client_id, check_first=False):
        if check_first and client_id in self.by_cid:
            return self.by_cid[client_id]
        opening = (side == "BUY") == (ps == "LONG")
        f = None if opening else self._fault("market", ["503", "lost", "4131", "partial", "none"])
        if f == "503":
            raise OrderUnknown("503，沒有下成")
        if f == "4131":
            raise BinanceError(400, -4131, "PERCENT_PRICE")
        q = float(quantity)
        if f in ("partial", "none"):
            done = 0.0 if f == "none" else max(0.001, int(q / 0.001 * self.rng.uniform(0.1, 0.9)) * 0.001)
            if done <= 0:
                r = self.by_cid[client_id] = {"executedQty": "0", "avgPrice": "0", "orderId": self._trade(ps, 0.0, self.px)}
            else:
                r = super().market_order(symbol, side, ps, str(done), client_id)
            r["status"] = "EXPIRED"
            self.log.append(("market", client_id, done))
            return r
        r = super().market_order(symbol, side, ps, quantity, client_id)
        r["status"] = "FILLED"
        self.log.append(("market", client_id, q))
        if f == "lost":
            raise OrderUnknown("逾時，其實成交了")
        return r

    # 行情走到新價格：依序觸發條件單
    def move(self, px):
        self.px = px
        for oid, o in getattr(self, "orders", {}).items():
            d = 1 if o["ps"] == "LONG" else -1
            if o["status"] == "NEW" and d * (px - o["price"]) >= 0:
                have = self.pos.get((o["symbol"], o["ps"]), 0.0)
                if have <= 1e-9:
                    o["status"] = "CANCELED"
                    continue
                o["qty"] = min(o["qty"], have)                 # 幣安會把超過倉位的平倉單縮小
                self.fill_limit(oid)
        for oid, o in sorted(self.algo.items(), key=lambda kv: -kv[1]["trigger"]):
            d = 1 if o["ps"] == "LONG" else -1
            hit = d * (px - o["trigger"]) <= 0 if o["type"] == "STOP_MARKET" else d * (px - o["trigger"]) >= 0
            if not hit:
                continue
            if self.pos.get((o["symbol"], o["ps"]), 0.0) <= 1e-9:   # 沒有倉位：觸發後被幣安取消
                self.done[oid] = {**self.algo.pop(oid), "algoStatus": "CANCELED"}
                continue
            self.trigger(o["type"], oid=oid, fill=px)

    def stops(self):
        return [o for o in self.algo.values() if o["type"] == "STOP_MARKET"]


def opened(tmp_path, ex, signals=None, maker_tp=False):
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=False, maker_tp=maker_tp)), ex)
    for s in signals or [make_signal()]:
        tr.try_open(s)
    return tr, sink


def mismatches(tr, ex, key=KEY):
    """程式記錄和交易所對不上的地方（沒有就是空的）。"""
    out = []
    ps = list(tr.store.positions.values())
    want = sum(p["remaining"] for p in ps)
    have = ex.pos.get(key, 0.0)
    if abs(want - have) > 5e-4:
        out.append(f"倉位：記錄 {want:.3f}，交易所 {have:.3f}")
    ids = {p["stop_id"] for p in ps}
    live = {o["algoId"]: o for o in ex.stops()}
    if set(live) != ids:
        out.append(f"止損單：記錄 {ids}，交易所 {set(live)}")
    for p in ps:
        o = live.get(p["stop_id"])
        if o and (abs(o["trigger"] - p["stop"]) > 0.0051 or abs(o["qty"] - p["remaining"]) > 5e-4):
            out.append(f"止損：記錄 {p['stop']:.2f} x {p['remaining']:.3f}，交易所 {o['trigger']} x {o['qty']}")
        for n in range(p["tps_hit"], len(p["tps"])):        # 每個還沒到的止盈都剛好有一張
            if str(n) in p.get("tp_early", {}) or p["remaining"] <= 5e-4 or not ps:
                continue
            if p.get("tp_kind") == "limit":
                ok = p["tp_ids"][n] in {o["orderId"] for o in ex.open_orders()}
            else:
                ok = p["tp_ids"][n] in ex.algo
            if not ok and n == p["tps_hit"]:
                out.append(f"TP{n + 1}：交易所上沒有")
    book = {i for p in ps for i in p["tp_ids"]}
    extra = {o["orderId"] for o in ex.open_orders()} | {k for k, o in ex.algo.items() if o["type"] != "STOP_MARKET"}
    if extra - book:
        out.append(f"多出來的止盈單：{extra - book}")
    return out
