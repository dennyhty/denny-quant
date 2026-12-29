import math

import pandas as pd
import pytest

from denny_quant.signals.strategy import LONG, SHORT, Signal
from denny_quant.signals.tracker import track
from denny_quant.trader.bot import Config, LiveBroker, Notifier, PaperBroker, Trader, bar_close
from denny_quant.trader.risk import RiskRules, can_open, risk_multiplier
from denny_quant.trader.sizing import Filters, fmt, parse_filters, plan_size, split

T0 = pd.Timestamp("2026-10-19 08:00", tz="UTC")
F = Filters(step=0.001, min_qty=0.001, max_qty=1e6, tick=0.01, min_notional=5.0)


# ---------- 倉位大小 ----------
def test_size_follows_risk():
    size, _ = plan_size(1000, 0.0025, 100.0, 96.0, F)
    assert size.steps * F.step == pytest.approx(0.625)  # 2.5U / 4
    assert size.risk_frac == pytest.approx(0.0025)
    assert sum(size.slices) == size.steps and not size.bumped


def test_min_notional_bumps_then_caps_risk():
    btc = Filters(step=0.001, min_qty=0.001, max_qty=1e6, tick=0.1, min_notional=100.0)
    size, why = plan_size(100, 0.0025, 70000.0, 68600.0, btc)  # 2% 止損，最少 100U → 風險 2%
    assert size is None and "超過上限" in why
    size, _ = plan_size(100, 0.0025, 70000.0, 68600.0, btc, max_risk=0.06)  # 要 4 個單位才分得成四段
    assert size.bumped and size.steps * btc.step * 70000 >= 100


def test_split_keeps_a_remainder_for_trailing():
    assert split(4) == [1, 1, 1, 1]
    assert split(10) == [2, 2, 2, 4]
    assert all(p >= 1 for p in split(5))


def test_fmt_rounds_to_unit():
    assert fmt(0.12345, 0.001) == "0.123"
    assert fmt(123.456, 0.1) == "123.5"
    assert fmt(5.0, 1.0) == "5"


def test_parse_filters_keeps_usdt_perps():
    info = {"symbols": [
        {"symbol": "XUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT",
         "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "1000"},
                     {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.01", "minQty": "0.01", "maxQty": "100"},
                     {"filterType": "PRICE_FILTER", "tickSize": "0.001"},
                     {"filterType": "MIN_NOTIONAL", "notional": "5"}]},
        {"symbol": "YUSDT", "status": "SETTLING", "contractType": "PERPETUAL", "quoteAsset": "USDT", "filters": []}]}
    f = parse_filters(info)
    assert list(f) == ["XUSDT"] and f["XUSDT"].max_qty == 100 and f["XUSDT"].min_notional == 5


# ---------- 風控 ----------
def test_half_risk_after_drawdown_until_new_high():
    rules = RiskRules(dd_half_r=20)
    led = [{"r": 10}] + [{"r": -1}] * 20
    assert risk_multiplier(led, rules) == 0.5
    assert risk_multiplier(led + [{"r": 5}], rules) == 0.5      # 回撤縮小但還沒新高，照樣減半
    assert risk_multiplier(led + [{"r": 20}], rules) == 1.0     # 回到新高
    assert risk_multiplier(led, RiskRules()) == 1.0
    assert can_open(14, RiskRules(max_open=15)) and not can_open(15, RiskRules(max_open=15))


# ---------- 測試用的假交易所 ----------
def candles(rows, start=T0, freq="2h"):
    df = pd.DataFrame(rows, columns=["high", "low", "close"])
    df["open"] = df["close"]
    df["volume"] = 1.0
    df["time"] = pd.date_range(start, periods=len(df), freq=freq, tz="UTC")
    return df


class FakeExchange:
    def __init__(self, price=100.0, df=None):
        self.px = price
        self.df = df
        self.pos = {}
        self.algo = {}
        self.next_id = 1
        self.pnl = 0.0
        self.hedge = False
        self.fail_stop = False
        self.done = {}
        self.client_ids = set()
        self.open_calls = 0
        self.fee = 0.0005          # 成交明細的手續費率
        self.trades = {}           # orderId → 成交明細（userTrades 的格式）
        self.next_order = 1000
        self.by_cid = {}           # client id → 市價單回應（check_first 查單用）

    def _trade(self, ps, qty, price):
        oid = self.next_order
        self.next_order += 1
        self.trades[oid] = [{"orderId": oid, "qty": str(qty), "price": str(price), "positionSide": ps,
                             "commission": str(qty * price * self.fee), "commissionAsset": "USDT"}]
        return oid

    # 行情
    def klines(self, symbol, interval, limit=500):
        return self.df

    def price(self, symbol):
        return self.px

    # 帳戶
    def balance_usdt(self):
        return 1000.0

    def positions(self):
        return {k: v for k, v in self.pos.items() if v > 1e-12}

    def position_amount(self, symbol, ps):
        return self.pos.get((symbol, ps), 0.0)

    def mark_price(self, symbol):
        return self.px

    def recent_trades(self, symbol):
        return []

    def position_risk(self):
        """強平價：測試用 self.liq[(代號, 方向)] 設定（沒設就是 0 = 查不到）；補保證金後照數量往外推。"""
        liq = getattr(self, "liq", {})
        return {k: {"amt": v, "liq": liq.get(k, 0.0), "entry": self.px, "margin": 0.0}
                for k, v in self.pos.items() if v > 1e-12}

    def add_position_margin(self, symbol, ps, amount):
        if not hasattr(self, "margin_calls"):
            self.margin_calls = []
        self.margin_calls.append((symbol, ps, amount))
        k = (symbol, ps)
        d = -1 if ps == "LONG" else 1
        self.liq[k] = self.liq[k] + d * amount / self.pos[k]

    def hedge_mode(self):
        return self.hedge

    def set_hedge_mode(self):
        self.hedge = True

    def set_leverage(self, s, lev):
        pass

    def set_isolated(self, s):
        pass

    def market_order(self, symbol, side, ps, quantity, client_id, check_first=False):
        if check_first and client_id in self.by_cid:
            return self.by_cid[client_id]
        q = float(quantity)
        opening = (side == "BUY") == (ps == "LONG")
        if not opening and self.pos.get((symbol, ps), 0.0) < q - 1e-9:
            from denny_quant.trader.binance import BinanceError
            raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
        self.pos[(symbol, ps)] = self.pos.get((symbol, ps), 0.0) + (q if opening else -q)
        oid = self._trade(ps, q, self.px)
        self.by_cid[client_id] = {"executedQty": quantity, "avgPrice": str(self.px), "orderId": oid}
        return self.by_cid[client_id]

    def order(self, symbol, client_id):
        if client_id not in self.by_cid:
            from denny_quant.trader.binance import BinanceError
            raise BinanceError(400, -2013, "Order does not exist.")
        return self.by_cid[client_id]

    def conditional_order(self, symbol, side, ps, kind, trigger, quantity=None, client_id=None):
        if kind == "STOP_MARKET" and self.fail_stop:
            from denny_quant.trader.binance import BinanceError
            raise BinanceError(400, -2021, "Order would immediately trigger.")
        if client_id in self.client_ids:
            from denny_quant.trader.binance import BinanceError
            raise BinanceError(400, -4116, "ClientOrderId is duplicated.")
        if quantity is not None and float(quantity) > self.pos.get((symbol, ps), 0.0) + 1e-9:
            from denny_quant.trader.binance import BinanceError
            raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
        self.client_ids.add(client_id)  # 通過檢查、真的下單後才算用掉這個 id
        oid = self.next_id
        self.next_id += 1
        self.algo[oid] = {"algoId": oid, "symbol": symbol, "ps": ps, "type": kind, "trigger": float(trigger),
                          "qty": None if quantity is None else float(quantity), "cid": client_id}
        return {"algoId": oid}

    def cancel_conditional(self, oid):
        o = self.algo.pop(oid, None)
        if o:
            self.done[oid] = {**o, "algoStatus": "CANCELED"}

    def algo_order(self, oid):
        o = self.done[oid]
        return {"algoStatus": o["algoStatus"], "triggerPrice": str(o["trigger"]),
                "actualPrice": str(o.get("fill") or 0), "actualOrderId": o.get("actualOrderId")}

    def algo_order_by_client(self, client_id):
        for oid, o in [*self.algo.items(), *self.done.items()]:
            if o.get("cid") == client_id:
                return {"algoId": oid, "algoStatus": o.get("algoStatus", "NEW"), "triggerPrice": str(o["trigger"])}
        from denny_quant.trader.binance import BinanceError
        raise BinanceError(400, -2013, "Order does not exist.")

    def order_trades(self, symbol, order_id):
        return self.trades.get(order_id, [])

    def open_conditionals(self, symbol=None):
        self.open_calls += 1
        return [o for o in self.algo.values() if symbol is None or o["symbol"] == symbol]

    def realized_since(self, symbol, ps, start):
        return self.pnl

    # 一般訂單（限價進場、限價止盈）
    def limit_order(self, symbol, side, ps, quantity, price, client_id, tif="GTX"):
        if getattr(self, "reject_post_only", False) and tif == "GTX":
            from denny_quant.trader.binance import BinanceError
            raise BinanceError(400, -5022, "Post Only order will be rejected")
        if (side == "BUY") != (ps == "LONG") and float(quantity) > self.pos.get((symbol, ps), 0.0) + 1e-9:
            from denny_quant.trader.binance import BinanceError  # 平倉單（只減倉）比倉位大：幣安拒絕
            raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
        oid = self.next_order
        self.next_order += 1
        if not hasattr(self, "orders"):
            self.orders = {}
        self.orders[oid] = {"orderId": oid, "symbol": symbol, "side": side, "ps": ps, "qty": float(quantity),
                            "price": float(price), "status": "NEW", "executedQty": 0.0, "avgPrice": 0.0,
                            "cid": client_id, "tif": tif}
        return self._view(oid)

    def _view(self, oid):
        o = self.orders[oid]
        return {"orderId": oid, "status": o["status"], "executedQty": str(o["executedQty"]),
                "avgPrice": str(o["avgPrice"]), "symbol": o["symbol"]}

    def fill_limit(self, oid, qty=None):
        """限價單成交 qty（預設全部），成交價 = 掛單價。"""
        o = self.orders[oid]
        q = o["qty"] - o["executedQty"] if qty is None else qty
        opening = (o["side"] == "BUY") == (o["ps"] == "LONG")
        key = (o["symbol"], o["ps"])
        self.pos[key] = self.pos.get(key, 0.0) + (q if opening else -q)
        o["executedQty"] += q
        o["avgPrice"] = o["price"]
        o["status"] = "FILLED" if o["executedQty"] >= o["qty"] - 1e-12 else "PARTIALLY_FILLED"
        self.trades.setdefault(oid, []).append(
            {"orderId": oid, "qty": str(q), "price": str(o["price"]), "positionSide": o["ps"],
             "commission": str(q * o["price"] * 0.0002), "commissionAsset": "USDT"})

    def order_by_id(self, symbol, oid):
        if oid not in getattr(self, "orders", {}) and oid in self.trades:  # 條件單觸發後送出的市價單：幣安查得到
            q = sum(float(t["qty"]) for t in self.trades[oid])
            px = self.trades[oid][0]["price"] if self.trades[oid] else "0"
            return {"orderId": oid, "status": "FILLED", "executedQty": str(q), "avgPrice": px, "symbol": symbol}
        return self._view(oid)

    def cancel_order(self, symbol, oid):
        o = self.orders[oid]
        if o["status"] in ("NEW", "PARTIALLY_FILLED"):
            o["status"] = "CANCELED"
        return self._view(oid)

    def open_orders(self, symbol=None):
        return [self._view(k) for k, o in getattr(self, "orders", {}).items()
                if o["status"] in ("NEW", "PARTIALLY_FILLED") and (symbol is None or o["symbol"] == symbol)]

    def trigger(self, kind, n=0, oid=None, fill=None):
        """讓第 n 張某類條件單（或指定 id）成交（fill：實際成交價，預設是觸發價）。
        只會減倉：數量比交易所上的合併倉位大時只平到倉位為止。"""
        o = self.algo[oid] if oid else [o for o in self.algo.values() if o["type"] == kind][n]
        key = (o["symbol"], o["ps"])
        amt = self.pos[key] if o["qty"] is None else min(o["qty"], self.pos[key])
        self.pos[key] -= amt
        del self.algo[o["algoId"]]
        aid = self._trade(o["ps"], amt, fill or o["trigger"])
        self.done[o["algoId"]] = {**o, "algoStatus": "FINISHED", "fill": fill, "actualOrderId": aid}


def make_signal(side=LONG, price=100.0, risk=4.0, interval="2H", t=T0):
    d = 1 if side == LONG else -1
    return Signal("XUSDT", interval, side, t, price, price - d * risk, [price + d * k * risk for k in (1, 3, 5)],
                  "vegas_trend", {"atr": risk / 1.5}, {"portions": [0.25, 0.25, 0.25], "trail": 8.0, "trail_atr": 3})


def make_trader(tmp_path, broker, ex, rules=RiskRules()):
    sink = []
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], rules=rules)
    tr = Trader(cfg, ex, broker, Notifier("test", sink=sink), {"XUSDT": F})
    return tr, sink


# ---------- 實盤 / 測試網 ----------
def test_live_open_places_stop_and_three_tps(tmp_path):
    ex = FakeExchange(price=101.0)
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    assert ex.hedge
    # 價位以成交價 101 重算：止損距離照訊號比例 4%
    assert pos["entry"] == 101.0 and pos["stop"] == pytest.approx(101 - 4.04)
    assert pos["tps"] == pytest.approx([101 + 4.04, 101 + 3 * 4.04, 101 + 5 * 4.04])
    kinds = sorted(o["type"] for o in ex.algo.values())
    assert kinds == ["STOP_MARKET"] + ["TAKE_PROFIT_MARKET"] * 3
    stop = next(o for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    assert stop["qty"] == pytest.approx(pos["qty_f"])  # 止損用這張單自己的數量
    assert "已開倉" in sink[-1]


def test_live_moves_stop_after_each_tp_then_trails(tmp_path):
    rows = [(101, 99, 100)] * 3
    ex = FakeExchange(price=100.0, df=candles(rows))
    broker = LiveBroker(ex, ex, Config())
    tr, sink = make_trader(tmp_path, broker, ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    stop_of = lambda: next(o["trigger"] for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    now = T0 + pd.Timedelta(minutes=30)

    ex.trigger("TAKE_PROFIT_MARKET", 0)
    tr.step_manage(now)
    assert stop_of() == pytest.approx(100 * 1.001)  # 保本 = 進場價 + 來回手續費
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    tr.step_manage(now)
    assert stop_of() == pytest.approx(104.0)        # TP2 後移到 TP1
    assert len([o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]) == 1

    ex.trigger("TAKE_PROFIT_MARKET", 0)
    tr.step_manage(now)
    assert tr.store.positions[pid]["tps_hit"] == 3
    # 下一根收盤後：TP3 那根起最高 130 → 追蹤止損 130 − 8 = 122
    ex.df = candles([(101, 99, 100), (130, 118, 125)], start=T0)
    tr.step_manage(T0 + pd.Timedelta(hours=4, seconds=20))
    assert stop_of() == pytest.approx(122.0)
    assert any("追蹤止損移到 122" in m for m in sink)

    stop = next(o for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    assert stop["qty"] == pytest.approx(0.625 - 3 * 0.156)  # 最後剩下的那一份
    ex.trigger("STOP_MARKET")
    tr.step_manage(T0 + pd.Timedelta(hours=5))
    assert not tr.store.positions and not ex.algo and not ex.positions()
    q, rest = 0.156, 0.625 - 3 * 0.156
    gross = q * 4 + q * 12 + q * 20 + rest * 22
    fees = 0.0005 * (100 * 0.625 + q * (104 + 112 + 120) + rest * 122)
    assert tr.store.ledger[-1]["pnl"] == pytest.approx(gross - fees)
    assert tr.store.ledger[-1]["r"] == pytest.approx((gross - fees) / 2.5)


def test_live_stop_failure_closes_position(tmp_path):
    ex = FakeExchange()
    ex.fail_stop = True
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    assert not tr.store.positions and not ex.positions()
    assert "已市價平倉" in sink[-1]


def test_one_per_coin_and_interval(tmp_path):
    ex = FakeExchange()
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(interval="2H"))
    tr.try_open(make_signal(side=SHORT, interval="2H"))     # 同幣同週期：一次一張
    assert len(tr.store.positions) == 1 and "已有做多單" in sink[-1]
    tr.try_open(make_signal(interval="4H"))                 # 另一個週期同方向：可以（2026-10-20 起）
    assert len(tr.store.positions) == 2


def test_two_same_side_positions_are_managed_separately(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(interval="2H"))
    tr.try_open(make_signal(interval="4H", t=T0 + pd.Timedelta(hours=4)))
    p2h, p4h = sorted(tr.store.positions.values(), key=lambda p: p["interval"])
    assert ex.positions()[("XUSDT", "LONG")] == pytest.approx(1.25)  # 幣安上合成一個倉位
    ex.trigger("STOP_MARKET", oid=p2h["stop_id"])           # 只有 2H 那張止損
    tr.step_manage(T0 + pd.Timedelta(hours=1))
    assert list(tr.store.positions) == [p4h["id"]]
    assert ex.positions()[("XUSDT", "LONG")] == pytest.approx(0.625)
    assert tr.store.ledger[-1]["interval"] == "2H" and tr.store.ledger[-1]["pnl"] < 0
    assert sum(o["type"] == "TAKE_PROFIT_MARKET" for o in ex.algo.values()) == 3  # 2H 的止盈已取消


def test_max_open_and_pause(tmp_path):
    ex = FakeExchange()
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex, RiskRules(max_open=0))
    tr.try_open(make_signal())
    assert not tr.store.positions and "上限" in sink[-1]
    tr.cfg.rules = RiskRules()
    (tmp_path / "pause").touch()
    tr.try_open(make_signal())
    assert not tr.store.positions and "暫停" in sink[-1]


def test_reconcile_replaces_missing_stop(tmp_path):
    ex = FakeExchange()
    broker = LiveBroker(ex, ex, Config())
    tr, sink = make_trader(tmp_path, broker, ex)
    tr.try_open(make_signal())
    stop_id = next(o["algoId"] for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    ex.cancel_conditional(stop_id)
    broker.reconcile(tr.store, tr.notify)
    assert any(o["type"] == "STOP_MARKET" for o in ex.algo.values())
    assert "補掛" in sink[-1]


# ---------- 紙上交易 = 回測 ----------
def test_paper_matches_tracker(tmp_path):
    rows = [(101, 99, 100), (105, 99, 104), (113, 103, 112), (121, 111, 120), (121, 110, 112)]
    ex = FakeExchange(df=candles(rows))
    cfg = Config(mode="paper", state_dir=tmp_path, coins=["X"])
    broker = PaperBroker(ex, cfg)
    sink = []
    tr = Trader(cfg, ex, broker, Notifier("paper", sink=sink), {"XUSDT": F})
    sig = make_signal()
    tr.try_open(sig)
    tr.step_manage(T0 + pd.Timedelta(hours=10))
    expect = track(sig, candles(rows), 0.0005, 240)
    assert expect.status == "CLOSED"
    row = tr.store.ledger[-1]
    pos_risk = 0.062 * 4.0  # 權益 100U × 0.25% ÷ 4，捨去到 0.001
    assert row["pnl"] == pytest.approx(expect.realized_r * pos_risk)
    assert row["r"] == pytest.approx(row["pnl"] / 0.25)
    assert broker.equity(tr.store) == pytest.approx(100 + row["pnl"])


# ---------- 進場時間 ----------
def test_first_run_does_not_trade_old_bars(tmp_path):
    ex = FakeExchange()
    tr, _ = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    now = T0 + pd.Timedelta(minutes=1)
    assert tr.due(now) == []                               # 第一次只記時間
    assert tr.due(now + pd.Timedelta(hours=2)) == ["2H"]   # 下一根 2H 收盤
    assert tr.due(now + pd.Timedelta(hours=4)) == ["2H", "4H"]
    assert bar_close(T0 + pd.Timedelta(hours=3), "4H") == pd.Timestamp("2026-10-19 08:00", tz="UTC")


def test_leverage_lowered_for_wide_stops(tmp_path):
    ex = FakeExchange()
    calls = []
    ex.set_leverage = lambda s, lev: calls.append(lev)
    tr, _ = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(risk=4.0))                       # 止損 4% → 5 倍
    tr.try_open(make_signal(risk=16.0, interval="4H"))       # 止損 16% → 3 倍（強平在約 33% 外）
    assert calls == [5, 3]
    assert tr.store.leverage == {"XUSDT": 3}


def test_reconcile_migrates_old_positions(tmp_path):
    ex = FakeExchange()
    broker = LiveBroker(ex, ex, Config())
    tr, sink = make_trader(tmp_path, broker, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    # 模擬舊版的單：沒有 remaining / fills，止損是全部平倉（沒有數量）
    del pos["remaining"], pos["fills"]
    ex.algo[pos["stop_id"]]["qty"] = None
    pos["tps_hit"] = 1
    broker.reconcile(tr.store, tr.notify)
    assert pos["remaining"] == pytest.approx(0.625 - 0.156)
    assert pos["fills"] == [[pytest.approx(0.156), pytest.approx(104.0)]]
    stops = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]
    assert len(stops) == 1 and stops[0]["qty"] == pytest.approx(0.625 - 0.156)


def test_same_bar_different_symbols_get_unique_client_ids(tmp_path):
    import dataclasses
    ex = FakeExchange()
    broker = LiveBroker(ex, ex, Config())
    tr, sink = make_trader(tmp_path, broker, ex)
    tr.filters["YUSDT"] = F
    a = make_signal(side=SHORT)
    b = dataclasses.replace(a, symbol="YUSDT")
    tr.try_open(a)
    tr.try_open(b)
    assert len(tr.store.positions) == 2, sink
    assert not any("失敗" in m for m in sink)
    assert len(ex.client_ids) == 8  # 每張單 1 止損 + 3 止盈


def test_stop_triggering_waits_and_crossed_stop_closes_at_market(tmp_path):
    from denny_quant.trader.binance import BinanceError
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    pos = tr.store.positions[pid]
    now = T0 + pd.Timedelta(minutes=30)
    # 止損剛觸發：已不在掛單清單，狀態 TRIGGERING，不能當成「不見了」去補掛
    o = ex.algo.pop(pos["stop_id"])
    ex.done[pos["stop_id"]] = {**o, "algoStatus": "TRIGGERING"}
    tr.step_manage(now)
    assert pid in tr.store.positions and not any("失敗" in m for m in sink)
    assert len([o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]) == 0
    # 狀態是 CANCELED（真的不見了），補掛時價格已越過止損（-2021）：市價平倉，不要一直失敗
    ex.done[pos["stop_id"]]["algoStatus"] = "CANCELED"
    real = ex.conditional_order

    def crossed(symbol, side, ps, kind, trigger, quantity=None, client_id=None):
        if kind == "STOP_MARKET":
            raise BinanceError(400, -2021, "Order would immediately trigger.")
        return real(symbol, side, ps, kind, trigger, quantity, client_id)

    ex.conditional_order = crossed
    tr.step_manage(now)
    assert pid not in tr.store.positions and not any("失敗" in m for m in sink)
    assert any("市價平倉" in m for m in sink) and len(tr.store.ledger) == 1


def test_missing_stop_after_tp_fill_is_replaced_with_reduced_quantity(tmp_path):
    """止盈成交後，交易所把原本全數量的止損單取消了：要先處理止盈，再用剩下的數量重掛，不能 -2022。"""
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    pos = tr.store.positions[pid]
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    ex.cancel_conditional(pos["stop_id"])
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    assert not any("失敗" in m for m in sink), sink
    assert pos["tps_hit"] == 1 and pos["stop_id"] in ex.algo
    assert ex.algo[pos["stop_id"]]["qty"] == pytest.approx(pos["remaining"])


def test_missing_stop_on_flat_position_is_booked_not_raised(tmp_path):
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    pos = tr.store.positions[pid]
    ex.pos[(pos["symbol"], pos["side"])] = 0.0   # 倉位被別的單平掉了
    ex.cancel_conditional(pos["stop_id"])
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    assert pid not in tr.store.positions and len(tr.store.ledger) == 1
    assert not any("失敗" in m for m in sink), sink
    assert any("已經沒有這個倉位" in m and "CANCELED" in m for m in sink)


def test_client_tag_is_ascii_and_unique_for_non_ascii_symbols():
    import dataclasses
    import re
    from denny_quant.trader.bot import client_tag
    a = make_signal(side=LONG)
    tags = {client_tag(dataclasses.replace(a, symbol=sym))
            for sym in ("APTUSDT", "1000PEPEUSDT", "币安人生USDT", "我踏马来了USDT", "SOMEVERYLONGSYMBOLNAMEUSDT")}
    assert len(tags) == 5
    for t in tags:
        assert re.fullmatch(r"[.A-Za-z0-9:/_-]{1,30}", t), t
        assert re.fullmatch(r"[.A-Za-z0-9:/_-]{1,36}", t + "s12"), t


def test_live_open_with_non_ascii_symbol_uses_legal_client_ids(tmp_path):
    import dataclasses
    import re
    ex = FakeExchange()
    ids = []
    real_market, real_cond = ex.market_order, ex.conditional_order

    def market(symbol, side, ps, quantity, client_id):
        ids.append(client_id)
        return real_market(symbol, side, ps, quantity, client_id)

    def cond(symbol, side, ps, kind, trigger, quantity=None, client_id=None):
        ids.append(client_id)
        return real_cond(symbol, side, ps, kind, trigger, quantity, client_id)

    ex.market_order, ex.conditional_order = market, cond
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.filters["币安人生USDT"] = F
    tr.try_open(dataclasses.replace(make_signal(), symbol="币安人生USDT"))
    assert len(tr.store.positions) == 1, sink
    assert ids and all(re.fullmatch(r"[.A-Za-z0-9:/_-]{1,36}", i) for i in ids), ids


def test_binance_client_clean_id():
    from denny_quant.trader.binance import clean_id
    assert clean_id("v2H1L币安人生s1") == "v2H1L____s1"
    assert all(c.isascii() for c in clean_id("币安人生"))
    assert len(clean_id("a" * 50)) == 36 and clean_id(None) is None


def _client_with(status, retry_after, monkeypatch):
    from denny_quant.trader import binance as bmod

    class Resp:
        headers = {"Retry-After": retry_after}
        text = "x"

        def __init__(self):
            self.status_code = status

        def json(self):
            return {"code": -1003, "msg": "x"}

    class Sess:
        calls = 0

        def request(self, *a, **k):
            Sess.calls += 1
            return Resp()

    waits = []
    monkeypatch.setattr(bmod.time, "sleep", waits.append)
    return bmod, bmod.BinanceFutures(key="k", secret="s", session=Sess()), Sess, waits


def test_binance_client_418_fails_fast_and_stops_sending_while_banned(monkeypatch):
    """418 帶 Retry-After 幾小時：不睡（單執行緒迴圈會整個停擺、日誌沒有一行），也不在封鎖期間繼續送簽名請求。"""
    bmod, cli, sess, waits = _client_with(418, "10800", monkeypatch)
    with pytest.raises(bmod.BinanceError):
        cli.open_conditionals("BTCUSDT")
    assert sess.calls == 1 and not waits
    with pytest.raises(bmod.BinanceError) as e:
        cli.positions()
    assert e.value.status == 418 and sess.calls == 1   # 封鎖期間沒有再送出去


def test_binance_client_429_waits_at_most_max_wait(monkeypatch):
    bmod, cli, sess, waits = _client_with(429, "10800", monkeypatch)
    with pytest.raises(bmod.BinanceError):
        cli.exchange_info()
    assert waits and max(waits) <= bmod.MAX_WAIT, waits


def test_stop_quantity_above_live_position_is_capped_and_reported(tmp_path):
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    pos = tr.store.positions[pid]
    ex.pos[(pos["symbol"], pos["side"])] = pos["remaining"] * 0.5   # 交易所倉位比記錄少
    ex.cancel_conditional(pos["stop_id"])
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    assert pos["stop_id"] in ex.algo
    assert ex.algo[pos["stop_id"]]["qty"] == pytest.approx(pos["remaining"] * 0.5, abs=0.001)
    assert any("交易所上只有" in m for m in sink), sink


def test_startup_survives_position_that_is_already_flat_on_exchange(tmp_path):
    """APT 的情況：程式記錄還有倉位、止損 id 是空的，交易所上已經空倉。啟動不能當掉，第一輪管理要結清。"""
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    broker = LiveBroker(ex, ex, Config())
    tr, sink = make_trader(tmp_path, broker, ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    pos = tr.store.positions[pid]
    for oid in [pos["stop_id"]] + pos["tp_ids"]:
        ex.cancel_conditional(oid)
    ex.pos[(pos["symbol"], pos["side"])] = 0.0
    pos["stop_id"] = None
    pos["tps_hit"] = 3
    pos["remaining"] = pos["slices"][3]
    tr.broker.reconcile(tr.store, tr.notify)   # 不能丟例外
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    assert pid not in tr.store.positions and len(tr.store.ledger) == 1
    assert any("已經沒有這個倉位" in m for m in sink), sink


def test_manage_reads_all_open_orders_once_per_poll(tmp_path):
    import dataclasses
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    for sym in ("YUSDT", "ZUSDT"):
        tr.filters[sym] = F
    sig = make_signal()
    for sym in ("XUSDT", "YUSDT", "ZUSDT"):
        tr.try_open(dataclasses.replace(sig, symbol=sym))
    assert len(tr.store.positions) == 3, sink
    ex.open_calls = 0
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    assert ex.open_calls == 1   # 三個幣、一個請求


def test_paper_manage_skips_recheck_within_interval(tmp_path):
    sink = []
    df = candles([(101, 99, 100)] * 3)
    cfg = Config(mode="paper", state_dir=tmp_path, coins=["X"])
    calls = []

    class Data:
        def klines(self, symbol, interval, limit=500):
            calls.append(1)
            return df

        def price(self, symbol):
            return 100.0

    tr = Trader(cfg, Data(), PaperBroker(Data(), cfg), Notifier("test", sink=sink), {"XUSDT": F})
    tr.try_open(make_signal())
    now = T0 + pd.Timedelta(minutes=30)
    tr.step_manage(now)
    tr.step_manage(now + pd.Timedelta(seconds=60))
    assert len(calls) == 1
    tr.step_manage(now + pd.Timedelta(seconds=cfg.paper_check + 1))
    assert len(calls) == 2


# ---------- 下單不盲目重送 ----------
class _Resp:
    def __init__(self, status, body):
        self.status_code, self.body = status, body
        self.headers = {}
        self.text = str(body)

    def json(self):
        return self.body


class _Script:
    """照順序回應的假 session：每一步是 (HTTP 狀態, 內容) 或要丟出的例外。"""

    def __init__(self, steps):
        self.steps, self.calls = list(steps), []

    def request(self, method, url, params=None, headers=None, timeout=None):
        self.calls.append((method, url.split("/fapi")[-1], dict(params or {})))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return _Resp(*step)


def _scripted(steps, monkeypatch):
    from denny_quant.trader import binance as bmod
    monkeypatch.setattr(bmod.time, "sleep", lambda s: None)
    sess = _Script(steps)
    return bmod, bmod.BinanceFutures(key="k", secret="s", session=sess), sess


def _posts(sess):
    return [c for c in sess.calls if c[0] == "POST"]


def test_market_order_timeout_is_looked_up_not_resent(monkeypatch):
    """第一次其實成交了但回應掉了：查單查到就用它，絕不再送一張（會變成兩倍倉位）。"""
    import requests
    filled = {"orderId": 5, "status": "FILLED", "executedQty": "0.625", "avgPrice": "100"}
    bmod, cli, sess = _scripted([requests.ReadTimeout("x"), (200, filled)], monkeypatch)
    assert cli.market_order("XUSDT", "BUY", "LONG", "0.625", "v2Habe") == filled
    assert len(_posts(sess)) == 1
    assert sess.calls[1][:2] == ("GET", "/v1/order") and sess.calls[1][2]["origClientOrderId"] == "v2Habe"


def test_market_order_5xx_then_not_found_is_resent_once(monkeypatch):
    ok = {"orderId": 6, "status": "FILLED", "executedQty": "1", "avgPrice": "100"}
    bmod, cli, sess = _scripted([(503, {"code": -1001, "msg": "x"}),
                                 (400, {"code": -2013, "msg": "Order does not exist."}),
                                 (200, ok)], monkeypatch)
    assert cli.market_order("XUSDT", "BUY", "LONG", "1", "v2Habe") == ok
    assert len(_posts(sess)) == 2


def test_market_order_unknown_when_lookup_also_fails(monkeypatch):
    import requests
    bmod, cli, sess = _scripted([requests.ReadTimeout("x")] + [requests.ConnectionError("y")] * 3, monkeypatch)
    with pytest.raises(bmod.OrderUnknown):
        cli.market_order("XUSDT", "BUY", "LONG", "1", "v2Habe")
    assert len(_posts(sess)) == 1


def test_conditional_order_lookup_by_client_algo_id(monkeypatch):
    bmod, cli, sess = _scripted([(502, {}), (200, {"algoId": 7, "algoStatus": "NEW"})], monkeypatch)
    r = cli.conditional_order("XUSDT", "SELL", "LONG", "STOP_MARKET", "96", quantity="1", client_id="v2Habs1")
    assert r["algoId"] == 7 and len(_posts(sess)) == 1
    assert sess.calls[1][2]["clientAlgoId"] == "v2Habs1"


def test_conditional_order_duplicate_on_resend_means_already_placed(monkeypatch):
    import requests
    bmod, cli, sess = _scripted([requests.ReadTimeout("x"),
                                 (400, {"code": -2013, "msg": "Order does not exist."}),   # 還查不到
                                 (400, {"code": -4116, "msg": "ClientOrderId is duplicated."}),
                                 (200, {"algoId": 9, "algoStatus": "NEW"})], monkeypatch)
    r = cli.conditional_order("XUSDT", "SELL", "LONG", "STOP_MARKET", "96", quantity="1", client_id="v2Habs1")
    assert r["algoId"] == 9 and len(_posts(sess)) == 2


def test_order_post_429_is_still_retried(monkeypatch):
    """429 是被拒絕（沒有執行），可以直接重送。"""
    ok = {"orderId": 6, "status": "FILLED", "executedQty": "1", "avgPrice": "100"}
    bmod, cli, sess = _scripted([(429, {"code": -1003, "msg": "x"}), (200, ok)], monkeypatch)
    assert cli.market_order("XUSDT", "BUY", "LONG", "1", "v2Habe") == ok
    assert len(_posts(sess)) == 2 and len(sess.calls) == 2


def test_entry_with_unknown_result_is_reported_and_hourly_audit_flags_once(tmp_path):
    from denny_quant.trader.binance import OrderUnknown
    from denny_quant.trader.bot import client_tag
    ex = FakeExchange()
    real = ex.market_order

    def lost(*a, **k):
        real(*a, **k)   # 交易所其實成交了，回應掉了
        raise OrderUnknown("/fapi/v1/order 送出後沒有回應")

    ex.market_order = lost
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    sig = make_signal()
    tr.try_open(sig)
    assert not tr.store.positions
    msg = sink[-1]
    assert "下單結果不明" in msg and "XUSDT" in msg and "LONG" in msg and f"{client_tag(sig)}e" in msg
    assert "開倉失敗" not in msg
    now = T0 + pd.Timedelta(minutes=5)
    tr.step_audit(now)
    assert "比這個程式記錄的多" in sink[-1]
    n = len(sink)
    tr.step_audit(now + pd.Timedelta(minutes=30))   # 還不到一小時：不查
    tr.step_audit(now + pd.Timedelta(hours=2))      # 同一個差異：不再推
    assert len(sink) == n
    ex.pos[("XUSDT", "LONG")] = 1.0                  # 數量變了：再推一次
    tr.step_audit(now + pd.Timedelta(hours=4))
    assert len(sink) == n + 1 and "比這個程式記錄的多" in sink[-1]


# ---------- 止損成交前先處理止盈 ----------
def test_tp_fill_is_booked_before_stop_fill(tmp_path):
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    ex.trigger("TAKE_PROFIT_MARKET", 0)    # TP1 成交後、程式還沒移止損，價格就回頭打到原始止損
    ex.trigger("STOP_MARKET")              # 止損是用 0.625 掛的，交易所只平到剩下的 0.469
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    assert not tr.store.positions and not ex.algo and not ex.positions()
    assert any("TP1 觸及" in m for m in sink)
    q, rest = 0.156, 0.625 - 0.156
    gross = q * 4 - rest * 4
    fees = 0.0005 * (100 * 0.625 + q * 104 + rest * 96)
    row = tr.store.ledger[-1]
    assert row["pnl"] == pytest.approx(gross - fees)
    assert row["pnl_source"] == "fills"


@pytest.mark.parametrize("tp_first", [True, False])
def test_oversized_exit_on_shared_position_is_taken_from_sibling(tmp_path, tp_first):
    """2H、4H 同幣同向合成一個倉位：2H 的止損用 TP 前的數量成交（或止損後 2H 剩下的止盈又成交），
    多平的部分其實是 4H 的數量，要從 4H 扣掉、4H 的止損改小，帳本總數和交易所一致。"""
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(interval="2H"))
    tr.try_open(make_signal(interval="4H", t=T0 + pd.Timedelta(hours=4)))
    p2h, p4h = sorted(tr.store.positions.values(), key=lambda p: p["interval"])
    tp1 = p2h["tp_ids"][0]
    if tp_first:
        ex.trigger("", oid=tp1)
        ex.trigger("", oid=p2h["stop_id"])
    else:
        ex.trigger("", oid=p2h["stop_id"])
        ex.trigger("", oid=tp1)
    live = ex.positions()[("XUSDT", "LONG")]
    assert live == pytest.approx(0.625 - 0.156)
    tr.step_manage(T0 + pd.Timedelta(hours=5))
    assert list(tr.store.positions) == [p4h["id"]]
    assert p4h["remaining"] == pytest.approx(live)
    assert p4h["fills"] == [[pytest.approx(0.156), pytest.approx(96.0)]]
    assert ex.algo[p4h["stop_id"]]["qty"] == pytest.approx(live)      # 4H 止損數量跟著改小
    assert sum(o["type"] == "TAKE_PROFIT_MARKET" for o in ex.algo.values()) == 3  # 只剩 4H 的止盈
    assert any("多平了" in m for m in sink), sink
    row = tr.store.ledger[-1]
    assert row["interval"] == "2H" and row["pnl_source"] == "estimate"  # 2H 的訂單平了比自己多：不用成交明細


def test_close_with_unknown_result_is_looked_up_before_resending(tmp_path):
    """超時平倉的市價單結果不明：下一輪先查單，不能再送一次（會平到同幣同向的 4H）。"""
    from denny_quant.trader.binance import OrderUnknown
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(interval="2H"))
    tr.try_open(make_signal(interval="4H", t=T0 + pd.Timedelta(hours=4)))
    real = ex.market_order
    calls = []

    def flaky(*a, **k):
        calls.append(k.get("check_first", False))
        r = real(*a, **k)
        if len(calls) == 1:
            raise OrderUnknown("timeout")
        return r

    ex.market_order = flaky
    pos2h = next(p for p in tr.store.positions.values() if p["interval"] == "2H")
    with pytest.raises(OrderUnknown):
        tr.broker._close_rest(pos2h, "t")
    tr.broker._close_rest(pos2h, "t")
    assert calls == [False, True]
    assert pos2h["remaining"] == 0.0                                   # 2H 的市價平倉重送時只查單、不重下
    assert ex.positions()[("XUSDT", "LONG")] == pytest.approx(0.625)   # 4H 的數量沒被動到


# ---------- 帳本用實際成交 ----------
def test_ledger_uses_actual_fills_and_commission(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    ex.fee = 0.0002
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.trigger("", oid=pos["stop_id"], fill=95.5)   # 止損滑價
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    row = tr.store.ledger[-1]
    real = 0.625 * (95.5 - 100) - 0.0002 * (0.625 * 100 + 0.625 * 95.5)
    est = 0.625 * (95.5 - 100) - 0.0005 * (0.625 * 100 + 0.625 * 95.5)
    assert row["pnl_source"] == "fills" and row["pnl"] == pytest.approx(real)
    assert row["pnl_est"] == pytest.approx(est)
    assert row["r"] == pytest.approx(real / 2.5)


def test_ledger_falls_back_to_estimate(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(interval="2H"))
    tr.try_open(make_signal(interval="4H", t=T0 + pd.Timedelta(hours=4)))
    p2h, p4h = sorted(tr.store.positions.values(), key=lambda p: p["interval"])
    del p4h["entry_order"]                           # 舊狀態檔的單：沒有進場單 id

    def broken(symbol, order_id):
        raise RuntimeError("HTTP 500")

    ex.order_trades = broken
    ex.trigger("", oid=p2h["stop_id"])
    ex.trigger("", oid=p4h["stop_id"])
    tr.step_manage(T0 + pd.Timedelta(hours=5))
    assert not tr.store.positions
    assert [r["pnl_source"] for r in tr.store.ledger] == ["estimate", "estimate"]
    assert all("pnl_est" not in r for r in tr.store.ledger)
    assert tr.store.ledger[0]["pnl"] == pytest.approx(-0.625 * 4 - 0.0005 * 0.625 * 196)


# ---------- 槓桿 ----------
def test_leverage_refused_with_open_position_keeps_entry_and_warns(tmp_path):
    from denny_quant.trader.binance import BinanceError
    ex = FakeExchange()
    calls = []

    def set_lev(s, lev):
        calls.append(lev)
        if ex.positions() and lev < 5:
            raise BinanceError(400, -4161, "Leverage reduction is not supported in Isolated Margin Mode with open positions")

    ex.set_leverage = set_lev
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(risk=4.0))
    tr.try_open(make_signal(risk=16.0, interval="4H"))
    assert calls == [5, 3] and len(tr.store.positions) == 2, sink
    assert not any("開倉失敗" in m for m in sink)
    assert any("沿用 5 倍" in m for m in sink), sink
    assert tr.store.leverage == {"XUSDT": 5}


def test_leverage_never_raised_above_what_open_positions_allow(tmp_path):
    ex = FakeExchange()
    calls = []
    ex.set_leverage = lambda s, lev: calls.append(lev)
    tr, _ = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(risk=16.0, interval="4H"))   # 3 倍
    tr.try_open(make_signal(risk=4.0, interval="2H"))    # 自己可以 5 倍，但 4H 還開著：維持 3 倍
    assert calls == [3] and len(tr.store.positions) == 2
    tr.store.positions.clear()
    tr.try_open(make_signal(risk=4.0, interval="2H", t=T0 + pd.Timedelta(hours=2)))  # 沒有其他倉位：回到 5 倍
    assert calls == [3, 5]


# ---------- 強平價保護：自動補逐倉保證金 ----------
def _open_with_liq(tmp_path, liq, cfg=None, side=LONG):
    ex = FakeExchange()
    ex.liq = {("XUSDT", side): liq}
    ex.margin_calls = []
    cfg = cfg or Config()
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, cfg), ex)
    tr.try_open(make_signal(side=side))
    return ex, tr, sink


def test_margin_topup_when_liq_inside_stop(tmp_path):
    ex, tr, sink = _open_with_liq(tmp_path, 97.0)   # 多單止損 96，目標強平價 95.04
    pos = next(iter(tr.store.positions.values()))
    assert len(ex.margin_calls) == 1
    sym, ps, amount = ex.margin_calls[0]
    assert (sym, ps) == ("XUSDT", "LONG")
    assert amount == pytest.approx(math.ceil((97.0 - 96.0 * 0.99) * pos["qty_f"] * 1.1 * 100 - 1e-9) / 100)
    assert any("比止損" in m and "已補逐倉保證金" in m and "新強平價約" in m for m in sink), sink


def test_margin_topup_short_side(tmp_path):
    ex, tr, sink = _open_with_liq(tmp_path, 103.0, side=SHORT)   # 空單止損 104，目標 105.04
    assert len(ex.margin_calls) == 1 and ex.margin_calls[0][:2] == ("XUSDT", "SHORT")
    assert any("已補逐倉保證金" in m for m in sink)


def test_no_margin_topup_when_liq_beyond_target(tmp_path):
    ex, tr, sink = _open_with_liq(tmp_path, 95.0)
    assert ex.margin_calls == []
    ex2, tr2, _ = _open_with_liq(tmp_path / "b", 0.0)   # 查不到強平價：跳過
    assert ex2.margin_calls == []


def test_margin_topup_respects_cap(tmp_path):
    ex, tr, sink = _open_with_liq(tmp_path, 97.0, Config(margin_topup_cap=0.05))
    assert [c[2] for c in ex.margin_calls] == [0.05]
    assert any("上限" in m and "仍比止損近" in m for m in sink), sink


def test_hourly_audit_tops_up_existing_position(tmp_path):
    ex, tr, sink = _open_with_liq(tmp_path, 95.0)
    assert ex.margin_calls == []
    ex.liq[("XUSDT", "LONG")] = 96.5      # 例如部署前就有的倉位，或價格變動後
    tr.step_audit(T0 + pd.Timedelta(hours=2))
    assert len(ex.margin_calls) == 1 and any("已補逐倉保證金" in m for m in sink)


def test_margin_topup_uses_widest_stop_of_symbol_side(tmp_path):
    ex = FakeExchange()
    ex.liq = {("XUSDT", "LONG"): 93.0}
    ex.margin_calls = []
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(risk=4.0))
    tr.try_open(make_signal(risk=8.0, interval="4H"))   # 最遠止損 92 → 目標 91.08；93 已在止損上方
    assert ex.margin_calls and ex.liq[("XUSDT", "LONG")] < 91.08 + 0.5


def test_margin_topup_off_and_paper_noop(tmp_path):
    ex, tr, sink = _open_with_liq(tmp_path, 97.0, Config(margin_topup=False))
    assert ex.margin_calls == []
    tr.step_audit(T0 + pd.Timedelta(hours=2))
    assert ex.margin_calls == []
    from denny_quant.trader.bot import PaperBroker
    PaperBroker(ex, Config()).ensure_liq_buffer(tr.store, sink.append, "XUSDT", "LONG")
    assert ex.margin_calls == []


def test_margin_topup_error_notifies_once(tmp_path):
    from denny_quant.trader.binance import BinanceError
    ex = FakeExchange()
    ex.liq = {("XUSDT", "LONG"): 97.0}

    def boom(*a):
        raise BinanceError(400, -4046, "no")

    ex.add_position_margin = boom
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    assert len(tr.store.positions) == 1 and sum("補逐倉保證金失敗" in m for m in sink) == 1
    tr.step_audit(T0 + pd.Timedelta(hours=2))
    assert sum("補逐倉保證金失敗" in m for m in sink) == 1


# ---------- 追蹤止損和回測一致 ----------
def test_trailing_starts_on_tp3_like_tracker(tmp_path):
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    now = T0 + pd.Timedelta(minutes=30)
    for _ in range(3):
        ex.trigger("TAKE_PROFIT_MARKET", 0)
        tr.step_manage(now)
    stop = ex.algo[pos["stop_id"]]
    assert stop["trigger"] == pytest.approx(120 - 8)          # TP3 那根就從 TP3 往回 trail，不等收盤
    assert stop["qty"] == pytest.approx(0.625 - 3 * 0.156)
    assert any("追蹤止損移到 112" in m for m in sink)


def test_trailing_on_tp3_never_moves_stop_backwards(tmp_path):
    import dataclasses
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    sig = make_signal()
    tr.try_open(dataclasses.replace(sig, exit={**sig.exit, "trail": 20.0}))   # 120 − 20 = 100，比 TP1 104 差
    pos = next(iter(tr.store.positions.values()))
    now = T0 + pd.Timedelta(minutes=30)
    for _ in range(3):
        ex.trigger("TAKE_PROFIT_MARKET", 0)
        tr.step_manage(now)
    stop = ex.algo[pos["stop_id"]]
    assert stop["trigger"] == pytest.approx(104.0)
    assert stop["qty"] == pytest.approx(0.625 - 3 * 0.156)
    assert not any("追蹤止損移到" in m for m in sink)


def test_stop_move_that_failed_after_tp_is_retried_next_poll(tmp_path):
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    broker = LiveBroker(ex, ex, Config())
    tr, sink = make_trader(tmp_path, broker, ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    stop_of = lambda: next(o["trigger"] for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    now = T0 + pd.Timedelta(minutes=30)
    old_stop = stop_of()

    ex.trigger("TAKE_PROFIT_MARKET", 0)
    real = ex.conditional_order
    ex.conditional_order = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("斷線"))
    tr.step_manage(now)   # TP1 記到了，但移止損時斷線
    assert tr.store.positions[pid]["tps_hit"] == 1 and stop_of() == old_stop
    ex.conditional_order = real
    tr.step_manage(now)   # 下一輪補移到保本，數量也改成剩下的
    assert stop_of() == pytest.approx(100 * 1.001)
    stops = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]
    assert len(stops) == 1 and stops[0]["qty"] == pytest.approx(tr.store.positions[pid]["remaining"])


# ---------- 可靠性：警報、心跳、推播佇列、掃描補抓、狀態檔保護 ----------
import importlib.util
import json
import time
from pathlib import Path

from denny_quant.trader import bot as botmod
from denny_quant.trader.binance import BinanceError
from denny_quant.trader.bot import StateCorrupt, Store

NOW = T0 + pd.Timedelta(minutes=30)
CLK = 1_800_000_000.0   # 假時鐘的起點（Unix 秒）


def _clocked(tmp_path):
    """有一張持倉的測試網 trader，時鐘可以手動撥。"""
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    ex.banned_until = 0.0
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    sink.clear()
    clock = [CLK]
    tr._clock = lambda: clock[0]
    return tr, ex, sink, clock


def _break_exchange(ex, exc):
    def boom(*a, **k):
        raise exc
    ex.open_conditionals = boom


def test_ban_alert_once_after_grace_then_recovered(tmp_path):
    tr, ex, sink, clock = _clocked(tmp_path)
    ex.banned_until = CLK + 3600
    _break_exchange(ex, BinanceError(418, -1003, "被幣安暫時封鎖"))
    for dt in (0, 300, 599):
        clock[0] = CLK + dt
        tr.run_once(NOW)
    assert not any("警報" in m for m in sink)
    for dt in (601, 660, 900):  # 超過 10 分鐘只推一次
        clock[0] = CLK + dt
        tr.run_once(NOW)
    alerts = [m for m in sink if "警報" in m]
    assert len(alerts) == 1 and "418" in alerts[0] and "UTC 解封" in alerts[0]
    hb = json.loads((tmp_path / "testnet.heartbeat.json").read_text())
    assert "418" in hb["problem"] and hb["last_manage_ok"] is None and hb["last_loop"] == int((CLK + 900) * 1000)
    # 恢復：推一次「已恢復」和中斷多久，心跳的問題清掉
    del ex.open_conditionals
    ex.banned_until = 0.0
    clock[0] = CLK + 1260
    tr.run_once(NOW)
    clock[0] = CLK + 1320
    tr.run_once(NOW)
    rec = [m for m in sink if "已恢復" in m]
    assert len(rec) == 1 and "21 分鐘" in rec[0]
    hb = json.loads((tmp_path / "testnet.heartbeat.json").read_text())
    assert hb["problem"] is None and hb["last_manage_ok"] == int((CLK + 1320) * 1000)


def test_short_outage_is_silent(tmp_path):
    tr, ex, sink, clock = _clocked(tmp_path)
    _break_exchange(ex, RuntimeError("斷線"))
    tr.step_manage(NOW)
    del ex.open_conditionals
    clock[0] = CLK + 120
    tr.step_manage(NOW)
    assert not any("警報" in m or "已恢復" in m for m in sink)


def test_repeated_manage_failure_alerts_with_reason(tmp_path):
    tr, ex, sink, clock = _clocked(tmp_path)
    _break_exchange(ex, RuntimeError("斷線了"))
    for dt in (0, 400, 700, 800):
        clock[0] = CLK + dt
        tr.step_manage(NOW)
    alerts = [m for m in sink if "警報" in m]
    assert len(alerts) == 1 and "斷線了" in alerts[0]


def test_scan_failure_does_not_skip_manage_and_alerts(tmp_path):
    tr, ex, sink, clock = _clocked(tmp_path)

    def bad(now):
        raise RuntimeError("掃描炸了")
    tr.step_entries = bad
    for dt in (0, 700):
        clock[0] = CLK + dt
        tr.run_once(NOW)
    assert tr.last_manage_ok == CLK + 700   # 掃描失敗，持倉管理照跑
    alerts = [m for m in sink if "警報" in m]
    assert len(alerts) == 1 and "掃描炸了" in alerts[0]
    tr.step_entries = lambda now: None
    clock[0] = CLK + 760
    tr.run_once(NOW)
    assert sum("已恢復" in m for m in sink) == 1


def test_heartbeat_file_written_each_loop(tmp_path):
    tr, ex, sink, clock = _clocked(tmp_path)
    tr.run_once(NOW)
    hb = json.loads((tmp_path / "testnet.heartbeat.json").read_text())
    assert hb == {"last_loop": int(CLK * 1000), "last_manage_ok": int(CLK * 1000), "problem": None,
                  "stream": "off", "stream_last_event": None}
    assert not list(tmp_path.glob("*.tmp"))


def test_feed_includes_heartbeat_or_null(tmp_path):
    spec = importlib.util.spec_from_file_location("trader_feed", Path(__file__).parent.parent / "deploy" / "trader_feed.py")
    feed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feed)
    (tmp_path / "testnet.json").write_text(json.dumps({"positions": {}, "ledger": [], "processed": {}}))
    (tmp_path / "paper.json").write_text(json.dumps({"positions": {}, "ledger": [], "processed": {}}))
    (tmp_path / "testnet.heartbeat.json").write_text(json.dumps(
        {"last_loop": 5, "last_manage_ok": 4, "problem": "x", "extra": 1}))
    books = feed.build(tmp_path)["books"]
    assert books["testnet"]["heartbeat"] == {"last_loop": 5, "last_manage_ok": 4, "problem": "x"}
    assert books["paper"]["heartbeat"] is None
    (tmp_path / "paper.heartbeat.json").write_text("{壞")
    assert feed.build(tmp_path)["books"]["paper"]["heartbeat"] is None


# ---------- Notifier 佇列 ----------
def _fake_send(monkeypatch, delay=0.0, fail_first=False):
    import signal_telegram
    got, state = [], {"n": 0}

    def send(messages, token, chat_id):
        state["n"] += 1
        time.sleep(delay)
        if fail_first and state["n"] == 1:
            raise RuntimeError("Telegram 掛了")
        got.extend(messages)
        return len(messages), 0
    monkeypatch.setattr(signal_telegram, "send", send)
    return got


def test_notifier_queues_in_order_without_blocking(monkeypatch):
    got = _fake_send(monkeypatch, delay=0.2)
    n = Notifier("p", "tok", "chat")
    t0 = time.monotonic()
    for i in range(3):
        n(f"m{i}")
    assert time.monotonic() - t0 < 0.3   # 呼叫端不等 Telegram
    assert n.flush(5) and got == ["［p］m0", "［p］m1", "［p］m2"]


def test_notifier_survives_failing_send(monkeypatch):
    got = _fake_send(monkeypatch, fail_first=True)
    n = Notifier("p", "tok", "chat")
    n("a")
    n("b")
    assert n.flush(5) and got == ["［p］b"]
    assert n._thread.is_alive()


def test_notifier_flush_is_bounded(monkeypatch):
    _fake_send(monkeypatch, delay=1.0)
    n = Notifier("p", "tok", "chat")
    n("a")
    t0 = time.monotonic()
    assert n.flush(0.2) is False and time.monotonic() - t0 < 0.8
    n.flush(5)


def test_alerts_only_notifier_sends_only_alerts(monkeypatch):
    """測試網：一般通知不送 Telegram，Outage 警報和恢復照送；實盤（預設）一般通知照送。"""
    from denny_quant.trader.bot import Outage
    got = _fake_send(monkeypatch)
    n = Notifier("測試網", "tok", "chat", alerts_only=True)
    n("BTC/USDT 4H 做多訊號")
    n("止盈 TP1 成交")
    o = Outage("主迴圈無法正常執行", n, grace=0)
    o.fail("boom", 100.0)
    o.ok(200.0)
    assert n.flush(5)
    assert len(got) == 2 and "警報" in got[0] and "已恢復" in got[1]
    live = Notifier("實盤", "tok", "chat")
    live("BTC/USDT 4H 做多訊號")
    assert live.flush(5) and got[-1] == "［實盤］BTC/USDT 4H 做多訊號"


def test_notifier_sink_stays_synchronous():
    sink = []
    Notifier("p", "tok", "chat", sink=sink)("x")
    assert sink == ["［p］x"]


def test_run_once_mode_flushes_notifier(tmp_path, monkeypatch):
    got = _fake_send(monkeypatch, delay=0.1)
    ex = FakeExchange()
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"])
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("t", "tok", "chat"), {"XUSDT": F})
    tr.run(once=True)
    assert got and "啟動" in got[0]   # run 回來前已經送完


# ---------- 掃描補抓 ----------
def _scan_trader(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(botmod, "RETRY_PAUSE", 0)
    calls = {}

    class Data:
        def klines(self, symbol, interval, limit=500):
            calls[symbol] = calls.get(symbol, 0) + 1
            if bad(symbol, calls[symbol]):
                raise RuntimeError("timeout")
            return candles([(101, 99, 100)] * 3)   # 不到 250 根：沒訊號
    ex = FakeExchange()
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.data = Data()
    tr.symbols = {f"S{i}USDT": f"S{i}" for i in range(7)}
    return tr, sink, calls


def test_scan_retries_failed_symbols_once(tmp_path, monkeypatch):
    tr, sink, calls = _scan_trader(tmp_path, monkeypatch, lambda s, n: s == "S3USDT" and n == 1)
    tr.find_signals("2H", T0)
    assert calls["S3USDT"] == 2 and calls["S0USDT"] == 1 and not sink


def test_scan_notifies_once_with_count_and_five_names(tmp_path, monkeypatch):
    tr, sink, calls = _scan_trader(tmp_path, monkeypatch, lambda s, n: s != "S0USDT")
    tr.store.processed = {"2H": int((T0 - pd.Timedelta(hours=2)).timestamp() * 1000), "4H": int(T0.timestamp() * 1000)}
    tr.step_entries(T0 + pd.Timedelta(minutes=1))
    assert all(c == 2 for s, c in calls.items() if s != "S0USDT")   # 只補抓一次
    assert len(sink) == 1 and "6 個幣" in sink[0] and sink[0].count("/USDT") == 5
    assert tr.store.processed["2H"] == int(T0.timestamp() * 1000)   # 照樣記成已處理


# ---------- 狀態檔保護 ----------
def _saved_store(path, day, monkeypatch, mark="a"):
    monkeypatch.setattr(botmod, "_utc_day", lambda: day)
    st = Store(path)
    st.processed["2H"] = ord(mark)
    st.save()
    return st


def test_store_daily_backup_keeps_seven(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    st = _saved_store(path, "20261101", monkeypatch)
    st.processed["4H"] = 1
    st.save()   # 同一天第二次存檔：不再備份
    assert [p.name for p in st.backups()] == ["t.json.bak-20261101"]
    assert json.loads((tmp_path / "t.json.bak-20261101").read_text())["processed"] == {"2H": 97}
    for d in range(2, 10):
        monkeypatch.setattr(botmod, "_utc_day", lambda d=d: f"2026110{d}")
        st.processed["2H"] = d
        st.save()
    names = [p.name for p in st.backups()]
    assert len(names) == 7 and names[0] == "t.json.bak-20261109" and names[-1] == "t.json.bak-20261103"


def test_store_corrupt_uses_newest_backup_and_keeps_bad_file(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    _saved_store(path, "20261101", monkeypatch)
    (tmp_path / "t.json.bak-20261102").write_text(json.dumps({"positions": {"p": {"symbol": "X"}}}))
    (tmp_path / "t.json.bak-20261103").write_text("{壞")   # 最新的備份也壞：往前找
    path.write_text('{"positions": {"p"')
    st = Store(path)
    assert "p" in st.positions and len(st.notices) == 1 and "t.json.bak-20261102" in st.notices[0]
    kept = list(tmp_path.glob("t.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text() == '{"positions": {"p"'
    assert not path.exists()
    st.save()   # 還原後第一次存檔一定寫回正式檔
    assert json.loads(path.read_text())["positions"] == {"p": {"symbol": "X"}}


def test_store_corrupt_without_backup_refuses_empty_state(tmp_path):
    path = tmp_path / "t.json"
    path.write_text("")
    with pytest.raises(StateCorrupt):
        Store(path)
    assert path.read_text() == ""   # 原檔不動，下次重開還是會擋住
    path.write_text("[1, 2]")       # 不是物件也算壞
    with pytest.raises(StateCorrupt):
        Store(path)


def test_trader_notifies_and_exits_on_unrecoverable_state_once(tmp_path):
    (tmp_path / "testnet.json").write_text("{壞")
    ex = FakeExchange()
    sink = []
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"])
    with pytest.raises(SystemExit):
        Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("t", sink=sink), {"XUSDT": F})
    assert len(sink) == 1 and "不能用空狀態" in sink[0]
    with pytest.raises(SystemExit):   # systemd 重開：同一個壞檔不再重複推播
        Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("t", sink=sink), {"XUSDT": F})
    assert len(sink) == 1


def test_trader_run_tells_user_about_backup_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(botmod, "_utc_day", lambda: "20261101")
    (tmp_path / "testnet.json.bak-20261101").write_text(json.dumps({"positions": {}, "processed": {"2H": 1}}))
    (tmp_path / "testnet.json").write_text("{壞")
    ex = FakeExchange()
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.run(once=True)
    assert any("改用備份" in m for m in sink)
    assert json.loads((tmp_path / "testnet.json").read_text())["processed"]["2H"] == 1


def test_store_fsyncs_tmp_before_rename(tmp_path, monkeypatch):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"processed": {"2H": 1}}))
    st = Store(path)
    seen = []
    real = botmod.os.fsync
    monkeypatch.setattr(botmod.os, "fsync", lambda fd: (seen.append((path.read_text(), (tmp_path / "t.tmp").exists())), real(fd)))
    st.processed["2H"] = 2
    st.save()
    assert json.loads(seen[0][0])["processed"]["2H"] == 1 and seen[0][1]   # 改名前：舊檔還在、暫存檔已存在
    assert json.loads(path.read_text())["processed"]["2H"] == 2


def test_store_skips_rewrite_when_unchanged_but_writes_every_change(tmp_path, monkeypatch):
    writes = []
    real = botmod._write_atomic
    monkeypatch.setattr(botmod, "_write_atomic", lambda p, t: (writes.append(p.name), real(p, t)))
    st = Store(tmp_path / "t.json")
    st.save()
    st.save()
    assert writes.count("t.json") == 1
    st.positions["a"] = {"x": 1}
    st.save()
    st.positions["a"]["x"] = 2   # 巢狀內容改了也要寫
    st.save()
    assert writes.count("t.json") == 3
    assert json.loads((tmp_path / "t.json").read_text())["positions"]["a"]["x"] == 2


def test_step_manage_does_not_rewrite_unchanged_state(tmp_path, monkeypatch):
    tr, ex, sink, clock = _clocked(tmp_path)
    tr.step_manage(NOW)
    writes = []
    real = botmod._write_atomic
    monkeypatch.setattr(botmod, "_write_atomic", lambda p, t: (writes.append(p.name), real(p, t)))
    tr.step_manage(NOW)
    tr.step_manage(NOW)
    assert "testnet.json" not in writes


def test_binance_client_418_waits_past_retry_after_and_prints_diagnosis(monkeypatch, capsys):
    bmod, client, Sess, _ = _client_with(418, "100", monkeypatch)
    t0 = bmod.time.time()
    with pytest.raises(bmod.BinanceError):
        client.positions()
    # Retry-After 到了還要多等一段才送，免得剛好在解封前一刻送出又被封
    assert client.banned_until >= t0 + 100 + bmod.BAN_MARGIN - 1
    out = capsys.readouterr().out
    assert "診斷：GET /fapi/v2/positionRisk" in out and "最近 1 分鐘送了 1 個" in out
    assert "signature" not in out and "'s'" not in out  # 不印簽名和金鑰


def test_binance_ban_survives_restart_and_blocks_unsigned_requests(monkeypatch, tmp_path):
    bmod, client, Sess, _ = _client_with(418, "100", monkeypatch)
    client.ban_file = tmp_path / "testnet.ban"
    with pytest.raises(bmod.BinanceError):
        client.positions()
    calls = Sess.calls
    again = bmod.BinanceFutures(key="k", secret="s", session=Sess(), ban_file=tmp_path / "testnet.ban")
    assert again.banned_until == pytest.approx(client.banned_until)
    with pytest.raises(bmod.BinanceError):
        again.klines("BTCUSDT", "2H")   # 不簽名的請求在封鎖期間也不送
    assert Sess.calls == calls


def test_testnet_418_on_shared_gateway_only_pauses_that_path(monkeypatch, capsys):
    bmod, client, Sess, _ = _client_with(418, "29384", monkeypatch)
    resp_cls = type(Sess().request())
    resp_cls.text = '{"code":-1003,"msg":"Way too many requests; IP(15.158.242.104) banned until 1794862858699."}'
    # 沒開這個判斷（正式站）：照 Retry-After 停，所有請求都停
    with pytest.raises(bmod.BinanceError):
        client.positions()
    assert client.banned_until > bmod.time.time() + 29000
    # 測試網、幣安回報用量 0：被封的是共用節點。原樣重送幾次，還是不行就只停這個路徑 60 秒
    resp_cls.headers = {"Retry-After": "29384", "x-mbx-used-weight-1m": "0"}
    client.banned_until, client.shared_ban_pause = 0.0, 60.0
    Sess.calls = 0
    with pytest.raises(bmod.BinanceError):
        client.positions()
    assert Sess.calls == 1 + bmod.SHARED_BAN_RETRIES
    assert client.banned_until == 0.0  # 其他路徑照送
    assert list(client._path_pause) == ["/fapi/v2/positionRisk"]
    assert bmod.time.time() + 50 < client._path_pause["/fapi/v2/positionRisk"] < bmod.time.time() + 70
    assert "共用節點 15.158.242.104" in capsys.readouterr().out
    Sess.calls = 0
    with pytest.raises(bmod.BinanceError):
        client.positions()  # 暫停期間這個路徑不送
    assert Sess.calls == 0
    # 用量真的很高：是我們自己的問題，照 Retry-After 停，但測試網最多停 TESTNET_BAN_CAP 秒
    resp_cls.headers = {"Retry-After": "29384", "x-mbx-used-weight-1m": "2300"}
    client._path_pause.clear()
    client._recent.extend([(bmod.time.time(), "GET", "/x")] * 200)  # 我們自己一分鐘送了 200 個
    with pytest.raises(bmod.BinanceError):
        client.positions()
    assert bmod.time.time() + bmod.TESTNET_BAN_CAP < client.banned_until < bmod.time.time() + bmod.TESTNET_BAN_CAP + bmod.BAN_MARGIN + 5


def test_testnet_shared_gateway_418_retry_gets_through(monkeypatch, capsys):
    """共用節點的封鎖時好時壞：被擋兩次、第三次成功，呼叫的人拿到正常結果，紀錄不吵。"""
    bmod, client, Sess, _ = _client_with(418, "29384", monkeypatch)
    resp_cls = type(Sess().request())
    resp_cls.headers = {"Retry-After": "29384", "x-mbx-used-weight-1m": "0"}
    resp_cls.text = '{"code":-1003,"msg":"Way too many requests; IP(15.158.242.104) banned until 1794862858699."}'
    client.shared_ban_pause = 60.0
    Sess.calls = 0

    class Ok:
        status_code, headers, text = 200, {}, "[]"

        def json(self):
            return []

    def request(self, *a, **k):
        Sess.calls += 1
        return resp_cls() if Sess.calls <= 2 else Ok()

    monkeypatch.setattr(Sess, "request", request)
    client.positions()  # 不丟錯誤
    assert Sess.calls == 3 and not client._path_pause and client.banned_until == 0.0
    assert capsys.readouterr().out == ""


# ---------- 流動性門檻、限價進場、限價止盈（2026-11-17） ----------
def make_maker(tmp_path, ex, **kw):
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], maker_entry=True, maker_tp=True, **kw)
    sink = []
    broker = LiveBroker(ex, ex, cfg)
    tr = Trader(cfg, ex, broker, Notifier("test", sink=sink), {"XUSDT": F})
    return tr, sink, broker


def test_daily_turnover_uses_last_30_days_of_closed_bars():
    from denny_quant.trader.bot import daily_turnover
    df = candles([(101, 99, 100)] * 400)          # 2H：30 天 = 360 根
    df["volume"] = 10.0
    assert daily_turnover(df, "2H") == pytest.approx(360 * 10 * 100 / 30)
    # 上架不滿 30 天：有幾根算幾根、照樣除以 30（和研究一樣）。以前回 None，成交額門檻就沒作用
    assert daily_turnover(df.iloc[:100], "2H") == pytest.approx(100 * 10 * 100 / 30)
    assert daily_turnover(df.iloc[:11], "2H") is None       # 連 1 天都不到


def test_illiquid_coin_is_skipped(tmp_path):
    ex = FakeExchange()
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], min_adv=5e7)
    sink = []
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=sink), {"XUSDT": F})
    sig = make_signal()
    sig.info["adv_usdt"] = 3.2e7
    tr.try_open(sig)
    assert not tr.store.positions and not ex.positions()
    assert "不做" in sink[-1] and "3,200 萬 U" in sink[-1] and "5,000 萬 U" in sink[-1]
    sig2 = make_signal(t=T0 + pd.Timedelta(hours=2))
    sig2.info["adv_usdt"] = 8e7
    tr.try_open(sig2)
    assert len(tr.store.positions) == 1


def test_limit_entry_waits_then_arms_stop_and_limit_tps(tmp_path):
    ex = FakeExchange(price=101.0, df=candles([(101, 99, 100)] * 3))
    tr, sink, _ = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    assert pos["pending"] and not ex.algo and not ex.positions()   # 還沒成交：沒有倉位、沒有止損
    lim = next(iter(ex.orders.values()))
    assert lim["price"] == 100.0 and lim["tif"] == "GTX" and lim["qty"] == pytest.approx(0.625)
    assert "已掛限價單" in sink[-1]
    now = T0 + pd.Timedelta(minutes=1)
    tr.step_manage(now)                                             # 還在等
    assert pos["pending"] and not ex.algo
    ex.fill_limit(lim["orderId"])
    tr.step_manage(now)
    assert "pending" not in pos and pos["entry"] == 100.0 and pos["remaining"] == pytest.approx(0.625)
    stop = next(o for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    assert stop["trigger"] == pytest.approx(96.0) and stop["qty"] == pytest.approx(0.625)
    tps = [o for o in ex.orders.values() if o["side"] == "SELL"]
    assert [o["price"] for o in tps] == pytest.approx([104.0, 112.0, 120.0]) and all(o["tif"] == "GTC" for o in tps)
    assert pos["tp_kind"] == "limit" and "進場 0.625 @ 100（全部掛單成交）" in sink[-1]


def test_limit_entry_timeout_cancels_and_buys_rest_at_market(tmp_path):
    ex = FakeExchange(price=102.0, df=candles([(101, 99, 100)] * 3))
    tr, sink, _ = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    lim = next(iter(ex.orders.values()))
    ex.fill_limit(lim["orderId"], 0.2)
    pos["pending"]["deadline"] = 0                                  # 時間到
    tr.step_manage(T0 + pd.Timedelta(minutes=11))
    assert lim["status"] == "CANCELED"
    assert ex.positions()[("XUSDT", "LONG")] == pytest.approx(0.625)
    assert pos["entry"] == pytest.approx((0.2 * 100 + 0.425 * 102) / 0.625)
    assert len(pos["entry_orders"]) == 2 and pos["maker_qty"] == pytest.approx(0.2)
    assert next(o for o in ex.algo.values() if o["type"] == "STOP_MARKET")["qty"] == pytest.approx(0.625)
    assert "其餘市價" in sink[-1]


def test_limit_entry_never_filled_and_rest_rejected_is_dropped(tmp_path):
    from denny_quant.trader.binance import BinanceError
    ex = FakeExchange(price=102.0)
    tr, sink, _ = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    pos["pending"]["deadline"] = 0

    def reject(*a, **k):
        raise BinanceError(400, -4164, "Order's notional must be no smaller than 5")

    ex.market_order = reject
    tr.step_manage(T0 + pd.Timedelta(minutes=11))
    assert not tr.store.positions and not tr.store.ledger and not ex.positions()
    assert "這張不做" in sink[-1]


def test_post_only_rejected_enters_at_market(tmp_path):
    ex = FakeExchange(price=99.5)
    ex.reject_post_only = True                                       # 價格已經比訊號價好
    tr, sink, _ = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    assert "pending" not in pos and pos["entry"] == 99.5 and ex.positions()[("XUSDT", "LONG")] == pytest.approx(0.625)
    assert "已開倉" in sink[-1]


def test_limit_tp_fill_moves_stop_and_partial_tp_is_booked_when_stopped(tmp_path):
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink, _ = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.fill_limit(next(iter(ex.orders)))
    now = T0 + pd.Timedelta(minutes=5)
    tr.step_manage(now)
    tp1, tp2, tp3 = pos["tp_ids"]
    ex.fill_limit(tp1)
    tr.step_manage(now)
    assert pos["tps_hit"] == 1 and any("TP1 觸及" in m for m in sink)
    be = next(o for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    assert be["trigger"] == pytest.approx(100 * 1.001) and be["qty"] == pytest.approx(0.625 - 0.156)
    ex.fill_limit(tp2, 0.05)                                         # TP2 只成交一部分，價格就回頭
    ex.trigger("STOP_MARKET")                                        # 止損用 0.469 掛，交易所只剩 0.419
    tr.step_manage(now)
    assert not tr.store.positions and not ex.positions()
    assert all(o["status"] != "NEW" for o in ex.orders.values())     # 剩下的止盈都撤掉了
    row = tr.store.ledger[-1]
    q, part, rest = 0.156, 0.05, 0.625 - 0.156 - 0.05
    gross = q * 4 + part * 12 + rest * (100.1 - 100)
    assert row["pnl_source"] == "fills"
    est = gross - 0.0005 * (100 * 0.625 + q * 104 + part * 112 + rest * 100.1)
    assert row["pnl_est"] == pytest.approx(est)


def test_restart_with_pending_limit_entry_does_not_place_stop(tmp_path):
    ex = FakeExchange()
    tr, sink, broker = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    broker.reconcile(tr.store, tr.notify)
    assert not ex.algo and next(iter(tr.store.positions.values()))["pending"]


def test_partial_limit_entry_does_not_wait_long_without_stop(tmp_path, monkeypatch):
    import denny_quant.trader.bot as bot
    clock = [1000.0]
    monkeypatch.setattr(bot.time, "time", lambda: clock[0])
    ex = FakeExchange(price=100.5, df=candles([(101, 99, 100)] * 3))
    tr, sink, _ = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.fill_limit(next(iter(ex.orders)), 0.3)
    tr.step_manage(T0 + pd.Timedelta(minutes=1))
    assert pos.get("pending")                         # 剛部分成交：先等一下
    clock[0] += 61                                    # 還沒到 10 分鐘，但部分成交已經超過 60 秒
    tr.step_manage(T0 + pd.Timedelta(minutes=2))
    assert "pending" not in pos and ex.positions()[("XUSDT", "LONG")] == pytest.approx(0.625)
    assert any(o["type"] == "STOP_MARKET" for o in ex.algo.values())


def test_testnet_418_without_weight_header_still_treated_as_shared(monkeypatch):
    """2026-11-18：418 沒帶 x-mbx-used-weight-1m，舊版就照 Retry-After 整段停好幾個小時。"""
    bmod, client, Sess, _ = _client_with(418, "25000", monkeypatch)
    resp_cls = type(Sess().request())
    resp_cls.text = '{"code":-1003,"msg":"Way too many requests; IP(15.158.242.104) banned until 1794900296244."}'
    client.shared_ban_pause = 60.0
    with pytest.raises(bmod.BinanceError):
        client.positions()
    assert client.banned_until == 0.0
    assert list(client._path_pause) == ["/fapi/v2/positionRisk"]


def test_testnet_418_with_high_weight_is_capped(monkeypatch):
    bmod, client, Sess, _ = _client_with(418, "25000", monkeypatch)
    resp_cls = type(Sess().request())
    resp_cls.headers = {"Retry-After": "25000", "x-mbx-used-weight-1m": "2300"}
    client.shared_ban_pause = 60.0
    client._recent.extend([(bmod.time.time(), "GET", "/x")] * 200)
    with pytest.raises(bmod.BinanceError):
        client.positions()
    assert client.banned_until < bmod.time.time() + bmod.TESTNET_BAN_CAP + bmod.BAN_MARGIN + 5


def test_testnet_418_judged_by_our_own_request_count_not_shared_weight(monkeypatch):
    """2026-11-18 11:42：幣安回報用量 575（共用節點上所有人加起來），我們一分鐘只送 1 個，仍要當成共用節點被封。"""
    bmod, client, Sess, _ = _client_with(418, "25456", monkeypatch)
    resp_cls = type(Sess().request())
    resp_cls.headers = {"Retry-After": "25456", "x-mbx-used-weight-1m": "575"}
    resp_cls.text = '{"code":-1003,"msg":"Way too many requests; IP(15.158.242.104) banned until 1795027619945."}'
    client.shared_ban_pause = 60.0
    with pytest.raises(bmod.BinanceError):
        client.positions()
    assert client.banned_until == 0.0 and list(client._path_pause) == ["/fapi/v2/positionRisk"]


# ---------- 暫停檔分模式、資金上限、--check ----------
def test_paused_by_pause_or_mode_specific_file(tmp_path):
    ex = FakeExchange()
    tr, _ = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)  # mode=testnet
    assert not tr.paused()
    (tmp_path / "pause-live").touch()
    assert not tr.paused()          # 別的模式的暫停檔不影響
    (tmp_path / "pause-testnet").touch()
    assert tr.paused()
    (tmp_path / "pause-testnet").unlink()
    (tmp_path / "pause").touch()
    assert tr.paused()              # pause 暫停所有模式
    tr.try_open(make_signal())
    assert not tr.store.positions


def test_live_equity_is_capped_only_when_set():
    class Ex:
        def balance_usdt(self):
            return 500.0
    assert LiveBroker(Ex(), Ex(), Config(max_equity=300.0)).equity(None) == 300.0
    assert LiveBroker(Ex(), Ex(), Config(max_equity=800.0)).equity(None) == 500.0
    assert LiveBroker(Ex(), Ex(), Config()).equity(None) == 500.0


def test_equity_cap_limits_position_size(tmp_path):
    ex = FakeExchange(price=101.0)
    sink = []
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], max_equity=100.0)
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=sink), {"XUSDT": F})
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    assert pos["base_usdt"] == pytest.approx(100.0 * cfg.risk)  # 用 100U 算風險，不是帳戶全部權益


class _CheckClient:
    """--check 用的假用戶端：只有讀取方法；任何寫入（下單、撤單、改設定）都會讓測試失敗。"""
    def __init__(self, restrictions=None, fail=None):
        self.restrictions, self.fail, self.calls = restrictions, fail, []

    def __getattr__(self, name):
        if name in ("market_order", "limit_order", "conditional_order", "cancel_order", "cancel_conditional",
                    "set_hedge_mode", "set_leverage", "set_isolated"):
            raise AssertionError(f"--check 不該呼叫 {name}")
        raise AttributeError(name)

    def sync_time(self): self.calls.append("time")
    def balance_usdt(self):
        if self.fail:
            raise self.fail
        return 500.0
    def hedge_mode(self): return False
    def positions(self): return {("BTCUSDT", "LONG"): 0.01}
    def open_orders(self): return [{}, {}]
    def open_conditionals(self): return [{}]
    def api_restrictions(self, base):
        if self.restrictions is None:
            raise RuntimeError("sapi 不通")
        return self.restrictions


def test_check_is_read_only_and_reports():
    import binance_trader as bt
    out = []
    rc = bt.preflight(_CheckClient({"enableWithdrawals": True, "enableFutures": True, "ipRestrict": False}),
                      "live", 0.0025, 300.0, out=out.append)
    text = "\n".join(out)
    assert rc == 0
    assert "500.00 U" in text and "300.00 U（資金上限 300 U）" in text and "0.75 U" in text
    assert "第一次下單時自動切換" in text and "BTCUSDT LONG" in text
    assert "一般訂單 2 張" in text and "條件單（algo）1 張" in text
    assert text.count("嚴重警告") == 2  # 能提幣、沒限制 IP


def test_check_survives_sapi_failure_and_skips_it_on_testnet():
    import binance_trader as bt
    out = []
    assert bt.preflight(_CheckClient(None), "live", 0.0025, None, out=out.append) == 0
    assert any("查不到 API 金鑰權限" in x for x in out) and any("未設" in x for x in out)
    out = []
    assert bt.preflight(_CheckClient(None), "testnet", 0.0025, None, out=out.append) == 0
    assert any("[略過]" in x for x in out)


def test_check_returns_1_with_ip_hint_on_invalid_key():
    import binance_trader as bt
    from denny_quant.trader.binance import BinanceError
    out = []
    rc = bt.preflight(_CheckClient(fail=BinanceError(401, -2015, "Invalid API-key, IP, or permissions")),
                      "live", 0.0025, None, out=out.append)
    assert rc == 1 and any("白名單" in x and "IPv6" in x for x in out)


def test_check_flag_paper_exits_0_and_missing_keys_exit_1(monkeypatch, capsys):
    import binance_trader as bt
    assert bt.main(["--mode", "paper", "--check"]) == 0
    monkeypatch.delenv("BINANCE_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_API_SECRET", raising=False)
    monkeypatch.setenv("TRADER_ALLOW_LIVE", "1")
    assert bt.main(["--mode", "live", "--check"]) == 1


# ---------- 日線吞沒 engulf_1d（2026-11-23 起）----------
import json  # noqa: E402

import denny_quant.trader.bot as botmod  # noqa: E402
from denny_quant.trader.bot import client_tag, pos_id, slot_key  # noqa: E402

E_T = pd.Timestamp("2026-11-20", tz="UTC")   # 吞沒 K 的收盤時間（= 訊號時間）
DAY_MS = 86_400_000


def engulf_signal(side=SHORT, px=100.0, risk=6.0, t=E_T, w2=False):
    """w2=False：2026-12-06 以前的舊規則（1R 全平，訊號裡沒有 ema_exit，狀態檔裡的舊單長這樣）；w2=True：新規則。"""
    d = 1 if side == LONG else -1
    ex = {"portions": [0.5], "ema_exit": 20} if w2 else {"portions": [1.0]}
    return Signal("XUSDT", "1D", side, t, px, px - d * risk, [px + d * risk], "engulf_1d",
                  {"atr": risk / 1.5, "adv_usdt": 1e6},
                  {**ex, "limit": True, "fill_bars": 3, "max_bars": 60, "bar_ms": DAY_MS})


def make_engulf(tmp_path, ex, monkeypatch, at=None, **kw):
    """at：假的現在時間（Unix 秒），預設是訊號收盤後 1 小時。回傳 (trader, sink, broker, clock)。"""
    clock = [E_T.timestamp() + 3600 if at is None else at]
    monkeypatch.setattr(botmod.time, "time", lambda: clock[0])
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], **kw)
    sink = []
    broker = LiveBroker(ex, ex, cfg)
    tr = Trader(cfg, ex, broker, Notifier("test", sink=sink), {"XUSDT": F})
    return tr, sink, broker, clock


def at(clock):
    return pd.Timestamp(clock[0], unit="s", tz="UTC")


def test_engulf_ids_and_tags_never_collide_with_vegas():
    v, g = make_signal(SHORT, interval="1D", t=E_T), engulf_signal()
    assert pos_id(v) == "XUSDT|1D|SHORT|1795132800"                 # 維加斯：舊格式不變
    assert pos_id(g) == pos_id(v) + "|engulf_1d"
    assert client_tag(v).startswith("v1D") and client_tag(g).startswith("g1D") and client_tag(v) != client_tag(g)
    assert len(client_tag(g)) + len("s12c") <= 36
    assert slot_key("vegas_trend", "2H") == "2H" and slot_key("engulf_1d", "1D") == "engulf_1d|1D"


def test_engulf_slot_is_scanned_at_daily_close_and_can_be_turned_off(tmp_path):
    ex = FakeExchange()
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"])
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=[]), {"XUSDT": F})
    assert tr.slots == [("vegas_trend", "2H"), ("vegas_trend", "4H"), ("engulf_1d", "1D")]
    day = pd.Timestamp("2026-11-21 00:00:20", tz="UTC")
    assert tr.due(day - pd.Timedelta(hours=1)) == []                      # 第一次只記時間
    assert tr.due(day) == ["2H", "4H", "engulf_1d|1D"]                    # 00:00 UTC：2H、4H、日線一起收盤
    tr.store.processed.update({k: int(day.floor(botmod.BAR[iv]).timestamp() * 1000)
                               for k, iv in (("2H", "2H"), ("4H", "4H"), ("engulf_1d|1D", "1D"))})
    assert tr.due(day + pd.Timedelta(hours=2)) == ["2H"]
    assert tr.due(day + pd.Timedelta(hours=4)) == ["2H", "4H"]            # 日線一天只掃一次
    assert tr.next_scan(day.timestamp() + 5) == day.floor("2h").timestamp() + 7200 + cfg.scan_delay
    off = Trader(Config(mode="testnet", state_dir=tmp_path / "off", coins=["X"], engulf=False), ex,
                 LiveBroker(ex, ex, cfg), Notifier("test", sink=[]), {"XUSDT": F})
    assert off.slots == [("vegas_trend", "2H"), ("vegas_trend", "4H")]


def test_find_signals_uses_the_slot_strategy(tmp_path, monkeypatch):
    ex = FakeExchange()
    tr, sink, _, _ = make_engulf(tmp_path, ex, monkeypatch)
    seen = {}

    class Spy:
        def scan(self, df, sym, interval, start=None):
            seen[interval] = len(df)
            return []

    tr.strategies = {"vegas_trend": Spy(), "engulf_1d": Spy()}
    df = candles([(101, 99, 100)] * 300, start=E_T - pd.Timedelta(days=300), freq="1D")
    tr.data = type("D", (), {"klines": lambda self, s, iv, n: df})()
    tr.symbols = {"XUSDT": "X"}
    tr.find_signals("1D", E_T, "engulf_1d")
    assert seen == {"1D": 300}


def test_engulf_min_adv_is_separate_from_vegas(tmp_path, monkeypatch):
    ex = FakeExchange(price=100.0)
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch, min_adv=5e7)    # 只管維加斯
    sig = engulf_signal()
    sig.info["adv_usdt"] = 1e6                                                  # 很小：維加斯會擋，日線吞沒不擋
    tr.try_open(sig)
    assert len(tr.store.positions) == 1
    tr2, sink2, _, _ = make_engulf(tmp_path / "b", FakeExchange(), monkeypatch, engulf_min_adv=5e7)
    tr2.try_open(engulf_signal())
    assert not tr2.store.positions and "不做" in sink2[-1] and "5,000 萬 U" in sink2[-1]


def test_engulf_rests_as_gtc_limit_until_filled_then_arms_one_stop_and_one_tp(tmp_path, monkeypatch):
    ex = FakeExchange(price=95.0, df=candles([(101, 99, 100)] * 3))
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch, maker_entry=True, maker_tp=True)
    tr.try_open(engulf_signal())
    pos = next(iter(tr.store.positions.values()))
    lim = next(iter(ex.orders.values()))
    assert pos["strategy"] == "engulf_1d" and pos["id"].endswith("|engulf_1d") and pos["tag"].startswith("g1D")
    assert lim["tif"] == "GTC" and lim["price"] == 100.0 and lim["side"] == "SELL" and lim["qty"] == pytest.approx(0.416)
    assert pos["pending"]["resting"] and pos["pending"]["deadline"] == E_T.timestamp() + 3 * 86400
    assert "日線吞沒" in sink[-1] and "3 天內沒成交就取消" in sink[-1]
    clock[0] += 2 * 86400                                              # 兩天後還在等，不追市價、沒有倉位和止損
    tr.step_manage(at(clock))
    assert pos["pending"] and not ex.algo and not ex.positions() and lim["status"] == "NEW"
    ex.fill_limit(lim["orderId"])
    tr.step_manage(at(clock))
    assert "pending" not in pos and pos["entry"] == pytest.approx(100.0) and pos["remaining"] == pytest.approx(0.416)
    stop = next(o for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    assert stop["trigger"] == pytest.approx(106.0) and stop["qty"] == pytest.approx(0.416)
    tps = [o for o in ex.orders.values() if o["side"] == "BUY"]
    assert [(o["price"], o["qty"]) for o in tps] == [(pytest.approx(94.0), pytest.approx(0.416))]   # 1R、全平
    assert len(pos["tp_ids"]) == 1
    assert pos["exit_at"] == (int(clock[0] * 1000) // DAY_MS + 61) * DAY_MS
    assert "日線吞沒" in sink[-1] and "進場 0.416 @ 100" in sink[-1]
    # TP 成交：全平，沒有保本移止損，記帳帶策略名
    ex.fill_limit(tps[0]["orderId"])
    tr.step_manage(at(clock))
    assert not tr.store.positions and not ex.positions() and not ex.algo
    row = tr.store.ledger[-1]
    assert row["strategy"] == "engulf_1d" and row["r"] > 0.9 and row["pnl_source"] == "fills"
    assert not any("保護止損" in m for m in sink)


def test_engulf_not_filled_within_three_days_is_cancelled_without_market_order(tmp_path, monkeypatch):
    ex = FakeExchange(price=95.0)
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch)
    tr.try_open(engulf_signal())
    lim = next(iter(ex.orders.values()))
    clock[0] = E_T.timestamp() + 3 * 86400 - 1
    tr.step_manage(at(clock))
    assert tr.store.positions and lim["status"] == "NEW"
    clock[0] += 2
    tr.step_manage(at(clock))
    assert lim["status"] == "CANCELED" and not tr.store.positions and not tr.store.ledger
    assert not ex.positions() and not ex.algo and "沒有成交" in sink[-1]


def test_engulf_partial_fill_keeps_filled_part_and_cancels_rest(tmp_path, monkeypatch):
    ex = FakeExchange(price=95.0)
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch)
    tr.try_open(engulf_signal())
    pos = next(iter(tr.store.positions.values()))
    lim = next(iter(ex.orders.values()))
    ex.fill_limit(lim["orderId"], 0.2)
    tr.step_manage(at(clock))
    assert pos.get("pending")                                          # 剛部分成交：先等一下剩下的
    clock[0] += 61                                                     # 超過 60 秒仍沒成交完：留下已成交的、取消剩下的
    tr.step_manage(at(clock))
    assert "pending" not in pos and lim["status"] == "CANCELED"
    assert ex.positions()[("XUSDT", "SHORT")] == pytest.approx(0.2)   # 沒有市價補單
    stop = next(o for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    assert stop["qty"] == pytest.approx(0.2) and pos["qty_f"] == pytest.approx(0.2)
    assert "其餘取消" in sink[-1]


def test_engulf_expiry_with_partial_fill_arms_filled_part(tmp_path, monkeypatch):
    ex = FakeExchange(price=95.0)
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch)
    tr.try_open(engulf_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.fill_limit(next(iter(ex.orders)), 0.1)
    clock[0] = E_T.timestamp() + 3 * 86400 + 1
    tr.step_manage(at(clock))
    assert "pending" not in pos and pos["qty_f"] == pytest.approx(0.1) and ex.positions()[("XUSDT", "SHORT")] == pytest.approx(0.1)


def test_engulf_and_vegas_share_a_side_with_their_own_quantities(tmp_path, monkeypatch):
    ex = FakeExchange(price=100.0)
    tr, sink, broker, clock = make_engulf(tmp_path, ex, monkeypatch)
    tr.try_open(make_signal(SHORT, interval="2H", t=E_T))              # 維加斯（市價進場）
    tr.try_open(engulf_signal())                                       # 日線吞沒（限價掛著）
    assert len(tr.store.positions) == 2
    g = next(p for p in tr.store.positions.values() if p["strategy"] == "engulf_1d")
    v = next(p for p in tr.store.positions.values() if p["strategy"] == "vegas_trend")
    assert "pending" in g and "pending" not in v
    ex.fill_limit(g["pending"]["order"])
    tr.step_manage(at(clock))
    assert ex.positions()[("XUSDT", "SHORT")] == pytest.approx(v["qty_f"] + g["qty_f"])
    gs = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET" and o["qty"] == pytest.approx(g["qty_f"])]
    vs = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET" and o["qty"] == pytest.approx(v["qty_f"])]
    assert len(gs) == 1 and len(vs) == 1
    sink.clear()
    broker.audit(tr.store, tr.notify)                                  # 合併倉位 = 兩張單的總和：不是多出來的
    assert not any("比這個程式記錄的多" in m for m in sink)
    # 日線吞沒的止盈只平自己的數量，維加斯那張不受影響
    ex.trigger("TAKE_PROFIT_MARKET", oid=g["tp_ids"][0])
    tr.step_manage(at(clock))
    assert g["id"] not in tr.store.positions and v["id"] in tr.store.positions
    assert ex.positions()[("XUSDT", "SHORT")] == pytest.approx(v["qty_f"])
    assert any(o["qty"] == pytest.approx(v["qty_f"]) for o in ex.algo.values() if o["type"] == "STOP_MARKET")
    assert tr.store.ledger[-1]["strategy"] == "engulf_1d"
    # 同一個幣已經有日線吞沒的單（或掛單）：新的日線吞沒訊號不做，維加斯不受影響
    tr.try_open(engulf_signal(t=E_T + pd.Timedelta(days=1)))
    tr.try_open(engulf_signal(t=E_T + pd.Timedelta(days=2)))
    tr.try_open(engulf_signal(t=E_T + pd.Timedelta(days=3)))
    assert sum(p["strategy"] == "engulf_1d" for p in tr.store.positions.values()) == 1
    assert "已有" in sink[-1]


def test_engulf_time_exit_closes_at_market_after_60_bars(tmp_path, monkeypatch):
    ex = FakeExchange(price=100.0)
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch)
    tr.try_open(engulf_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.fill_limit(pos["pending"]["order"])
    tr.step_manage(at(clock))
    assert pos["exit_at"] > clock[0] * 1000 and ex.algo
    clock[0] = pos["exit_at"] / 1000 - 5                                # 還沒到
    tr.step_manage(at(clock))
    assert tr.store.positions
    ex.px = 98.0
    clock[0] = pos["exit_at"] / 1000 + 5
    tr.step_manage(at(clock))
    assert not tr.store.positions and not ex.positions() and not ex.algo
    row = tr.store.ledger[-1]
    assert row["strategy"] == "engulf_1d" and row["r"] == pytest.approx(2 / 6, abs=0.05)
    assert "已市價平倉" in sink[-1] or any("已市價平倉" in m for m in sink)


def test_old_format_vegas_positions_still_load_and_are_managed(tmp_path):
    """2026-11-23 以前的狀態檔：單沒有 strategy 欄、processed 只有 2H / 4H。"""
    ex = FakeExchange(price=100.0)
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"])
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=[]), {"XUSDT": F})
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    assert pid == "XUSDT|2H|LONG|1792396800"
    old_state = json.loads((tmp_path / "testnet.json").read_text())
    old_state["positions"][pid].pop("strategy")                          # 舊版沒有這欄
    old_state["ledger"].append({"id": "old", "symbol": "XUSDT", "interval": "4H", "side": "LONG", "opened": 1,
                                "closed": 2, "pnl": 0.1, "r": 0.4, "pnl_source": "fills"})
    old_state["processed"] = {"2H": 1, "4H": 2}
    (tmp_path / "testnet.json").write_text(json.dumps(old_state))
    sink = []
    tr2 = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=sink), {"XUSDT": F})
    assert set(tr2.store.positions) == {pid}
    assert tr2.blocked(make_signal()) and not tr2.blocked(engulf_signal())    # 舊單算維加斯 2H
    now = T0 + pd.Timedelta(minutes=5)
    tr2.broker.reconcile(tr2.store, tr2.notify)
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    tr2.step_manage(now)
    assert tr2.store.positions[pid]["tps_hit"] == 1 and any("TP1 觸及" in m for m in sink)
    assert "日線吞沒" not in " ".join(sink)                                   # 舊單的訊息照舊用 2H
    ex.trigger("STOP_MARKET")
    tr2.step_manage(now)
    assert not tr2.store.positions and tr2.store.ledger[-1]["strategy"] == "vegas_trend"
    assert tr2.due(pd.Timestamp("2026-11-21 00:00:20", tz="UTC")) == ["2H", "4H"]   # 日線沒有舊紀錄：只記時間、不補開單
    assert tr2.store.processed["engulf_1d|1D"] == int(pd.Timestamp("2026-11-21", tz="UTC").timestamp() * 1000)


def test_paper_engulf_fills_in_window_then_matches_tracker_and_expires_otherwise(tmp_path):
    def run(rows, name):
        ex = FakeExchange(df=candles(rows, start=E_T, freq="1D"))
        cfg = Config(mode="paper", state_dir=tmp_path / name, coins=["X"])
        sink = []
        tr = Trader(cfg, ex, PaperBroker(ex, cfg), Notifier("paper", sink=sink), {"XUSDT": F})
        sig = engulf_signal()
        tr.try_open(sig)
        assert next(iter(tr.store.positions.values()))["pending"]["resting"]
        tr.step_manage(E_T + pd.Timedelta(days=len(rows)))
        return tr, sink, sig

    rows = [(98, 94, 96), (99, 95, 98), (101, 97, 100), (100, 92, 95)]     # 第 3 根碰到 100 成交、下一根到 94（1R）
    tr, sink, sig = run(rows, "fill")
    expect = track(sig, candles(rows, start=E_T, freq="1D"), 0.0005)
    assert expect.status == "CLOSED"
    row = tr.store.ledger[-1]
    assert row["strategy"] == "engulf_1d" and row["pnl"] == pytest.approx(expect.realized_r * 0.05 * 6)   # 紙上權益 100U：最小量 0.05
    assert any("掛單成交" in m for m in sink)
    miss = [(98, 94, 96), (99, 95, 98), (99, 95, 97), (101, 96, 100)]      # 第 4 根才碰到：超過 3 根，不成交
    tr, sink, _ = run(miss, "miss")
    assert not tr.store.positions and not tr.store.ledger and any("沒成交" in m for m in sink)


def test_feed_and_report_carry_strategy_with_vegas_default(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "deploy"))
    import trader_feed
    monkeypatch.setattr(trader_feed, "mark_prices", lambda: {})
    from research.trader_report import build, to_md
    st = {"positions": {"a": {"id": "a", "symbol": "XUSDT", "interval": "2H", "side": "LONG", "entry": 1.0, "stop": 0.9,
                              "tps": [1.1], "qty_f": 1.0, "opened": 1, "tps_hit": 0},
                        "b": {"id": "b", "symbol": "XUSDT", "interval": "1D", "side": "SHORT", "entry": 1.0, "stop": 1.1,
                              "tps": [0.9], "qty_f": 0.0, "opened": 1, "strategy": "engulf_1d", "pending": {"resting": True}}},
          "ledger": [{"id": "o", "symbol": "XUSDT", "interval": "4H", "side": "LONG", "opened": 1, "closed": 2,
                      "pnl": 0.1, "r": 0.4},
                     {"id": "n", "symbol": "XUSDT", "interval": "1D", "side": "SHORT", "opened": 1, "closed": 2,
                      "pnl": -0.2, "r": -1.0, "strategy": "engulf_1d"}], "processed": {}}
    (tmp_path / "paper.json").write_text(json.dumps(st))
    book = trader_feed.build(tmp_path)["books"]["paper"]
    assert [x["strategy"] for x in book["ledger"]] == ["vegas_trend", "engulf_1d"]
    assert {p["id"]: p["strategy"] for p in book["positions"]} == {"a": "vegas_trend", "b": "engulf_1d"}
    assert next(p for p in book["positions"] if p["id"] == "b")["pending"] is True
    rep = build({"generated": 1e9, "books": {"paper": {**book, "updated": 1e9}}}, "all", 1e9)
    by = rep["books"]["paper"]["by_strategy"]
    assert by["vegas_trend"]["all_time"]["trades"] == 1 and by["engulf_1d"]["all_time"]["mean_r"] == -1.0
    assert "engulf_1d" in to_md(rep)


def test_vegas_short_skipped_when_funding_negative(tmp_path):
    ex = FakeExchange()
    ex.funding = -0.0002
    ex.last_funding_rate = lambda symbol: ex.funding
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], skip_neg_funding_short=True)
    sink = []
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=sink), {"XUSDT": F})
    tr.try_open(make_signal(side=SHORT))
    assert not tr.store.positions
    assert "不做" in sink[-1] and "資金費率" in sink[-1] and "-0.0200%" in sink[-1]
    sk = tr.store.skipped      # 網站靠這個標「資金費率過濾・實盤不做」，要存進狀態檔
    assert len(sk) == 1 and next(iter(sk.values()))["kind"] == "funding"
    assert tr.store.pool == sorted(tr.symbols)
    assert Store(tmp_path / "testnet.json").skipped == sk
    tr.try_open(make_signal(side=LONG, t=T0 + pd.Timedelta(hours=2)))      # 多單不受影響
    assert len(tr.store.positions) == 1
    ex.funding = 0.0001
    tr.try_open(make_signal(side=SHORT, interval="4H", t=T0 + pd.Timedelta(hours=4)))   # 正費率照做
    assert len(tr.store.positions) == 2


def test_funding_lookup_failure_does_not_block_short(tmp_path):
    ex = FakeExchange()

    def boom(symbol):
        raise RuntimeError("down")
    ex.last_funding_rate = boom
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], skip_neg_funding_short=True)
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=[]), {"XUSDT": F})
    tr.try_open(make_signal(side=SHORT))
    assert len(tr.store.positions) == 1


def test_funding_filter_off_by_default(tmp_path):
    ex = FakeExchange()
    ex.last_funding_rate = lambda symbol: -0.01
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"])
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=[]), {"XUSDT": F})
    tr.try_open(make_signal(side=SHORT))
    assert len(tr.store.positions) == 1


def _breadth_trader(tmp_path, rates, coins=30):
    ex = FakeExchange()
    ex.last_funding_rate = lambda symbol: 0.0001
    ex.funding_rates = lambda: rates
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], skip_neg_funding_short=True, market_neg_funding_max=0.3)
    sink = []
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=sink), {"XUSDT": F})
    tr.symbols = {f"C{i}USDT": f"C{i}" for i in range(coins)} | {"XUSDT": "X"}
    return tr, sink


def test_market_wide_negative_funding_blocks_shorts(tmp_path):
    rates = {f"C{i}USDT": (-0.0001 if i < 12 else 0.0001) for i in range(30)}   # 12/30 = 40%
    tr, sink = _breadth_trader(tmp_path, rates)
    tr.try_open(make_signal(side=SHORT))
    assert not tr.store.positions and "全市場 40%" in sink[-1]
    tr.try_open(make_signal(side=LONG, t=T0 + pd.Timedelta(hours=2)))           # 多單照做
    assert len(tr.store.positions) == 1


def test_market_wide_below_threshold_or_too_few_coins(tmp_path):
    rates = {f"C{i}USDT": (-0.0001 if i < 6 else 0.0001) for i in range(30)}    # 20%
    tr, _ = _breadth_trader(tmp_path, rates)
    tr.try_open(make_signal(side=SHORT))
    assert len(tr.store.positions) == 1
    rates2 = {f"C{i}USDT": -0.0001 for i in range(10)}                          # 只有 10 個幣有費率：不判斷
    tr2, _ = _breadth_trader(tmp_path / "b", rates2)
    tr2.try_open(make_signal(side=SHORT))
    assert len(tr2.store.positions) == 1


def test_every_skip_reason_is_recorded_for_the_site(tmp_path):
    ex = FakeExchange()
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], min_adv=5e7)
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=[]), {"XUSDT": F})
    low = make_signal(side=LONG)
    low.info = {"adv_usdt": 1e6}
    tr.try_open(low)
    assert tr.store.skipped[pos_id(low)]["kind"] == "adv"
    tr.cfg.min_adv = 0
    ok = make_signal(side=LONG, t=T0 + pd.Timedelta(hours=2))
    tr.try_open(ok)
    assert len(tr.store.positions) == 1 and pos_id(ok) not in tr.store.skipped
    dup = make_signal(side=LONG, t=T0 + pd.Timedelta(hours=4))
    tr.try_open(dup)
    assert tr.store.skipped[pos_id(dup)]["kind"] == "dup"


# ---------- 查無此單（-2013）不能讓持倉卡住（2026-12-05 INJ 實盤） ----------
def _armed_maker(tmp_path):
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink, broker = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.fill_limit(next(iter(ex.orders)))
    tr.step_manage(T0 + pd.Timedelta(minutes=1))
    assert "pending" not in pos
    return ex, tr, sink, pos


def _not_found(*a, **k):
    from denny_quant.trader.binance import BinanceError
    raise BinanceError(400, -2013, "Order does not exist.")


def test_limit_tp_not_found_is_replaced_not_stuck(tmp_path, monkeypatch):
    ex, tr, sink, pos = _armed_maker(tmp_path)
    old = pos["tp_ids"][0]
    ex.orders[old]["status"] = "CANCELED"          # 被取消、沒成交、超過 3 天：幣安查不到
    real = ex.order_by_id
    monkeypatch.setattr(ex, "order_by_id", lambda s, oid: _not_found() if oid == old else real(s, oid))
    tr.step_manage(T0 + pd.Timedelta(minutes=2))
    assert tr.last_manage_ok                          # 沒有卡住
    new = pos["tp_ids"][0]
    assert new != old and ex.orders[new]["status"] == "NEW"
    assert ex.orders[new]["price"] == pytest.approx(104.0) and ex.orders[new]["qty"] == pytest.approx(pos["slices"][0])
    assert "TP1 止盈單不見了，已補掛" in sink[-1]
    ex.fill_limit(new)                                # 補掛的單照常成交、移止損
    tr.step_manage(T0 + pd.Timedelta(minutes=3))
    assert pos["tps_hit"] == 1 and "保護止損" in sink[-1]


def test_cancelled_tp_with_partial_fill_books_the_fill(tmp_path):
    ex, tr, sink, pos = _armed_maker(tmp_path)
    old = pos["tp_ids"][0]
    slice0, rem = pos["slices"][0], pos["remaining"]
    ex.fill_limit(old, 0.05)
    ex.orders[old]["status"] = "CANCELED"
    tr.step_manage(T0 + pd.Timedelta(minutes=2))
    assert pos["remaining"] == pytest.approx(rem - 0.05)
    assert pos["slices"][0] == pytest.approx(slice0 - 0.05)
    assert ex.orders[pos["tp_ids"][0]]["qty"] == pytest.approx(slice0 - 0.05)


def test_tp_replace_failure_does_not_block_and_retries_hourly(tmp_path, monkeypatch):
    from denny_quant.trader.binance import BinanceError
    ex, tr, sink, pos = _armed_maker(tmp_path)
    ex.orders[pos["tp_ids"][0]]["status"] = "CANCELED"
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
    monkeypatch.setattr(ex, "limit_order", boom)
    tr.step_manage(T0 + pd.Timedelta(minutes=2))
    tr.step_manage(T0 + pd.Timedelta(minutes=3))
    assert len(calls) == 1 and "補掛失敗" in sink[-1]
    assert "管理失敗" not in " ".join(sink)


def test_stop_not_found_is_replaced(tmp_path, monkeypatch):
    ex, tr, sink, pos = _armed_maker(tmp_path)
    old = pos["stop_id"]
    ex.algo.pop(old)                                  # 止損不在掛單清單，查也查不到
    monkeypatch.setattr(ex, "algo_order", _not_found)
    tr.step_manage(T0 + pd.Timedelta(minutes=2))
    assert pos["stop_id"] != old and pos["stop_id"] in ex.algo
    assert "止損單不見了（交易所狀態 查無此單），已補掛" in sink[-1]


# ---------- 補掛止盈時價格已越過止盈價 / 倉位已經不在（2026-12-06 測試網 CRV、XPL、FET） ----------
def test_gone_tp_beyond_price_closes_slice_at_market_and_counts_as_hit(tmp_path):
    ex = FakeExchange(price=101.0)
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)   # 條件單止盈（舊單）
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    tp1 = pos["tp_ids"][0]
    ex.cancel_conditional(tp1)                       # 止盈被取消（不見了）
    ex.px = pos["tps"][0] + 1                        # 價格已越過 TP1：條件單會被 -2021 拒絕
    rem = pos["remaining"]
    tr.step_manage(T0 + pd.Timedelta(minutes=1))
    assert pos["tps_hit"] == 1
    assert pos["remaining"] == pytest.approx(rem - pos["slices"][0])
    assert pos["fills"][-1][1] == pytest.approx(ex.px)
    assert any("TP1 觸及" in m for m in sink) and any("保護止損" in m for m in sink)
    assert "管理失敗" not in " ".join(sink) and "補掛失敗" not in " ".join(sink)


def test_gone_tp_on_flat_position_is_booked_and_closed(tmp_path):
    ex, tr, sink, pos = _armed_maker(tmp_path)
    ex.orders[pos["tp_ids"][0]]["status"] = "CANCELED"
    ex.pos[("XUSDT", pos["side"])] = 0.0             # 倉位在交易所上已經不在
    tr.step_manage(T0 + pd.Timedelta(minutes=2))
    assert not tr.store.positions and len(tr.store.ledger) == 1
    assert any("交易所上也已經沒有這個倉位" in m for m in sink)


def test_same_tp_replace_error_is_pushed_once(tmp_path, monkeypatch):
    from denny_quant.trader.binance import BinanceError
    ex, tr, sink, pos = _armed_maker(tmp_path)
    ex.orders[pos["tp_ids"][0]]["status"] = "CANCELED"

    def boom(*a, **k):
        raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
    monkeypatch.setattr(ex, "limit_order", boom)
    pos.setdefault("tp_retry", {})
    for k in range(3):
        pos["tp_retry"].clear()                       # 模擬過了一小時再試
        tr.step_manage(T0 + pd.Timedelta(minutes=2 + k))
    assert sum("補掛失敗" in m for m in sink) == 1


# ---------- 日線吞沒 W2 出場（2026-12-06 起）----------
def w2_klines(last_rows):
    """40 根 100 附近的日線（到訊號那天為止）+ 之後的 (high, low, close)；EMA20 約 100。"""
    return candles([(100.5, 99.5, 100)] * 40 + last_rows, start=E_T - pd.Timedelta(days=40), freq="1D")


def w2_open(tmp_path, monkeypatch, rows, **kw):
    ex = FakeExchange(price=100.0, df=w2_klines(rows))
    tr, sink, broker, clock = make_engulf(tmp_path, ex, monkeypatch, **kw)
    tr.try_open(engulf_signal(w2=True))
    pos = next(iter(tr.store.positions.values()))
    ex.fill_limit(pos["pending"]["order"])
    tr.step_manage(at(clock))
    return ex, tr, sink, clock, pos


def test_engulf_w2_tp1_closes_half_then_be_stop_and_no_second_tp(tmp_path, monkeypatch):
    ex, tr, sink, clock, pos = w2_open(tmp_path, monkeypatch, [(100.5, 93, 95)])
    assert pos["slices"] == [pytest.approx(0.208), pytest.approx(0.208)] and len(pos["tp_ids"]) == 1
    tps = [o for o in ex.algo.values() if o["type"] == "TAKE_PROFIT_MARKET"]
    assert len(tps) == 1 and tps[0]["qty"] == pytest.approx(0.208)                     # 1R 平一半
    ex.trigger("TAKE_PROFIT_MARKET", oid=pos["tp_ids"][0])
    tr.step_manage(at(clock))
    assert pos["tps_hit"] == 1 and pos["remaining"] == pytest.approx(0.208)
    live_stop = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET" and o.get("status", "NEW") == "NEW"]
    assert any(o["trigger"] == pytest.approx(pos["be"]) and o["qty"] == pytest.approx(0.208) for o in live_stop)
    assert len([o for o in ex.algo.values() if o["type"] == "TAKE_PROFIT_MARKET"]) == 0       # 剩下那半沒有止盈單（TP1 已成交）
    assert any("TP1 觸及" in m for m in sink) and any("保護止損設於" in m for m in sink)
    # 同一天（TP1 那天）還沒收盤、之後幾輪都不會再掛止盈單或平倉
    for _ in range(3):
        clock[0] += 3600
        tr.step_manage(at(clock))
    assert pos["id"] in tr.store.positions and pos["remaining"] == pytest.approx(0.208)


def test_engulf_w2_closes_rest_at_market_when_daily_close_crosses_back_over_ema20(tmp_path, monkeypatch):
    # 11-20 TP1 日收 95（EMA20 下方，空單不出）、11-21 收 96（不出）、11-22 收 101（漲回 EMA20 之上）→ 11-23 00:00 平倉
    ex, tr, sink, clock, pos = w2_open(tmp_path, monkeypatch, [(100.5, 93, 95), (97, 95, 96), (101.5, 96, 101), (101, 100, 100.5)])
    ex.trigger("TAKE_PROFIT_MARKET", oid=pos["tp_ids"][0])
    tr.step_manage(at(clock))
    assert pos["tps_hit"] == 1
    for days, still_open in ((1, True), (2, True)):
        clock[0] = E_T.timestamp() + days * 86400 + 5
        tr.step_manage(at(clock))
        assert tr.store.positions and still_open
    ex.px = 101.0
    clock[0] = E_T.timestamp() + 3 * 86400 + 5
    tr.step_manage(at(clock))
    assert not tr.store.positions and not ex.positions() and not any(
        o["type"] == "STOP_MARKET" and o.get("status", "NEW") == "NEW" for o in ex.algo.values())
    row = tr.store.ledger[-1]
    assert row["strategy"] == "engulf_1d" and row["pnl_source"] == "fills"
    assert any("EMA20" in m and "市價平掉剩下的一半" in m for m in sink)


def test_engulf_w2_late_discovered_tp1_ignores_the_bar_that_closed_before_it(tmp_path, monkeypatch):
    # 11-20 沒碰 TP1、收 101（會算漲回）；TP1 在 11-21 才到：11-21 00:00 剛過時發現的 TP1 其實是 11-21 的事，不能用 11-20 的收盤平倉
    ex, tr, sink, clock, pos = w2_open(tmp_path, monkeypatch, [(102, 99.5, 101), (101, 93, 96)])
    clock[0] = E_T.timestamp() + 86400 + 30
    ex.trigger("TAKE_PROFIT_MARKET", oid=pos["tp_ids"][0])
    ex.df = w2_klines([(102, 99.5, 101)])                          # 此時 11-21 那根還沒收完，K 線裡只有 11-20
    tr.step_manage(at(clock))
    assert pos["tps_hit"] == 1 and tr.store.positions


def test_engulf_legacy_single_tp_position_still_closes_fully_without_ema_logic(tmp_path, monkeypatch):
    ex = FakeExchange(price=100.0, df=w2_klines([(100.5, 93, 95)] + [(110, 99, 105)] * 3))
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch)
    tr.try_open(engulf_signal())                                          # 舊規則：portions [1.0]、沒有 ema_exit
    pos = next(iter(tr.store.positions.values()))
    ex.fill_limit(pos["pending"]["order"])
    tr.step_manage(at(clock))
    assert pos["slices"][0] == pytest.approx(0.416)
    ex.trigger("TAKE_PROFIT_MARKET", oid=pos["tp_ids"][0])
    tr.step_manage(at(clock))
    assert not tr.store.positions and not ex.positions()


# ---------- 止盈單被幣安縮小（2026-12-22 PAXG：掛 0.007 只成交 0.002，狀態是 FILLED）----------
def _shrunk_tp(tmp_path, px):
    """TP1 掛單被縮小後成交。回傳 (ex, tr, sink, pos, TP1 原本的數量, 實際成交量)。"""
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    ex.reject_post_only = True                        # 直接市價進場
    tr, sink, _ = make_maker(tmp_path, ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    want = pos["slices"][0]
    done = 0.05
    o = ex.orders[pos["tp_ids"][0]]
    o["qty"] = done
    ex.fill_limit(pos["tp_ids"][0])
    assert o["status"] == "FILLED" and want > done
    ex.px = px
    tr.step_manage(T0 + pd.Timedelta(minutes=30))
    return ex, tr, sink, pos, want, done


def test_shrunk_tp_closes_the_rest_at_market_when_price_is_beyond(tmp_path):
    ex, tr, sink, pos, want, done = _shrunk_tp(tmp_path, px=104.5)
    assert pos["tps_hit"] == 1
    assert pos["remaining"] == pytest.approx(pos["qty_f"] - want)
    assert ex.positions()[("XUSDT", "LONG")] == pytest.approx(pos["remaining"])   # 程式記的和交易所一致
    assert any("只成交 0.05" in m for m in sink)
    stops = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]
    assert len(stops) == 1 and stops[0]["qty"] == pytest.approx(pos["remaining"])


def test_shrunk_tp_is_replaced_when_price_came_back(tmp_path):
    ex, tr, sink, pos, want, done = _shrunk_tp(tmp_path, px=102.0)
    assert pos["tps_hit"] == 0
    assert pos["remaining"] == pytest.approx(pos["qty_f"] - done)
    assert ex.positions()[("XUSDT", "LONG")] == pytest.approx(pos["remaining"])
    new = ex.orders[pos["tp_ids"][0]]
    assert new["status"] == "NEW" and new["qty"] == pytest.approx(want - done)
    stops = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]
    assert len(stops) == 1 and stops[0]["qty"] == pytest.approx(pos["remaining"])
    ex.fill_limit(pos["tp_ids"][0])
    ex.px = 104.5
    tr.step_manage(T0 + pd.Timedelta(minutes=31))
    assert pos["tps_hit"] == 1 and pos["remaining"] == pytest.approx(pos["qty_f"] - want)
    assert ex.positions()[("XUSDT", "LONG")] == pytest.approx(pos["remaining"])


def test_testnet_mode_is_idle_without_opt_in(monkeypatch, capsys):
    """測試網停用：不設 TRADER_TESTNET=1 就只閒置，不建任何連線；實盤不受影響。"""
    import binance_trader as bt

    class Stop(Exception):
        pass

    def fake_sleep(_):
        raise Stop

    monkeypatch.delenv("TRADER_TESTNET", raising=False)
    monkeypatch.setattr(bt.time, "sleep", fake_sleep)
    monkeypatch.setattr(bt, "BinanceFutures", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不該連幣安")))
    with pytest.raises(Stop):
        bt.main(["--mode", "testnet"])
    assert "測試網已停用" in capsys.readouterr().out


def test_position_notifications_carry_the_trade_link(tmp_path):
    """進場、止盈、止損、平倉的通知都帶持倉 id（Telegram 網址會連到那張單）；沒有持倉的通知不帶。"""
    ex = FakeExchange(price=100.0, df=candles([(101, 99, 100)] * 3))
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pid = next(iter(tr.store.positions))
    now = T0 + pd.Timedelta(minutes=30)
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    tr.step_manage(now)
    ex.trigger("STOP_MARKET")
    tr.step_manage(now + pd.Timedelta(minutes=30))
    assert not tr.store.positions
    linked = {m for m, _ in tr.notify.links}
    assert any("已開倉" in m for m in linked) and any("已平倉" in m for m in linked)
    assert {l for _, l in tr.notify.links} == {pid}
    assert any("止損已掛在" in m or "止盈" in m or "TP1" in m for m in linked)


def test_notifier_sends_trade_url(monkeypatch):
    got = []
    import signal_telegram
    monkeypatch.setattr(signal_telegram, "send", lambda msgs, t, c: got.extend(msgs) or (len(msgs), 0))
    n = Notifier("p", "tok", "chat")
    n("有單", link="LTCUSDT|2H|LONG|1798365600|engulf_1d")
    n("沒單")
    assert n.flush(5)
    assert got[0] == ("［p］有單", "https://dennyhty.github.io/denny-quant/#t=LTCUSDT%7C2H%7CLONG%7C1798365600%7Cengulf_1d")
    assert got[1] == "［p］沒單"


# ---------- 2026-12-29 審查：實盤和回測要看同一個數字 ----------
def _funding_rows(now_ms, spec):
    """spec: [(代號, 幾小時前結算, 費率)] → fundingRate 端點的格式（照時間由舊到新）。"""
    rows = [{"symbol": s, "fundingTime": int(now_ms - h * 3_600_000), "fundingRate": str(r)} for s, h, r in spec]
    return sorted(rows, key=lambda x: x["fundingTime"])


def test_last_funding_rate_reads_settled_rate_not_the_running_estimate(monkeypatch):
    """看起來沒問題卻是錯的情況：premiumIndex 的 lastFundingRate 是這一期的預估值，正負號可能和已結算的相反。"""
    now = 1_800_000_000_000
    bmod, c, sess = _scripted([(200, _funding_rows(now, [("XUSDT", 1, "-0.0002")]))], monkeypatch)
    monkeypatch.setattr(bmod.time, "time", lambda: now / 1000)
    assert c.last_funding_rate("XUSDT") == pytest.approx(-0.0002)
    assert sess.calls == [("GET", "/v1/fundingRate", {"symbol": "XUSDT", "limit": 1})]   # 不是 premiumIndex


def test_last_funding_rate_is_none_when_no_recent_settlement(monkeypatch):
    now = 1_800_000_000_000
    bmod, c, _ = _scripted([(200, _funding_rows(now, [("XUSDT", 25, "-0.0002")])), (200, [])], monkeypatch)
    monkeypatch.setattr(bmod.time, "time", lambda: now / 1000)
    assert c.last_funding_rate("XUSDT") is None     # 超過 24 小時：和回測一樣當作沒有資料（照做）
    assert c.last_funding_rate("XUSDT") is None     # 新上市還沒結算過


def test_funding_rates_pages_back_until_8h_coins_are_covered(monkeypatch):
    """一頁 1000 筆只涵蓋最近幾小時：8 小時結算一次的幣在下一頁。只看第一頁的話它們整批不見，全市場占比會算錯。"""
    now = 1_800_000_000_000
    page1 = _funding_rows(now, [("FASTUSDT", 5 - i * 0.004, "0.0001") for i in range(998)]
                          + [("FASTUSDT", 0.5, "-0.0003"), ("FOURUSDT", 2, "0.0002")])
    page2 = _funding_rows(now, [("SLOWUSDT", 7, "-0.0001"), ("FOURUSDT", 6, "-0.0009"), ("OLDUSDT", 10, "0.0001")])
    bmod, c, sess = _scripted([(200, page1), (200, page2)], monkeypatch)
    monkeypatch.setattr(bmod.time, "time", lambda: now / 1000)
    rates = c.funding_rates()
    assert rates == {"FASTUSDT": pytest.approx(-0.0003), "FOURUSDT": pytest.approx(0.0002),   # 每個幣取最新的一筆
                     "SLOWUSDT": pytest.approx(-0.0001), "OLDUSDT": pytest.approx(0.0001)}
    assert sess.calls[0] == ("GET", "/v1/fundingRate", {"limit": 1000})
    assert sess.calls[1] == ("GET", "/v1/fundingRate", {"limit": 1000, "endTime": page1[0]["fundingTime"]})


def test_funding_rates_keeps_coins_settled_at_the_page_boundary(monkeypatch):
    """幾百個幣同一刻結算，1000 筆剛好切在那一刻中間：同一刻剩下的幣在下一頁，不能跳過（審查者找到的漏洞）。"""
    now = 1_800_000_000_000
    page1 = _funding_rows(now, [("AUSDT", 4, "-0.0001")] + [(f"F{i}USDT", 1, "0.0001") for i in range(999)])
    page2 = _funding_rows(now, [("BUSDT", 4, "-0.0002"), ("AUSDT", 4, "-0.0001"), ("CUSDT", 9.5, "0.0003")])
    bmod, c, sess = _scripted([(200, page1), (200, page2)], monkeypatch)
    monkeypatch.setattr(bmod.time, "time", lambda: now / 1000)
    rates = c.funding_rates()
    assert rates["BUSDT"] == pytest.approx(-0.0002) and rates["AUSDT"] == pytest.approx(-0.0001)
    assert sess.calls[1][2]["endTime"] == int(now - 4 * 3_600_000)   # 含這一刻


def test_funding_rates_rejects_truncated_reply(monkeypatch):
    """該失敗的情況：回應不滿 1000 筆又還沒涵蓋 8 小時 = 被截掉了，不能拿來算全市場占比。"""
    now = 1_800_000_000_000
    bmod, c, _ = _scripted([(200, _funding_rows(now, [(f"F{i}USDT", 1, "-0.0001") for i in range(200)]))], monkeypatch)
    monkeypatch.setattr(bmod.time, "time", lambda: now / 1000)
    with pytest.raises(RuntimeError, match="沒有抓滿"):
        c.funding_rates()


def test_failed_market_funding_lookup_is_not_repeated_for_every_short(tmp_path):
    calls = []

    def boom():
        calls.append(1)
        raise RuntimeError("down")
    tr, _ = _breadth_trader(tmp_path, {})
    tr.data.funding_rates = boom
    assert tr.market_neg_funding() == (None, 0) and tr.market_neg_funding() == (None, 0)
    assert len(calls) == 1


def test_funding_rates_raises_when_history_cannot_be_covered(monkeypatch):
    """該失敗的情況：每一頁都滿、卻一直翻不到 8 小時前 → 丟例外（上層查不到就不擋單），不能拿半套資料算占比。"""
    now = 1_800_000_000_000
    pages = [_funding_rows(now, [("FASTUSDT", 0.5 * k + i * 0.0004, "0.0001") for i in range(1000)]) for k in range(bmod_pages())]
    bmod, c, sess = _scripted([(200, pg) for pg in pages], monkeypatch)     # 每頁只往回半小時：6 頁才 3 小時
    monkeypatch.setattr(bmod.time, "time", lambda: now / 1000)
    with pytest.raises(RuntimeError, match="沒有抓滿"):
        c.funding_rates()
    assert len(sess.calls) == bmod_pages()
    stuck = _funding_rows(now, [(f"F{i}USDT", 1, "0.0001") for i in range(1000)])   # 整頁同一刻：翻不動也要停
    bmod, c, sess = _scripted([(200, stuck), (200, stuck)], monkeypatch)
    with pytest.raises(RuntimeError, match="沒有抓滿"):
        c.funding_rates()
    assert len(sess.calls) == 2


def bmod_pages():
    from denny_quant.trader import binance as bmod
    return bmod.FUNDING_PAGES


def test_short_goes_ahead_when_settled_funding_is_missing(tmp_path):
    ex = FakeExchange()
    ex.last_funding_rate = lambda symbol: None
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], skip_neg_funding_short=True)
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=[]), {"XUSDT": F})
    tr.try_open(make_signal(side=SHORT))
    assert len(tr.store.positions) == 1


def test_turnover_floor_applies_to_coin_listed_under_30_days(tmp_path):
    """2H 上架 21 ~ 30 天的幣：K 線夠出訊號（250 根）但不滿 30 天（360 根），以前成交額是 None、門檻沒作用。"""
    from denny_quant.trader.bot import daily_turnover
    df = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=300, freq="2h", tz="UTC"),
                       "close": 1.0, "volume": 1e6})            # 每天 1,200 萬 U，25 天
    adv = daily_turnover(df, "2H")
    assert adv == pytest.approx(300 * 1e6 / 30)                  # 1,000 萬
    ex = FakeExchange()
    cfg = Config(mode="testnet", state_dir=tmp_path, coins=["X"], min_adv=3e7)
    sink = []
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=sink), {"XUSDT": F})
    sig = make_signal(side=LONG)
    sig.info = {"adv_usdt": adv}
    tr.try_open(sig)
    assert not tr.store.positions and tr.store.skipped[pos_id(sig)]["kind"] == "adv"


def test_default_risk_matches_live(monkeypatch):
    """實盤 0.3% 以前只寫在 VPS 的服務設定裡：repo 的預設要一樣，重裝服務才不會悄悄變回 0.25%。"""
    import binance_trader
    seen = {}
    monkeypatch.setattr(binance_trader, "preflight", lambda venue, mode, risk, cap: seen.update(risk=risk) or 0)
    monkeypatch.setenv("BINANCE_API_KEY", "k")
    monkeypatch.setenv("BINANCE_API_SECRET", "s")
    monkeypatch.setenv("TRADER_ALLOW_LIVE", "1")
    assert binance_trader.main(["--mode", "live", "--check"]) == 0
    assert seen["risk"] == 0.003


def test_feed_shows_paused_for_mode_specific_pause_file(tmp_path):
    spec = importlib.util.spec_from_file_location("trader_feed", Path(__file__).parent.parent / "deploy" / "trader_feed.py")
    trader_feed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trader_feed)
    (tmp_path / "live.json").write_text(json.dumps({"positions": {}, "ledger": [], "processed": {}}))
    assert trader_feed.build(tmp_path)["books"]["live"]["paused"] is False
    (tmp_path / "pause-testnet").touch()
    assert trader_feed.build(tmp_path)["books"]["live"]["paused"] is False   # 別的模式的暫停檔不算
    (tmp_path / "pause-live").touch()
    assert trader_feed.build(tmp_path)["books"]["live"]["paused"] is True


def test_failed_market_funding_lookup_cache_counts_from_when_the_lookup_ended(tmp_path, monkeypatch):
    """逾時的查詢本身要幾十秒：60 秒要從查完算起，不然下一張空單又重查一次（壓力測試串找到的）。"""
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(botmod.time, "time", lambda: clock["t"])
    calls = []

    def slow_boom():
        calls.append(1)
        clock["t"] += 48          # 逾時重試花掉 48 秒
        raise RuntimeError("timeout")
    tr, _ = _breadth_trader(tmp_path, {})
    tr.data.funding_rates = slow_boom
    assert tr.market_neg_funding() == (None, 0)
    clock["t"] += 48              # 這張空單自己的費率查詢又卡 48 秒
    assert tr.market_neg_funding() == (None, 0) and len(calls) == 1
    clock["t"] += 61              # 過了 60 秒才再查
    tr.market_neg_funding()
    assert len(calls) == 2
