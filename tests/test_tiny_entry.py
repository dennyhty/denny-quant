"""進場只成交極少量、分不出止盈而要平掉：平倉沒有全部成交時不能丟下，剩下的要有止損並繼續平。"""
import pandas as pd
import pytest
from chaos import Chaos, mismatches
from test_trader import LONG, SHORT, T0, make_signal, make_trader

from denny_quant.trader.binance import BinanceError
from denny_quant.trader.bot import Config, LiveBroker, Trader


@pytest.fixture(autouse=True)
def no_lookup_grace(monkeypatch):
    # 這裡的每一輪是瞬間的，正式環境隔幾秒到幾十秒：結果不明的單「查無此單先等 30 秒」當作已經過了。
    # 寬限本身在 test_review_round3.py 用假時鐘測
    monkeypatch.setattr("denny_quant.trader.bot.ENTRY_LOOKUP_GRACE", 0.0)


NOW = T0 + pd.Timedelta(minutes=30)


class Tiny(Chaos):
    """限價進場掛著不會自己成交；進場的市價補單一律被拒。"""

    def limit_order(self, symbol, side, ps, quantity, price, client_id, tif="GTX"):
        if (side == "BUY") == (ps == "LONG"):
            return super(Chaos, self).limit_order(symbol, side, ps, quantity, price, client_id, tif)
        return super().limit_order(symbol, side, ps, quantity, price, client_id, tif)

    def market_order(self, symbol, side, ps, quantity, client_id, check_first=False):
        if (side == "BUY") == (ps == "LONG") and client_id not in self.by_cid:
            raise BinanceError(400, -4164, "notional too small")
        return super().market_order(symbol, side, ps, quantity, client_id, check_first)


def start(tmp_path, side=LONG, filled=0.003):
    ex = Tiny()
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=True, maker_tp=True)), ex)
    tr.try_open(make_signal(side=side))
    p = next(iter(tr.store.positions.values()))
    if filled:
        ex.fill_limit(p["pending"]["order"], filled)
    p["pending"]["deadline"] = 0
    return ex, tr, sink, p


@pytest.mark.parametrize("side", [LONG, SHORT])
@pytest.mark.parametrize("how", ["partial", "none", "4131", "503", "lost"])
def test_tiny_fill_is_closed_completely(tmp_path, side, how):
    ex, tr, sink, p = start(tmp_path, side)
    key = ("XUSDT", side)
    ex.plan = {"market": [how, how, how]}
    for _ in range(8):
        tr.step_manage(NOW)
        if ex.pos[key] > 5e-4:      # 還有倉位：一定還在記錄裡、有止損、幾秒後重試
            assert p["remaining"] == pytest.approx(ex.pos[key]) and p in tr.store.positions.values() and tr._urgent
            assert [o["algoId"] for o in ex.stops()] == [p["stop_id"]] and ex.stops()[0]["qty"] >= p["remaining"] - 1e-9
    assert not tr.store.positions and ex.pos[key] == pytest.approx(0) and not ex.stops()
    assert tr.store.ledger == [] and "這張不做" in sink[-1]


def test_tiny_fill_normal_close_is_one_order(tmp_path):
    ex, tr, sink, p = start(tmp_path)
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo
    assert [x[0] for x in ex.log] == ["market"] and "這張不做" in sink[-1]


def test_tiny_leftover_survives_restart_and_stop_closes_it(tmp_path):
    ex, tr, sink, p = start(tmp_path)
    ex.plan = {"market": ["4131"] * 20}
    tr.step_manage(NOW)
    tr = Trader(tr.cfg, ex, tr.broker, tr.notify, tr.filters)
    tr.broker.reconcile(tr.store, tr.notify)
    tr.step_manage(NOW)
    assert len(ex.stops()) == 1 and len(tr.store.positions) == 1
    ex.move(95.0)
    for _ in range(3):
        tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo


def test_unknown_tiny_close_does_not_eat_the_sibling(tmp_path):
    """那張平倉單其實成交了但沒收到結果：不能再平一次，平到同幣同向另一張單。"""
    ex, tr, sink, p = start(tmp_path)
    other = Trader(tr.cfg, ex, LiveBroker(ex, ex, Config(maker_entry=False, maker_tp=True)), tr.notify, tr.filters)
    other.store = tr.store
    real = Tiny.market_order
    Tiny.market_order = Chaos.market_order
    try:
        other.try_open(make_signal(interval="4H", risk=20.0))
    finally:
        Tiny.market_order = real
    b = next(x for x in tr.store.positions.values() if x is not p)
    ex.plan = {"market": ["lost"]}
    for _ in range(4):
        tr.step_manage(NOW)
    assert list(tr.store.positions.values()) == [b] and mismatches(tr, ex) == []


def test_price_lookup_failure_after_fill_does_not_drop_the_position(tmp_path):
    """成交後查價失敗（還沒掛止損）：不能丟下這張單，下一輪再接著做。"""
    ex, tr, sink, p = start(tmp_path, filled=None)
    ex.fill_limit(p["pending"]["order"], 0.3)
    close = ex.market_order
    ex.market_order = lambda s, side, ps, q, cid, check_first=False: (
        {**Chaos.market_order(ex, s, side, ps, q, cid, check_first), "avgPrice": "0"} if side == "BUY"
        else close(s, side, ps, q, cid, check_first))
    ex.plan = {"q_price": [1]}
    tr.step_manage(NOW)
    assert tr.store.positions and tr._urgent
    tr.step_manage(NOW)
    assert mismatches(tr, ex) == [] and len(ex.stops()) == 1


@pytest.mark.parametrize("how", [None, "4131", "partial"])
def test_market_entry_that_fills_too_little(tmp_path, how):
    """市價進場也可能只成交幾個最小單位：不能掛出比倉位還多的止盈，照樣平掉。"""
    ex = Chaos()
    real = ex.market_order

    def thin(s, side, ps, q, cid, check_first=False):
        return real(s, side, ps, "0.002" if side == "BUY" else q, cid, check_first)
    ex.market_order = thin
    ex.plan = {"market": [how] if how else []}
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=False, maker_tp=True)), ex)
    tr.try_open(make_signal())
    assert mismatches(tr, ex) == [] and not ex.open_orders()
    for _ in range(4):
        tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo


@pytest.mark.parametrize("filled", [None, 0.002, 0.3])
@pytest.mark.parametrize("first", ["NEW", "price", "lost"])
def test_unknown_chase_then_failed_lookup_is_not_a_rejection(tmp_path, filled, first):
    """市價補單其實成交了、第一輪沒做完，下一輪查單又失敗：不能當成「市價下不了」放棄，留下沒止損的倉位。"""
    from denny_quant.trader.binance import OrderUnknown
    ex, tr, sink, p = start(tmp_path, filled=filled)
    bought = []

    def market(s, side, ps, q, cid, check_first=False):
        r = Chaos.market_order(ex, s, side, ps, q, cid, check_first)
        if side == "BUY":
            bought.append(cid)
            if first == "lost":
                raise OrderUnknown("逾時，其實成交了")
            if first == "price":
                r["avgPrice"] = "0"
            return {**r, "status": "NEW", "executedQty": "0"} if first == "NEW" else r
        return r
    ex.market_order = market
    ex.plan = {"q_order": [0], "q_price": [1]}
    tr.step_manage(NOW)
    ex.plan = {"q_order": [1]}
    tr.step_manage(NOW)
    assert tr.store.positions and tr._urgent
    for _ in range(3):
        tr.step_manage(NOW)
    assert len(bought) == 1 and len(ex.stops()) == 1 and mismatches(tr, ex) == []
    assert ex.pos[("XUSDT", LONG)] == pytest.approx(0.625)


def test_close_with_failed_price_lookup_is_not_sent_twice(tmp_path):
    ex, tr, sink, p = start(tmp_path)
    ex.pos[("XUSDT", LONG)] += 0.5       # 同一個合併倉位裡的別張單
    real = ex.market_order
    ex.market_order = lambda *a, **k: {**real(*a, **k), "avgPrice": "0"}
    ex.plan = {"q_price": [1]}
    for _ in range(4):
        tr.step_manage(NOW)
    assert not tr.store.positions and ex.pos[("XUSDT", LONG)] == pytest.approx(0.5)


def test_failed_open_orders_query_does_not_delay_the_tiny_close(tmp_path):
    ex, tr, sink, p = start(tmp_path)

    def down(symbol=None):
        raise BinanceError(503, None, "Service Unavailable")
    ex.open_conditionals = down
    tr.step_manage(NOW)
    assert ex.pos[("XUSDT", LONG)] == pytest.approx(0)


@pytest.mark.parametrize("final", [0.625, 0.002])
def test_market_entry_waits_for_the_final_quantity(tmp_path, monkeypatch, final):
    """市價進場查回來還沒成交完：等最後的數量，不能只平掉已成交的就忘了後面的。"""
    monkeypatch.setattr("denny_quant.trader.bot.time.sleep", lambda s: None)
    ex = Chaos()
    real = ex.market_order

    def slow(s, side, ps, q, cid, check_first=False):
        r = real(s, side, ps, str(final) if side == "BUY" else q, cid, check_first)
        return {**r, "status": "PARTIALLY_FILLED", "executedQty": "0.001"} if side == "BUY" else r
    ex.market_order = slow
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=False, maker_tp=True)), ex)
    tr.try_open(make_signal())
    assert mismatches(tr, ex) == [] and len(tr.store.positions) == (1 if final > 0.1 else 0)


def test_market_entry_is_kept_when_the_price_lookup_fails(tmp_path):
    ex = Chaos()
    real = ex.market_order
    ex.market_order = lambda *a, **k: {**real(*a, **k), "avgPrice": "0"}
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=False, maker_tp=True)), ex)
    fill, n = ex.price, []

    def price(symbol):
        if ex.pos and not n:
            n.append(1)
            raise BinanceError(503, None, "Service Unavailable")
        return fill(symbol)
    ex.price = price
    tr.try_open(make_signal())
    assert n and mismatches(tr, ex) == [] and len(ex.stops()) == 1
