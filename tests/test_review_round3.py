"""第三輪之後的審查找到的問題：平倉單 / 止盈單結果不明時重複送、最小下單量變大、倉位清單漏了合約、備份裡的進場記錄。
只用 test_stress_client 的假幣安和假時鐘。每一類都有「不該觸發」的對照。"""
import json

import pytest
import requests
from test_filter_change import after_tp1
from test_stress_client import (Lost, clock, client, err, manage, once, protected, reply, setup, signal)  # noqa: F401（clock 是 fixture）

from denny_quant.trader.binance import BinanceFutures, OrderUnknown
from denny_quant.trader.bot import LiveBroker, Notifier, Trader


def two(tmp_path, clock, **kw):
    """同幣同向兩張單：2H 0.625、4H 0.5。"""
    tr, ex, sink = setup(tmp_path, clock, **kw)
    tr.try_open(signal())
    tr.try_open(signal(interval="4H", risk=5.0))
    manage(tr, clock)
    return tr, ex, sink, *tr.store.positions.values()


def markets(ex, since=0):
    return [c[3]["quantity"] for c in ex.calls[since:] if c[1] == "POST" and c[2].endswith("/order") and c[3]["type"] == "MARKET"]


def unread(ex, executed=True, lag=0.0, hide=False, n=1, kind="MARKET"):
    """前 n 張 kind 單回 HTTP 200 但內容是空的。lag：幾秒後才查得到；hide：用編號永遠查無此單。"""
    left, ids = [n], set()

    def f(m, path, q):
        if m == "POST" and path.endswith("/order") and q["type"] == kind and left[0]:
            left[0] -= 1
            ids.add(q["newClientOrderId"])
            ex.not_indexed = lag
            return Lost(reply(200, "")) if executed else reply(200, "")
        if m == "GET" and path.endswith("/order") and hide and q.get("origClientOrderId") in ids:
            return err(-2013, "Order does not exist.")
        return None
    ex.fault = f


def time_out(pos):
    pos["exit_at"], pos["signal"]["exit"]["max_bars"] = 1, 1


# ---------- 1. 平倉單結果不明 ----------
@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("lag,hide", [(20, False), (25, False), (0, True)])
def test_unreadable_close_is_never_sent_twice(tmp_path, clock, which, lag, hide):
    tr, ex, sink, *ps = two(tmp_path, clock)
    gone, kept = ps[which], ps[1 - which]
    want, left = kept["remaining"], round(kept["remaining"], 3)
    time_out(gone)
    unread(ex, lag=lag, hide=hide)
    n = len(ex.calls)
    manage(tr, clock, 12, gap=5)
    assert len(markets(ex, n)) == 1 and ex.live() == pytest.approx(left)
    assert list(tr.store.positions.values()) == [kept] and kept["remaining"] == want and protected(ex)
    (row,) = tr.store.ledger
    assert bool(row.get("price_estimated")) == hide and any("估算記帳" in m for m in sink) == hide


def test_unindexed_close_uses_the_real_fill_from_the_trade_list(tmp_path, clock):
    tr, ex, sink, a, b = two(tmp_path, clock)
    time_out(a)
    unread(ex, hide=True)
    manage(tr, clock, 1)
    ex.px["XUSDT"] = 90.0                                 # 之後的價格不能拿來記帳
    oid = max(ex.orders)
    ex.trades[None] = [{**ex.trades[oid][0], "side": "SELL", "time": int(clock.now * 1000)}]
    ex.stops()[0]["triggerPrice"] = "80"
    manage(tr, clock, 10, gap=5)
    (row,) = tr.store.ledger
    assert row["pnl"] == pytest.approx(0) and row["pnl_source"] == "fills" and not row.get("price_estimated")


def test_close_that_never_arrived_is_resent_once_after_the_grace(tmp_path, clock):
    tr, ex, sink, a, b = two(tmp_path, clock)
    time_out(a)
    unread(ex, executed=False)
    n = len(ex.calls)
    manage(tr, clock, 4, gap=5)
    assert len(markets(ex, n)) == 1 and ex.live() == pytest.approx(1.125) and len(ex.stops()) == 2
    manage(tr, clock, 8, gap=5)
    assert markets(ex, n) == ["0.625", "0.625"] and ex.live() == pytest.approx(0.5)
    assert list(tr.store.positions.values()) == [b] and not tr.store.ledger[0].get("price_estimated")


def test_close_waits_while_the_position_query_fails(tmp_path, clock):
    tr, ex, sink, a, b = two(tmp_path, clock)
    time_out(a)
    unread(ex, hide=True)
    first = ex.fault
    ex.fault = lambda m, p, q: err(-1000, "x", 503) if p.endswith("/positionRisk") else first(m, p, q)
    n = len(ex.calls)
    manage(tr, clock, 20, gap=10)
    assert len(markets(ex, n)) == 1 and a["pending_close"] and a["remaining"] == pytest.approx(0.625)
    ex.fault = first
    manage(tr, clock, 2)
    assert len(markets(ex, n)) == 1 and ex.live() == pytest.approx(0.5) and list(tr.store.positions.values()) == [b]


def test_old_state_without_the_time_is_resent_like_before(tmp_path, clock):
    tr, ex, sink, a, b = two(tmp_path, clock)
    time_out(a)
    a["pending_close"] = f"{a['tag']}z"
    n = len(ex.calls)
    manage(tr, clock, 1, gap=1)
    assert markets(ex, n) == ["0.625"] and list(tr.store.positions.values()) == [b]


@pytest.mark.parametrize("executed", [True, False])
def test_two_unknown_closes_do_not_wait_for_each_other(tmp_path, clock, executed):
    tr, ex, sink, a, b = two(tmp_path, clock)
    time_out(a), time_out(b)
    unread(ex, executed=executed, hide=True, n=2)
    n = len(ex.calls)
    manage(tr, clock, 25, gap=5)
    assert ex.live() == 0 and not tr.store.positions and not ex.stops() and len(markets(ex, n)) == (2 if executed else 4)


def test_only_one_of_two_unknown_closes_executed_is_not_guessed(tmp_path, clock):
    tr, ex, sink, a, b = two(tmp_path, clock)
    time_out(a), time_out(b)
    unread(ex, hide=True, n=2)
    real, seen = ex.fault, []

    def f(m, path, q):
        r = real(m, path, q)
        if isinstance(r, Lost):
            seen.append(1)
            return r if len(seen) == 1 else reply(200, "")
        return r
    ex.fault = f
    n = len(ex.calls)
    manage(tr, clock, 25, gap=5)
    assert len(markets(ex, n)) == 2 and ex.live() == pytest.approx(0.5) and len(ex.stops()) == 2 and tr.store.positions


def test_take_profit_filled_while_the_close_is_unknown(tmp_path, clock):
    """移止損時的市價平倉結果不明（沒有成交），等待期間 TP2 成交：不能當成平倉成交了，也不能多平。"""
    tr, ex, sink, a, b = two(tmp_path, clock)
    unread(ex, executed=False)
    ex.trigger(ex.algo[a["tp_ids"][0]])
    ex.px["XUSDT"] = 99.0                                 # 保本止損掛不上（-2021）→ 市價平倉
    manage(tr, clock, 1)
    assert a.get("pending_close")
    ex.trigger(ex.algo[a["tp_ids"][1]])
    manage(tr, clock, 12, gap=5)
    assert ex.live() == pytest.approx(0.5) and list(tr.store.positions.values()) == [b]
    assert not tr.store.ledger[0].get("price_estimated")


@pytest.mark.parametrize("executed", [True, False])
def test_stop_fires_while_the_close_is_unknown(tmp_path, clock, executed):
    tr, ex, sink, a, b = two(tmp_path, clock)
    time_out(a)
    unread(ex, executed=executed, hide=True)
    n = len(ex.calls)
    manage(tr, clock, 1)
    ex.trigger(ex.algo[a["stop_id"]])
    manage(tr, clock, 15, gap=5)
    assert len(markets(ex, n)) == 1 and len(tr.store.ledger) == (1 if ex.live() else 2)
    assert sum(p["remaining"] for p in tr.store.positions.values()) == pytest.approx(ex.live()) and protected(ex)


def test_naked_position_gets_its_stop_back_while_waiting(tmp_path, clock):
    """進場後止損被拒、市價平倉又結果不明（沒有成交）：等的時候先把止損掛回去。"""
    tr, ex, sink = setup(tmp_path, clock)
    unread(ex, executed=False)
    real, bad = ex.fault, [1]

    def f(m, path, q):
        if m == "POST" and path.endswith("/order") and q["side"] == "BUY":
            return None
        if m == "POST" and path.endswith("/algoOrder") and bad:
            bad.pop()
            return err(-4131)
        return real(m, path, q)
    ex.fault = f
    tr.try_open(signal())
    assert ex.live() and not ex.stops()
    manage(tr, clock, 1, gap=5)
    assert protected(ex) and len(ex.stops()) == 1
    manage(tr, clock, 12, gap=5)
    assert len(ex.stops()) == 1 and protected(ex) and ex.live() == pytest.approx(0.625)


# ---------- 1. 止盈 ----------
@pytest.mark.parametrize("executed,hide", [(True, False), (True, True), (False, False)])
def test_market_take_profit_with_an_unreadable_reply(tmp_path, clock, executed, hide):
    tr, ex, sink, a, b = two(tmp_path, clock)
    ex.algo[a["tp_ids"][0]]["algoStatus"] = "CANCELED"
    ex.px["XUSDT"] = 104.5
    unread(ex, executed=executed, lag=20, hide=hide)
    n = len(ex.calls)
    manage(tr, clock, 4, gap=5)
    assert len(markets(ex, n)) == 1
    manage(tr, clock, 10, gap=5)
    assert len(markets(ex, n)) == (1 if executed else 2)
    assert a["tps_hit"] == 1 and a["remaining"] == pytest.approx(0.469) and ex.live() == pytest.approx(0.969)
    assert protected(ex)


def tp_orders(ex, pos):
    return [o for o in ex.orders.values() if o["status"] == "NEW" and o["side"] == "SELL" and pos["tag"] in o["clientOrderId"]
            and float(o["price"]) == pos["tps"][0]]


@pytest.mark.parametrize("executed", [True, False])
@pytest.mark.parametrize("hide", [True, False])
def test_limit_take_profit_with_an_unreadable_reply_is_placed_once(tmp_path, clock, executed, hide):
    tr, ex, sink = setup(tmp_path, clock)
    tr.cfg.maker_tp = tr.broker.cfg.maker_tp = True
    unread(ex, executed=executed, lag=20, hide=hide, kind="LIMIT")
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    for _ in range(12):
        manage(tr, clock, 1, gap=5)
        assert len(tp_orders(ex, pos)) <= 1
    (o,) = tp_orders(ex, pos)
    assert pos["tp_ids"][0] == o["orderId"] and not pos.get("tp_try")


def test_exit_waits_for_an_unknown_take_profit(tmp_path, clock):
    """止盈掛上了但還查不到時剛好要平倉：不能結案而留下沒人管的止盈。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.cfg.maker_tp = tr.broker.cfg.maker_tp = True
    unread(ex, lag=20, kind="LIMIT")
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    time_out(pos)
    manage(tr, clock, 12, gap=5)
    assert not tr.store.positions and ex.live() == 0 and not ex.stops()
    assert not [o for o in ex.orders.values() if o["status"] == "NEW"]


# ---------- 2. 最小下單量變大 ----------
def raise_min(ex, low, info=True):
    real = ex.handle

    def handle(m, path, q):
        if m == "POST" and path.endswith("rder") and float(q["quantity"]) < low:
            return err(-4004, "Quantity less than min quantity.")
        r = real(m, path, q)
        if path.endswith("exchangeInfo") and info:
            for f in r["symbols"][0]["filters"]:
                if "minQty" in f:
                    f["minQty"] = str(low)
        return r
    ex.handle = handle


@pytest.mark.parametrize("info", [True, False], ids=["規格已更新", "規格還沒更新"])
def test_raised_min_qty_keeps_the_old_stop(tmp_path, clock, info):
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    old = pos["stop_id"]
    raise_min(ex, 0.5, info)
    manage(tr, clock, 10)
    assert [o["algoId"] for o in ex.stops()] == [old] == [pos["stop_id"]] and not ex.sent("DELETE", "algoOrder")
    assert sum("請到幣安手動處理" in m and "警報" not in m for m in sink) == 1 and not markets(ex, 3)[1:]
    ex.trigger(ex.stops()[0])
    manage(tr, clock, 2)
    assert not tr.store.positions and ex.live() == 0


def test_raised_min_qty_after_a_step_change_keeps_the_stop_after_tp3(tmp_path, clock):
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    ex.step = "0.01"
    raise_min(ex, 0.2)
    manage(tr, clock, 2)
    for n, px in ((1, 112.05), (2, 120.05)):
        ex.px["XUSDT"] = px
        ex.trigger(ex.algo[pos["tp_ids"][n]])
        manage(tr, clock, 5)
        assert len(ex.stops()) == 1 and ex.stops()[0]["algoId"] == pos["stop_id"]
    assert pos["tps_hit"] == 3 and float(ex.stops()[0]["triggerPrice"]) == 104
    assert any("請到幣安手動處理" in m for m in sink)


def test_min_qty_that_still_fits_moves_the_stop_as_usual(tmp_path, clock):
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    raise_min(ex, 0.3)
    manage(tr, clock, 2)
    assert [float(o["triggerPrice"]) for o in ex.stops()] == [100.1] and not any("手動處理" in m for m in sink)


# ---------- 3. 倉位清單漏了合約 ----------
OTHER = [{"symbol": "BTCUSDT", "positionSide": "LONG", "positionAmt": "0"}]


def omitted(tmp_path, clock, status="SETTLING"):
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    ex.status["XUSDT"] = status
    ex.fault = lambda m, p, q: reply(200, OTHER) if p.endswith("/positionRisk") else None
    return tr, ex, sink, pos


def test_position_amount_tells_missing_row_from_zero(clock):
    from test_stress_client import FakeBinance
    ex = FakeBinance(clock)
    c = client(ex)
    assert c.position_amount("XUSDT", "LONG") == 0.0
    ex.fault = lambda m, p, q: reply(200, OTHER)
    assert c.position_amount("XUSDT", "LONG") is None and c.position_amount("BTCUSDT", "LONG") == 0.0


def test_missing_row_never_cancels_a_live_stop(tmp_path, clock):
    tr, ex, sink, pos = omitted(tmp_path, clock)
    old = pos["stop_id"]
    manage(tr, clock, 60, gap=30)
    assert tr.store.positions and not tr.store.ledger and [o["algoId"] for o in ex.stops()] == [old]
    assert not ex.sent("DELETE", "algoOrder")


def test_missing_row_with_dead_orders_is_booked_only_after_minutes(tmp_path, clock):
    tr, ex, sink, pos = omitted(tmp_path, clock)
    ex.pos.clear()
    for a in ex.algo.values():
        if a["algoStatus"] == "NEW":
            a["algoStatus"] = "EXPIRED"
    manage(tr, clock, 20, gap=10)
    assert tr.store.positions and not tr.store.ledger
    manage(tr, clock, 20, gap=10)
    assert not tr.store.positions and tr.store.ledger[-1]["close_reason"] == "settled"


def test_missing_row_while_the_contract_is_trading_is_not_settled(tmp_path, clock):
    tr, ex, sink, pos = omitted(tmp_path, clock, status="TRADING")
    real = ex.fault
    ex.fault = lambda m, p, q: err(-4108) if m == "POST" else real(m, p, q)
    for a in ex.stops():
        a["algoStatus"] = "EXPIRED"
    manage(tr, clock, 30)
    assert tr.store.positions and not tr.store.ledger and "settle_omit_at" not in pos


# ---------- 4. 備份裡的進場記錄 ----------
def restored(tmp_path, clock, before_restart, maker=False):
    """備份是在進場單送出前存的（含 entering）；before_restart(tr, ex) 之後狀態檔不見、用備份重開。"""
    tr, ex, sink = setup(tmp_path, clock, maker=maker)
    snap = []

    def f(m, path, q):
        if m == "POST" and path.endswith("/order") and not snap:
            snap.append((tmp_path / "live.json").read_text())
    ex.fault = f
    tr.try_open(signal())
    ex.fault = None
    assert json.loads(snap[0])["entering"]
    before_restart(tr, ex)
    for p in tmp_path.glob("live.json*"):
        p.unlink()
    (tmp_path / "live.json.bak-20261019").write_text(snap[0])
    clock.now += 60
    out, venue, data = [], client(ex), BinanceFutures(session=ex)
    new = Trader(tr.cfg, data, LiveBroker(venue, data, tr.cfg), Notifier("test", sink=out), tr.filters)
    ex.calls.clear()
    return new, ex, out


def finish_trade(tr, ex, clock):
    (pos,) = tr.store.positions.values()
    manage(tr, clock)
    ex.px["XUSDT"] = 104.05
    ex.trigger(ex.algo[pos["tp_ids"][0]])
    manage(tr, clock, 2)
    ex.trigger(ex.stops()[0])
    ex.px["XUSDT"] = 100.05
    manage(tr, clock, 2)
    assert not tr.store.positions and ex.live() == 0
    ex.px["XUSDT"] = 102.0


@pytest.mark.parametrize("sibling", [False, True])
def test_finished_trade_in_a_backup_is_not_revived(tmp_path, clock, sibling):
    def go(tr, ex):
        finish_trade(tr, ex, clock)
        if sibling:                                       # 後來開的另一張，備份裡也沒有
            tr.try_open(signal(interval="4H", risk=4.0))
    tr, ex, sink = restored(tmp_path, clock, go)
    live, stops = ex.live(), [o["algoId"] for o in ex.stops()]
    manage(tr, clock, 6)
    assert not [c for c in ex.calls if c[1] in ("POST", "DELETE")]
    assert not tr.store.entering and not tr.store.positions and not tr.store.ledger
    assert ex.live() == live and [o["algoId"] for o in ex.stops()] == stops
    assert sum("不接手" in m for m in sink) == 1


def test_open_trade_in_a_backup_is_still_adopted(tmp_path, clock):
    tr, ex, sink = restored(tmp_path, clock, lambda tr, ex: None)
    manage(tr, clock, 3)
    (pos,) = tr.store.positions.values()
    assert pos["remaining"] == pytest.approx(0.625) and len(ex.stops()) == 1 and all(pos["tp_ids"])
    assert not ex.sent("POST", "rder")


def test_resting_entry_in_a_backup_is_still_adopted(tmp_path, clock):
    tr, ex, sink = restored(tmp_path, clock, lambda tr, ex: None, maker=True)
    manage(tr, clock, 1)
    (o,) = ex.orders.values()
    ex.fill(o, float(o["origQty"]), 100.0)
    manage(tr, clock, 2)
    assert len(tr.store.positions) == 1 and protected(ex) and not tr.store.entering


# ---------- 其他 ----------
def test_rejection_after_an_unknown_stop_is_still_unknown(clock):
    from test_stress_client import FakeBinance
    ex = FakeBinance(clock)
    c = client(ex)
    c.market_order("XUSDT", "BUY", "LONG", "1", "e")
    ex.not_indexed = 60
    answers = [Lost(requests.ConnectionError("reset")), err(-2022)]
    ex.fault = lambda m, p, q: answers.pop(0) if m == "POST" and answers else None
    with pytest.raises(OrderUnknown):
        c.conditional_order("XUSDT", "SELL", "LONG", "STOP_MARKET", "96.00", quantity="1", client_id="s1")


def test_full_disk_is_reported_even_when_banned(tmp_path, clock):
    tr, ex, sink, a, b = two(tmp_path, clock)
    ex.fault = lambda m, p, q: err(-1003, "banned", 418)

    def full():
        raise OSError(28, "No space left on device")
    tr.store.save = full
    with pytest.raises(OSError):
        manage(tr, clock, 1)
