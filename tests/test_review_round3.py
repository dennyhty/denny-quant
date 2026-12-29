"""第三輪之後的審查找到的問題：平倉單回應讀不出來時重複送、最小下單量變大、倉位清單漏了合約、備份裡的進場記錄。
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


def time_out(pos):
    pos["exit_at"], pos["signal"]["exit"]["max_bars"] = 1, 1


# ---------- 1. 平倉單回 200 但內容讀不出來：只送一次，不能吃到同幣同向的另一張單 ----------
@pytest.mark.parametrize("lag", [0, 20, 60], ids=["馬上查得到", "20 秒後才查得到", "60 秒後才查得到"])
def test_unreadable_time_exit_is_sent_once_and_leaves_the_sibling(tmp_path, clock, lag):
    tr, ex, sink, kept, gone = two(tmp_path, clock)       # 2H 留著、4H 時間到
    assert (kept["interval"], gone["interval"]) == ("2H", "4H")
    time_out(gone)
    ex.not_indexed = lag
    ex.fault = once("POST", "/order", Lost(reply(200, "")))
    n = len(ex.calls)
    manage(tr, clock, 12, gap=5)
    assert markets(ex, n) == ["0.500"] and ex.live() == pytest.approx(0.625)
    assert list(tr.store.positions.values()) == [kept] and kept["remaining"] == pytest.approx(0.625)
    assert len(ex.stops()) == 1 and protected(ex) and len(tr.store.ledger) == 1


@pytest.mark.parametrize("lag", [0, 20, 60], ids=["馬上查得到", "20 秒後才查得到", "60 秒後才查得到"])
def test_unreadable_market_take_profit_is_sent_once_and_leaves_the_sibling(tmp_path, clock, lag):
    tr, ex, sink, a, b = two(tmp_path, clock)
    ex.algo[a["tp_ids"][0]]["algoStatus"] = "CANCELED"    # TP1 不見了、價格已越過：市價平那一份
    ex.px["XUSDT"] = 104.5
    ex.not_indexed = lag
    ex.fault = once("POST", "/order", Lost(reply(200, "")))
    n = len(ex.calls)
    manage(tr, clock, 13, gap=5)
    assert markets(ex, n) == ["0.156"] and ex.live() == pytest.approx(0.969)
    assert a["tps_hit"] == 1 and a["remaining"] == pytest.approx(0.469) and b["remaining"] == pytest.approx(0.5)
    assert protected(ex)


@pytest.mark.parametrize("executed", [True, False])
def test_unreadable_entry_market_order_is_still_unknown_and_not_resent(tmp_path, clock, executed):
    """對照：平倉的例外不能套到進場的市價單。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.not_indexed = 20
    ex.fault = once("POST", "/order", Lost(reply(200, "")) if executed else reply(200, ""))
    tr.try_open(signal())
    assert tr.store.entering and not tr.store.positions and any("結果不明" in m for m in sink)
    manage(tr, clock, 12, gap=5)
    assert markets(ex) == ["0.625"] and not tr.store.entering
    assert len(tr.store.positions) == (1 if executed else 0) and protected(ex)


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
    assert any("沒有任何記錄對得上" in m and "可能沒有止損" in m for m in sink) == sibling


def test_unexplained_quantity_in_a_backup_is_reported_plainly(tmp_path, clock):
    """成交後、掛止損前就停掉，又從備份還原：不接手，但推播要說清楚有多少倉位沒人管、可能沒有止損。"""
    tr, ex, sink = restored(tmp_path, clock, lambda tr, ex: ex.algo.clear())
    manage(tr, clock, 3)
    assert not [c for c in ex.calls if c[1] in ("POST", "DELETE")] and not tr.store.entering
    (m,) = [m for m in sink if "不接手" in m]
    assert "有 0.625 沒有任何記錄對得上" in m and "可能沒有止損" in m and "人工核對" in m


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
