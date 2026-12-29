"""合約被交易所結算後的結案條件，和 K 線逾時 / 過期時的持倉管理。只用 test_stress_client 的假幣安。"""
import threading

import pandas as pd
import pytest
import requests
from test_stress_client import T0, clock, err, manage, reply, setup, signal  # noqa: F401（clock 是 fixture）

import denny_quant.trader.bot as botmod
from denny_quant.trader.binance import BinanceError

KEY = ("XUSDT", "LONG")


def halted(tmp_path, clock, flat=True, two=False):
    """開倉後合約停止交易、掛單全部失效；flat=False：倉位還在。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    if two:
        tr.try_open(signal(interval="4H", risk=5.0))
    manage(tr, clock)
    if flat:
        ex.pos.clear()
    ex.status["XUSDT"] = "SETTLING"
    for a in ex.algo.values():
        a["algoStatus"] = "EXPIRED"
    sink.clear()
    return tr, ex, sink


# ---------- 合約結算 ----------
def test_not_booked_while_the_exchange_still_shows_quantity(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock, flat=False)
    manage(tr, clock, 60)
    assert len(tr.store.positions) == 1 and not tr.store.ledger
    assert sum("不能確認倉位已經結算" in m and "警報" not in m for m in sink) == 1
    ex.pos.clear()
    manage(tr, clock, 2)
    assert not tr.store.positions and tr.store.ledger[-1]["close_reason"] == "settled"


@pytest.mark.parametrize("answer", [
    reply(200, []), reply(200, ""), reply(200, {"msg": "?"}), err(-1000, status=503), requests.ReadTimeout("x"),
    reply(200, [{"symbol": "XUSDT", "positionSide": "LONG"}])], ids=["empty", "blank", "dict", "503", "timeout", "no_amount"])
def test_not_booked_when_the_position_query_is_not_conclusive(tmp_path, clock, answer):
    tr, ex, sink = halted(tmp_path, clock)
    ex.fault = lambda m, p, q: answer if p.endswith("/positionRisk") else None
    manage(tr, clock, 10)
    assert len(tr.store.positions) == 1 and not tr.store.ledger
    assert sum("不能確認倉位已經結算" in m and "警報" not in m for m in sink) == 1
    ex.fault = None
    manage(tr, clock, 2)
    assert not tr.store.positions


def test_flat_must_be_confirmed_in_two_consecutive_rounds(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock)
    manage(tr, clock)
    assert tr.store.positions and tr._urgent                  # 第一次只記下來，幾秒後再確認
    ex.pos[KEY] = 0.625
    manage(tr, clock)
    ex.pos.clear()
    manage(tr, clock)
    assert tr.store.positions
    manage(tr, clock)
    assert not tr.store.positions


def test_flat_with_another_rejection_is_not_a_settlement(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock)
    ex.status["XUSDT"] = "TRADING"
    ex.fault = lambda m, p, q: err(-4131) if m == "POST" else None
    manage(tr, clock, 10)
    assert len(tr.store.positions) == 1 and not any("結算" in m for m in sink)


def test_estimated_settlement_is_labelled(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock)
    ex.fault = lambda m, p, q: reply(200, {"symbol": "XUSDT", "markPrice": "98"}) if p.endswith("/premiumIndex") else None
    manage(tr, clock, 2)
    row = tr.store.ledger[-1]
    assert (row["close_reason"], row["price_estimated"], row["pnl_source"]) == ("settled", True, "estimate")
    assert row["pnl"] == pytest.approx(-2 * 0.625, abs=0.1)
    assert any("已被交易所結算" in m and "標記價格 98" in m and "估算" in m for m in sink)


def test_no_price_anywhere_uses_the_stop_and_says_so(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock)
    manage(tr, clock, 2)
    assert tr.store.ledger[-1]["price_estimated"] and tr.store.ledger[-1]["r"] < -0.9
    assert any("查不到任何市價" in m for m in sink)


def test_price_outage_waits_instead_of_guessing(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock)
    ex.fault = lambda m, p, q: requests.ReadTimeout("x") if p.endswith("/premiumIndex") else None
    manage(tr, clock, 4)
    assert tr.store.positions and not tr.store.ledger
    ex.fault = lambda m, p, q: reply(200, {"markPrice": "98"}) if p.endswith("/premiumIndex") else None
    manage(tr, clock)
    assert not tr.store.positions


def trade(clock, qty, price, oid=9001, **kw):
    return {"orderId": oid, "qty": str(qty), "price": str(price), "side": "SELL", "positionSide": "LONG",
            "time": int(clock.now * 1000), "commission": "0", "commissionAsset": "USDT", **kw}


def test_settlement_trades_give_the_real_price(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock)
    t = trade(clock, 0.625, 97.0)
    old = trade(clock, 0.1, 50.0, 9000, time=int((clock.now - 7200) * 1000))   # 更早以前的單：不算
    ex.trades[None], ex.trades[9001] = [old, t], [t]          # None = 不帶 orderId 的查詢
    manage(tr, clock, 2)
    row = tr.store.ledger[-1]
    assert (row["price_estimated"], row["pnl_source"]) == (False, "fills") and row["pnl"] == pytest.approx(-3 * 0.625)
    assert any("結算的成交價 97" in m and "估算" not in m for m in sink)


def test_settlement_trades_of_a_merged_position(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock, two=True)
    total = sum(p["remaining"] for p in tr.store.positions.values())
    ex.trades[None] = [trade(clock, total, 97.0)]
    manage(tr, clock, 2)
    assert not tr.store.positions and [r["price_estimated"] for r in tr.store.ledger] == [False, False]


def test_trades_that_do_not_add_up_are_not_used(tmp_path, clock):
    tr, ex, sink = halted(tmp_path, clock)
    ex.trades[None] = [trade(clock, 0.3, 97.0)]
    manage(tr, clock, 2)
    assert tr.store.ledger[-1]["price_estimated"]


def test_moving_the_stop_on_a_halted_contract_keeps_the_old_stop(tmp_path, clock):
    """TP1 成交後合約暫停、倉位和舊止損都還在：移保本被 -4108 拒絕時不能先撤掉舊止損。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    ex.px["XUSDT"] = 104.0
    ex.trigger(ex.algo[pos["tp_ids"][0]])
    ex.status["XUSDT"] = "SETTLING"
    old = pos["stop_id"]
    manage(tr, clock, 5)
    assert [o["algoId"] for o in ex.stops()] == [old] == [pos["stop_id"]] and not ex.sent("DELETE", "algoOrder")
    ex.status["XUSDT"] = "TRADING"
    manage(tr, clock, 2)
    (stop,) = ex.stops()
    assert float(stop["triggerPrice"]) == pytest.approx(pos["be"], abs=0.01)


# ---------- K 線 ----------
def test_positions_are_managed_while_the_scan_hangs(tmp_path, clock, monkeypatch):
    """掃描的 K 線卡住：掃描還沒結束，不見的止損就要補好。"""
    monkeypatch.setattr(botmod, "SCAN_MANAGE_EVERY", 0.05)
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    ex.stops()[0]["algoStatus"] = "CANCELED"
    done, seen, main = threading.Event(), [], threading.current_thread()
    real = tr._manage_in_scan

    def managed():
        assert threading.current_thread() is main              # 不能和掃描執行緒同時改記錄
        real()
        seen.append(len(ex.stops()))
        done.set()
    tr._manage_in_scan = managed

    def hang(*a):
        assert done.wait(10)
        raise requests.ReadTimeout("x")
    tr.data.klines = hang
    tr.find_signals("2H", T0)
    assert seen and seen[0] == 1


def test_healthy_scan_asks_every_coin_and_does_not_manage_in_between(tmp_path, clock):
    syms = [f"C{i}USDT" for i in range(84)]
    tr, ex, _ = setup(tmp_path, clock, syms)
    tr.symbols = {s: s for s in syms}
    tr._manage_in_scan = lambda: pytest.fail("正常的掃描不必中途管理")
    tr.find_signals("2H", T0)
    assert {c[3]["symbol"] for c in ex.sent("GET", "/klines")} == set(syms)


def test_kline_timeouts_are_waited_for_once_not_per_position(tmp_path, clock):
    tr, ex, _ = setup(tmp_path, clock)
    ex.fault = lambda m, p, q: requests.ReadTimeout("x") if p.endswith("/klines") else None
    br, pos = tr.broker, {"symbol": "XUSDT", "interval": "2H"}
    texts = []
    for _ in range(5):
        with pytest.raises(RuntimeError) as e:
            br._klines(pos, 10)
        texts.append(str(e.value))
    assert len(ex.sent("GET", "/klines")) == 3 and len(set(texts)) == 1   # 一次查詢 = 用戶端重試 3 次
    ex.fault, ex.klines = None, lambda s, q: [[int(T0.timestamp() * 1000), "1", "1", "1", "1", "1"]]
    clock.now += botmod.KLINE_BACKOFF + 1
    assert len(br._klines(pos, 10)) == 1


def test_trailing_stop_waits_for_the_bar_that_just_closed(tmp_path, clock):
    """TP3 之後，剛收盤的那根 K 線還沒出現：不能記成這根查過了，晚一根才移止損。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    ex.px["XUSDT"] = 121.0
    for oid in list(pos["tp_ids"]):
        ex.trigger(ex.algo[oid])
    bar = lambda t, high: [int(t.timestamp() * 1000), "120", str(high), "119", "120", "1"]
    ex.klines = lambda s, q: []
    manage(tr, clock)
    assert pos["tps_hit"] == 3 and pos["stop"] == pytest.approx(112)
    ex.klines = lambda s, q: [bar(T0 - pd.Timedelta(hours=2), 120)]
    clock.now = T0.timestamp() + 7200 + 5
    manage(tr, clock, gap=0)
    assert pos["stop"] == pytest.approx(112)
    ex.klines = lambda s, q: [bar(T0 - pd.Timedelta(hours=2), 120), bar(T0, 130)]
    manage(tr, clock)
    assert pos["stop"] == pytest.approx(122)
    n = len(ex.sent("GET", "/klines"))
    manage(tr, clock, 3)
    assert len(ex.sent("GET", "/klines")) == n               # 查到了就不再每輪查


def test_error_code_is_found_even_if_causes_loop(tmp_path, clock):
    tr, ex, _ = setup(tmp_path, clock)
    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    with pytest.raises(RuntimeError, match="^a$"):
        tr.broker._book_settled({"symbol": "XUSDT"}, a, None, ())
    a.__cause__ = BinanceError(400, -4108, "x")
    pos = {"symbol": "XUSDT", "side": "LONG"}
    with pytest.raises(botmod.PlannedExit):
        tr.broker._book_settled(pos, a, None, ())
    assert pos["settle_seen"]
