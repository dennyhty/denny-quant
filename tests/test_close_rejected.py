"""市價平倉被拒 / 只成交一部分時，倉位不能沒有止損（2026-12-24 測試網 UNI：-4131 後 5 分鐘沒止損）。"""
import pandas as pd
import pytest
from test_trader import SHORT, T0, FakeExchange, make_signal, make_trader

from denny_quant.signals.strategy import LONG
from denny_quant.trader.binance import BinanceError, OrderUnknown
from denny_quant.trader.bot import Config, LiveBroker

NOW = T0 + pd.Timedelta(minutes=30)


class ThinBook(FakeExchange):
    """條件單價格已越過就回 -2021（和幣安一樣）；close 控制平倉市價單："ok"、"reject"（-4131）、"unknown"、數字（只成交這麼多）。"""
    close = "ok"
    naked = 0          # 有倉位、沒有止損時又收到平倉單的次數

    def conditional_order(self, symbol, side, ps, kind, trigger, quantity=None, client_id=None):
        d = 1 if ps == "LONG" else -1
        if kind == "STOP_MARKET" and d * (self.px - float(trigger)) <= 0:
            raise BinanceError(400, -2021, "Order would immediately trigger.")
        return super().conditional_order(symbol, side, ps, kind, trigger, quantity, client_id)

    def market_order(self, symbol, side, ps, quantity, client_id, check_first=False):
        if (side == "BUY") == (ps == "LONG") or self.close == "ok":
            return super().market_order(symbol, side, ps, quantity, client_id, check_first)
        self.naked += not self.stops()
        if self.close == "reject":
            raise BinanceError(400, -4131, "The counterparty's best price does not meet the PERCENT_PRICE filter limit.")
        if self.close == "unknown":  # 其實成交了，但程式不知道
            super().market_order(symbol, side, ps, quantity, client_id)
            raise OrderUnknown("逾時")
        r = super().market_order(symbol, side, ps, str(self.close), client_id)
        r["status"] = "EXPIRED"
        return r

    def stops(self):
        return [o for o in self.algo.values() if o["type"] == "STOP_MARKET"]


def opened(tmp_path, side=LONG):
    ex = ThinBook(price=100.0)
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(side=side))
    return ex, tr, sink, next(iter(tr.store.positions.values()))


def two_tps_then_back(ex, side=LONG):
    ex.px = 102.0 if side == LONG else 98.0   # 碰到 TP1、TP2 後，價格已退回 TP1 以內、保本之外
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    ex.trigger("TAKE_PROFIT_MARKET", 0)


@pytest.mark.parametrize("side,be", [(LONG, 100.1), (SHORT, 99.9)])
def test_rejected_close_keeps_a_stop_and_retries_soon(tmp_path, side, be):
    ex, tr, sink, pos = opened(tmp_path, side)
    two_tps_then_back(ex, side)
    ex.close = "reject"
    for i in range(3):  # 一直被拒：每一輪結束時、送平倉單時都要有止損
        tr.step_manage(NOW)
        assert [o["trigger"] for o in ex.stops()] == [pytest.approx(be)] and ex.naked == 0
        assert pos["stop"] == pytest.approx(be) and pos["stop_id"] == ex.stops()[0]["algoId"]
    fails = [m for m in sink if "-4131" in m]
    assert len(fails) == 1 and "止損暫時留在" in fails[0]  # 同樣的錯只推一次，而且寫明有沒有止損
    assert tr._urgent == 3

    ex.close = "ok"
    tr.step_manage(NOW)
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo
    row = tr.store.ledger[-1]
    assert row["pnl_source"] == "fills" and row["pnl"] == pytest.approx(row["pnl_est"])
    assert tr._urgent == 0


def test_old_stop_still_protects_while_close_is_rejected(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    two_tps_then_back(ex)
    ex.close = "reject"
    tr.step_manage(NOW)
    ex.trigger("STOP_MARKET")  # 價格續跌打到保本止損
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo and tr.store.ledger[-1]["pnl"] > 0


def test_price_recovers_moves_the_stop_instead(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    two_tps_then_back(ex)
    ex.close = "reject"
    tr.step_manage(NOW)
    ex.px = 108.0
    tr.step_manage(NOW)
    assert [o["trigger"] for o in ex.stops()] == [104.0] and pos["stop"] == 104.0
    assert pos.get("stop_want") is None and tr._urgent == 0


def test_partial_close_is_not_booked_as_flat(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    two_tps_then_back(ex)
    left = pos["remaining"] - 2 * 0.156
    ex.close = 0.1
    tr.step_manage(NOW)
    assert pos["remaining"] == pytest.approx(left - 0.1) == pytest.approx(ex.positions()[("XUSDT", "LONG")])
    assert ex.stops() and "只成交 0.1" in sink[-1]
    ex.close = "ok"
    tr.step_manage(NOW)
    tr.step_manage(NOW)
    assert not ex.positions() and not ex.algo and tr.store.ledger[-1]["pnl_source"] == "fills"


def test_unknown_close_is_looked_up_not_sent_twice(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    ex.pos[("XUSDT", "LONG")] += 1.0  # 同幣同向還有別的倉位：重複平倉會平到它
    two_tps_then_back(ex)
    ex.close = "unknown"
    tr.step_manage(NOW)
    ex.close = "ok"
    tr.step_manage(NOW)
    tr.step_manage(NOW)
    assert not tr.store.positions and ex.positions()[("XUSDT", "LONG")] == pytest.approx(1.0)


def test_missing_stop_and_rejected_close_says_unprotected_and_retries(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    ex.cancel_conditional(pos["stop_id"])
    ex.px, ex.close = 95.0, "reject"
    tr.step_manage(NOW)
    assert "目前沒有止損" in sink[-1] and tr._urgent == 1
    ex.close = "ok"
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo


def test_time_exit_rejected_puts_the_stop_back(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    pos["exit_at"] = 1
    pos["signal"]["exit"]["max_bars"] = 1
    ex.close = "reject"
    for _ in range(3):
        tr.step_manage(NOW)
        assert [o["trigger"] for o in ex.stops()] == [pytest.approx(96.0)]
    assert len(sink) == 2 and tr._urgent == 3  # 開倉 + 一則失敗，不洗版
    ex.close = "ok"
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo


def test_urgent_retry_waits_seconds_then_backs_off(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)

    class Healthy:
        import threading
        healthy, wake = True, threading.Event()
    t = [T0.timestamp() + 600]
    tr.stream, tr._clock, tr._sleep = Healthy(), lambda: t[0], lambda s: None
    tr.cfg.delist_short = False

    def wait(ev, s):
        t[0] += s
        return False
    tr._wait = wait
    waits = []
    for n in (0, 1, 2, 3, 4, 5, 9):
        tr._urgent, start = n, t[0]
        tr.idle(60.0)
        waits.append(round(t[0] - start))
    assert waits == [300, 5, 10, 20, 40, 60, 60]


def test_time_exit_keeps_the_stop_while_closing(tmp_path):
    """平倉單送出時（被拒、被封 418、止盈撤單斷線）交易所上都要有止損。"""
    ex, tr, sink, pos = opened(tmp_path)
    pos["exit_at"], pos["signal"]["exit"]["max_bars"] = 1, 1
    real = ex.market_order

    def banned(*a, **k):
        raise BinanceError(418, -1003, "banned")
    ex.market_order = banned
    tr.step_manage(NOW)
    assert len(ex.stops()) == 1 and pos["stop_id"] == ex.stops()[0]["algoId"] and tr._urgent == 1
    ex.market_order, ex.close = real, "reject"
    tr.step_manage(NOW)
    assert ex.naked == 0 and "止損暫時留在" in sink[-1]


def test_message_does_not_claim_a_dead_stop(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    ex.cancel_conditional(pos["stop_id"])      # 止損不見了，同一輪 TP1 又成交
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    ex.px, ex.close = 95.0, "reject"           # 保本和原止損都被越過，掛不回去
    tr.step_manage(NOW)
    assert not ex.stops() and "目前沒有止損" in sink[-1] and tr._urgent == 1


def test_ban_without_a_stop_is_announced_once(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    ex.cancel_conditional(pos["stop_id"])

    def banned(*a, **k):
        raise BinanceError(418, -1003, "banned")
    ex.conditional_order = banned
    tr.step_manage(NOW)
    tr.step_manage(NOW)
    assert len([m for m in sink if "目前沒有止損" in m]) == 1


@pytest.mark.parametrize("err", [OrderUnknown("逾時"), BinanceError(400, -1111, "precision")])
def test_failed_replacement_of_missing_stop_retries_soon_without_duplicates(tmp_path, err):
    ex, tr, sink, pos = opened(tmp_path)
    ex.cancel_conditional(pos["stop_id"])
    real, sent = ex.conditional_order, []

    def flaky(*a, **k):
        cid = k["client_id"]
        if cid in sent:                        # 和幣安用戶端一樣：重複 id 查回前一次掛上的那張
            return {"algoId": ex.stops()[0]["algoId"]}
        if isinstance(err, OrderUnknown):      # 其實掛上了
            sent.append(cid)
            real(*a, **k)
        raise err
    ex.conditional_order = flaky
    tr.step_manage(NOW)
    assert pos["stop_id"] is None and tr._urgent == 1
    if not sent:
        ex.conditional_order = real
    tr.step_manage(NOW)
    assert [o["algoId"] for o in ex.stops()] == [pos["stop_id"]] and tr._urgent == 0


# 2026-12-27 測試網 UNI、AVAX：價格已越過新止損、照計畫市價平倉，推播卻寫「管理失敗」
def test_planned_exit_is_not_reported_as_a_failure(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    two_tps_then_back(ex)
    tr.step_manage(NOW)
    assert not ex.positions() and tr._urgent == 1        # 已平掉，幾秒後結算
    assert "已越過要移到的止損 104" in sink[-1] and "已直接市價平掉" in sink[-1]
    assert tr._manage_out.since is None                  # 不算這輪失敗
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.algo
    assert not any("管理失敗" in m or "-2021" in m for m in sink)


def test_partly_filled_planned_exit_says_the_stop_is_still_there(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    two_tps_then_back(ex)
    ex.close = 0.1
    tr.step_manage(NOW)
    assert "管理失敗" not in sink[-1] and "止損暫時留在" in sink[-1] and "自動重試" in sink[-1]
    assert ex.stops() and tr._manage_out.since is not None   # 還沒平完：卡太久仍要提醒


def test_real_failures_are_still_reported_as_failures(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    two_tps_then_back(ex)
    ex.cancel_conditional(pos["stop_id"])                # 沒有止損、又平不掉
    ex.px, ex.close = 95.0, "reject"
    tr.step_manage(NOW)
    assert "管理失敗" in sink[-1] and "目前沒有止損" in sink[-1]


def test_stop_rejected_for_another_reason_is_a_failure(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    ex.px = 104.0
    ex.trigger("TAKE_PROFIT_MARKET", 0)

    def refuse(*a, **k):
        raise BinanceError(400, -1111, "precision")
    ex.conditional_order = refuse
    tr.step_manage(NOW)
    assert not ex.positions() and "管理失敗：止損移不上去，已市價平倉" in sink[-1] and "-1111" in sink[-1]


def test_close_failing_for_another_reason_is_still_a_failure(tmp_path):
    ex, tr, sink, pos = opened(tmp_path)
    two_tps_then_back(ex)

    def denied(*a, **k):
        raise BinanceError(401, -2015, "Invalid API-key, IP, or permissions for action")
    ex.market_order = denied
    tr.step_manage(NOW)
    assert ex.stops() and "管理失敗" in sink[-1] and "-2015" in sink[-1]
