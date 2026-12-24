"""進場成交後止損掛不上、市價平倉也沒成功：這張單要留在記錄裡繼續處理，不能只推播就不管。"""
import pytest
from test_close_rejected import NOW, ThinBook
from test_trader import make_signal, make_trader

from denny_quant.trader.binance import BinanceError
from denny_quant.trader.bot import Config, LiveBroker, Trader

KEY = ("XUSDT", "LONG")


class NoStop(ThinBook):
    """stop_err：掛止損時要丟的錯（None = 正常）。"""
    stop_err = BinanceError(400, -1111, "Precision is over the maximum defined.")

    def conditional_order(self, symbol, side, ps, kind, trigger, quantity=None, client_id=None):
        if kind == "STOP_MARKET" and self.stop_err:
            raise self.stop_err
        return super().conditional_order(symbol, side, ps, kind, trigger, quantity, client_id)


def setup(tmp_path, close, maker=False):
    ex = NoStop(price=100.0)
    ex.close = close
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=maker, maker_tp=maker)), ex)
    tr.try_open(make_signal())
    return ex, tr, sink


def only(tr):
    return next(iter(tr.store.positions.values()))


def test_market_entry_is_tracked_and_closed_later(tmp_path):
    ex, tr, sink = setup(tmp_path, "reject")
    pos = only(tr)
    assert pos["stop_id"] is None and pos["remaining"] == pytest.approx(ex.positions()[KEY])
    assert "目前沒有止損" in sink[-1] and not any("已開倉" in m for m in sink)
    tr.step_manage(NOW)
    assert tr._urgent == 1 and tr.store.positions     # 還是不行：幾秒後再試
    ex.px, ex.close, ex.stop_err = 95.0, "ok", None   # 價格已越過止損：平掉
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo
    assert tr.store.ledger[-1]["pnl_source"] == "fills" and tr.store.ledger[-1]["r"] < 0


def test_stop_works_on_retry_then_trade_goes_on_with_all_tps(tmp_path):
    ex, tr, sink = setup(tmp_path, "reject")
    ex.stop_err, ex.close = None, "ok"
    tr.step_manage(NOW)
    assert [o["trigger"] for o in ex.stops()] == [pytest.approx(96.0)] and tr._urgent == 0
    assert "止損已掛在 96" in sink[-1]
    tps = sorted(o["trigger"] for o in ex.algo.values() if o["type"] == "TAKE_PROFIT_MARKET")
    assert tps == pytest.approx([104.0, 112.0, 120.0])


def test_partial_close_after_failed_stop_keeps_the_rest(tmp_path):
    ex, tr, sink = setup(tmp_path, 0.05)
    pos = only(tr)
    assert pos["remaining"] == pytest.approx(0.575) == pytest.approx(ex.positions()[KEY])
    assert not any("已市價平倉" in m for m in sink)
    ex.stop_err, ex.close, ex.px = None, "ok", 95.0
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and tr.store.ledger[-1]["pnl_source"] == "fills"


def test_unknown_close_that_did_fill_never_touches_the_sibling(tmp_path):
    """平倉其實成交了但沒收到回應：先查單，不能替已經平掉的數量再掛止損，也不能再平一次。"""
    ex, tr, sink = setup(tmp_path, "unknown")
    ex.pos[KEY] = ex.pos.get(KEY, 0.0) + 1.0          # 同幣同向的另一張單
    ex.stop_err, ex.close = None, "ok"
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.algo and ex.positions()[KEY] == pytest.approx(1.0)


def test_unknown_close_that_did_not_fill_is_still_handled(tmp_path):
    ex, tr, sink = setup(tmp_path, "reject")
    only(tr)["pending_close"] = "never-arrived"
    ex.stop_err, ex.close = None, "ok"
    tr.step_manage(NOW)
    assert ex.stops() and "pending_close" not in only(tr)


def test_unknown_close_then_price_recovers_does_not_leave_a_ghost_stop(tmp_path):
    """審查發現的舊漏洞：移止損時平倉結果不明（其實成交），下一輪價格回來，會替不存在的數量掛止損。"""
    ex = ThinBook(price=100.0)
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    ex.pos[KEY] += 1.0
    ex.px = 102.0
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    ex.trigger("TAKE_PROFIT_MARKET", 0)
    ex.close = "unknown"
    tr.step_manage(NOW)
    ex.close, ex.px = "ok", 108.0
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.algo and ex.positions()[KEY] == pytest.approx(1.0)


def test_limit_entry_is_tracked_too(tmp_path):
    ex, tr, sink = setup(tmp_path, "reject", maker=True)
    pos = only(tr)
    ex.fill_limit(pos["pending"]["order"])
    tr.step_manage(NOW)
    assert tr.store.positions and not pos.get("pending") and pos["stop_id"] is None and tr._urgent == 1
    assert "目前沒有止損" in sink[-1] and not any("進場 0.625" in m for m in sink)
    ex.stop_err, ex.close = None, "ok"
    tr.step_manage(NOW)
    assert [o["trigger"] for o in ex.stops()] == [pytest.approx(96.0)]


def test_survives_restart(tmp_path):
    ex, tr, sink = setup(tmp_path, "unknown")
    tr2 = Trader(tr.cfg, ex, tr.broker, tr.notify, tr.filters)
    ex.stop_err, ex.close = None, "ok"
    tr2.broker.reconcile(tr2.store, tr2.notify)       # 平倉結果還沒查清楚，不能先掛止損
    assert not ex.algo
    tr2.step_manage(NOW)
    assert not tr2.store.positions and not ex.positions()


def test_stop_keeps_failing_then_position_is_closed(tmp_path):
    ex, tr, sink = setup(tmp_path, "reject")
    ex.close = "ok"                                   # 止損還是掛不上，但可以平倉了
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and tr.store.ledger[-1]["pnl_source"] == "fills"


def test_restart_before_retry_still_places_tps(tmp_path):
    ex, tr, sink = setup(tmp_path, "reject")
    tr2 = Trader(tr.cfg, ex, tr.broker, tr.notify, tr.filters)
    ex.stop_err, ex.close = None, "ok"
    tr2.broker.reconcile(tr2.store, tr2.notify)
    tr2.step_manage(NOW)
    assert len(ex.stops()) == 1 and len(ex.algo) == 4 and tr2._urgent == 0


@pytest.mark.parametrize("close", ["reject", "ok", 0.05])
def test_unknown_first_stop_that_is_live_is_adopted_not_doubled(tmp_path, close):
    class Lost(NoStop):
        stop_err, cids = None, {}

        def conditional_order(self, *a, client_id=None, **k):
            r = super().conditional_order(*a, client_id=client_id, **k)
            if client_id.endswith("s0"):
                self.cids = {client_id: r["algoId"]}
                raise OrderUnknown("逾時")
            return r

        def algo_order_by_client(self, cid):
            if cid not in self.cids:
                raise BinanceError(400, -2013, "Order does not exist.")
            return {"algoId": self.cids[cid]}
    ex = Lost(price=100.0)
    ex.close = close
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=False, maker_tp=False)), ex)
    tr.try_open(make_signal())
    ex.close = "ok"
    tr.step_manage(NOW)
    if close == "ok":                                 # 已平倉：留下的止損單要取消
        assert not tr.store.positions and not ex.algo and not ex.positions()
    else:
        assert len(ex.stops()) == 1 and len(ex.algo) == 4 and tr._urgent == 0
        assert ex.stops()[0]["qty"] == pytest.approx(ex.positions()[KEY]) == pytest.approx(only(tr)["remaining"])


def test_canceled_entry_waiting_for_close_is_urgent():
    assert Trader._needs_retry({"pending": {"canceled": {"status": "CANCELED"}}})
    assert not Trader._needs_retry({"pending": {"order": 1}})
