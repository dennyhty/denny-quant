"""同幣同向兩張單共用一個倉位：一張出場時，幣安把另一張的止盈單也取消（2026-12-27 實盤 UNI）。"""
import pandas as pd
import pytest
from test_trader import T0, FakeExchange, candles, make_maker, make_signal

from denny_quant.trader.binance import BinanceError

KEY = ("XUSDT", "LONG")


class SharedExchange(FakeExchange):
    """掛著的限價平倉單加起來不能超過合併倉位，超過的新單以 -2022 拒絕。"""
    rejected = 0

    def limit_order(self, symbol, side, ps, quantity, price, client_id, tif="GTX"):
        if (side == "BUY") != (ps == "LONG"):
            resting = sum(o["qty"] - o["executedQty"] for o in getattr(self, "orders", {}).values()
                          if o["status"] in ("NEW", "PARTIALLY_FILLED") and o["side"] == side)
            if resting + float(quantity) > self.pos.get(KEY, 0.0) + 1e-9:
                self.rejected += 1
                raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
        return super().limit_order(symbol, side, ps, quantity, price, client_id, tif)


def two_positions(tmp_path):
    """keep 先開（每輪先被管理）、gone 後開；都已進場、止損止盈都掛好。"""
    ex = SharedExchange(df=candles([(101, 99, 100)] * 3))
    tr, sink, _ = make_maker(tmp_path, ex)
    for k, sig in enumerate((make_signal(interval="4H"), make_signal(interval="2H"))):
        tr.try_open(sig)
        entry = next(i for i, o in ex.orders.items() if o["side"] == "BUY" and o["status"] == "NEW")
        ex.fill_limit(entry)
        tr.step_manage(T0 + pd.Timedelta(minutes=1 + k))
    keep, gone = tr.store.positions.values()
    assert keep["interval"] == "4H" and all(keep["tp_ids"]) and all(gone["tp_ids"])
    return ex, tr, sink, keep, gone


def test_tp_cancelled_by_sibling_exit_is_replaced_within_seconds(tmp_path):
    ex, tr, sink, keep, gone = two_positions(tmp_path)
    stop = keep["stop_id"]
    ex.trigger("STOP_MARKET", oid=gone["stop_id"])        # 另一張止損，它的止盈還掛著、佔住倉位
    ex.orders[keep["tp_ids"][0]]["status"] = "EXPIRED"    # 幣安把這張的止盈取消
    tr.step_manage(T0 + pd.Timedelta(minutes=5))
    assert ex.rejected == 1 and list(tr.store.positions) == [keep["id"]]
    assert tr._needs_retry(keep)                          # 不等一小時
    assert not any("補掛失敗" in m for m in sink)
    tr.step_manage(T0 + pd.Timedelta(minutes=5, seconds=5))
    new = keep["tp_ids"][0]
    assert ex.orders[new]["status"] == "NEW" and ex.orders[new]["qty"] == pytest.approx(keep["slices"][0])
    assert any("TP1 止盈單不見了，已補掛" in m for m in sink)
    assert keep["stop_id"] == stop and stop in ex.algo and not tr._needs_retry(keep)


def test_tp_blocked_for_good_still_alerts_and_backs_off(tmp_path):
    """另一張單一直在、倉位一直被佔住：不能無限快速重試，也不能不通知。"""
    from denny_quant.trader.bot import SHARED_TP_TRIES
    ex, tr, sink, keep, gone = two_positions(tmp_path)
    ex.orders[keep["tp_ids"][0]]["status"] = "EXPIRED"
    ex.pos[KEY] -= 0.4                                    # 有人在外面平掉一部分：剩下的位置不夠掛
    for k in range(SHARED_TP_TRIES + 4):
        tr.step_manage(T0 + pd.Timedelta(minutes=5, seconds=5 * k))
    assert ex.rejected == SHARED_TP_TRIES + 1
    assert sum("補掛失敗" in m for m in sink) == 1 and not tr._needs_retry(keep)
    assert keep["stop_id"] in ex.algo
