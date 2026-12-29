"""幣安在程式執行期間改價格 / 數量單位：重抓規格後照新單位重送，舊止損在新的掛上之前不能撤。
也測不該觸發的情況：規格沒變、規格抓不到時，照原本的流程走。"""
import pandas as pd
import pytest
import requests
from test_stress_client import Lost, clock, err, manage, once, protected, setup, signal  # noqa: F401（clock 是 fixture）

from denny_quant.signals.strategy import LONG, SHORT


def info_calls(ex):
    return len(ex.sent("GET", "exchangeInfo"))


def after_tp1(tmp_path, clock, side=LONG, **kw):
    """開倉、TP1 剛成交、程式還沒處理。"""
    tr, ex, sink = setup(tmp_path, clock, **kw)
    tr.try_open(signal(side))
    (pos,) = tr.store.positions.values()
    ex.px["XUSDT"] = 104.05 if side == LONG else 95.95
    ex.trigger(ex.algo[pos["tp_ids"][0]])
    return tr, ex, sink, pos


def test_dust_below_the_new_step_is_reported_and_the_rest_is_managed_to_the_end(tmp_path, clock):
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    ex.step = "0.01"                                   # 剩 0.469：0.46 可以交易，0.009 是零頭
    manage(tr, clock, 2)
    assert pos["remaining"] == pytest.approx(0.46) and [o["quantity"] for o in ex.stops()] == ["0.46"]
    assert sum("0.009 不足新的數量單位" in m for m in sink) == 1
    (stop,) = ex.stops()
    ex.trigger(stop)
    manage(tr, clock, 2)
    assert not tr.store.positions and not ex.stops() and ex.live() == pytest.approx(0.009)


def test_whole_position_below_the_new_step_keeps_the_old_stop(tmp_path, clock):
    """剩下的整個不到新的一個單位：掛不了新止損，舊止損絕對不能撤，也不能記成已平倉。"""
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    old = ex.stops()[0]["algoId"]
    ex.step = "1"
    manage(tr, clock, 10)
    assert [o["algoId"] for o in ex.stops()] == [old] and tr.store.positions
    assert sum("請到幣安手動處理" in m for m in sink) == 1
    ex.trigger(ex.stops()[0])                          # 舊止損之後成交：照常結案
    manage(tr, clock, 2)
    assert not tr.store.positions and ex.live() == 0


@pytest.mark.parametrize("side,want", [(LONG, 100.5), (SHORT, 99.5)])
def test_stop_is_rounded_to_the_protective_side(tmp_path, clock, side, want):
    """保本價 100.1 / 99.9，新單位 0.5：四捨五入會變成 100.0（虧手續費），要往保護的方向取整。"""
    tr, ex, sink, pos = after_tp1(tmp_path, clock, side)
    ex.tick = "0.5"
    manage(tr, clock, 2)
    assert [float(o["triggerPrice"]) for o in ex.stops()] == [want]
    assert any("往保護的方向取整" in m for m in sink)


@pytest.mark.parametrize("broken", [True, False], ids=["exchangeInfo壞掉", "規格沒變"])
def test_no_resend_when_the_rules_did_not_change(tmp_path, clock, broken):
    """被拒但規格抓不到 / 沒變：不重送，照原本的流程（撤舊的再掛，不行就平掉），管理迴圈不能當掉。"""
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    ex.calls.clear()

    def fault(m, p, q):
        if broken and p.endswith("/exchangeInfo"):
            return err(-1000, "unknown")
        return err(-1111) if m == "POST" and p.endswith("/algoOrder") else None
    ex.fault = fault
    manage(tr, clock, 2)
    assert len(ex.sent("POST", "/algoOrder")) == 2     # 和以前一樣：掛一次、撤掉舊的再掛一次
    assert info_calls(ex) == 1
    assert not tr.store.positions and ex.live() == 0


def test_banned_while_refreshing_keeps_the_old_stop(tmp_path, clock):
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    old = ex.stops()[0]["algoId"]
    ex.tick = "0.5"
    ex.fault = once("GET", "/exchangeInfo", err(-1003, "banned", 418))
    manage(tr, clock)
    assert [o["algoId"] for o in ex.stops()] == [old]
    manage(tr, clock, 10)                              # 解封後照新單位移過去
    assert len(ex.stops()) == 1 and ex.stops()[0]["algoId"] != old


def test_other_rejections_do_not_fetch_the_rules(tmp_path, clock):
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    ex.calls.clear()
    ex.fault = once("POST", "/algoOrder", err(-2021))
    manage(tr, clock)
    assert info_calls(ex) == 0


@pytest.mark.parametrize("maker", [False, True], ids=["market", "limit"])
def test_entry_is_resized_for_the_new_step_and_sent_once(tmp_path, clock, maker):
    tr, ex, sink = setup(tmp_path, clock, maker=maker)
    ex.step = "0.1"
    tr.try_open(signal())
    (o,) = [o for o in ex.orders.values() if (o["side"] == "BUY")]
    assert float(o["origQty"]) == pytest.approx(0.6) and len(tr.store.positions) == 1
    assert not any("開倉失敗" in m for m in sink)


def test_entry_that_no_longer_fits_the_risk_is_skipped(tmp_path, clock):
    """新的最小數量太大：照風險上限不做，不能硬下。"""
    tr, ex, sink = setup(tmp_path, clock)
    ex.step = "10"
    tr.try_open(signal())
    assert not ex.orders and not tr.store.positions and not tr.store.entering and "超過上限" in sink[-1]


def test_step_change_between_entry_fill_and_stop(tmp_path, clock):
    """進場成交後、掛止損前規格變了：止損照新單位掛上，止盈合計不超過止損的數量。"""
    tr, ex, sink = setup(tmp_path, clock)
    real = ex.fill

    def fill(o, qty, price):
        real(o, qty, price)
        ex.step, ex.tick = "0.1", "0.5"
    ex.fill = fill
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    assert [o["quantity"] for o in ex.stops()] == ["0.6"] and pos["remaining"] == pytest.approx(0.6)
    tps = [o for o in ex.algo.values() if o["type"] != "STOP_MARKET"]
    assert len(tps) == 3 and sum(float(o["quantity"]) for o in tps) <= 0.6 + 1e-9
    manage(tr, clock, 3)
    assert len(ex.stops()) == 1


@pytest.mark.parametrize("maker", [False, True], ids=["market", "limit"])
def test_missing_take_profit_is_replaced_with_the_new_units(tmp_path, clock, maker):
    tr, ex, sink = setup(tmp_path, clock)
    tr.cfg.maker_tp = tr.broker.cfg.maker_tp = maker
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    stop = ex.stops()[0]["algoId"]
    (ex.orders if maker else ex.algo)[pos["tp_ids"][0]]["status" if maker else "algoStatus"] = "CANCELED"
    ex.step = "0.01"
    manage(tr, clock, 2)
    new = (ex.orders if maker else ex.algo)[pos["tp_ids"][0]]
    assert float(new["origQty" if maker else "quantity"]) == pytest.approx(0.15)
    assert [o["algoId"] for o in ex.stops()] == [stop] and protected(ex)   # 舊止損蓋著全部，不必動


def test_market_close_uses_the_new_step(tmp_path, clock):
    """時間出場的市價平倉也照新單位；平完止損、止盈都撤掉。"""
    tr, ex, sink = setup(tmp_path, clock)
    tr.try_open(signal())
    (pos,) = tr.store.positions.values()
    pos["exit_at"] = 1
    pos["signal"]["exit"]["max_bars"] = 1
    ex.step = "0.1"
    manage(tr, clock, 2)
    assert not tr.store.positions and not ex.stops() and ex.live() == pytest.approx(0.025)
    assert any("0.025 不足新的數量單位" in m for m in sink)


def test_hourly_audit_refreshes_the_rules_and_survives_a_failure(tmp_path, clock):
    tr, ex, sink = setup(tmp_path, clock)
    ex.tick = "0.1"
    clock.now += 4000
    ex.fault = lambda m, p, q: err(-1000) if p.endswith("/exchangeInfo") else None
    tr.step_audit(pd.Timestamp(clock.now, unit="s", tz="UTC"))
    assert tr.filters["XUSDT"].tick == 0.01
    ex.fault = None
    clock.now += 4000
    tr.step_audit(pd.Timestamp(clock.now, unit="s", tz="UTC"))
    assert tr.filters["XUSDT"].tick == 0.1


@pytest.mark.parametrize("closed_by_hand", [False, True])
def test_dust_adds_up_to_whole_units_and_is_protected_again(tmp_path, clock, closed_by_hand):
    """規格改之前掛的止盈照舊數量成交，每次又多出零頭：累積滿一個單位就加回來，不能越積越多都沒有止損。
    零頭已經手動平掉的話不能加回來。"""
    tr, ex, sink, pos = after_tp1(tmp_path, clock)
    ex.step = "0.05"
    manage(tr, clock, 2)
    assert pos["remaining"] == pytest.approx(0.45) and pos["dust"] == pytest.approx(0.019)
    if closed_by_hand:
        ex.pos[("XUSDT", LONG)] -= 0.019
    for n, px in ((1, 112.05), (2, 120.05)):
        ex.px["XUSDT"] = px
        ex.trigger(ex.algo[pos["tp_ids"][n]])
        manage(tr, clock, 2)
        assert len(ex.stops()) == 1
    # 0.469 − 0.156 × 2 = 0.157；手動平掉 0.019 後是 0.138
    want = 0.10 if closed_by_hand else 0.15
    assert pos["remaining"] == pytest.approx(want) and float(ex.stops()[0]["quantity"]) == pytest.approx(want)
    assert closed_by_hand or ex.live() - want < 0.05


def test_unknown_entry_adopted_after_the_rules_changed(tmp_path, clock):
    """進場結果不明，追查期間規格改了、每小時重抓也換了新規格：接手時照送單當時的單位記，再換成新單位掛止損。"""
    tr, ex, sink = setup(tmp_path, clock)

    def fault(m, p, q):  # 送出後連線斷掉，查單也查不到
        if p.endswith("/order"):
            return Lost(requests.ConnectionError("reset")) if m == "POST" else err(-1000)
    ex.fault = fault
    tr.try_open(signal())
    assert tr.store.entering and not tr.store.positions and ex.live() == pytest.approx(0.625)
    ex.step, ex.fault = "0.1", None
    clock.now += 4000
    tr.step_audit(pd.Timestamp(clock.now, unit="s", tz="UTC"))
    assert tr.filters["XUSDT"].step == 0.1
    manage(tr, clock, 3)
    (pos,) = tr.store.positions.values()
    assert pos["remaining"] == pytest.approx(0.6) and [o["quantity"] for o in ex.stops()] == ["0.6"]
    assert pos["dust"] == pytest.approx(0.025)
