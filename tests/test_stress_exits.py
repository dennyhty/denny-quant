"""出場管理壓力測試（只用假交易所）：止損觸發後市價單沒成交完、合約結算、價格單位變更、日線缺資料、錯誤洗版。
每個情境跑完再多管理幾輪，檢查：交易所倉位 = 記錄的剩餘、每張單剛好一張止損而且數量和方向對、沒有保護時有警報。"""
import pandas as pd
import pytest
import requests
from chaos import Chaos, mismatches, opened
from test_delist_short_live import SETTLE, Feed, at as poll_at, started
from test_delist_short_live import Venue as DelistVenue
from test_new_listing_live import NEW
from test_new_listing_live import make as make_new, now as now_of
from test_new_listing_live import Venue as NewVenue
from test_trader import E_T, SHORT, T0, FakeExchange, engulf_signal, make_engulf, make_signal, w2_klines, w2_open
from test_trader import at as clock_at

from denny_quant.signals import delist_short as ds
from denny_quant.signals.strategy import LONG
from denny_quant.trader.binance import BinanceError, OrderUnknown

NOW = T0 + pd.Timedelta(minutes=30)
DAY = 86_400
SIDES = [(LONG, 1), (SHORT, -1)]


class Venue(Chaos):
    """Chaos 再加：止損觸發後市價單只成交一部分、合約結算、價格單位變更、止損張數上限。"""
    fill_ratio = 1.0       # 止損觸發後的市價單成交多少比例，剩下的被幣安取消（EXPIRED）
    settled = False
    tick = None            # 新的價格單位（None = 沒變）
    max_stops = None

    def trigger(self, kind, n=0, oid=None, fill=None):
        if kind != "STOP_MARKET" or self.fill_ratio >= 1:
            return super().trigger(kind, n, oid, fill)
        o = self.algo.pop(oid or self.stops()[n]["algoId"])
        key = (o["symbol"], o["ps"])
        amt = round(int(round(min(o["qty"], self.pos[key]) * 1000)) * self.fill_ratio) / 1000
        self.pos[key] -= amt
        aid = self._trade(o["ps"], amt, fill or o["trigger"])
        if amt <= 0:
            self.trades[aid] = []
        self.halves = getattr(self, "halves", {})
        self.halves[aid] = {"orderId": aid, "status": "EXPIRED", "executedQty": str(amt), "origQty": str(o["qty"]),
                            "avgPrice": str((fill or o["trigger"]) if amt else 0), "symbol": o["symbol"]}
        self.done[o["algoId"]] = {**o, "algoStatus": "FINISHED", "fill": fill if amt else None, "actualOrderId": aid}

    def order_by_id(self, symbol, oid):
        return getattr(self, "halves", {}).get(oid) or super().order_by_id(symbol, oid)

    def settle(self):
        """合約到期結算：幣安強制平倉、取消所有掛單，之後任何下單都回 -4108。"""
        self.settled = True
        self.pos.clear()
        for oid in list(self.algo):
            self.done[oid] = {**self.algo.pop(oid), "algoStatus": "CANCELED"}
        for o in self.orders.values():
            if o["status"] in ("NEW", "PARTIALLY_FILLED"):
                o["status"] = "CANCELED"

    def _closed(self):
        if self.settled:
            raise BinanceError(400, -4108, "Symbol is on delivering or delivered or settling or closed or pre-trading.")

    def limit_order(self, *a, **k):
        self._closed()
        return super().limit_order(*a, **k)

    def market_order(self, *a, **k):
        self._closed()
        return super().market_order(*a, **k)

    def conditional_order(self, symbol, side, ps, kind, trigger, quantity=None, client_id=None):
        self._closed()
        if self.tick and abs(float(trigger) / self.tick - round(float(trigger) / self.tick)) > 1e-6:
            raise BinanceError(400, -4014, "Price not increased by tick size.")
        if self.max_stops is not None and kind == "STOP_MARKET" and len(self.stops()) >= self.max_stops:
            raise BinanceError(400, -4045, "Reach max stop order limit.")
        return super().conditional_order(symbol, side, ps, kind, trigger, quantity, client_id)


def one(tr):
    assert len(tr.store.positions) == 1
    return next(iter(tr.store.positions.values()))


def rounds(tr, n=5, now=NOW):
    for _ in range(n):
        tr.step_manage(now)


def spec(tick="0.01", step="0.001"):
    return {"symbols": [{"symbol": "XUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT", "filters": [
        {"filterType": "LOT_SIZE", "stepSize": step, "minQty": step, "maxQty": "1000"},
        {"filterType": "PRICE_FILTER", "tickSize": tick}, {"filterType": "MIN_NOTIONAL", "notional": "5"}]}]}


def flat(tr, ex):
    return not tr.store.positions and not ex.positions() and not ex.algo and not ex.open_orders()


# ---------- A. 止損 ----------
@pytest.mark.parametrize("side,d", SIDES)
@pytest.mark.parametrize("ratio", [0.0, 0.4])
def test_stop_triggered_but_market_order_expired_unfilled(tmp_path, side, d, ratio):
    """急跌、盤口太薄：止損觸發（algoStatus FINISHED），送出的市價單卻 EXPIRED，只成交一部分或完全沒成交。
    FINISHED 的意思是「觸發後的單已成交或已取消」，不是全部成交：剩下的倉位還在，不能記成已平倉。"""
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(side=side)], maker_tp=True)
    ex.fill_ratio = ratio
    ex.move(100 - d * 6)
    assert ex.pos[("XUSDT", side)] > 0                # 前提：止損觸發後交易所上真的還有
    ex.fill_ratio = 1.0
    tr.step_manage(NOW)
    left = ex.pos[("XUSDT", side)]
    if not tr.store.positions and left > 0:
        pytest.fail(f"記成已平倉（{tr.store.ledger[-1]['pnl']:.3f} U），交易所上還有 {left:g}，沒有止損也沒人管")
    rounds(tr)
    assert flat(tr, ex) or mismatches(tr, ex, ("XUSDT", side)) == []


@pytest.mark.parametrize("status", ["CANCELED", "EXPIRED", "REJECTED", "SOMETHING_NEW"])
def test_dead_stop_of_any_status_is_replaced(tmp_path, status):
    ex = Venue()
    tr, sink = opened(tmp_path, ex, maker_tp=True)
    oid = one(tr)["stop_id"]
    ex.done[oid] = {**ex.algo.pop(oid), "algoStatus": status}
    rounds(tr)
    assert mismatches(tr, ex) == [] and sum("止損單不見了" in m for m in sink) == 1


@pytest.mark.parametrize("side,d", SIDES)
def test_tick_size_change_does_not_kill_a_winning_trade(tmp_path, side, d):
    """持倉期間幣安把價格單位改大（公告常見）：TP1 後的保本價用舊單位送會被 -4014 拒絕。
    應該照新的單位取整後掛上，不是把還在賺的 3/4 倉位市價平掉。"""
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(side=side)], maker_tp=True)
    ex.tick = 0.5                                      # 保本價 100.1 / 99.9 不是 0.5 的倍數
    ex.exchange_info = lambda: {"symbols": [{"symbol": "XUSDT", "status": "TRADING", "contractType": "PERPETUAL",
                                             "quoteAsset": "USDT", "filters": [
        {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001", "maxQty": "1000"},
        {"filterType": "PRICE_FILTER", "tickSize": "0.5"}, {"filterType": "MIN_NOTIONAL", "notional": "5"}]}]}
    ex.move(100 + d * 5)
    rounds(tr)
    assert tr.store.positions, f"整張被市價平掉：{sink[-2:]}"
    assert len(ex.stops()) == 1


def test_missing_stop_after_tick_change_does_not_stay_naked(tmp_path):
    """止損不見了，補掛又因為價格單位變了一直被 -4014 拒絕：不能永遠沒有止損（要嘛取整掛上，要嘛平掉）。"""
    ex = Venue(price=101.0)
    tr, sink = opened(tmp_path, ex, maker_tp=True)     # 止損 96.96
    ex.tick = 0.1
    # 假交易所原本沒有 exchangeInfo（真的幣安一定有）：沒有它程式無從知道新單位，也不該為了猜而平倉
    ex.exchange_info = lambda: spec(tick="0.1")
    ex.cancel_conditional(one(tr)["stop_id"])
    rounds(tr, 60)
    assert flat(tr, ex) or len(ex.stops()) == 1, f"60 輪後還是沒有止損，總共只推了 {sum('-4014' in m for m in sink)} 則"


def test_max_stop_orders_reached_still_moves_the_stop(tmp_path):
    ex = Venue()
    tr, sink = opened(tmp_path, ex, maker_tp=True)
    ex.max_stops = 1
    ex.move(105)
    rounds(tr)
    assert mismatches(tr, ex) == [] and one(tr)["stop"] == pytest.approx(100.1)


@pytest.mark.parametrize("side,d", SIDES)
def test_hours_of_percent_price_rejects_keep_one_stop_and_one_alert(tmp_path, side, d):
    """TP1、TP2 一次成交、價格又退回 TP1 內，市價平倉連續 3 小時被 -4131 拒絕，價格在兩邊來回。"""
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(side=side)], maker_tp=True)
    ex.move(100 + d * 13)
    ex.px = 100 + d * 2
    ex.plan = {"market": ["4131"] * 10_000}
    before = len(sink)
    for k in range(180):
        ex.px = 100 + d * (2 + (k % 3) * 0.5)          # 都在保本和 TP1 之間
        tr.step_manage(NOW)
        assert len(ex.stops()) == 1 and ex.stops()[0]["qty"] == pytest.approx(ex.pos[("XUSDT", side)])
        assert tr._urgent > 0
    assert sum("-4131" in m for m in sink[before:]) == 1
    ex.plan = {}
    rounds(tr, 2)
    assert flat(tr, ex) and tr.store.ledger[-1]["pnl"] > 0


@pytest.mark.parametrize("side,d", SIDES)
def test_stop_price_oscillates_until_it_can_be_placed(tmp_path, side, d):
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(side=side)], maker_tp=True)
    ex.move(100 + d * 13)
    ex.px = 100 + d * 3
    ex.plan = {"market": ["4131"] * 3}
    rounds(tr, 3)
    ex.px = 100 + d * 6                                 # 回到 TP1 之外：改成掛得上
    rounds(tr)
    p = one(tr)
    assert p["stop"] == pytest.approx(100 + d * 4) and mismatches(tr, ex, ("XUSDT", side)) == [] and tr._urgent == 0


@pytest.mark.parametrize("side,d", SIDES)
@pytest.mark.parametrize("maker", [True, False])
def test_gap_through_every_tp_then_through_the_trailing_stop(tmp_path, side, d, maker):
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(side=side)], maker_tp=maker)
    ex.move(100 + d * 40)                               # 一次穿過 TP1~3
    ex.df = pd.DataFrame({"time": [T0], "high": [140.0], "low": [60.0], "close": [100 + d * 40]})
    rounds(tr)
    p = one(tr)
    assert p["tps_hit"] == 3 and p["stop"] == pytest.approx(100 + d * 12)
    assert mismatches(tr, ex, ("XUSDT", side)) == []
    ex.df = pd.DataFrame({"time": [T0], "high": [140.0], "low": [60.0], "close": [100 + d * 40]})
    later = T0 + pd.Timedelta(hours=2, minutes=1)       # K 線收盤：從最有利價 140 / 60 往回 8
    rounds(tr, 3, later)
    assert p["stop"] == pytest.approx(100 + d * 32) and mismatches(tr, ex, ("XUSDT", side)) == []
    ex.df.loc[0, ["high", "low"]] = [120.0, 90.0]       # 資料變差也不能往回移
    p.pop("trail_checked")
    rounds(tr, 3, later)
    assert p["stop"] == pytest.approx(100 + d * 32)
    ex.move(100 - d * 20)                               # 再一次跳空穿過止損
    rounds(tr, 2, later)
    assert flat(tr, ex) and tr.store.ledger[-1]["pnl_source"] == "fills"


@pytest.mark.parametrize("side,d", SIDES)
def test_trailing_stop_past_the_market_closes(tmp_path, side, d):
    """TP3 後大幅拉回：K 線收盤算出來的追蹤止損已經在市價另一邊，要直接平掉。"""
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(side=side)], maker_tp=True)
    ex.move(100 + d * 21)
    rounds(tr, 1)
    ex.df = pd.DataFrame({"time": [T0], "high": [150.0], "low": [50.0], "close": [100 + d * 20]})
    ex.px = 100 + d * 20                                # 追蹤止損應在 142 / 58
    rounds(tr, 4, T0 + pd.Timedelta(hours=2, minutes=1))
    assert flat(tr, ex) and tr.store.ledger[-1]["pnl"] > 0


@pytest.mark.parametrize("side,d", SIDES)
def test_gap_through_the_stop(tmp_path, side, d):
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(side=side)], maker_tp=True)
    ex.move(100 - d * 30)
    rounds(tr)
    assert flat(tr, ex)
    assert tr.store.ledger[-1]["pnl"] < -30 * 0.6       # 照實際成交價記，不是照止損價


# ---------- 合約結算（永續被下架）----------
def test_vegas_position_force_closed_at_settlement_is_booked(tmp_path):
    """永續合約下架：幣安在結算時強制平倉、取消所有掛單，之後下單都回 -4108。
    交易所上已經沒有倉位：要記帳結案，不能永遠當成「沒有止損的持倉」每分鐘重試、占一個名額。"""
    ex = Venue()
    tr, sink = opened(tmp_path, ex, maker_tp=True)
    ex.settle()
    rounds(tr, 60)
    assert not tr.store.positions, f"60 輪後還卡著：{sink[-1]}"
    assert len(tr.store.ledger) == 1


def test_delist_short_settled_while_the_bot_was_down_is_booked(tmp_path, monkeypatch):
    """下架做空：程式停機錯過「結算前 1 小時平倉」，重開時合約已經結算。"""
    class V(DelistVenue):
        settled = False

        def conditional_order(self, *a, **k):
            if self.settled:
                raise BinanceError(400, -4108, "Symbol is on delivering or delivered or settling or closed or pre-trading.")
            return super().conditional_order(*a, **k)

        def market_order(self, *a, **k):
            if self.settled:
                raise BinanceError(400, -4108, "Symbol is on delivering or delivered or settling or closed or pre-trading.")
            return super().market_order(*a, **k)
    ex = V()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, Feed())
    poll_at(tr, clock, 1_798_100_000_000 + ds.DELAY)
    p = one(tr)
    ex.pos.clear()
    ex.cancel_conditional(p["stop_id"])
    ex.settled, ex.symbols, ex.px = True, [], 60.0
    clock[0] = SETTLE / 1000 + 3600
    for _ in range(20):
        clock[0] += 60
        t = pd.Timestamp(clock[0], unit="s", tz="UTC")
        tr.step_delist_exits(t)
        tr.step_manage(t)
    assert not tr.store.positions, f"卡住：{sink[-1]}"


# ---------- B. 日線吞沒 ----------
CROSS = [(100.5, 93, 95), (97, 95, 96), (101.5, 96, 101)]   # TP1、還在 EMA20 下方、收回 EMA20 上方


def w2_tp1(tmp_path, monkeypatch, rows):
    ex, tr, sink, clock, pos = w2_open(tmp_path, monkeypatch, rows)
    ex.trigger("TAKE_PROFIT_MARKET", oid=pos["tp_ids"][0])
    tr.step_manage(clock_at(clock))
    assert pos["tps_hit"] == 1
    return ex, tr, sink, clock, pos


def test_engulf_stale_daily_klines_do_not_skip_the_exit_for_a_day(tmp_path, monkeypatch):
    """剛過 00:00 查日線，回應還沒有剛收盤的那根：不能記成「這天查過了」，資料到了就要平倉。"""
    ex, tr, sink, clock, pos = w2_tp1(tmp_path, monkeypatch, CROSS[:2])
    clock[0] = E_T.timestamp() + 3 * DAY + 2
    tr.step_manage(clock_at(clock))
    assert tr.store.positions
    ex.df = w2_klines(CROSS + [(101, 100, 100.5)])
    ex.px = 101.0
    for _ in range(60):                                # 一小時後還沒平就是漏了這一天
        clock[0] += 60
        tr.step_manage(clock_at(clock))
    assert not tr.store.positions


def test_engulf_kline_outage_for_days_then_exits(tmp_path, monkeypatch):
    ex, tr, sink, clock, pos = w2_tp1(tmp_path, monkeypatch, CROSS)
    good = ex.klines
    ex.klines = lambda *a, **k: (_ for _ in ()).throw(BinanceError(503, None, "down"))
    n = len(sink)
    for h in range(1, 5 * 24):
        clock[0] = E_T.timestamp() + 3600 + h * 3600
        tr.step_manage(clock_at(clock))
        assert len([o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]) == 1
    assert pos["remaining"] == pytest.approx(ex.positions()[("XUSDT", "SHORT")])
    assert sum("管理失敗" in m and "警報" not in m for m in sink[n:]) == 1
    ex.klines = good
    tr.step_manage(clock_at(clock))
    assert not tr.store.positions and not ex.positions()


def test_engulf_break_even_move_is_retried_while_klines_are_down(tmp_path, monkeypatch):
    """TP1 後移保本那一步斷線，接著日線一直抓不到：保本止損要照樣補移，不能被查日線的錯擋住。"""
    ex, tr, sink, clock, pos = w2_open(tmp_path, monkeypatch, CROSS)
    good, fails = ex.conditional_order, [1]

    def flaky(*a, **k):
        if fails:
            fails.pop()
            raise OrderUnknown("503")
        return good(*a, **k)
    ex.trigger("TAKE_PROFIT_MARKET", oid=pos["tp_ids"][0])
    ex.conditional_order = flaky
    ex.klines = lambda *a, **k: (_ for _ in ()).throw(BinanceError(503, None, "klines down"))
    for _ in range(10):
        clock[0] += 60
        tr.step_manage(clock_at(clock))
    stops = [o["trigger"] for o in ex.algo.values() if o["type"] == "STOP_MARKET"]
    assert stops == [pytest.approx(pos["be"])], f"止損還在 {stops}"


@pytest.mark.parametrize("rows", [[], None])
def test_engulf_empty_or_short_klines_still_hit_the_60_bar_cap(tmp_path, monkeypatch, rows):
    ex, tr, sink, clock, pos = w2_tp1(tmp_path, monkeypatch, CROSS)
    ex.df = ex.df.iloc[:0] if rows is None else ex.df.iloc[-1:]
    clock[0] = pos["exit_at"] / 1000 - 5
    tr.step_manage(clock_at(clock))
    assert tr.store.positions
    clock[0] += 10
    tr.step_manage(clock_at(clock))
    assert not tr.store.positions and not ex.positions()


def test_engulf_expired_entry_whose_cancel_reply_was_lost_is_dropped(tmp_path, monkeypatch):
    """限價單掛滿 3 天要取消：取消成功但沒收到回應。幣安查不到「已取消、沒成交、建立超過 3 天」的單（-2013），
    下一輪不能永遠卡在查單。"""
    ex = FakeExchange(price=95.0)
    tr, sink, _, clock = make_engulf(tmp_path, ex, monkeypatch)
    tr.try_open(engulf_signal(w2=True))
    created, view, cancel = clock[0], ex.order_by_id, ex.cancel_order

    def by_id(symbol, oid):
        if ex.orders[oid]["status"] == "CANCELED" and clock[0] > created + 3 * DAY:
            raise BinanceError(400, -2013, "Order does not exist.")
        return view(symbol, oid)

    def lost(symbol, oid):
        cancel(symbol, oid)
        raise requests.ReadTimeout("read timed out")
    ex.order_by_id, ex.cancel_order = by_id, lost
    clock[0] = created + 3 * DAY - 3600 + 5            # 訊號收盤 + 3 天
    tr.step_manage(clock_at(clock))
    clock[0] = created + 3 * DAY + 60
    for _ in range(60):
        clock[0] += 60
        tr.step_manage(clock_at(clock))
    assert not tr.store.positions, f"卡住：{sink[-1]}"


# ---------- 新幣做空、下架做空 ----------
@pytest.mark.parametrize("liquidated", [False, True])
def test_new_listing_doubles_before_the_stop_fills(tmp_path, monkeypatch, liquidated):
    ex = NewVenue()
    tr, sink, clock = make_new(tmp_path, monkeypatch, ex)
    tr.step_entries(now_of(clock))
    p = one(tr)
    qty, ex.px = p["qty_f"], 200.0
    if liquidated:                                       # 先被強平：倉位沒了、掛單被取消
        ex.pos.clear()
        ex.cancel_conditional(p["stop_id"])
        for o in ex.orders.values():
            o["status"] = "EXPIRED"
    else:
        ex.trigger("STOP_MARKET", fill=200.0)
    for _ in range(3):
        clock[0] += 60
        tr.step_manage(now_of(clock))
    assert flat(tr, ex) and tr.store.ledger[-1]["pnl"] == pytest.approx(-100 * qty, rel=0.01)


def test_new_listing_time_exit_rejected_for_hours(tmp_path, monkeypatch):
    ex = NewVenue()
    tr, sink, clock = make_new(tmp_path, monkeypatch, ex)
    tr.step_entries(now_of(clock))
    p, good = one(tr), ex.market_order
    ex.market_order = lambda *a, **k: (_ for _ in ()).throw(BinanceError(400, -4131, "PERCENT_PRICE"))
    clock[0] = p["exit_at"] / 1000 + 1
    for _ in range(120):
        clock[0] += 60
        tr.step_manage(now_of(clock))
        assert [o["qty"] for o in ex.algo.values()] == [pytest.approx(ex.positions()[(NEW, "SHORT")])]
    assert sum("-4131" in m and "警報" not in m for m in sink) == 1
    ex.market_order = good
    tr.step_manage(now_of(clock))
    assert flat(tr, ex)


def test_delist_coin_repeated_in_title_opens_once(tmp_path, monkeypatch):
    ex = DelistVenue()
    feed = Feed(title="Binance Will Delist AAA, AAA on 2027-01-10")
    tr, sink, clock = started(tmp_path, monkeypatch, ex, feed)
    poll_at(tr, clock, 1_798_100_000_000 + ds.DELAY)
    assert one(tr)["qty_f"] == pytest.approx(ex.positions()[("AAAUSDT", "SHORT")])


def test_delist_notice_edited_after_we_acted_does_not_reopen(tmp_path, monkeypatch):
    ex, feed = DelistVenue("AAAUSDT", "CCCUSDT"), Feed()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, feed)
    t = 1_798_100_000_000 + ds.DELAY
    poll_at(tr, clock, t)
    qty = ex.positions()
    feed.list[0] = {**feed.list[0], "title": "Binance Will Delist AAA, BBB, CCC on 2027-01-11", "release": t}
    feed.bodies["c"] += " (CCC)"
    poll_at(tr, clock, t + ds.DELAY + 1000)
    assert ex.positions() == qty


# ---------- C. 一張單一直出錯 ----------
def two_symbols(tmp_path):
    from dataclasses import replace
    ex = Venue()
    bad = make_signal()
    good = replace(make_signal(interval="4H"), symbol="YUSDT")
    tr, sink = opened(tmp_path, ex, maker_tp=True)
    tr.filters["YUSDT"] = tr.filters["XUSDT"]
    tr.try_open(good)
    a, b = tr.store.positions.values()
    assert a["id"].startswith(bad.symbol)
    return ex, tr, sink, a, b


def test_one_failing_position_does_not_block_the_others_or_flood(tmp_path):
    ex, tr, sink, a, b = two_symbols(tmp_path)
    real = tr.broker._manage

    def manage(pos, *args):
        if pos is a:
            raise KeyError("壞掉的欄位")
        return real(pos, *args)
    tr.broker._manage = manage
    n = len(sink)
    ex.fill_limit(b["tp_ids"][0])
    rounds(tr, 50)
    assert b["tps_hit"] == 1 and b["stop"] == pytest.approx(100.1)
    assert sum("壞掉的欄位" in m for m in sink[n:]) == 1


def test_connection_errors_are_pushed_once_not_every_round(tmp_path):
    """連不上幣安時 requests 的錯誤文字帶完整網址（timestamp、signature 每次不同）：同一個故障不能每輪每張單都推一則。"""
    ex, tr, sink, a, b = two_symbols(tmp_path)
    calls = []

    def down(symbol=None):
        calls.append(1)
        raise requests.ConnectTimeout(
            f"HTTPSConnectionPool(host='fapi.binance.com', port=443): Max retries exceeded with url: /fapi/v1/openAlgoOrders"
            f"?timestamp={1798100000000 + len(calls)}&recvWindow=10000&signature={len(calls):064x} (Caused by ConnectTimeoutError(...))")
    ex.open_conditionals = down
    n = len(sink)
    rounds(tr, 20)
    pushed = [m for m in sink[n:] if "管理失敗" in m]
    assert len(pushed) <= 3, f"20 輪推了 {len(pushed)} 則"
    assert not any("signature=" in m for m in pushed)


def fail_once(ex, name):
    good, left = getattr(ex, name), [1]

    def f(*a, **k):
        if left:
            left.pop()
            raise requests.ReadTimeout("HTTPSConnectionPool(host='fapi.binance.com', port=443): Read timed out.")
        return good(*a, **k)
    setattr(ex, name, f)


def test_one_failed_open_orders_query_does_not_duplicate_other_stops(tmp_path):
    """這輪抓「掛著的條件單」逾時一次（第一張單出錯），後面的單不能拿到空清單、以為止損不見了又補掛一張。"""
    ex, tr, sink, a, b = two_symbols(tmp_path)
    fail_once(ex, "open_conditionals")
    rounds(tr)
    got = {s: [o["algoId"] for o in ex.stops() if o["symbol"] == s] for s in ("XUSDT", "YUSDT")}
    assert got == {"XUSDT": [a["stop_id"]], "YUSDT": [b["stop_id"]]}


def test_duplicated_stop_later_closes_the_next_trade(tmp_path):
    """同上的後果：多出來的止損沒有人記得，這張單平掉後還掛著，之後同幣同向的新單會被它平掉。"""
    from dataclasses import replace
    ex, tr, sink, a, b = two_symbols(tmp_path)
    fail_once(ex, "open_conditionals")
    rounds(tr)
    b["exit_at"] = 1
    rounds(tr)
    assert b["id"] not in tr.store.positions and not ex.pos.get(("YUSDT", "LONG"))
    ex.px = 98.0
    tr.try_open(replace(make_signal(interval="4H", price=98.0, t=T0 + pd.Timedelta(hours=4)), symbol="YUSDT"))
    new = next(p for p in tr.store.positions.values() if p["symbol"] == "YUSDT")
    ex.move(95.5)                                        # 新單的止損在 94，還沒到
    assert new["stop"] == pytest.approx(94.0) and ex.pos[("YUSDT", "LONG")] == pytest.approx(new["remaining"])
    assert len([o for o in ex.stops() if o["symbol"] == "YUSDT"]) == 1


def test_one_failed_open_orders_query_does_not_orphan_limit_tps(tmp_path):
    """抓「掛著的限價單」逾時一次，同一輪另一張單的止損剛好成交：它的止盈要撤掉，不能留著平到同幣同向的單。"""
    ex = Venue()
    tr, sink = opened(tmp_path, ex, [make_signal(), make_signal(interval="4H", risk=2.0)], maker_tp=True)
    a, b = tr.store.positions.values()
    ex.trigger("STOP_MARKET", oid=b["stop_id"])
    fail_once(ex, "open_orders")
    rounds(tr)
    assert list(tr.store.positions.values()) == [a] and mismatches(tr, ex) == []


def test_stop_missing_from_list_but_alive_is_cancelled_when_the_trade_ends(tmp_path):
    """掛單清單漏了還活著的止損（查單是 NEW），同一輪這張單結束：止損要撤掉，不能留在交易所上。"""
    from unittest.mock import MagicMock

    from denny_quant.trader.bot import Config, LiveBroker
    client = MagicMock()
    client.open_conditionals.return_value = []
    client.algo_order.return_value = {"algoId": 7, "algoStatus": "NEW", "triggerPrice": "96"}
    br = LiveBroker(client, client, Config())
    br.begin_step()
    pos = {"symbol": "XUSDT", "side": "LONG", "stop_id": 7, "tp_ids": []}
    assert br.status(pos, 7) == ("open", 0.0)
    client.algo_order.return_value = {"algoId": 7, "algoStatus": "CANCELED", "triggerPrice": "96"}  # 撤掉之後的狀態
    br._cancel_orders(pos)
    client.cancel_conditional.assert_called_once_with(7)
