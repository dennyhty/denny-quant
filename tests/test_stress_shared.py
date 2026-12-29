"""壓力測試：同一個幣有好幾張單（同向 2～3 張、另加反向）時的故障。只用模擬交易所。
失敗的測試 = 目前程式真的有的問題，不要放寬。"""
from dataclasses import replace

import pandas as pd
import pytest
from chaos import Chaos, mismatches, opened
from test_trader import LONG, SHORT, T0, make_signal, make_trader

from denny_quant.signals import new_listing
from denny_quant.trader.binance import BinanceError, OrderUnknown
from denny_quant.trader.bot import ENGULF, NEW_LISTING, Config, LiveBroker


@pytest.fixture(autouse=True)
def no_lookup_grace(monkeypatch):
    # 這裡的每一輪是瞬間的，正式環境隔幾秒到幾十秒：結果不明的單「查無此單先等 30 秒」當作已經過了。
    # 寬限本身在 test_review_round3.py 用假時鐘測
    monkeypatch.setattr("denny_quant.trader.bot.ENTRY_LOOKUP_GRACE", 0.0)


NOW = T0 + pd.Timedelta(minutes=30)
L, S = ("XUSDT", LONG), ("XUSDT", SHORT)


class Shared(Chaos):
    """幣安合併倉位：掛著的限價平倉單合計不能超過倉位，倉位變小時超過的由交易所取消（2026-12-27 實盤）。
    before：{動作: 函式}，某個請求送到交易所的前一刻發生的事（只發生一次），用來模擬一輪管理做到一半時行情在動。"""

    def __init__(self, price=100.0, seed=0, rate=0.0):
        super().__init__(price, seed, rate)
        self.before = {}

    def _at(self, act):
        f = self.before.pop(act, None)
        if f:
            f()

    def closers(self, key):
        return [o for o in self.orders.values() if (o["symbol"], o["ps"]) == key and o["status"] in ("NEW", "PARTIALLY_FILLED")
                and (o["side"] == "BUY") != (o["ps"] == LONG)]

    def prune(self):
        for key in {(o["symbol"], o["ps"]) for o in self.orders.values()}:
            for o in reversed(self.closers(key)):
                if sum(x["qty"] - x["executedQty"] for x in self.closers(key)) <= self.pos.get(key, 0.0) + 1e-9:
                    break
                o["status"] = "EXPIRED"

    def limit_order(self, symbol, side, ps, quantity, price, client_id, tif="GTX"):
        if (side == "BUY") != (ps == LONG) and all(o["cid"] != client_id for o in self.closers((symbol, ps))):
            used = sum(o["qty"] - o["executedQty"] for o in self.closers((symbol, ps)))
            if used + float(quantity) > self.pos.get((symbol, ps), 0.0) + 1e-9:
                raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
        return super().limit_order(symbol, side, ps, quantity, price, client_id, tif)

    def market_order(self, symbol, side, ps, quantity, client_id, check_first=False):
        if (side == "BUY") != (ps == LONG):
            self._at("close")
        try:
            return super().market_order(symbol, side, ps, quantity, client_id, check_first)
        finally:
            self.prune()

    def cancel_conditional(self, oid):
        self._at("cancel")
        return super().cancel_conditional(oid)

    def trigger(self, *a, **k):
        super().trigger(*a, **k)
        self.prune()

    def manual(self, key, qty):
        """在幣安 App 手動平掉 qty。"""
        self.pos[key] -= qty
        self.prune()
        if self.pos[key] <= 1e-9:
            for o in self.closers(key):
                o["status"] = "EXPIRED"


def sig(interval="2H", risk=4.0, side=LONG, **kw):
    return replace(make_signal(side=side, interval=interval, risk=risk), **kw)


def engulf(**kw):
    s = sig("1D", 10.0)
    return replace(s, strategy=ENGULF, tps=s.tps[:1], exit={"portions": [0.5]}, **kw)


def runner(side=LONG, risk=20.0, interval="1D"):
    """沒有止盈的單（下架做空那種）。"""
    return replace(sig(interval, risk, side), strategy="delist_short", tps=[], exit={"portions": []})


def rounds(tr, n=6, now=NOW):
    for _ in range(n):
        tr.step_manage(now)


def settled(tr, ex, *keys):
    """記錄和交易所完全一致（同向各看各的）。"""
    out = []
    for key in keys or (L,):
        class View:                                       # mismatches 看全部的單，這裡只給它一個方向的
            store = type("St", (), {"positions": {k: p for k, p in tr.store.positions.items() if p["side"] == key[1]}})
        ps = key[1]
        exv = type("Ex", (), {"pos": ex.pos, "orders": {i: o for i, o in ex.orders.items() if o["ps"] == ps},
                              "algo": {i: o for i, o in ex.algo.items() if o["ps"] == ps},
                              "stops": lambda self, ps=ps: [o for o in ex.stops() if o["ps"] == ps],
                              "open_orders": lambda self, ps=ps: [o for o in ex.open_orders() if ex.orders[o["orderId"]]["ps"] == ps]})()
        out += mismatches(View, exv, key)
    return out


def three(tmp_path, order=(0, 1, 2)):
    ex = Shared()
    s = [sig(), sig("4H", 8.0), engulf()]
    tr, sink = opened(tmp_path, ex, [s[i] for i in order], maker_tp=True)
    return ex, tr, sink, {p["interval"]: p for p in tr.store.positions.values()}


# ---------- 一輪管理做到一半，止損在交易所上成交 ----------
@pytest.mark.parametrize("when", ["close", "cancel"])
def test_stop_fires_while_the_time_exit_is_closing(tmp_path, when):
    """A（日線吞沒，TP1 後止損在保本）要市價平掉剩下的；掛單清單是這輪一開始抓的，送市價單前一刻（或成交後、撤止損前一刻）
    保本止損成交了。止損和市價單平到同一個合併倉位：B 被多平的要扣掉，不能當成沒事。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [engulf()], maker_tp=True)
    a = next(iter(tr.store.positions.values()))
    ex.move(110.0)
    rounds(tr, 2)
    ex.px = 104.0
    tr.try_open(make_signal(price=104.0, risk=5.0, interval="4H"))
    b = list(tr.store.positions.values())[1]
    assert settled(tr, ex) == [] and a["stop"] == pytest.approx(100.1) and b["stop"] == 99.0

    def hit():
        ex.px = 100.0
        ex.trigger("STOP_MARKET", oid=a["stop_id"], fill=100.0)
    ex.before[when] = hit
    a["exit_at"] = 1
    rounds(tr)
    assert list(tr.store.positions.values()) == [b]
    assert settled(tr, ex) == []


def test_old_stop_fires_while_tp1_moves_it(tmp_path):
    """TP1 成交後價格急跌：這輪開始時舊止損還在，掛保本止損被 -2021 拒絕、改市價平倉的前一刻舊止損成交。
    市價平倉平到的是別張單的，要照實扣。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [sig(), sig("4H", 5.0), runner(LONG, 5.0)], maker_tp=True)
    a = next(iter(tr.store.positions.values()))
    ex.move(104.5)
    ex.px = 97.0

    def crash():
        ex.px = 95.9
        ex.trigger("STOP_MARKET", oid=a["stop_id"], fill=95.9)
    ex.before["close"] = crash
    rounds(tr)
    assert a["id"] not in tr.store.positions
    assert settled(tr, ex) == []


def test_new_and_old_stop_both_fire_before_the_old_one_is_cancelled(tmp_path):
    """移止損是先掛新的再撤舊的：撤單前價格跳空，新舊兩張都成交，A 的數量平了兩次。
    撤單被回「已觸發」時不能當成撤掉了，多平的要從別張單扣掉。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [sig(), sig("4H", 5.0), runner(LONG, 5.0)], maker_tp=True)
    a = next(iter(tr.store.positions.values()))
    ex.move(104.5)

    def gap():
        ex.move(95.5)
    ex.before["cancel"] = gap
    rounds(tr)
    # A 的舊止損（0.625）多平的數量比 4H 單（0.5）還多：4H 單整張被平掉是事實，要照實結案；剩下的從第三張扣
    assert a["id"] not in tr.store.positions and tr.store.ledger[0]["id"] == a["id"]
    assert settled(tr, ex) == []
    assert sum(p["remaining"] for p in tr.store.positions.values()) == pytest.approx(ex.pos[("XUSDT", LONG)])


def test_oversized_stop_after_an_over_close_is_fixed_within_seconds(tmp_path):
    """B 被 A 的止損多平、從記錄扣掉之後，B 的止損還是舊的（比較大）：價格打到會再平到 C。
    即時推送正常時一般輪詢是 5 分鐘，改小止損（和還沒對完的 recheck）要走幾秒後的快速重試。"""
    ex = Shared()
    tr, _ = opened(tmp_path, ex, [sig("4H", 8.0), sig(), engulf()], maker_tp=True)
    b, a, _ = tr.store.positions.values()
    ex.partial(a["tp_ids"][0], 0.156)
    ex.trigger("STOP_MARKET", oid=a["stop_id"])
    for _ in range(6):
        tr.step_manage(NOW)
        assert not settled(tr, ex) or tr._urgent, "止損數量不對，卻要等一般輪詢"
    assert settled(tr, ex) == [] and b["remaining"] == pytest.approx(0.156)


def test_tps_fit_again_after_a_sibling_took_part_of_this_trade(tmp_path):
    """B 被多平之後剩下的比三個止盈合計還少，幣安取消了它的 TP1：TP2、TP3 佔滿倉位，TP1 怎麼補都是 -2022。
    要把後面的止盈縮小或撤掉，讓下一個止盈掛得上；不能放著每小時失敗一次。"""
    ex = Shared()
    tr, _ = opened(tmp_path, ex, [sig(), sig("4H", 7.0)], maker_tp=True)
    a, b = tr.store.positions.values()
    ex.fill_limit(a["tp_ids"][0])                          # A 的 TP1 成交，止損還是原本的數量
    ex.trigger("STOP_MARKET", oid=a["stop_id"])           # 多平 0.156 到 B
    for m, st in enumerate(["EXPIRED", "NEW", "NEW"]):     # 幣安取消哪一張不一定，這裡是最早的那張
        ex.orders[b["tp_ids"][m]]["status"] = st
    for h in range(5):
        b.pop("tp_retry", None)                            # 當作一小時過了
        rounds(tr, 5)
    assert list(tr.store.positions.values()) == [b] and b["remaining"] == pytest.approx(ex.pos[L])
    assert settled(tr, ex) == []


def shrunk(tmp_path):
    """B 被 A 多平 0.156，TP1 又被幣安取消（同上一個測試）。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [sig(), sig("4H", 7.0)], maker_tp=True)
    a, b = tr.store.positions.values()
    ex.fill_limit(a["tp_ids"][0])
    ex.trigger("STOP_MARKET", oid=a["stop_id"])
    for m, st in enumerate(["EXPIRED", "NEW", "NEW"]):
        ex.orders[b["tp_ids"][m]]["status"] = st
    return ex, tr, sink, b


def test_shrunk_trade_still_runs_through_all_its_tps(tmp_path):
    """撤掉的止盈輪到它時要補回來；全程記錄和交易所一致。"""
    ex, tr, sink, b = shrunk(tmp_path)
    rounds(tr)
    assert settled(tr, ex) == [] and b["tp_ids"][2] is None and sum("先撤掉 TP3" in m for m in sink) == 1
    ex.move(107.5)
    rounds(tr)
    ex.move(121.5)
    rounds(tr)
    assert settled(tr, ex) == [] and b["tps_hit"] == 2 and b["tp_ids"][2] is not None
    ex.move(135.5)
    rounds(tr)
    assert not tr.store.positions and not ex.positions() and not ex.stops() and not ex.closers(L)


@pytest.mark.parametrize("how", ["filled", "partial", "503", "lost"])
def test_making_room_for_a_tp_survives_a_race(tmp_path, how):
    """撤 TP3 的時候它剛好成交（全部或一部分）、或撤單出錯：照實記帳，止損一直都在，最後對得上。"""
    ex, tr, sink, b = shrunk(tmp_path)
    real, oid = ex.cancel_order, b["tp_ids"][2]

    def race(symbol, o):
        if o == oid:
            ex.cancel_order = real
            if how == "filled":
                ex.fill_limit(oid)
            elif how == "partial":
                ex.partial(oid, 0.03)
            else:
                ex.plan["cancel_tp"] = [how]
        return ex.__class__.cancel_order(ex, symbol, o)
    ex.cancel_order = race
    for _ in range(12):
        b.pop("tp_retry", None)
        tr.step_manage(NOW)
        assert ex.stops()
    assert settled(tr, ex) == [] and tr._urgent == 0


def test_replacing_a_tp_normally_cancels_nothing(tmp_path):
    """數量夠的時候（一般的止盈單不見）只補掛，不可以動其他止盈。"""
    ex = Shared()
    tr, _ = opened(tmp_path, ex, [sig(), sig("4H", 7.0)], maker_tp=True)
    a, _ = tr.store.positions.values()
    keep = a["tp_ids"][1:]
    ex.orders[a["tp_ids"][0]]["status"] = "EXPIRED"
    ex.cancel_order = lambda *x: pytest.fail("不該撤單")
    rounds(tr)
    assert a["tp_ids"][1:] == keep and settled(tr, ex) == []


# ---------- 三張同向 ----------
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
@pytest.mark.parametrize("px", [95.0, 91.0, 85.0])
def test_gap_through_one_two_or_three_stops(tmp_path, order, px):
    """跳空同時打到 1、2、3 張止損，其中一張的止盈剛成交一部分（止損合計比倉位大）。"""
    ex, tr, sink, p = three(tmp_path, order)
    ex.partial(p["2H"]["tp_ids"][0], 0.1)
    before = ex.pos[L]
    ex.move(px)
    rounds(tr)
    assert settled(tr, ex) == []
    assert len(tr.store.ledger) == {95.0: 1, 91.0: 2, 85.0: 3}[px]
    assert ex.pos[L] <= before
    # 損益合計 = 交易所真正成交的合計（用估算的那幾張只差手續費）
    if px == 85.0:
        real = sum((float(t["price"]) - 100) * float(t["qty"]) for i, o in ex.orders.items() for t in ex.trades.get(i, []))
        real += sum((float(t["price"]) - 100) * float(t["qty"]) for o in ex.done.values() if o.get("actualOrderId")
                    for t in ex.trades[o["actualOrderId"]])
        assert sum(x["pnl"] for x in tr.store.ledger) == pytest.approx(real, abs=0.2)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0)])
def test_one_tp_and_another_stop_in_the_same_round(tmp_path, order):
    """A 的 TP1 成交、還沒移止損就掉下來打到 A 的舊止損（多平到別人），同時 B 的 TP1 也成交了一部分。"""
    ex, tr, sink, p = three(tmp_path, order)
    ex.move(104.5)
    ex.partial(p["4H"]["tp_ids"][0], 0.05)
    ex.move(95.0)
    rounds(tr)
    assert settled(tr, ex) == [] and len(tr.store.ledger) == 1


@pytest.mark.parametrize("fault", ["503", "lost", "4131", "partial", "none"])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0)])
def test_time_exit_with_two_siblings(tmp_path, order, fault):
    ex, tr, sink, p = three(tmp_path, order)
    ex.partial(p["2H"]["tp_ids"][1], 0.05)
    p["2H"]["exit_at"] = 1
    ex.plan = {"market": [fault, fault]}
    for _ in range(6):
        tr.step_manage(NOW)
        assert len(ex.stops()) >= len(tr.store.positions)
    assert {x["interval"] for x in tr.store.positions.values()} == {"4H", "1D"}
    assert settled(tr, ex) == [] and tr._urgent == 0


def test_two_time_exits_in_the_same_round_with_lost_replies(tmp_path):
    ex, tr, sink, p = three(tmp_path)
    p["2H"]["exit_at"] = p["1D"]["exit_at"] = 1
    ex.plan = {"market": ["lost", "lost"]}
    rounds(tr)
    assert [x["interval"] for x in tr.store.positions.values()] == ["4H"] and settled(tr, ex) == []


# ---------- 多空同時 ----------
def test_long_and_short_of_one_coin_stay_apart(tmp_path):
    ex = Shared()
    short = replace(sig(new_listing.INTERVAL, 6.0, SHORT), strategy=NEW_LISTING)
    tr, sink = opened(tmp_path, ex, [sig(), sig("4H", 8.0), short], maker_tp=True)
    assert len(tr.store.positions) == 3 and settled(tr, ex, L, S) == []
    ex.move(107.0)                                        # 多單 TP1、空單止損
    rounds(tr)
    assert settled(tr, ex, L, S) == [] and [x["side"] for x in tr.store.ledger] == [SHORT]


# ---------- 清算 ----------
def test_liquidation_of_the_merged_position_closes_every_record(tmp_path):
    ex, tr, sink, p = three(tmp_path)
    ex.px = 93.0
    ex.pos[L] = 0.0
    for o in ex.closers(L):
        o["status"] = "EXPIRED"
    for i in list(ex.algo):
        ex.done[i] = {**ex.algo.pop(i), "algoStatus": "CANCELED"}
    rounds(tr)
    assert not tr.store.positions and len(tr.store.ledger) == 3 and not ex.closers(L)


# ---------- 手動平倉 ----------
def test_hourly_audit_reports_a_position_smaller_than_the_records(tmp_path):
    """手動平掉一部分：止損合計比倉位大，每小時對帳要提醒（docs/binance_bot.md：另一張單由每小時對帳提醒）。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [runner(), sig("4H", 8.0)], maker_tp=True)
    ex.manual(L, 0.05)
    n = len(sink)
    for h in range(1, 4):
        tr.step_manage(NOW + pd.Timedelta(hours=h))
        tr.step_audit(NOW + pd.Timedelta(hours=h))
    assert sink[n:], "倉位比記錄少，三個小時都沒有任何提醒"


def test_part_closed_by_hand_does_not_eat_the_next_trade(tmp_path):
    """手動平掉一部分，幾個小時後別的策略同幣同向進場：舊單時間到用記錄的數量平倉，會平到新單的份。
    至少要在新單進場前就提醒過（或把記錄改對）。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [runner(SHORT)], maker_tp=True)
    old = next(iter(tr.store.positions.values()))
    n = len(sink)
    ex.manual(S, 0.05)
    for h in range(1, 4):
        tr.step_manage(NOW + pd.Timedelta(hours=h))
        tr.step_audit(NOW + pd.Timedelta(hours=h))
    warned = len(sink) > n
    tr.try_open(sig(side=SHORT))
    new = next(p for p in tr.store.positions.values() if p is not old)
    old["exit_at"] = 1
    rounds(tr)
    assert warned or ex.pos[S] == pytest.approx(new["qty_f"])


# ---------- 逐倉保證金 ----------
def _liq(ex, table):
    ex.liq, ex.margin_calls = dict(table), []


def capped(tmp_path, ex, liq):
    """還沒有單、補保證金單次上限很小的交易程式。"""
    _liq(ex, {L: liq})
    return make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_tp=True, margin_topup_cap=0.05)), ex)


def test_topup_works_again_for_a_new_position_after_the_cap(tmp_path):
    """補到單次上限的倉位平掉之後，同幣同向的新倉位要重新檢查：不能一直當作「已補滿」而不補、也不提醒。"""
    ex = Shared()
    tr, sink = capped(tmp_path, ex, 99.0)
    tr.try_open(make_signal())
    assert len(ex.margin_calls) == 1
    ex.move(95.0)
    rounds(tr)
    assert not tr.store.positions
    tr.step_audit(NOW)
    ex.px, ex.liq = 100.0, {L: 99.0}
    n = len(sink)
    tr.try_open(make_signal(t=T0 + pd.Timedelta(hours=2)))
    tr.step_audit(NOW + pd.Timedelta(hours=3))
    assert len(ex.margin_calls) == 2 or any("強平價" in m for m in sink[n:])


def test_topup_capped_position_that_grows_is_reported_again(tmp_path):
    """同上，但倉位沒平、是第二個策略加進來（止損更遠）。"""
    ex = Shared()
    tr, sink = capped(tmp_path, ex, 95.5)
    tr.try_open(make_signal())
    n = len(sink)
    tr.try_open(sig("4H", 20.0))
    assert len(ex.margin_calls) == 2 or any("強平價" in m for m in sink[n:])


def test_topup_cap_still_holds_for_the_same_trades(tmp_path):
    """同一批單（或其中一張出場後剩下的）補到上限就不再補，不會每小時加錢。"""
    ex = Shared()
    tr, sink = capped(tmp_path, ex, 95.5)
    tr.try_open(make_signal())
    tr.try_open(sig("4H", 20.0))
    n, m = len(ex.margin_calls), sum("強平價" in x for x in sink)
    ex.move(95.9)                                         # 2H 止損，4H 還在
    rounds(tr)
    assert len(tr.store.positions) == 1
    for h in range(1, 5):
        tr.step_audit(NOW + pd.Timedelta(hours=h))
    assert len(ex.margin_calls) == n and sum("強平價" in x for x in sink) == m


def test_topup_with_unknown_result_does_not_skip_the_other_side(tmp_path):
    """多空同時持倉，第一筆補保證金逾時（OrderUnknown，不是 BinanceError）：另一邊照樣要補，不能等下一個小時。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [sig(), sig("4H", 6.0, SHORT)], maker_tp=True)
    _liq(ex, {L: 97.0, S: 104.0})
    real, calls = ex.add_position_margin, []

    def flaky(*a):
        calls.append(a)
        if len(calls) == 1:
            raise OrderUnknown("逾時")
        return real(*a)
    ex.add_position_margin = flaky
    tr.step_audit(NOW)
    assert {c[1] for c in calls} == {LONG, SHORT}


def test_topup_is_not_reported_as_failed_when_only_the_followup_query_failed(tmp_path):
    """保證金已經補進去、只是之後查新強平價失敗：不能推播「補保證金失敗」，也不能下一小時又補一次上限。"""
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [sig()], maker_tp=True)
    _liq(ex, {L: 99.0})
    tr.broker.cfg.margin_topup_cap = 0.05
    real, n = ex.position_risk, [0]

    def risk():
        n[0] += 1
        if n[0] == 2:
            raise BinanceError(503, None, "Service Unavailable")
        return real()
    ex.position_risk = risk
    tr.step_audit(NOW)
    tr.step_audit(NOW + pd.Timedelta(hours=2))
    assert len(ex.margin_calls) == 1 and not any("補逐倉保證金失敗" in m for m in sink)


@pytest.mark.parametrize("liq", [0.0, None])
def test_missing_liquidation_price_never_tops_up(tmp_path, liq):
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [sig(), sig("4H", 8.0)], maker_tp=True)
    _liq(ex, {L: liq})
    for h in range(1, 5):
        tr.step_audit(NOW + pd.Timedelta(hours=h))
    assert ex.margin_calls == []


def test_repeated_audits_do_not_keep_adding_margin(tmp_path):
    ex = Shared()
    tr, sink = opened(tmp_path, ex, [sig(), sig("4H", 8.0)], maker_tp=True)
    _liq(ex, {L: 97.0})
    for h in range(1, 10):
        tr.step_audit(NOW + pd.Timedelta(hours=h))
    assert len(ex.margin_calls) == 1


# ---------- 隨機 ----------
def chaos_run(tmp_path, seed, steps=25, rate=0.3, getrate=0.06):
    """三張同向 + 一張反向，價格亂走、請求隨機出錯；故障停了再跑幾輪，兩個方向都要和交易所一致。"""
    ex = Shared(seed=seed)
    main, other = (LONG, SHORT) if seed % 2 else (SHORT, LONG)
    d = 1 if main == LONG else -1
    s = [sig(side=main), sig("4H", 7.0, main), replace(sig("1D", 10.0, main), strategy=ENGULF, exit={"portions": [0.5]}),
         replace(sig(new_listing.INTERVAL, 8.0, other), strategy=NEW_LISTING, exit={"portions": [1.0]})]
    for i in (2, 3):
        s[i] = replace(s[i], tps=s[i].tps[:1])
    ex.rng.shuffle(s)
    tr, sink = opened(tmp_path, ex, s, maker_tp=seed % 4 < 2)
    ex.df = pd.DataFrame({"time": [T0], "open": [100.0], "high": [100.0], "low": [100.0], "close": [100.0], "volume": [1.0]})
    ex.rate, ex.getrate = rate, getrate
    px = 100.0
    for _ in range(steps):
        px = min(130.0, max(70.0, px * (1 + ex.rng.gauss(0.002 * d, 0.025))))
        ex.move(px)
        ex.prune()
        lim = [q for q, o in ex.orders.items() if o["status"] == "NEW"]
        if lim and ex.rng.random() < 0.15:
            q = ex.rng.choice(lim)
            f = round(ex.orders[q]["qty"] * ex.rng.uniform(0.2, 0.8), 3)
            if 0 < f < ex.orders[q]["qty"] and f <= ex.pos.get(("XUSDT", ex.orders[q]["ps"]), 0.0):
                ex.partial(q, f, dead=ex.rng.random() < 0.5)
        if ex.rng.random() < 0.05 and tr.store.positions:
            ex.rng.choice(list(tr.store.positions.values()))["exit_at"] = 1
        tr.step_manage(NOW)
    ex.rate = ex.getrate = 0.0
    for _ in range(10):
        for p in tr.store.positions.values():
            p["tp_retry"] = {}
        tr.step_manage(NOW)
    return tr, ex


@pytest.mark.parametrize("block", range(8))
def test_random_faults_with_three_siblings_and_an_opposite_trade(tmp_path, block):
    bad = {}
    for seed in range(block * 40, block * 40 + 40):
        tr, ex = chaos_run(tmp_path / str(seed), seed)
        out = settled(tr, ex, L, S)
        if out or tr._urgent or len(tr.store.ledger) + len(tr.store.positions) != 4:
            bad[seed] = out or f"urgent {tr._urgent}"
    assert not bad
