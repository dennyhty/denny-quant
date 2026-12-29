"""進場路徑壓力測試：下單結果不明、部分成交、取消出錯、止損掛不上、程式在中間被關掉重開。
每個情況之後都檢查：交易所上的倉位都有記錄、有數量正確的止損；沒有多出來的單；沒有重複進場。"""
import random
import threading
import time

import pandas as pd
import pytest
from chaos import Chaos, mismatches
from test_trader import LONG, SHORT, T0, F, FakeExchange, make_signal, make_trader

from denny_quant.trader.binance import BinanceError, OrderUnknown
from denny_quant.trader.bot import Config, LiveBroker, Trader


@pytest.fixture(autouse=True)
def no_lookup_grace(monkeypatch, request):
    # 這裡的每一輪是瞬間的，正式環境隔幾秒到幾十秒：結果不明的單「查無此單先等 30 秒」當作已經過了。
    # 寬限本身在 test_review_round3.py 用假時鐘測
    if request.node.name.startswith("test_entry_record_is_not_dropped"):  # 這個測試自己測寬限
        return
    monkeypatch.setattr("denny_quant.trader.bot.ENTRY_LOOKUP_GRACE", 0.0)


NOW = T0 + pd.Timedelta(minutes=30)
KEY = ("XUSDT", LONG)
SKEY = ("XUSDT", SHORT)
FULL = 0.625


class Crash(BaseException):
    """程式被關掉（systemd 重啟、當機）：不是 Exception，任何 except Exception 都攔不到。"""


ERR = {"2021": (400, -2021, "Order would immediately trigger."), "4131": (400, -4131, "PERCENT_PRICE"),
       "418": (418, -1003, "banned"), "2019": (400, -2019, "Margin is insufficient."),
       "4164": (400, -4164, "notional too small"), "5022": (400, -5022, "Post Only order will be rejected")}


class Entry(Chaos):
    """進場單也會出錯的 Chaos。plan 的鍵：open_limit、open_market（進場）、cancel_tp（撤一般單）、stop、market（平倉）…
    lost = 其實成功但沒收到回應；503 = 沒有下成也沒有回應；crash = 交易所收到後程式被關掉。
    用戶端查單也失敗才會丟 OrderUnknown，所以 503 / lost 代表「送出和查單都沒有結果」。"""
    entry_rate = 0.0
    banned = False

    def _gate(self):
        if self.banned:     # 被封期間每個請求都是 418（用戶端 banned_until 的行為）
            raise BinanceError(*ERR["418"])

    def _entry_fault(self, act, kinds):
        self._gate()
        q = self.plan.get(act)
        f = q.pop(0) if q else (self.rng.choice(kinds) if self.rng.random() < self.entry_rate else None)
        if f == "503":
            raise OrderUnknown("503，沒有下成，查單也失敗")
        if f in ERR:
            raise BinanceError(*ERR[f])
        return f

    @staticmethod
    def _after(f):
        if f == "crash":
            raise Crash
        if f == "lost":
            raise OrderUnknown("其實下成了，查單也失敗")

    def limit_order(self, symbol, side, ps, quantity, price, client_id, tif="GTX"):
        if (side == "BUY") != (ps == "LONG"):
            self._gate()
            return super().limit_order(symbol, side, ps, quantity, price, client_id, tif)
        f = self._entry_fault("open_limit", ["503", "lost", "5022", "expired"])
        for oid, o in self.orders.items():       # 只跟還掛著的單比 id（已成交的 id 可以再用）
            if o["cid"] == client_id and o["status"] in ("NEW", "PARTIALLY_FILLED"):
                return self._view(oid)
        r = FakeExchange.limit_order(self, symbol, side, ps, quantity, price, client_id, tif)
        if f == "expired":
            self.orders[r["orderId"]]["status"] = "EXPIRED"
        if f == "filled":
            self.fill_limit(r["orderId"])
        self._after(f)
        return self._view(r["orderId"])

    def market_order(self, symbol, side, ps, quantity, client_id, check_first=False):
        if (side == "BUY") != (ps == "LONG"):
            self._gate()
            q = self.plan.get("market")
            if q and q[0] == "418":
                q.pop(0)
                raise BinanceError(*ERR["418"])
            return super().market_order(symbol, side, ps, quantity, client_id, check_first)
        f = self._entry_fault("open_market", ["503", "lost", "none", "half", "2019"])
        q = {"none": "0", "half": f"{float(quantity) / 2:.3f}"}.get(f, quantity)
        r = FakeExchange.market_order(self, symbol, side, ps, q, client_id)
        r["status"] = "EXPIRED" if f in ("none", "half") else "FILLED"
        self.log.append(("entry", client_id, float(q)))
        self._after(f)
        return r

    def conditional_order(self, symbol, side, ps, kind, *a, **k):
        self._gate()
        q = self.plan.get("stop") if kind == "STOP_MARKET" else None
        if q and q[0] in ERR:
            raise BinanceError(*ERR[q.pop(0)])
        if q and q[0] == "crash":
            q.pop(0)
            super().conditional_order(symbol, side, ps, kind, *a, **k)
            raise Crash
        return super().conditional_order(symbol, side, ps, kind, *a, **k)

    def order_by_id(self, symbol, oid):
        self._gate()
        return super().order_by_id(symbol, oid)

    def order(self, symbol, client_id):
        self._gate()
        return super().order(symbol, client_id)

    def open_conditionals(self, symbol=None):
        self._gate()
        return super().open_conditionals(symbol)

    def cancel_order(self, symbol, oid):
        self._gate()
        q = self.plan.get("cancel_tp")
        if q and q[0] == "fill_then_lost":       # 撤單前剛好全部成交，回應又掉了
            q.pop(0)
            self.fill_limit(oid)
            raise BinanceError(503, None, "Service Unavailable")
        if q and q[0] == "fill":                 # 撤單前剛好全部成交：-2011 → 用戶端改查單
            q.pop(0)
            self.fill_limit(oid)
            return self._view(oid)
        if q and q[0] == "crash":
            q.pop(0)
            FakeExchange.cancel_order(self, symbol, oid)
            raise Crash
        return super().cancel_order(symbol, oid)

    def entries(self):
        """還掛著的進場單。"""
        return [i for i, o in self.orders.items() if (o["side"] == "BUY") == (o["ps"] == "LONG")
                and o["status"] in ("NEW", "PARTIALLY_FILLED")]


def start(tmp_path, maker=True, plan=None, sig=None, maker_tp=True):
    ex = Entry()
    ex.plan = plan or {}
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=maker, maker_tp=maker_tp)), ex)
    if sig is not False:
        tr.try_open(sig or make_signal())
    return ex, tr, sink


def restart(tr, ex, reconcile=True):
    """從硬碟上的狀態檔重新開一個程式，和 run() 一樣先比對。"""
    b = LiveBroker(ex, ex, tr.broker.cfg)
    tr2 = Trader(tr.cfg, ex, b, tr.notify, tr.filters)
    if reconcile:
        b.reconcile(tr2.store, tr2.notify)
    return tr2


def rounds(tr, n=6):
    for _ in range(n):
        tr.step_manage(NOW)


def only(tr):
    assert len(tr.store.positions) == 1
    return next(iter(tr.store.positions.values()))


def wrong(tr, ex, key=KEY):
    """記錄和交易所對不上的地方，再加上沒有記錄的進場掛單。"""
    out = mismatches(tr, ex, key)
    book = {p["pending"]["order"] for p in tr.store.positions.values() if p.get("pending")}
    return out + [f"沒有記錄的進場單 {i}" for i in ex.entries() if i not in book]


def scan(tr, monkeypatch, sig):
    """跑真正的 step_entries：這根收盤有 sig 這個訊號。"""
    from denny_quant.trader.bot import slot_key
    key = slot_key(sig.strategy, sig.interval)
    for n, iv in tr.slots:
        tr.store.processed.setdefault(slot_key(n, iv), int(NOW.timestamp() * 1000))
    if tr.store.processed[key] > int(sig.time.timestamp() * 1000):
        tr.store.processed[key] = int(sig.time.timestamp() * 1000) - 1
    monkeypatch.setattr(tr, "find_signals", lambda iv, close, strategy=None:
                        [sig] if (iv, strategy) == (sig.interval, sig.strategy) else [])
    tr.step_entries(sig.time + pd.Timedelta(minutes=1))


# ---------- 下單結果不明 ----------
def test_unknown_market_entry_that_filled_gets_a_stop(tmp_path):
    """市價進場成交了但回應和查單都掉了：之後查得到，要接手並掛止損，不能只推播一次。"""
    ex, tr, sink = start(tmp_path, maker=False, plan={"open_market": ["lost"]})
    assert ex.pos[KEY] == pytest.approx(FULL) and "下單結果不明" in sink[-1]
    rounds(tr)
    assert wrong(tr, ex) == [] and len(ex.stops()) == 1


def test_unknown_limit_entry_is_not_left_resting(tmp_path):
    """限價進場其實掛上了：GTX 單不會過期，之後隨時可能成交。要接手或撤掉。"""
    ex, tr, sink = start(tmp_path, plan={"open_limit": ["lost"]})
    rounds(tr)
    # 接手成「限價進場還在等」的單（還沒成交、沒有止損是正常的；mismatches 只看得懂已成交的單）
    (p,) = tr.store.positions.values()
    assert ex.entries() == [p["pending"]["order"]] and not tr.store.entering and not ex.positions()


def test_unknown_limit_entry_that_fills_later_gets_a_stop(tmp_path):
    ex, tr, sink = start(tmp_path, plan={"open_limit": ["lost"]})
    rounds(tr, 2)
    for i in ex.entries():
        ex.fill_limit(i)
    rounds(tr)
    assert wrong(tr, ex) == []


@pytest.mark.parametrize("maker,act", [(True, "open_limit"), (False, "open_market")])
def test_unknown_entry_that_was_not_placed_leaves_nothing(tmp_path, maker, act):
    ex, tr, sink = start(tmp_path, maker, {act: ["503"]})
    rounds(tr)
    assert "下單結果不明" in sink[0] and wrong(tr, ex) == [] and not ex.positions()


# ---------- 程式在下單後、存檔前被關掉 ----------
@pytest.mark.parametrize("where", ["open_market", "stop"])
def test_crash_after_market_entry_does_not_enter_twice(tmp_path, monkeypatch, where):
    """這根收盤還沒記成已處理，重開後會再掃到同一個訊號：同一個 client id 已經成交過，不能再買一次。"""
    sig = make_signal()
    ex, tr, sink = start(tmp_path, maker=False, plan={where: ["crash"]}, sig=False)
    with pytest.raises(Crash):
        scan(tr, monkeypatch, sig)
    tr = restart(tr, ex)
    scan(tr, monkeypatch, sig)
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL)
    assert wrong(tr, ex) == []


def test_crash_after_limit_entry_that_filled_does_not_enter_twice(tmp_path, monkeypatch):
    sig = make_signal()
    ex, tr, sink = start(tmp_path, plan={"open_limit": ["crash"]}, sig=False)
    with pytest.raises(Crash):
        scan(tr, monkeypatch, sig)
    ex.fill_limit(ex.entries()[0])               # 重開之前成交了
    tr = restart(tr, ex)
    scan(tr, monkeypatch, sig)
    for i in ex.entries():
        ex.fill_limit(i)
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL)
    assert wrong(tr, ex) == []


@pytest.mark.parametrize("part", [0, 0.3])
def test_crash_after_limit_entry_still_resting_is_adopted(tmp_path, monkeypatch, part):
    sig = make_signal()
    ex, tr, sink = start(tmp_path, plan={"open_limit": ["crash"]}, sig=False)
    with pytest.raises(Crash):
        scan(tr, monkeypatch, sig)
    if part:
        ex.fill_limit(ex.entries()[0], part)
    tr = restart(tr, ex)
    scan(tr, monkeypatch, sig)
    assert only(tr)["pending"]["order"] == ex.entries()[0] and len(ex.entries()) == 1
    ex.fill_limit(ex.entries()[0])
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL) and wrong(tr, ex) == []


def test_crash_after_limit_entry_restart_after_the_next_bar_reports_the_orphan(tmp_path, monkeypatch):
    """停機跨過下一根收盤：舊訊號不會再掃到，掛著的進場單沒人管。啟動比對至少要講出來（或撤掉）。"""
    sig = make_signal()
    ex, tr, sink = start(tmp_path, plan={"open_limit": ["crash"]}, sig=False)
    with pytest.raises(Crash):
        scan(tr, monkeypatch, sig)
    sink.clear()
    tr = restart(tr, ex)
    rounds(tr)
    assert not ex.entries() or any("XUSDT" in m or "X/USDT" in m for m in sink)


@pytest.mark.parametrize("plan,part", [({"cancel_tp": ["crash"]}, 0.3), ({"cancel_tp": ["crash"]}, 0),
                                       ({"open_market": ["crash"]}, 0.3), ({"open_market": ["crash"]}, 0),
                                       ({"stop": ["crash"]}, 0.3), ({"stop": ["crash"]}, FULL)])
def test_crash_while_finishing_a_limit_entry(tmp_path, plan, part):
    """掛單已經存檔；取消、市價補單、掛止損之後才被關掉：重開後接著做，不重複。"""
    ex, tr, sink = start(tmp_path)
    p = only(tr)
    if part:
        ex.fill_limit(p["pending"]["order"], part)
    p["pending"]["deadline"] = 0
    tr.store.save()
    ex.plan = plan
    with pytest.raises(Crash):
        tr.step_manage(NOW)
    tr = restart(tr, ex)
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL) and wrong(tr, ex) == [] and len(ex.stops()) == 1


def test_limit_entry_fills_while_down(tmp_path):
    ex, tr, sink = start(tmp_path)
    ex.fill_limit(only(tr)["pending"]["order"])
    tr = restart(tr, ex)
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL) and wrong(tr, ex) == [] and len(ex.stops()) == 1


# ---------- 限價進場部分成交、取消出錯 ----------
@pytest.mark.parametrize("part", [0, 0.3])
@pytest.mark.parametrize("how", ["503", "lost", "fill_then_lost", "fill"])
def test_cancel_trouble_ends_with_one_full_entry(tmp_path, how, part):
    ex, tr, sink = start(tmp_path)
    p = only(tr)
    if part:
        ex.fill_limit(p["pending"]["order"], part)
    p["pending"]["deadline"] = 0
    ex.plan = {"cancel_tp": [how]}
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL) and wrong(tr, ex) == [] and len(ex.stops()) == 1


@pytest.mark.parametrize("part", [0, 0.3])
@pytest.mark.parametrize("how", ["503", "lost", "none", "half", "2019", "4164"])
def test_chase_trouble(tmp_path, how, part):
    ex, tr, sink = start(tmp_path)
    p = only(tr)
    if part:
        ex.fill_limit(p["pending"]["order"], part)
    p["pending"]["deadline"] = 0
    ex.plan = {"open_market": [how]}
    rounds(tr)
    assert wrong(tr, ex) == [] and ex.pos.get(KEY, 0) <= FULL + 1e-9
    assert len(ex.stops()) == (1 if ex.pos.get(KEY, 0) > 5e-4 else 0)


def test_failed_cancel_of_a_partial_fill_is_retried_within_seconds(tmp_path):
    """已經成交 0.3、沒有止損，撤剩下的時候 503：不能等下一次一般輪詢（推播正常時 5 分鐘）。"""
    ex, tr, sink = start(tmp_path)
    p = only(tr)
    ex.fill_limit(p["pending"]["order"], 0.3)
    p["pending"]["deadline"] = 0
    ex.plan = {"cancel_tp": ["503"]}
    tr.step_manage(NOW)
    assert ex.pos[KEY] == pytest.approx(0.3) and not ex.stops()
    assert tr._urgent


def test_partial_fill_is_protected_within_the_grace_period_when_stream_is_healthy(tmp_path, monkeypatch):
    """PARTIAL_GRACE 是 60 秒；推播健康時下一輪不能等到 300 秒。"""
    import denny_quant.trader.bot as bot
    clock = [T0.timestamp() + 1800.0]
    monkeypatch.setattr(bot.time, "time", lambda: clock[0])

    class Stream:
        healthy, enabled, wake, state = True, True, threading.Event(), "healthy"
    ex, tr, sink = start(tmp_path)
    tr.stream = Stream()
    tr._clock = lambda: clock[0]
    tr._sleep = lambda s: clock.__setitem__(0, clock[0] + s)

    def wait(ev, t):
        clock[0] += t
        return False
    tr._wait = wait
    ex.fill_limit(only(tr)["pending"]["order"], 0.3)
    tr.step_manage(NOW)                          # 成交推播叫醒的那一輪
    t0 = clock[0]
    while not ex.stops() and clock[0] - t0 < 900:
        tr.idle(60.0)
        tr.step_manage(NOW)
    assert ex.stops() and clock[0] - t0 <= bot.PARTIAL_GRACE + 15


def test_ban_with_a_partially_filled_entry_says_there_is_no_stop(tmp_path):
    """部分成交後被 418 封住：和一般持倉一樣要推播「目前沒有止損」。"""
    ex, tr, sink = start(tmp_path)
    ex.fill_limit(only(tr)["pending"]["order"], 0.3)
    tr.step_manage(NOW)                          # 看到部分成交
    only(tr)["pending"]["deadline"] = 0
    ex.banned = True
    tr.step_manage(NOW)
    said = any("沒有止損" in m for m in sink)
    ex.banned = False
    rounds(tr)
    assert wrong(tr, ex) == [] and len(ex.stops()) == 1
    assert said


def test_expired_unfilled_order_older_than_three_days_does_not_block_the_slot(tmp_path):
    """日線吞沒掛 3 天沒成交，撤單成功但回應掉了；沒成交、建立超過 3 天的已撤單幣安查不到（-2013）。"""
    from test_trader import engulf_signal
    ex, tr, sink = start(tmp_path, sig=engulf_signal())
    p = only(tr)
    p["pending"]["deadline"] = 0
    ex.plan = {"cancel_tp": ["lost"]}
    real = ex.order_by_id

    def old(symbol, oid):
        if ex.orders[oid]["status"] in ("CANCELED", "EXPIRED") and not ex.orders[oid]["executedQty"]:
            raise BinanceError(400, -2013, "Order does not exist.")
        return real(symbol, oid)
    ex.order_by_id = old
    rounds(tr, 10)
    assert not ex.entries() and not ex.positions()
    assert not tr.store.positions


def _lookup_says_gone(ex):
    def gone(symbol, oid):
        raise BinanceError(400, -2013, "Order does not exist.")
    ex.order_by_id = gone


def test_lost_limit_entry_is_kept_when_the_exchange_holds_more_than_recorded(tmp_path):
    """查無此單，但交易所上有沒人認領的數量：可能其實成交了。留著、推播，不放掉也不送單。"""
    from test_trader import engulf_signal
    ex, tr, sink = start(tmp_path, sig=engulf_signal())
    p = only(tr)
    ex.fill_limit(p["pending"]["order"])
    p["pending"]["deadline"] = 0
    _lookup_says_gone(ex)
    log = len(ex.log)
    rounds(tr, 5)
    assert only(tr)["pending"] and len(ex.log) == log
    assert len([m for m in sink if "對不起來" in m]) == 1


@pytest.mark.parametrize("why", ["too_young", "still_listed", "no_age_but_past_deadline"])
def test_lost_limit_entry_is_kept_while_it_may_still_be_live(tmp_path, why):
    """查無此單但還不夠久，或掛單清單裡還有它：不是「3 天前已取消」，照舊當錯誤、每輪再查。"""
    from test_trader import engulf_signal
    if why == "no_age_but_past_deadline":      # 一般限價進場只等幾分鐘：過了期限不代表建立超過 3 天
        ex, tr, sink = start(tmp_path)
    else:
        ex, tr, sink = start(tmp_path, sig=engulf_signal())
    p = only(tr)
    if why == "too_young":
        p["pending"]["deadline"] = time.time() + 3600
    else:
        p["pending"]["deadline"] = 0
    if why != "still_listed":
        ex.orders[p["pending"]["order"]]["status"] = "CANCELED"
    _lookup_says_gone(ex)
    rounds(tr, 5)
    assert only(tr)["pending"] and not ex.positions()


@pytest.mark.parametrize("live, kept", [(0.4, False), (0.5, True), (0.3, True)])
def test_lost_limit_entry_with_a_sibling_on_the_same_side(tmp_path, live, kept):
    """同幣同向還有別張單（記錄 0.4）：交易所數量剛好對得上才放掉；多了或少了都留著。"""
    from test_trader import engulf_signal
    ex, tr, sink = start(tmp_path, sig=engulf_signal())
    p = only(tr)
    ex.orders[p["pending"]["order"]]["status"] = "CANCELED"
    p["pending"]["deadline"] = 0
    _lookup_says_gone(ex)
    ex.pos[(p["symbol"], p["side"])] = live
    broker, said = tr.broker, []
    try:
        broker.manage(p, NOW, said.append, [{"symbol": p["symbol"], "side": p["side"], "remaining": 0.4}])
    except RuntimeError as e:
        assert "對不起來" in str(e)
    assert bool(p.get("drop")) is not kept


def test_ban_without_a_partial_fill_does_not_claim_a_missing_stop(tmp_path):
    ex, tr, sink = start(tmp_path)
    tr.step_manage(NOW)
    ex.banned = True
    tr.step_manage(NOW)
    assert not any("沒有止損" in m for m in sink)


# ---------- 只掛單被拒、過期、馬上成交 ----------
@pytest.mark.parametrize("how", ["5022", "expired", "filled"])
def test_post_only_outcomes(tmp_path, how):
    ex, tr, sink = start(tmp_path, plan={"open_limit": [how]})
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL) and wrong(tr, ex) == [] and len(ex.stops()) == 1


@pytest.mark.parametrize("how", ["none", "half", "2019", "503"])
def test_post_only_rejected_then_market_trouble(tmp_path, how):
    ex, tr, sink = start(tmp_path, plan={"open_limit": ["5022"], "open_market": [how]})
    rounds(tr)
    assert wrong(tr, ex) == []


# ---------- 止損掛不上，市價平倉也失敗 ----------
@pytest.mark.parametrize("side", [LONG, SHORT])
@pytest.mark.parametrize("maker", [False, True])
@pytest.mark.parametrize("stop", ["2021", "4131", "418", "503", "lost"])
@pytest.mark.parametrize("close", [None, "4131", "418", "503", "lost", "partial", "none"])
def test_stop_rejected_then_close_fails(tmp_path, stop, close, maker, side):
    key = ("XUSDT", side)
    ex, tr, sink = start(tmp_path, maker, sig=make_signal(side) if maker else False)
    plan = {"stop": [stop], "market": [close] if close else []}
    if maker:
        ex.fill_limit(only(tr)["pending"]["order"])
        ex.plan = plan
        tr.step_manage(NOW)
    else:
        ex.plan = plan
        tr.try_open(make_signal(side))
    if ex.pos.get(key, 0) > 5e-4:                # 還有倉位：有記錄；沒止損的話講明而且幾秒後重試
        p = only(tr)
        if not ex.stops():
            assert any("沒有止損" in m for m in sink) and tr._needs_retry(p)
    tr = restart(tr, ex)
    rounds(tr)
    assert wrong(tr, ex, key) == []
    if ex.pos.get(key, 0) > 5e-4:
        assert sum(o["qty"] for o in ex.stops()) == pytest.approx(ex.pos[key])
    else:
        assert not ex.algo and not ex.open_orders()


# ---------- 同一個訊號兩次、兩個策略同一輪 ----------
@pytest.mark.parametrize("maker", [False, True])
def test_same_signal_twice_enters_once(tmp_path, maker):
    ex, tr, sink = start(tmp_path, maker)
    tr.try_open(make_signal())
    tr = restart(tr, ex)
    tr.try_open(make_signal())
    for i in ex.entries():
        ex.fill_limit(i)
    rounds(tr)
    assert ex.pos[KEY] == pytest.approx(FULL) and wrong(tr, ex) == []


@pytest.mark.parametrize("maker", [False, True])
@pytest.mark.parametrize("bad", [None, "stop", "close"])
def test_two_strategies_same_side_same_pass(tmp_path, maker, bad):
    """2H 和 4H 同一輪進場，第二張的止損掛不上：不能動到第一張的數量和止損。"""
    ex, tr, sink = start(tmp_path, maker)
    tr.try_open(make_signal(interval="4H", risk=5.0))
    a, b = tr.store.positions.values()
    for i in ex.entries():
        ex.fill_limit(i)
    if bad:
        ex.plan = {"stop": ["2021"], "market": ["4131"] if bad == "close" else []}
    rounds(tr)
    want = sum(p["remaining"] for p in tr.store.positions.values())
    assert ex.pos[KEY] == pytest.approx(want) and wrong(tr, ex) == []
    assert len(ex.stops()) == len(tr.store.positions)
    assert b["id"] in tr.store.positions


def test_partial_entry_and_filled_sibling(tmp_path):
    """第一張只部分成交、第二張已成交並打到止損：第二張的結算不能動到還在等的第一張。"""
    ex, tr, sink = start(tmp_path)
    a = only(tr)
    ex.fill_limit(a["pending"]["order"], 0.3)
    tr.try_open(make_signal(interval="4H", risk=2.0))
    b = [p for p in tr.store.positions.values() if p is not a][0]
    ex.fill_limit(b["pending"]["order"])
    tr.step_manage(NOW)
    ex.trigger("STOP_MARKET", oid=b["stop_id"])
    a["pending"]["deadline"] = 0
    rounds(tr)
    assert only(tr) is a and ex.pos[KEY] == pytest.approx(FULL) and wrong(tr, ex) == []


# ---------- 數量很小 ----------
@pytest.mark.parametrize("part", [0.001, 0.003, 0.004, 0.005])
def test_smallest_fills(tmp_path, part):
    """剩下的市價補不了，只有幾個最小單位：分得出止盈就留著，分不出就平掉；每張止盈都不是 0。"""
    ex, tr, sink = start(tmp_path)
    p = only(tr)
    ex.fill_limit(p["pending"]["order"], part)
    p["pending"]["deadline"] = 0
    ex.plan = {"open_market": ["4164"]}
    rounds(tr)
    assert wrong(tr, ex) == []
    if part >= 0.004:
        assert ex.pos[KEY] == pytest.approx(part) and len(ex.open_orders()) == 3
        assert all(ex.orders[i]["qty"] >= F.step - 1e-12 for i in p["tp_ids"])
    else:
        assert not ex.positions() and not tr.store.positions


# ---------- 亂數 ----------
@pytest.mark.parametrize("maker", [False, True])
def test_random_entry_faults_end_consistent(tmp_path, maker):
    """亂數出錯（不含下單當下就結果不明的第一張單，那個另外有測試）：最後一定對得上，沒有沒止損的倉位。"""
    bad = []
    for seed in range(400):
        d = tmp_path / f"{maker}{seed}"
        d.mkdir()
        rng = random.Random(seed)
        ex, tr, sink = start(d, maker, sig=False, maker_tp=rng.random() < 0.5)
        ex.rng, ex.rate = random.Random(seed), 0.35
        side = rng.choice([LONG, SHORT])
        ex.plan = {"open_limit": [None, None], "open_market": [] if maker else [rng.choice([None, "half", "none"]) for _ in "ab"]}
        tr.try_open(make_signal(side))
        if rng.random() < 0.5:
            tr.try_open(make_signal(side, interval="4H", risk=5.0))
        for i in ex.entries():
            if rng.random() < 0.7:
                ex.fill_limit(i, rng.choice([None, 0.002, 0.1, 0.3]))
        ex.entry_rate, ex.getrate = 0.35, 0.2
        for p in tr.store.positions.values():
            if p.get("pending"):
                p["pending"]["deadline"] = 0
        for _ in range(8):
            tr.step_manage(NOW)
            if rng.random() < 0.2:
                tr.store.save()
                tr = restart(tr, ex)
        ex.rate = ex.entry_rate = ex.getrate = 0.0
        for p in tr.store.positions.values():
            p.pop("tp_retry", None)
        rounds(tr, 8)
        w = wrong(tr, ex, ("XUSDT", side))
        if w:
            bad.append((seed, w))
    assert bad == []


def test_entry_record_is_not_dropped_while_the_order_may_not_be_indexed_yet(tmp_path, monkeypatch):
    """進場單剛送出、程式馬上重啟，查單回「查無此單」（幣安還沒建好）：30 秒內不能當成沒下成而再買一次；
    過了寬限還查不到才放掉。"""
    import time as _time
    from denny_quant.trader import bot as botmod
    from denny_quant.trader.bot import client_tag, pos_id
    ex = Chaos()
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config(maker_entry=False)), ex)
    sig = make_signal()
    tr.store.entering[pos_id(sig)] = {"signal": sig.to_dict(), "tag": client_tag(sig), "t": _time.time(), "qty": 0.625,
                                      "base_usdt": 1.0, "risk_mult": 1.0, "step": 0.001, "tick": 0.01}
    tr.step_manage(NOW)
    tr.try_open(sig)                                    # 重掃到同一個訊號
    assert pos_id(sig) in tr.store.entering and not ex.positions() and not tr.store.positions
    monkeypatch.setattr(botmod, "ENTRY_LOOKUP_GRACE", 0.0)   # 過了寬限
    tr.step_manage(NOW)
    assert not tr.store.entering
    tr.try_open(sig)                                    # 這時重掃才會真的進場
    assert len(tr.store.positions) == 1
