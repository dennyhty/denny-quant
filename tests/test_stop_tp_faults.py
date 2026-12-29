"""撤舊止損失敗、止盈改市價平時只成交一部分 / 結果不明：記錄要和交易所一致，不能留下沒止損的數量。"""
import pandas as pd
import pytest
from chaos import Chaos, mismatches, opened
from test_trader import LONG, SHORT, T0, FakeExchange, make_signal

from denny_quant.trader.bot import Trader


@pytest.fixture(autouse=True)
def no_lookup_grace(monkeypatch):
    # 這裡的每一輪是瞬間的，正式環境隔幾秒到幾十秒：結果不明的單「查無此單先等 30 秒」當作已經過了。
    # 寬限本身在 test_review_round3.py 用假時鐘測
    monkeypatch.setattr("denny_quant.trader.bot.ENTRY_LOOKUP_GRACE", 0.0)


NOW = T0 + pd.Timedelta(minutes=30)


def one(tr):
    return next(iter(tr.store.positions.values()))


def lose_tp(ex, n):
    """第 n 個止盈單不見了，價格又越過它。"""
    tps = sorted((o for o in ex.algo.values() if o["type"] == "TAKE_PROFIT_MARKET"), key=lambda o: o["trigger"])
    o = tps[n]
    ex.done[o["algoId"]] = {**ex.algo.pop(o["algoId"]), "algoStatus": "CANCELED"}


@pytest.mark.parametrize("how", ["503", "lost"])
def test_old_stop_cancel_fails_then_next_tp(tmp_path, how):
    """TP1 後新止損掛上、撤舊止損失敗，下一輪 TP2 又成交：止損要真的在 TP1 價，不能只有記錄是。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex)
    ex.move(104.5)
    ex.plan = {"cancel": [how]}
    tr.step_manage(NOW)
    ex.move(112.5)
    tr.step_manage(NOW)
    tr.step_manage(NOW)
    assert mismatches(tr, ex) == []
    assert [o["trigger"] for o in ex.stops()] == [104.0] and tr._urgent == 0


def test_stale_stop_never_eats_the_sibling(tmp_path):
    """舊止損一直撤不掉，價格先後打到新、舊止損：同幣同向另一張單被多平的要照實扣掉。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, [make_signal(), make_signal(interval="4H", risk=20.0)])
    ex.move(104.5)
    ex.plan = {"cancel": ["503"] * 50}
    tr.step_manage(NOW)
    ex.move(95.0)   # 保本 100.1 和舊的 96 都打到，另一張的止損在 80
    ex.plan = {}
    for _ in range(3):
        tr.step_manage(NOW)
    assert mismatches(tr, ex) == []
    assert sum(1 for p in tr.store.ledger) + len(tr.store.positions) == 2


@pytest.mark.parametrize("n,px", [(0, 105.0), (1, 113.0), (2, 121.0)])
@pytest.mark.parametrize("how", ["partial", "none", "lost", "503", "4131"])
def test_missing_tp_closed_at_market(tmp_path, n, px, how):
    ex = Chaos()
    tr, sink = opened(tmp_path, ex)
    for k in range(n):
        ex.move([104.5, 112.5][k])
        tr.step_manage(NOW)
    lose_tp(ex, 0)
    ex.move(px)
    ex.plan = {"market": [how]}
    for _ in range(3):
        try:
            tr.step_manage(NOW)
        finally:
            assert ex.stops(), "倉位還在卻沒有止損"
    assert mismatches(tr, ex) == []
    assert one(tr)["tps_hit"] == n + 1 and tr._urgent == 0


def test_full_exit_tp_partially_filled_is_finished(tmp_path):
    """只有一個止盈而且要全平的策略（新幣做空）：只平一部分時要繼續平完。"""
    from dataclasses import replace
    sig = make_signal()
    sig = replace(sig, tps=sig.tps[:1], exit={"portions": [1.0]})
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, [sig])
    lose_tp(ex, 0)
    ex.move(105.0)
    ex.plan = {"market": ["partial"]}
    tr.step_manage(NOW)
    assert tr._urgent == 1 and ex.stops()
    tr.step_manage(NOW)
    tr.step_manage(NOW)
    assert not tr.store.positions and not ex.positions() and not ex.algo
    assert tr.store.ledger[-1]["pnl_source"] == "fills"


def two():
    return [make_signal(), make_signal(interval="4H", risk=20.0)]


def rounds(tr, n=4):
    for _ in range(n):
        tr.step_manage(NOW)


def test_dead_partial_tp_is_booked_once(tmp_path):
    """限價 TP1 成交一部分後被交易所取消、又補掛不上：那部分只能記一次，不能每輪重複記到「平倉」、把止損撤掉。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, maker_tp=True)
    p = one(tr)
    ex.partial(p["tp_ids"][0], 0.06, dead=True)
    ex.plan = {"tp": ["reject"]}
    rounds(tr, 12)
    assert p["remaining"] == pytest.approx(0.565) and len(p["fills"]) == 1 and ex.stops()


def test_dead_partial_tp_is_booked_when_the_stop_fills(tmp_path):
    """TP2 部分成交後被取消，接著止損成交：兩筆都要記到，另一張單不能被多扣或少扣。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, two(), maker_tp=True)
    a, b = tr.store.positions.values()
    ex.partial(a["tp_ids"][1], 0.1, dead=True)
    ex.move(95.0)
    rounds(tr)
    assert mismatches(tr, ex) == [] and len(tr.store.ledger) == 1
    assert b["remaining"] == pytest.approx(ex.pos[("XUSDT", "LONG")])


def test_partial_fill_never_leaks_into_another_trade(tmp_path):
    """A 的部分成交不能記到 B 頭上。"""
    from dataclasses import replace
    sig = make_signal()
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, [replace(sig, tps=sig.tps[:1], exit={"portions": [0.5]}),
                                     make_signal(interval="4H", risk=20.0)], maker_tp=True)
    a, b = tr.store.positions.values()
    ex.partial(a["tp_ids"][0], 0.1, dead=True)
    ex.trigger("STOP_MARKET", oid=a["stop_id"])
    ex.orders[b["tp_ids"][0]]["status"] = "CANCELED"
    b["tp_ids"][0] = None
    rounds(tr)
    assert b["fills"] == [] or sum(q for q, _ in b["fills"]) + b["remaining"] == pytest.approx(b["qty_f"])
    assert mismatches(tr, ex) == []


@pytest.mark.parametrize("px", [99.0, 101.0])
def test_unknown_stop_that_already_triggered(tmp_path, px):
    """保本止損其實掛上了但沒收到回應，重送前就觸發：重送被拒不代表它不存在，不能再掛一張或漏記。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, two())
    ex.move(104.5)
    ex.plan = {"stop": ["lost"]}
    tr.step_manage(NOW)
    ex.move(99.0)
    ex.move(px)
    rounds(tr)
    assert mismatches(tr, ex) == [] and tr._urgent == 0


def test_ban_while_resending_unknown_stop(tmp_path):
    """結果不明的止損，下一輪遇到 418：解封後不能把舊價位的那張當成新止損。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex)
    ex.move(104.5)
    ex.plan = {"stop": ["lost"]}
    tr.step_manage(NOW)
    ex.plan = {"stop": ["418"]}
    tr.step_manage(NOW)
    ex.move(112.5)
    rounds(tr)
    assert mismatches(tr, ex) == [] and [o["trigger"] for o in ex.stops()] == [104.0]


def test_failed_lookup_is_not_a_rejected_stop(tmp_path):
    """查不到上一張止損的結果時，不能當成「止損掛不上」去市價平倉。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex)
    ex.move(104.5)
    ex.plan = {"stop": ["lost"]}
    tr.step_manage(NOW)
    ex.move(112.5)
    ex.plan = {"q_algo_cid": [1, 1, 1]}
    for _ in range(3):
        tr.step_manage(NOW)
        assert ex.stops() and ex.pos[("XUSDT", "LONG")] > 0.3
    rounds(tr)
    assert mismatches(tr, ex) == [] and one(tr)["tps_hit"] == 2


@pytest.mark.parametrize("status", [418, 429])
def test_rate_limit_is_not_a_rejected_stop(tmp_path, status):
    """移止損時被限流：舊止損留著，不能平倉。"""
    from denny_quant.trader.binance import BinanceError
    ex = Chaos()
    tr, sink = opened(tmp_path, ex)
    ex.move(104.5)

    def limited(*a, **k):
        raise BinanceError(status, -1003, "Too many requests")
    ex.conditional_order = limited
    rounds(tr, 2)
    assert [o["trigger"] for o in ex.stops()] == [96.0] and ex.pos[("XUSDT", "LONG")] > 0.4
    del ex.conditional_order
    rounds(tr)
    assert mismatches(tr, ex) == [] and [o["trigger"] for o in ex.stops()] == [100.1]


@pytest.mark.parametrize("fault", [{"tp": ["503"] * 3}, {"q_algo": [0, 1, 0, 1]}, {"q_price": [1] * 3}])
def test_tp_trouble_never_blocks_the_missing_stop(tmp_path, fault):
    """止損和止盈都不見了，補止盈一直出錯：止損還是要在第一輪就補上。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex)
    lose_tp(ex, 0)
    so = ex.stops()[0]
    ex.done[so["algoId"]] = {**ex.algo.pop(so["algoId"]), "algoStatus": "CANCELED"}
    ex.plan = fault
    tr.step_manage(NOW)
    assert [o["trigger"] for o in ex.stops()] == [96.0]
    ex.plan = {}
    one(tr)["tp_retry"] = {}
    rounds(tr)
    assert mismatches(tr, ex) == []


@pytest.mark.parametrize("status", ["NEW", "PARTIALLY_FILLED"])
@pytest.mark.parametrize("what", ["tp", "close"])
def test_market_order_without_final_result_is_not_resent(tmp_path, status, what):
    """市價單回的還不是最後結果：先查，不能再送一張。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, two())
    a, b = tr.store.positions.values()
    if what == "tp":
        lose_tp(ex, 0)
        ex.move(105.0)
    else:
        a["exit_at"] = 1
    real, first = ex.market_order, [1]

    def early(*args, **k):
        r = real(*args, **k)
        return {**r, "status": status, "executedQty": "0.05" if status != "NEW" else "0"} if first and first.pop() else r
    ex.market_order = early
    rounds(tr)
    assert mismatches(tr, ex) == []
    assert len([x for x in ex.log if x[0] == "market" and not x[1].endswith("e")]) == 1


@pytest.mark.parametrize("sib", [False, True])
def test_time_exit_when_exchange_holds_less_than_recorded(tmp_path, sib):
    """手動平過一部分：時間到了要把真正剩下的平掉，不能每輪 -2022；另一張單的份不能動。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, [make_signal(), make_signal(interval="4H", risk=20.0)] if sib else None)
    p = one(tr)
    if sib:
        tr.store.positions = dict(reversed(tr.store.positions.items()))
    ex.pos[("XUSDT", "LONG")] -= 0.2
    p["exit_at"] = 1
    rounds(tr)
    if sib:  # 合併倉位夠大：平的是這張記錄的數量，幣安分不出來，另一張由每小時對帳提醒
        assert p not in tr.store.positions.values()
    else:
        assert not tr.store.positions and not ex.positions() and any("比記錄少" in m for m in sink)


def test_sibling_share_survives_a_write_off(tmp_path):
    """記錄比交易所多、又有同幣同向另一張單：只平自己那份，另一張要留得住。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, two())
    a, b = tr.store.positions.values()
    ex.pos[("XUSDT", "LONG")] = b["remaining"] + 0.1
    a["exit_at"] = 1
    rounds(tr)
    assert list(tr.store.positions.values()) == [b] and mismatches(tr, ex) == []


def test_write_off_counts_open_partial_fills_once(tmp_path):
    """倉位比記錄少，是因為還掛著的止盈已成交一部分：照成交記一次，不能又當成手動平掉再扣一次。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, maker_tp=True)
    p = one(tr)
    ex.partial(p["tp_ids"][1], 0.05)
    p["exit_at"] = 1
    rounds(tr)
    assert not tr.store.positions and not ex.positions()
    assert tr.store.ledger[-1]["pnl_source"] == "fills" and not any("比記錄少" in m for m in sink)


def test_time_exit_with_a_resting_sibling(tmp_path):
    """另一張單的限價進場還掛著：不能讓這張平不掉，也不能算到它的份。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex)
    p = one(tr)
    ex.pos[("XUSDT", "LONG")] -= 0.2
    o = ex.limit_order("XUSDT", "BUY", "LONG", "0.3", "90", "rest")
    ex.fill_limit(o["orderId"], 0.1)
    s = {**p, "pending": {"order": o["orderId"], "price": 90.0, "deadline": 9e12, "partial_at": 9e12, "resting": True, "qty_f": 0.3}}
    for k in ("remaining", "stop_id", "tp_ids"):
        s.pop(k)
    tr.store.positions["rest"] = s
    p["exit_at"] = 1
    rounds(tr)
    assert list(tr.store.positions) == ["rest"] and ex.pos[("XUSDT", "LONG")] == pytest.approx(0.1)


def test_time_exit_after_unknown_stop_triggered(tmp_path):
    """結果不明的止損其實掛上又成交了，接著時間到要平倉：不能再平一次，平到另一張單。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, two())
    a, b = tr.store.positions.values()
    ex.move(104.5)
    ex.plan = {"stop": ["lost"]}
    tr.step_manage(NOW)
    ex.move(99.0)
    a["exit_at"] = 1
    rounds(tr)
    assert list(tr.store.positions.values()) == [b] and mismatches(tr, ex) == []


def test_unknown_reduced_entry_stop_is_found(tmp_path):
    """進場止損用縮小後的數量重掛（id 多一個 c）而結果不明：要用實際送出的 id 去查，不能留下一張沒人管的。"""
    from denny_quant.trader.binance import BinanceError, OrderUnknown
    ex = Chaos()
    real, n = ex.conditional_order, []

    def flaky(*a, **k):
        n.append(k["client_id"])
        if len(n) == 1:
            ex.pos[("XUSDT", "LONG")] -= 0.1
            raise BinanceError(400, -2022, "ReduceOnly Order is rejected.")
        r = real(*a, **k)
        if len(n) == 2:
            raise OrderUnknown("逾時，其實掛上了")
        return r
    ex.conditional_order = flaky
    ex.plan = {"market": ["4131"]}
    tr, sink = opened(tmp_path, ex)
    rounds(tr, 6)
    assert len(ex.stops()) == len(tr.store.positions) and tr._urgent == 0
    if tr.store.positions:
        assert ex.stops()[0]["algoId"] == one(tr)["stop_id"]


def test_unknown_sibling_close_is_not_written_off_from_this_trade(tmp_path):
    """手動少了一部分，另一張又剛平倉但沒收到結果：不能把它平掉的算成這張少的，留下沒人管、沒止損的倉位。"""
    from dataclasses import replace
    ex = Chaos()
    b = replace(make_signal(interval="4H", risk=6.0), tps=[], exit={"portions": []})
    tr, sink = opened(tmp_path, ex, [b, make_signal()], maker_tp=True)
    for p in tr.store.positions.values():
        p["exit_at"] = 1
    ex.pos[("XUSDT", "LONG")] -= 0.2
    ex.plan = {"market": ["lost"]}
    rounds(tr, 6)
    assert not tr.store.positions and not ex.positions() and not ex.stops()


@pytest.mark.parametrize("portions", [[0.5], [1.0], [0.25, 0.25, 0.25]])
@pytest.mark.parametrize("maker", [True, False])
def test_tp_fills_just_before_a_time_exit(tmp_path, portions, maker):
    """時間到要平倉，撤止盈的前一刻止盈剛好成交：只能再平剩下的，不能平到另一張單。"""
    from dataclasses import replace
    sig = make_signal()
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, [replace(sig, tps=sig.tps[:len(portions)], exit={"portions": portions}),
                                     make_signal(interval="4H", risk=6.0)], maker_tp=maker)
    a, b = tr.store.positions.values()
    a["exit_at"], tid = 1, a["tp_ids"][0]
    name = "cancel_order" if maker else "cancel_conditional"
    real = getattr(ex, name)

    def race(*args):
        if args[-1] == tid and maker and ex.orders[tid]["status"] == "NEW":
            ex.fill_limit(tid)
        elif args[-1] == tid and tid in ex.algo:
            ex.trigger("TAKE_PROFIT_MARKET", oid=tid)
        return real(*args)
    setattr(ex, name, race)
    rounds(tr, 5)
    assert list(tr.store.positions.values()) == [b] and mismatches(tr, ex) == []
    assert tr.store.ledger[-1]["pnl"] > 0 and tr.store.ledger[-1]["pnl_source"] == "fills"


def test_over_close_is_found_while_another_entry_is_pending(tmp_path):
    """A 的止損多平到 B，同時 C 的限價進場剛成交還沒處理：C 的數量不能掩蓋 B 少掉的。"""
    ex = Chaos()
    tr, sink = opened(tmp_path, ex, two(), maker_tp=True)
    a, b = tr.store.positions.values()
    ex.partial(a["tp_ids"][0], 0.1)
    o = FakeExchange.limit_order(ex, "XUSDT", "BUY", "LONG", "0.3", "96", "rest")
    s = {**b, "pending": {"order": o["orderId"], "price": 96.0, "deadline": 9e12, "partial_at": 9e12, "resting": True,
                          "qty_f": 0.5}, "remaining": 0.0, "fills": [], "stop_id": None, "tp_ids": []}
    tr.store.positions["rest"] = s
    ex.fill_limit(o["orderId"], 0.29)
    ex.trigger("STOP_MARKET", oid=a["stop_id"])
    rounds(tr)
    assert b["remaining"] == pytest.approx(ex.pos[("XUSDT", "LONG")] - 0.29)


def test_repeated_warning_is_kept_once(tmp_path):
    """每輪都失敗時，同一句提醒不能一直接下去（超過 Telegram 長度上限會整則送不出去）。"""
    from denny_quant.trader.bot import _warn
    p = {}
    for _ in range(50):
        _warn(p, "甲")
        _warn(p, "乙")
    assert p["warn"] == "甲；乙"


def run_chaos(tmp_path, seed, steps=25, rate=0.35, getrate=0.08, partial=0.1):
    """兩張同幣同向的單，價格亂走、請求隨機出錯、偶爾重啟；故障停止後再跑幾輪，記錄必須和交易所完全一致。
    seed 決定做多 / 做空、條件單 / 限價止盈。回傳 (Trader, 交易所, 倉位的 key)。"""
    ex = Chaos(seed=seed)
    side, d = (LONG, 1) if seed % 2 else (SHORT, -1)
    maker = seed % 4 < 2
    if seed % 3 == 0:                            # 有時連進場時的止損、止盈都出錯
        ex.rate = rate
    tr, sink = opened(tmp_path, ex, [make_signal(side=side), make_signal(side=side, interval="4H", risk=6.0)], maker)
    ex.df = pd.DataFrame({"time": [T0], "open": [100.0], "high": [100.0], "low": [100.0], "close": [100.0], "volume": [1.0]})
    ex.rate, ex.getrate = rate, getrate
    px = 100.0
    for i in range(steps):
        px = min(130.0, max(70.0, px * (1 + ex.rng.gauss(0.002 * d, 0.02))))
        ex.move(px)
        if ex.rng.random() < partial:            # 限價止盈成交一部分，有時接著被取消
            lim = [q for q, o in getattr(ex, "orders", {}).items() if o["status"] == "NEW"]
            if lim:
                q = ex.rng.choice(lim)
                f = round(ex.orders[q]["qty"] * ex.rng.uniform(0.2, 0.8), 3)
                if 0 < f < ex.orders[q]["qty"] and f <= ex.pos.get(("XUSDT", side), 0.0):
                    ex.partial(q, f, dead=ex.rng.random() < 0.5)
        if ex.rng.random() < 0.02 and tr.store.positions:   # 時間出場
            next(iter(tr.store.positions.values()))["exit_at"] = 1
        if ex.rng.random() < 0.15:
            lose_random_tp(ex)
        if ex.rng.random() < 0.05:               # 程式重啟
            tr = Trader(tr.cfg, ex, tr.broker, tr.notify, tr.filters)
            try:
                tr.broker.reconcile(tr.store, tr.notify)
            except Exception:                    # Trader.run 也是接住、照常往下
                pass
        tr.step_manage(NOW)
    ex.rate = ex.getrate = 0.0
    for p in tr.store.positions.values():       # 明確被拒的止盈是每小時再試：當作一小時過了
        p["tp_retry"] = {}
    for _ in range(8):
        tr.step_manage(NOW)
    return tr, ex, ("XUSDT", side)


def lose_random_tp(ex):
    algo = [o for o in ex.algo.values() if o["type"] == "TAKE_PROFIT_MARKET"]
    lim = [o for o in getattr(ex, "orders", {}).values() if o["status"] == "NEW"]
    if algo:
        o = ex.rng.choice(algo)
        ex.done[o["algoId"]] = {**ex.algo.pop(o["algoId"]), "algoStatus": "CANCELED"}
    elif lim:
        ex.rng.choice(lim)["status"] = "CANCELED"


@pytest.mark.parametrize("block", range(10))
def test_random_faults_end_consistent(tmp_path, block):
    for seed in range(block * 40, block * 40 + 40):
        tr, ex, key = run_chaos(tmp_path / str(seed), seed)
        assert mismatches(tr, ex, key) == [], f"seed {seed}"
        assert tr._urgent == 0, f"seed {seed}"
