"""撤舊止損失敗、止盈改市價平時只成交一部分 / 結果不明：記錄要和交易所一致，不能留下沒止損的數量。"""
import pandas as pd
import pytest
from chaos import Chaos, mismatches, opened
from test_trader import LONG, SHORT, T0, make_signal

from denny_quant.trader.bot import Trader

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


def run_chaos(tmp_path, seed, steps=25, rate=0.35):
    """兩張同幣同向的單，價格亂走、請求隨機出錯、偶爾重啟；故障停止後再跑幾輪，記錄必須和交易所完全一致。
    seed 決定做多 / 做空、條件單 / 限價止盈。回傳 (Trader, 交易所, 倉位的 key)。"""
    ex = Chaos(seed=seed)
    side, d = (LONG, 1) if seed % 2 else (SHORT, -1)
    maker = seed % 4 < 2
    if seed % 3 == 0:                            # 有時連進場時的止損、止盈都出錯
        ex.rate = rate
    tr, sink = opened(tmp_path, ex, [make_signal(side=side), make_signal(side=side, interval="4H", risk=6.0)], maker)
    ex.df = pd.DataFrame({"time": [T0], "open": [100.0], "high": [100.0], "low": [100.0], "close": [100.0], "volume": [1.0]})
    ex.rate = rate
    px = 100.0
    for i in range(steps):
        px = min(130.0, max(70.0, px * (1 + ex.rng.gauss(0.002 * d, 0.02))))
        ex.move(px)
        if ex.rng.random() < 0.15:
            lose_random_tp(ex)
        if ex.rng.random() < 0.05:               # 程式重啟
            tr = Trader(tr.cfg, ex, tr.broker, tr.notify, tr.filters)
            try:
                tr.broker.reconcile(tr.store, tr.notify)
            except Exception:                    # Trader.run 也是接住、照常往下
                pass
        tr.step_manage(NOW)
    ex.rate = 0.0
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
