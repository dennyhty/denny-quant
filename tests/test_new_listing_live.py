"""新幣做空（new_listing）：訊號、進場、止損止盈、時間出場。"""
import pandas as pd
import pytest

import denny_quant.trader.bot as botmod
from denny_quant.signals import new_listing as nl
from denny_quant.signals.tracker import track
from denny_quant.trader.bot import Config, LiveBroker, Notifier, PaperBroker, Trader, client_tag, pos_id
from tests.test_trader import FakeExchange

CLOSE = pd.Timestamp("2026-12-26 08:00", tz="UTC")
BAR = pd.Timedelta(hours=4)
NEW = "NEWUSDT"


def bars(n_closed=6, px=100.0, close=CLOSE, extra=()):
    """收在 close 的 n_closed 根，加上之後的 K 線 extra = [(high, low, close)]。"""
    rows = [(px, px, px)] * n_closed + list(extra)
    df = pd.DataFrame(rows, columns=["high", "low", "close"])
    df["open"], df["volume"] = df["close"], 1.0
    df["time"] = pd.date_range(close - n_closed * BAR, periods=len(df), freq="4h")
    return df


def symbol(name, min_notional="5", **kw):
    return {"symbol": name, "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT", "underlyingType": "COIN",
            "onboardDate": int((CLOSE - 6 * BAR).timestamp() * 1000),
            "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001", "maxQty": "100000"},
                        {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                        {"filterType": "MIN_NOTIONAL", "notional": min_notional}], **kw}


class Venue(FakeExchange):
    def __init__(self, price=100.0, df=None, symbols=None):
        super().__init__(price, bars() if df is None else df)
        self.symbols = [symbol(NEW)] if symbols is None else symbols
        self.levs, self.info_calls = [], 0

    def exchange_info(self):
        self.info_calls += 1
        return {"symbols": self.symbols}

    def balance_usdt(self):
        return 505.0

    def set_leverage(self, s, lev):
        self.levs.append((s, lev))


def make(tmp_path, monkeypatch, ex, data=None, late=15.0, **kw):
    clock = [CLOSE.timestamp() + late]
    monkeypatch.setattr(botmod.time, "time", lambda: clock[0])
    cfg = Config(mode="live", state_dir=tmp_path, coins=[], risk=0.003, new_listing=True, engulf=False,
                 maker_entry=True, maker_tp=True, min_adv=3e7, skip_neg_funding_short=True, market_neg_funding_max=0.4, **kw)
    sink = []
    tr = Trader(cfg, data or ex, LiveBroker(ex, data or ex, cfg), Notifier("test", sink=sink), {})
    tr._clock, tr._sleep = (lambda: clock[0]), (lambda s: None)
    old = int((CLOSE - BAR).timestamp() * 1000)
    tr.store.processed.update({"2H": int(CLOSE.timestamp() * 1000), "4H": int(CLOSE.timestamp() * 1000), "new_listing|4H": old})
    return tr, sink, clock


def now(clock):
    return pd.Timestamp(clock[0], unit="s", tz="UTC")


def one(tr):
    assert len(tr.store.positions) == 1
    return next(iter(tr.store.positions.values()))


# ---------- 訊號 ----------
def test_signal_only_on_the_sixth_bar():
    for k in (1, 5, 7, 11):
        assert nl.signal_at(NEW, bars(k), CLOSE) is None
    s = nl.signal_at(NEW, bars(6, extra=[(101, 99, 100)]), CLOSE)   # 還沒收完的那根不算
    assert (s.side, s.price, s.sl, s.tps) == ("SHORT", 100.0, pytest.approx(130.0), [pytest.approx(70.0)])
    assert nl.signal_at(NEW, bars(6, close=CLOSE - BAR), CLOSE) is None


@pytest.mark.parametrize("bad", [{"contractType": "TRADIFI_PERPETUAL"}, {"underlyingType": "EQUITY"}, {"underlyingType": None},
                                 {"status": "PENDING_TRADING"}, {"quoteAsset": "USDC"}, {"onboardDate": 1}])
def test_candidates_exclude_stocks_old_and_untraded(bad):
    t = int(CLOSE.timestamp() * 1000)
    assert nl.candidates({"symbols": [symbol(NEW), symbol("BADUSDT", **bad)]}, t) == [NEW]


# ---------- 進場 ----------
def test_opens_short_at_market_with_stop_and_tp(tmp_path, monkeypatch):
    ex = Venue()
    tr, sink, clock = make(tmp_path, monkeypatch, ex)
    tr.step_entries(now(clock))
    p = one(tr)
    assert "pending" not in p and p["strategy"] == "new_listing"
    assert p["entry"] == 100 and p["stop"] == pytest.approx(130) and p["tps"] == [pytest.approx(70)]
    qty = ex.positions()[(NEW, "SHORT")]
    assert 5.25 <= qty * 100 < 5.35                                       # 0.3% 風險約 5 U，加 5% 避開最小名目金額
    assert p["risk_usdt"] / 505 < 0.0032
    stop = [o for o in ex.algo.values() if o["type"] == "STOP_MARKET"]
    assert len(stop) == 1 and stop[0]["trigger"] == 130 and stop[0]["qty"] == pytest.approx(qty)
    tp = list(ex.orders.values())
    assert len(tp) == 1 and tp[0]["side"] == "BUY" and tp[0]["price"] == 70 and tp[0]["qty"] == pytest.approx(qty)
    assert ex.levs == [(NEW, 1)]
    assert p["exit_at"] == int((CLOSE + pd.Timedelta(days=7)).timestamp() * 1000)
    assert "新幣做空" in sink[-1] and "已開倉" in sink[-1]
    tr.step_entries(now(clock))                                          # 同一根不會再做
    one(tr)


def test_larger_equity_is_not_bumped(tmp_path, monkeypatch):
    ex = Venue()
    ex.balance_usdt = lambda: 5000.0
    tr, _, clock = make(tmp_path, monkeypatch, ex)
    tr.step_entries(now(clock))
    assert one(tr)["risk_usdt"] == pytest.approx(15.0, rel=1e-3)


def test_first_start_does_not_open(tmp_path, monkeypatch):
    ex = Venue()
    tr, _, clock = make(tmp_path, monkeypatch, ex)
    del tr.store.processed["new_listing|4H"]
    tr.step_entries(now(clock))
    assert not tr.store.positions


def test_late_scan_does_not_chase(tmp_path, monkeypatch):
    ex = Venue()
    tr, sink, clock = make(tmp_path, monkeypatch, ex, late=3600)
    tr.step_entries(now(clock))
    assert not tr.store.positions and not ex.positions() and "不追" in sink[-1]


def test_testnet_without_the_coin_is_skipped(tmp_path, monkeypatch):
    ex = Venue(symbols=[])
    tr, sink, clock = make(tmp_path, monkeypatch, ex, data=Venue())
    tr.step_entries(now(clock))
    assert not tr.store.positions and "沒有這個合約" in sink[-1]
    assert next(iter(tr.store.skipped.values()))["kind"] == "unlisted"


def test_exchange_info_failure_retries_next_loop(tmp_path, monkeypatch):
    ex = Venue()
    tr, _, clock = make(tmp_path, monkeypatch, ex)
    good, ex.exchange_info = ex.exchange_info, lambda: (_ for _ in ()).throw(RuntimeError("斷線"))
    with pytest.raises(RuntimeError):
        tr.step_entries(now(clock))
    assert not tr.store.positions
    ex.exchange_info = good
    clock[0] += 60
    tr.step_entries(now(clock))
    one(tr)


def test_huge_minimum_order_is_rejected_by_max_risk(tmp_path, monkeypatch):
    ex = Venue(symbols=[symbol(NEW, min_notional="100")])                # 100 U × 30% = 30 U 風險
    tr, sink, clock = make(tmp_path, monkeypatch, ex)
    tr.step_entries(now(clock))
    assert not tr.store.positions and "超過上限" in sink[-1]


def test_stop_failure_closes_position(tmp_path, monkeypatch):
    ex = Venue()
    ex.fail_stop = True
    tr, sink, clock = make(tmp_path, monkeypatch, ex)
    tr.step_entries(now(clock))
    assert not tr.store.positions and not ex.positions() and "已市價平倉" in sink[-1]


def test_disabled_never_queries(tmp_path):
    ex = Venue()
    cfg = Config(mode="live", state_dir=tmp_path, coins=[])
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("t", sink=[]), {})
    assert ("new_listing", "4H") not in tr.slots


# ---------- 出場 ----------
def opened(tmp_path, monkeypatch):
    ex = Venue()
    tr, sink, clock = make(tmp_path, monkeypatch, ex)
    tr.step_entries(now(clock))
    return ex, tr, sink, clock


def test_take_profit_closes_everything_and_cancels_stop(tmp_path, monkeypatch):
    ex, tr, _, clock = opened(tmp_path, monkeypatch)
    ex.px = 70.0
    ex.fill_limit(next(iter(ex.orders)))
    clock[0] += 3600
    tr.step_manage(now(clock))
    assert not tr.store.positions and not ex.positions() and not ex.algo
    assert tr.store.ledger[-1]["strategy"] == "new_listing" and 0.9 < tr.store.ledger[-1]["r"] < 1.1


def test_stop_closes_everything_and_cancels_tp(tmp_path, monkeypatch):
    ex, tr, _, clock = opened(tmp_path, monkeypatch)
    ex.trigger("STOP_MARKET")
    clock[0] += 3600
    tr.step_manage(now(clock))
    assert not tr.store.positions and not ex.positions() and not ex.open_orders()
    assert -1.2 < tr.store.ledger[-1]["r"] < -0.95


def test_time_exit_exactly_seven_days(tmp_path, monkeypatch):
    ex, tr, sink, clock = opened(tmp_path, monkeypatch)
    end = (CLOSE + pd.Timedelta(days=7)).timestamp()
    clock[0] = end - 1
    tr.step_manage(now(clock))
    one(tr)
    ex.px, clock[0] = 90.0, end + 5
    tr.step_manage(now(clock))
    assert not tr.store.positions and not ex.positions() and not ex.algo and not ex.open_orders()
    assert any("持倉已滿 42 根" in m for m in sink)


# ---------- 紙上 / tracker / id ----------
def test_tracker_times_out_on_the_42nd_closed_bar():
    s = nl.signal_at(NEW, bars(), CLOSE)
    flat = [(101, 99, 100)]
    assert track(s, bars(extra=flat * 42)).status == "OPEN"              # 第 42 根還可能沒收完
    r = track(s, bars(extra=flat * 41 + [(101, 80, 80)] + flat))
    assert r.status == "CLOSED" and r.events[-1].kind == "TIMEOUT" and r.realized_r == pytest.approx(0.2 / 0.3, abs=0.01)
    assert track(s, bars(extra=[(100, 69, 75)])).realized_r == pytest.approx(1.0, abs=0.01)


def test_paper_broker(tmp_path, monkeypatch):
    ex = Venue()
    tr, _, clock = make(tmp_path, monkeypatch, ex, paper_equity=505.0)
    tr.broker = PaperBroker(ex, tr.cfg)
    tr.step_entries(now(clock))
    one(tr)
    ex.df = bars(extra=[(131, 100, 120)])
    clock[0] += 5 * 3600
    tr.step_manage(now(clock))
    assert not tr.store.positions and tr.store.ledger[-1]["r"] < -0.95


def test_ids_do_not_collide_with_vegas():
    s = nl.signal_at(NEW, bars(), CLOSE)
    assert client_tag(s).startswith("n4H") and pos_id(s).endswith("|new_listing")


def test_cli_enables_by_default_and_flag_disables(monkeypatch, tmp_path):
    import binance_trader as bt
    seen = []

    class T:
        def __init__(self, cfg, *a, **k):
            seen.append(cfg.new_listing)

        def run(self, once=False):
            pass

    monkeypatch.setattr(bt, "Trader", T)
    monkeypatch.setattr(bt.BinanceFutures, "exchange_info", lambda self: {"symbols": []})
    monkeypatch.setattr(bt.signal, "signal", lambda *a: None)
    for extra in ([], ["--no-new-listing"]):
        bt.main(["--mode", "paper", "--state-dir", str(tmp_path), *extra])
    assert seen == [True, False]


def test_notifications_link_to_the_trade_open_and_closed(tmp_path, monkeypatch):
    """開倉、時間到平倉的通知都連到同一張單（持倉 id 後面帶 new_listing）。"""
    ex = Venue()
    tr, sink, clock = make(tmp_path, monkeypatch, ex)
    tr.step_entries(now(clock))
    pid = next(iter(tr.store.positions))
    assert pid.endswith("|SHORT|%d|new_listing" % int(CLOSE.timestamp()))
    assert any("已開倉" in m and l == pid for m, l in tr.notify.links)
    ex.px = 90.0
    clock[0] = one(tr)["exit_at"] / 1000 + 2
    tr.step_manage(now(clock))
    assert not tr.store.positions
    assert any("已平倉" in m and l == pid for m, l in tr.notify.links)
    assert {l for _, l in tr.notify.links} == {pid}
