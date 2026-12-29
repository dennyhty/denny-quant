"""Upbit 開盤做空（upbit_listing）：新市場偵測、T0 + 60 分鐘進場、每幣一次、各種不做的情況、Upbit／公告來源故障。"""
import pandas as pd
import pytest

import denny_quant.trader.bot as botmod
from denny_quant.signals import delist_short as ds
from denny_quant.signals import upbit_listing as ub
from denny_quant.trader.bot import Config, LiveBroker, Notifier, Store, Trader
from tests.test_new_listing_live import Venue as BaseVenue
from tests.test_new_listing_live import one, symbol

T0 = 1_798_100_000_000            # 該幣 KRW 市場第一根 1 分 K（毫秒）
ENTRY = T0 + 3_600_000           # 規格：T0 + 60 分鐘（寫死，不跟程式的常數連動）
FAR = 4_133_404_800_000
ONBOARD = T0 - 20 * ub.DAY
OLD_SPOT = {"title": "Binance Will Delist ZZZ on 2026-01-01", "release": T0 - 90 * ub.DAY, "code": "old"}
MARKETS = {f"C{i}" for i in range(150)}


class Upbit:
    def __init__(self, t0=T0):
        self.markets, self.t0, self.err = set(MARKETS), {}, None
        self.candle_t0 = t0

    def krw_bases(self):
        if self.err:
            raise self.err
        return set(self.markets)

    def first_candle(self, base, now):
        if self.err:
            raise self.err
        return self.t0.get(base)

    def list_market(self, base, t0=T0):
        self.markets.add(base)
        self.t0[base] = t0


class Spot:
    """幣安下架公告清單（只有 articles）。"""

    def __init__(self, *arts):
        self.list, self.err = [OLD_SPOT, *arts], None

    def articles(self, now):
        if self.err:
            raise self.err
        return self.list


class Venue(BaseVenue):
    def __init__(self, *syms, price=100.0, **kw):
        super().__init__(price, None, [symbol(s, deliveryDate=FAR, onboardDate=ONBOARD, **kw) for s in syms or ("AAAUSDT",)])


def make(tmp_path, monkeypatch, ex, up, spot=None, start=T0 - 3_600_000):
    clock = [start / 1000]
    monkeypatch.setattr(botmod.time, "time", lambda: clock[0])
    cfg = Config(mode="live", state_dir=tmp_path, coins=[], risk=0.003, upbit_short=True, engulf=False, maker_entry=True,
                 maker_tp=True, min_adv=3e7, skip_neg_funding_short=True, market_neg_funding_max=0.4)
    sink = []
    tr = Trader(cfg, ex, LiveBroker(ex, ex, cfg), Notifier("test", sink=sink), {}, announcements=spot or Spot(), upbit_feed=up)
    tr._clock, tr._sleep = (lambda: clock[0]), (lambda s: None)
    return tr, sink, clock


def at(tr, clock, ms):
    clock[0] = ms / 1000
    tr.poll_upbit()


def started(tmp_path, monkeypatch, ex, up, **kw):
    tr, sink, clock = make(tmp_path, monkeypatch, ex, up, **kw)
    tr.poll_upbit()                         # 第一次啟動：記下現有的市場
    return tr, sink, clock


# ---------- Upbit 回應 ----------
class Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


def feed_of(payload, status=200):
    return ub.Feed(session=type("S", (), {"get": lambda self, *a, **k: Resp(payload, status)})())


def all_markets(n=150):
    return [{"market": f"KRW-C{i}"} for i in range(n)] + [{"market": "BTC-ETH"}]


def test_feed_markets_ok():
    assert feed_of(all_markets()).krw_bases() == MARKETS


@pytest.mark.parametrize("payload", [ValueError("html"), {}, [], [{"x": 1}], [{"market": 5}], [{"market": "krw btc"}], all_markets(50),
                                     [{"market": "BTC-ETH"}] * 200])
def test_feed_refuses_unknown_format(payload):
    with pytest.raises((ub.FormatError, RuntimeError)):
        feed_of(payload).krw_bases()


def test_feed_http_error():
    with pytest.raises(RuntimeError):
        feed_of({}, 429).krw_bases()


def candles(*times):
    return [{"candle_date_time_utc": pd.Timestamp(t, unit="ms").strftime("%Y-%m-%dT%H:%M:%S")} for t in times]


def test_first_candle_is_the_earliest_and_none_when_empty():
    assert feed_of(candles(T0 + 2 * ub.MIN, T0, T0 + ub.MIN)).first_candle("AAA", T0 + 10 * ub.MIN) == T0
    assert feed_of([]).first_candle("AAA", T0) is None


def test_first_candle_refuses_old_markets_and_bad_format():
    full = candles(*[T0 + i * ub.MIN for i in range(200)])
    with pytest.raises(ub.TooOld):                      # 翻了 3 頁都還是滿的：查不準
        feed_of(full).first_candle("AAA", T0 + DAY_OF(3))
    for bad in ({}, [{"x": 1}], [{"candle_date_time_utc": "not a date"}]):
        with pytest.raises(ub.FormatError):
            feed_of(bad).first_candle("AAA", T0)
    with pytest.raises(ub.FormatError):                      # K 線時間比現在還晚
        feed_of(candles(T0 + 3_600_000)).first_candle("AAA", T0)


def DAY_OF(n):
    return n * ub.DAY


# ---------- 進場 ----------
def test_opens_sixty_minutes_after_first_candle_with_stop_and_no_tp(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")                                                                   # 起動後才出現的新市場
    at(tr, clock, T0 + 5 * ub.MIN)
    assert not ex.positions()
    at(tr, clock, ENTRY - 30_000)
    assert not ex.positions() and tr._upbit_next == ENTRY / 1000                             # 準時在 T0 + 60 分鐘醒來
    at(tr, clock, ENTRY)
    p = one(tr)
    assert p["strategy"] == "upbit_listing" and p["side"] == "SHORT" and p["stop"] == pytest.approx(130) and p["tps"] == []
    qty = ex.positions()[("AAAUSDT", "SHORT")]
    assert 5.25 <= qty * 100 < 5.35
    assert [o["type"] for o in ex.algo.values()] == ["STOP_MARKET"] and not getattr(ex, "orders", {})
    assert ex.levs == [("AAAUSDT", 1)]
    assert p["exit_at"] == ENTRY + 7 * 86_400_000                                                   # 7 天
    assert "沒有止盈" in sink[-1] and "Upbit 開盤做空" in sink[-1]
    for k in range(1, 5):                                                                   # 同一個市場不會再做
        at(tr, clock, ENTRY + k * 60_000)
    one(tr)


def test_exit_before_contract_settlement(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    ex.symbols[0]["deliveryDate"] = ENTRY + 3 * ub.DAY
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    assert one(tr)["exit_at"] == ENTRY + 3 * ub.DAY - ub.HOUR


def test_existing_markets_at_first_start_are_never_traded(tmp_path, monkeypatch):
    ex, up = Venue("C1USDT"), Upbit()
    up.t0["C1"] = T0
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    for k in range(5):
        at(tr, clock, T0 + k * 30 * ub.MIN)
    assert not ex.positions() and "pending" in tr.store.upbit and not tr.store.upbit["pending"]


def test_market_listed_but_no_trades_yet_waits_then_gives_up(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.markets.add("AAA")                                                                   # 列出來但還沒有 K 線
    at(tr, clock, T0)
    assert not ex.positions() and "AAA" in tr.store.upbit["pending"]
    up.t0["AAA"] = T0 + 10 * ub.MIN
    at(tr, clock, T0 + ub.MIN)
    assert tr.store.upbit["pending"]["AAA"]["t0"] == T0 + 10 * ub.MIN
    tr2, sink2, clock2 = started(tmp_path / "b", monkeypatch, ex, Upbit())
    tr2.upbit_feed.markets.add("BBB")
    at(tr2, clock2, T0)
    at(tr2, clock2, T0 + ub.DAY + 1)
    assert not tr2.store.upbit["pending"] and "放棄" in sink2[-1]


def test_never_twice_after_restart(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    qty = ex.positions()[("AAAUSDT", "SHORT")]
    saved = Store(tmp_path / "live.json")
    assert saved.upbit["seen"] == {"AAAUSDT": T0} and "AAA" in saved.upbit["known"] and not saved.upbit["pending"]
    tr2, _, clock2 = make(tmp_path, monkeypatch, ex, up, start=ENTRY + 60_000)
    tr2.store.positions.clear()                                                             # 就算那張已經平倉
    tr2.poll_upbit()
    assert ex.positions()[("AAAUSDT", "SHORT")] == qty


def test_restart_between_detection_and_entry_still_opens_once(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    at(tr, clock, T0 + 3 * ub.MIN)
    tr2, _, clock2 = make(tmp_path, monkeypatch, ex, up, start=ENTRY)                       # 程式在等待期間重啟
    tr2.poll_upbit()
    tr2.poll_upbit()
    one(tr2)


def test_marked_before_order_so_a_failed_order_is_not_repeated(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    calls = []

    def boom(*a, **k):
        calls.append(dict(Store(tmp_path / "live.json").upbit["seen"]))
        raise RuntimeError("bad")
    ex.market_order = boom
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    at(tr, clock, ENTRY + 60_000)
    assert calls == [{"AAAUSDT": T0}] and "開倉失敗" in sink[-1]


def test_late_is_not_chased(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    at(tr, clock, ENTRY + 31 * ub.MIN)                                                      # 程式剛好那段時間掛掉
    assert not ex.positions() and "不追" in sink[-1] and not tr.store.upbit["pending"]
    up.list_market("BBB", T0 + 5 * ub.MIN)
    at(tr, clock, ENTRY + 31 * ub.MIN + 60_000)
    assert not ex.positions()


def test_late_but_inside_window_still_opens(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    at(tr, clock, ENTRY + 29 * ub.MIN)
    one(tr)


# ---------- 不做的情況 ----------
@pytest.mark.parametrize("base, venue_kw, spot, text", [
    ("USDC", {}, [], "穩定幣"),
    ("AAA", {"onboardDate": T0 - 10 * ub.DAY}, [], "滿 14 天"),
    ("AAA", {"underlyingType": "COMMODITY"}, [], "滿 14 天"),
    ("AAA", {"status": "SETTLING"}, [], "滿 14 天"),
    ("AAA", {}, [{"title": "Binance Will Delist AAA, BBB on 2026-12-20", "release": T0 - 10 * ub.DAY, "code": "d"}], "30 天內"),
    ("AAA", {}, [{"title": "Binance Will Delist AAA and Support Rebranding", "release": T0 - 10 * ub.DAY, "code": "d"}], "30 天內"),
    ("AAA", {"deliveryDate": ENTRY + 3_600_000}, [], "太快結算"),
])
def test_does_not_open(tmp_path, monkeypatch, base, venue_kw, spot, text):
    ex, up = Venue(f"{base}USDT"), Upbit()
    ex.symbols[0].update(venue_kw)
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up, spot=Spot(*spot))
    up.list_market(base)
    at(tr, clock, ENTRY)
    assert not ex.positions() and text in sink[-1] and not tr.store.upbit["pending"]


def test_old_delist_notice_does_not_block(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    old = {"title": "Binance Will Delist AAA on 2026-10-01", "release": T0 - 45 * ub.DAY, "code": "d"}
    tr, _, clock = started(tmp_path, monkeypatch, ex, up, spot=Spot(old))
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    one(tr)


def test_other_coin_notice_and_futures_notice_do_not_block(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    arts = [{"title": "Binance Will Delist BBB on 2026-12-20", "release": T0 - 5 * ub.DAY, "code": "x"},
            {"title": "Binance Futures Will Delist USDⓈ-M AAAUSDT Perpetual Contract (2026-12-29)", "release": T0 - 5 * ub.DAY, "code": "y"}]
    tr, _, clock = started(tmp_path, monkeypatch, ex, up, spot=Spot(*arts))
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    one(tr)


def test_takes_the_1000_contract_and_ignores_missing_perp(tmp_path, monkeypatch):
    ex, up = Venue("1000AAAUSDT"), Upbit()
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    assert ("1000AAAUSDT", "SHORT") in ex.positions()


def test_no_perp_on_binance(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("NOPE")
    at(tr, clock, ENTRY)
    assert not ex.positions() and "沒有上架滿 14 天" in sink[-1]


def test_other_strategy_on_same_coin_does_not_block(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    sig = ub.signal("AAAUSDT", 100.0, T0, ENTRY + 7 * 86_400_000)
    tr.store.positions["x"] = {"id": "x", "symbol": "AAAUSDT", "interval": "4H", "strategy": "delist_short", "side": "SHORT"}
    assert tr.blocked(sig) == ""                                                             # 下架做空、新幣做空、維加斯的單都不擋
    tr.store.positions["y"] = {"id": "y", "symbol": "AAAUSDT", "interval": "4H", "strategy": "upbit_listing", "side": "SHORT"}
    assert "已有" in tr.blocked(sig)                                                         # 自己的同一張才擋


# ---------- 來源故障 ----------
def test_upbit_down_means_no_new_positions_then_alert_then_recovery(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    up.err = RuntimeError("Upbit HTTP 503")
    at(tr, clock, T0 + 5 * ub.MIN)
    at(tr, clock, T0 + 20 * ub.MIN)
    assert not ex.positions() and any("警報" in x and "Upbit" in x for x in sink)
    up.err = None
    at(tr, clock, T0 + 25 * ub.MIN)
    assert any("已恢復" in x for x in sink)
    at(tr, clock, ENTRY)
    one(tr)


def test_unreadable_upbit_format_does_not_open(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, _, clock = started(tmp_path, monkeypatch, ex, up)
    up.list_market("AAA")
    up.err = ub.FormatError("bad")
    at(tr, clock, ENTRY)
    assert not ex.positions()


def test_delist_feed_down_retries_then_gives_up_at_the_deadline(tmp_path, monkeypatch):
    ex, up, spot = Venue(), Upbit(), Spot()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up, spot=spot)
    up.list_market("AAA")
    spot.err = RuntimeError("HTTP 403")
    at(tr, clock, ENTRY)
    at(tr, clock, ENTRY + 10 * ub.MIN)
    assert not ex.positions() and "AAA" in tr.store.upbit["pending"]                          # 不能漏掉規則，所以不做、繼續試
    spot.err = None
    at(tr, clock, ENTRY + 12 * ub.MIN)
    one(tr)                                                                                 # 恢復了、還在追單期限內：照做
    ex2, up2, spot2 = Venue(), Upbit(), Spot()
    tr2, sink2, clock2 = started(tmp_path / "b", monkeypatch, ex2, up2, spot=spot2)
    up2.list_market("AAA")
    spot2.err = RuntimeError("HTTP 403")
    at(tr2, clock2, ENTRY)
    at(tr2, clock2, ENTRY + 31 * ub.MIN)
    spot2.err = None
    at(tr2, clock2, ENTRY + 32 * ub.MIN)
    assert not ex2.positions() and not tr2.store.upbit["pending"] and "不追" in sink2[-1]


def test_delist_list_not_covering_30_days_does_not_open(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    spot = Spot()
    spot.list = [{"title": "Binance Will Delist ZZZ on 2026-12-20", "release": T0 - 5 * ub.DAY, "code": "z"}]
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up, spot=spot)
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    assert not ex.positions() and "沒有涵蓋" in sink[-1]


def test_exchange_without_the_contract(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    tr.data = type("D", (), {"exchange_info": lambda s: Venue("AAAUSDT").exchange_info(), "price": lambda s, x: 100.0})()
    ex.symbols = []
    up.list_market("AAA")
    at(tr, clock, ENTRY)
    assert not ex.positions() and "沒有 AAA/USDT" in sink[-1]


def test_idle_loop_polls_upbit_when_enabled(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, _, clock = make(tmp_path, monkeypatch, ex, up)
    polled = []
    tr.poll_upbit = lambda: (polled.append(1), setattr(tr, "_upbit_next", clock[0] + 10_000))
    tr._wait = lambda ev, t: True
    tr.idle(60.0)
    assert polled == [1]


def test_ub_main_helpers():
    assert ds.coins("Binance Will Delist AAA, BBB on 2026-12-20") == ["AAA", "BBB"]
    assert ub.perp("AAA", {}, T0) is None


def test_old_market_that_reappears_is_skipped_without_an_outage(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.markets.add("AAA")                                                                   # 清單暫時缺漏後又出現的舊市場
    up.first_candle = lambda base, now: (_ for _ in ()).throw(ub.TooOld("old"))
    at(tr, clock, ENTRY)
    assert not ex.positions() and "太舊" in sink[-1] and not tr.store.upbit["pending"] and tr._upbit_out.since is None


def test_market_whose_candles_always_fail_is_dropped_after_a_day(tmp_path, monkeypatch):
    ex, up = Venue(), Upbit()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, up)
    up.markets.add("AAA")
    up.first_candle = lambda base, now: (_ for _ in ()).throw(RuntimeError("Upbit HTTP 404"))
    at(tr, clock, T0)
    assert "AAA" in tr.store.upbit["pending"]
    at(tr, clock, T0 + ub.DAY + 60_000)
    assert not tr.store.upbit["pending"] and "放棄" in sink[-1]
    up.markets.discard("AAA")
    at(tr, clock, T0 + ub.DAY + 120_000)
    assert tr._upbit_out.since is None


def test_crash_right_after_the_entry_order_is_adopted_after_restart_without_a_second_entry(tmp_path):
    """Upbit 事件不會重掃補回來：進場單送出後程式被關掉，重開後靠「進場中」紀錄接手，補上止損，不會再買一次。"""
    import sys
    sys.path.insert(0, "tests")
    from test_stress_entry import SKEY, Crash, restart, start, wrong
    sig = ub.signal("XUSDT", 100.0, T0, ENTRY + 7 * 86_400_000)
    ex, tr, _ = start(tmp_path, maker=False, plan={"stop": ["crash"]}, sig=False)
    with pytest.raises(Crash):
        tr.try_open(sig)
    qty = ex.pos[SKEY]
    tr2 = restart(tr, ex)
    tr2._resolve_entering()
    for _ in range(4):
        tr2.step_manage(pd.Timestamp(ENTRY / 1000, unit="s", tz="UTC"))
    assert ex.pos[SKEY] == pytest.approx(qty) and len(tr2.store.positions) == 1 and wrong(tr2, ex, SKEY) == []
    assert next(iter(tr2.store.positions.values()))["strategy"] == "upbit_listing"
