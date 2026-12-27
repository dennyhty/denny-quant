"""下架做空（delist_short）：公告判讀、進場、每幣一次、結算前平倉、公告來源故障。"""
import pandas as pd
import pytest

import denny_quant.trader.bot as botmod
from denny_quant.signals import delist_short as ds
from denny_quant.trader.bot import Config, LiveBroker, Notifier, Store, Trader, client_tag
from tests.test_new_listing_live import Venue as BaseVenue
from tests.test_new_listing_live import one, symbol

T0 = 1_798_100_000_000            # 公告時間（毫秒）
FAR = 4_133_404_800_000
SETTLE = int(pd.Timestamp("2026-12-30 09:00", tz="UTC").timestamp() * 1000)
TITLE = "Binance Will Delist AAA, BBB on 2027-01-10"
PAD = " Fellow Binancians." * 20
BODY = ("Binance will delist and cease trading on all trading pairs for the following token(s): Aaa (AAA) Bbb (BBB)."
        "Binance will not support the AAA token swap." + PAD)
FUT = (" Binance Futures will close all positions and conduct an automatic settlement on the contracts of the aforementioned token(s) "
       "at  2026-12-30 09:00 (UTC) . Users are not allowed to open new positions for the contracts of the aforementioned token(s) "
       "starting from  2026-12-30 08:30 (UTC) .")


class Feed:
    def __init__(self, title=TITLE, body=BODY + FUT, others=(), release=T0):
        self.list = [{"title": title, "release": release, "code": "c"}, *others]
        self.bodies, self.err = {"c": body}, None

    def articles(self, now):
        if self.err:
            raise self.err
        return self.list

    def body(self, code):
        return self.bodies[code]


class Venue(BaseVenue):
    def __init__(self, *syms, price=100.0, **kw):
        super().__init__(price, None, [symbol(s, deliveryDate=FAR, **kw) for s in syms or ("AAAUSDT",)])


def make(tmp_path, monkeypatch, ex, feed, start=T0 - 3_600_000, data=None):
    clock = [start / 1000]
    monkeypatch.setattr(botmod.time, "time", lambda: clock[0])
    cfg = Config(mode="live", state_dir=tmp_path, coins=[], risk=0.003, delist_short=True, engulf=False, maker_entry=True,
                 maker_tp=True, min_adv=3e7, skip_neg_funding_short=True, market_neg_funding_max=0.4)
    sink = []
    tr = Trader(cfg, data or ex, LiveBroker(ex, data or ex, cfg), Notifier("test", sink=sink), {}, announcements=feed)
    tr._clock, tr._sleep = (lambda: clock[0]), (lambda s: None)
    return tr, sink, clock


def at(tr, clock, ms):
    clock[0] = ms / 1000
    tr.poll_delist()


def started(tmp_path, monkeypatch, ex, feed, **kw):
    tr, sink, clock = make(tmp_path, monkeypatch, ex, feed, **kw)
    tr.poll_delist()                       # 第一次啟動：記下 since
    return tr, sink, clock


# ---------- 公告判讀 ----------
@pytest.mark.parametrize("title, want", [
    ("Binance Will Delist GLMR, GNS, HEI, MOVR on 2026-12-22", ["GLMR", "GNS", "HEI", "MOVR"]),
    ("Binance Will Delist PNUT on 2026-12-16", ["PNUT"]),
    ("Binance Will Delist HNT and WABI on 2023-03-24", ["HNT", "WABI"]),
    ("Binance Announced the First Batch of Vote to Delist Results and Will Delist BADGER, BAL on 2025-04-16", ["BADGER", "BAL"]),
    ("Binance Futures Will Delist USDⓈ-M AAAUSDT Perpetual Contract (2026-12-29)", []),
    ("Binance Margin Will Delist PNUT on 2026-12-16", []),
    ("Notice of Removal of Spot Trading Pairs - 2026-12-11", []),
    ("Binance Will Delist SRM and RAY Margin Pairs and Binance Earn Products", []),
    ("Binance Will Delist UTK and Support Rebranding and Airdrop Plan on Binance Alpha", None),
    ("Binance to Delist AAA on 2027-01-10", None),
])
def test_strict_title(title, want):
    assert ds.strict_coins(title) == want


def test_body_times_and_swap():
    assert ds.times(ds.SETTLE, BODY + FUT) == [SETTLE] and ds.times(ds.NO_OPEN, BODY + FUT) == [SETTLE - 30 * ds.MIN]
    assert not ds.is_swap(BODY) and ds.is_swap("Binance will support the AAA token swap")
    assert ds.body_problem(["AAA", "BBB"], BODY) == "" and "CCC" in ds.body_problem(["AAA", "CCC"], BODY)


class Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


def cms(**kw):
    a = {"title": TITLE, "releaseDate": T0, "code": "c"} | kw
    return {"code": "000000", "data": {"catalogs": [{"catalogId": 161, "articles": [a]}]}}


@pytest.mark.parametrize("payload", [
    ValueError("html"), {}, {"code": "1", "data": {}}, {"code": "000000", "data": {"catalogs": []}},
    {"code": "000000", "data": {"catalogs": [{"catalogId": 161, "articles": []}]}},
    cms(releaseDate="2026-12-24"), cms(releaseDate=T0 // 1000), cms(title=None), cms(code=""), cms(title="币安将下架 AAA"),
    cms(releaseDate=T0 - 90 * ds.DAY)])
def test_feed_refuses_unknown_format(payload):
    s = type("S", (), {"get": lambda self, *a, **k: Resp(payload)})()
    with pytest.raises(ds.FormatError):
        ds.Feed(session=s).articles(T0 + ds.DELAY)


def test_feed_ok_and_http_error():
    s = type("S", (), {"get": lambda self, *a, **k: Resp(cms())})()
    assert ds.Feed(session=s).articles(T0 + ds.DELAY) == [{"title": TITLE, "release": T0, "code": "c"}]
    s = type("S", (), {"get": lambda self, *a, **k: Resp({}, 403)})()
    with pytest.raises(RuntimeError):
        ds.Feed(session=s).articles(T0)


# ---------- 進場 ----------
def test_opens_five_minutes_after_notice_with_stop_and_no_tp(tmp_path, monkeypatch):
    ex, feed = Venue(), Feed()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, feed)
    at(tr, clock, T0 + 270_000)
    assert not ex.positions() and tr._delist_next == (T0 + ds.DELAY) / 1000    # 準時在滿 5 分鐘醒來
    at(tr, clock, T0 + ds.DELAY)
    p = one(tr)
    assert p["strategy"] == "delist_short" and p["side"] == "SHORT" and p["stop"] == pytest.approx(130) and p["tps"] == []
    qty = ex.positions()[("AAAUSDT", "SHORT")]
    assert 5.25 <= qty * 100 < 5.35 and p["slices"] == [pytest.approx(qty)]
    assert [o["type"] for o in ex.algo.values()] == ["STOP_MARKET"] and not getattr(ex, "orders", {})  # 只有止損，沒有止盈單
    assert ex.levs == [("AAAUSDT", 1)]
    assert p["exit_at"] == SETTLE - ds.HOUR                                                # 內文的結算時間前 1 小時
    assert "沒有止盈" in sink[-1] and "BBB 沒有交易中的合約" in sink[-2]
    for k in range(1, 5):                                                                   # 同一則不會再做
        at(tr, clock, T0 + ds.DELAY + k * 60_000)
    one(tr)


def test_never_twice_after_restart_or_reposted_notice(tmp_path, monkeypatch):
    ex, feed = Venue(), Feed()
    tr, _, clock = started(tmp_path, monkeypatch, ex, feed)
    at(tr, clock, T0 + ds.DELAY)
    qty = ex.positions()[("AAAUSDT", "SHORT")]
    saved = Store(tmp_path / "live.json")
    assert saved.delist["seen"] == {"AAAUSDT": T0} and saved.delist["done"] == ["c"]
    tr2, _, clock2 = make(tmp_path, monkeypatch, ex, feed, start=T0 + ds.DELAY + 60_000)
    tr2.store.positions.clear()                                                             # 就算那張已經平倉
    tr2.poll_delist()
    feed.list[0] = {**feed.list[0], "code": "c2", "release": T0 + 600_000}                   # 同一個幣重發一則
    feed.bodies["c2"] = feed.bodies["c"]
    at(tr2, clock2, T0 + 600_000 + ds.DELAY)
    assert ex.positions()[("AAAUSDT", "SHORT")] == qty


def test_marked_before_order_so_a_failed_order_is_not_repeated(tmp_path, monkeypatch):
    ex = Venue()
    calls = []

    def boom(*a, **k):
        calls.append(Store(tmp_path / "live.json").delist["seen"])
        raise RuntimeError("bad")
    ex.market_order = boom
    tr, sink, clock = started(tmp_path, monkeypatch, ex, Feed())
    at(tr, clock, T0 + ds.DELAY)
    at(tr, clock, T0 + ds.DELAY + 60_000)
    assert calls == [{"AAAUSDT": T0}] and "開倉失敗" in sink[-1]


def test_first_start_ignores_old_notices(tmp_path, monkeypatch):
    ex = Venue()
    tr, _, clock = started(tmp_path, monkeypatch, ex, Feed(), start=T0 + 60_000)
    at(tr, clock, T0 + ds.DELAY)
    assert not ex.positions() and "seen" in tr.store.delist


def test_late_notice_is_not_chased(tmp_path, monkeypatch):
    ex = Venue()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, Feed())
    at(tr, clock, T0 + 61 * ds.MIN)
    assert not ex.positions() and "不追" in sink[-1]


@pytest.mark.parametrize("feed, text", [
    (Feed(title="Binance Will Delist AAA and Support Rebranding"), "標題格式沒見過"),
    (Feed(body="Binance will do something with (AAA) (BBB)." + PAD), "停止所有交易對"),
    (Feed(body=BODY.replace("(BBB)", "") + FUT), "找不到 BBB"),
    (Feed(body=BODY + "Binance will support the BBB token swap"), "換幣"),
    (Feed(body=BODY + FUT.replace("2026-12-30 08:30", "2026-12-24 08:00")), "禁止開新倉"),
    (Feed(body=BODY + FUT.replace("2026-12-30 09:00", "2026-12-24 10:00")), "太快結算"),
])
def test_does_not_open(tmp_path, monkeypatch, feed, text):
    ex = Venue()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, feed)
    at(tr, clock, T0 + ds.DELAY)
    assert not ex.positions() and text in sink[-1]


def test_skips_coin_whose_perp_delisting_came_first(tmp_path, monkeypatch):
    ex = Venue("AAAUSDT", "BBBUSDT")
    old = {"title": "Binance Futures Will Delist Multiple USDⓈ-M Perpetual Contracts", "release": T0 - 5 * ds.DAY, "code": "f"}
    feed = Feed(others=[old])
    feed.bodies["f"] = "will delist AAAUSDT perpetual contracts"
    tr, sink, clock = started(tmp_path, monkeypatch, ex, feed)
    at(tr, clock, T0 + ds.DELAY)
    assert list(ex.positions()) == [("BBBUSDT", "SHORT")] and any("AAA 合約 30 天內已先公告下架" in x for x in sink)


@pytest.mark.parametrize("bad", [{"status": "SETTLING"}, {"underlyingType": "INDEX"}, {"contractType": "TRADIFI_PERPETUAL"}])
def test_contract_must_be_tradable_crypto_perp(tmp_path, monkeypatch, bad):
    ex = Venue(**bad)
    tr, _, clock = started(tmp_path, monkeypatch, ex, Feed())
    at(tr, clock, T0 + ds.DELAY)
    assert not ex.positions()


def test_contract_missing_on_order_venue(tmp_path, monkeypatch):
    ex = Venue("ZZZUSDT")
    tr, sink, clock = started(tmp_path, monkeypatch, ex, Feed(), data=Venue())
    at(tr, clock, T0 + ds.DELAY)
    assert not ex.positions() and "AAA 在幣安實盤沒有這個合約" in sink[-1]


# ---------- 平倉 ----------
def test_exit_moves_forward_when_settlement_is_scheduled_then_closes(tmp_path, monkeypatch):
    ex = Venue()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, Feed(body=BODY))
    at(tr, clock, T0 + ds.DELAY)
    p = one(tr)
    assert p["exit_at"] == T0 + ds.DELAY + ds.HOLD                                          # 還沒排定結算：7 天
    ex.symbols[0]["deliveryDate"] = SETTLE
    tr.step_delist_exits(None)
    assert p["exit_at"] == SETTLE - ds.HOUR and "最晚平倉時間改成" in sink[-1]
    ex.symbols[0]["deliveryDate"] = FAR                                                     # 只往前改，不往後延
    clock[0] += 3600
    tr.step_delist_exits(None)
    assert p["exit_at"] == SETTLE - ds.HOUR
    ex.px = 70.0
    clock[0] = (SETTLE - ds.HOUR) / 1000 - 1
    tr.step_manage(pd.Timestamp(clock[0], unit="s", tz="UTC"))
    one(tr)
    clock[0] += 2
    tr.step_manage(pd.Timestamp(clock[0], unit="s", tz="UTC"))
    assert not ex.positions() and not ex.algo and not tr.store.positions
    assert tr.store.ledger[-1]["strategy"] == "delist_short" and tr.store.ledger[-1]["r"] == pytest.approx(1.0, abs=0.1)
    assert any("到了最晚平倉時間" in x for x in sink)


def test_stop_failure_closes_position(tmp_path, monkeypatch):
    ex = Venue()
    ex.fail_stop = True
    tr, sink, clock = started(tmp_path, monkeypatch, ex, Feed())
    at(tr, clock, T0 + ds.DELAY)
    assert not ex.positions() and not tr.store.positions and "開倉失敗" in sink[-1]


# ---------- 來源故障 ----------
def test_unreadable_feed_alerts_once_and_never_opens(tmp_path, monkeypatch):
    ex, feed = Venue(), Feed()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, feed)
    feed.err = ds.FormatError("公告清單格式不對")
    for k in range(20):
        at(tr, clock, T0 + k * 60_000)
    assert not ex.positions() and len(sink) == 1 and "警報" in sink[0] and "暫停開新倉" in sink[0]
    feed.err = None                                                                         # 20 分鐘後恢復：還在 60 分鐘內，照做
    at(tr, clock, T0 + 20 * 60_000)
    assert ex.positions() and any("已恢復" in x for x in sink)


def test_retries_when_exchange_query_fails(tmp_path, monkeypatch):
    ex = Venue()
    tr, _, clock = started(tmp_path, monkeypatch, ex, Feed())
    good, ex.exchange_info = ex.exchange_info, lambda: 1 / 0
    at(tr, clock, T0 + ds.DELAY)
    assert not ex.positions() and not tr.store.delist["done"]
    ex.exchange_info = good
    at(tr, clock, T0 + ds.DELAY + 60_000)
    one(tr)


def test_idle_polls_notices_without_a_full_pass(tmp_path, monkeypatch):
    ex, feed = Venue(), Feed()
    tr, _, clock = make(tmp_path, monkeypatch, ex, feed, start=T0 - 130_000)
    tr.stream = type("S", (), {"healthy": True, "wake": tr._idle_ev})()
    polls = []
    real = tr.poll_delist
    tr.poll_delist = lambda: (polls.append(clock[0]), real())
    tr._wait = lambda ev, t: clock.__setitem__(0, clock[0] + t)
    tr.next_scan = lambda t: 1e12
    assert tr.idle(60) == "poll" and tr.idle(60) == "poll"                                  # 兩個 300 秒的等待
    assert (T0 + ds.DELAY) / 1000 in polls and max(b - a for a, b in zip(polls, polls[1:])) <= 60.001
    one(tr)


def test_disabled_does_not_poll(tmp_path, monkeypatch):
    ex = Venue()
    tr, _, clock = make(tmp_path, monkeypatch, ex, Feed())
    tr.cfg.delist_short = False
    tr.poll_delist = lambda: pytest.fail("不該看公告")
    tr._wait = lambda ev, t: clock.__setitem__(0, clock[0] + t)
    assert tr.idle(60) == "poll"


def test_client_tag_is_valid_and_distinct():
    s = ds.signal("1000AAAUSDT", 1.0, T0, T0 + ds.DELAY, FAR)
    tag = client_tag(s)
    assert tag.startswith("d4H") and len(tag) <= 32


def test_notifications_link_to_the_trade_open_and_closed(tmp_path, monkeypatch):
    """下架做空：開倉、最晚平倉時間改變、平倉的通知都連到同一張單（持倉 id 後面帶 delist_short）。"""
    ex = Venue()
    tr, sink, clock = started(tmp_path, monkeypatch, ex, Feed(body=BODY))
    at(tr, clock, T0 + ds.DELAY)
    p = one(tr)
    pid = p["id"]
    assert pid.endswith("|SHORT|%d|delist_short" % (p["opened"] // 1000))
    ex.symbols[0]["deliveryDate"] = SETTLE
    tr.step_delist_exits(None)
    ex.px = 70.0
    clock[0] = (SETTLE - ds.HOUR) / 1000 + 1
    tr.step_manage(pd.Timestamp(clock[0], unit="s", tz="UTC"))
    assert not tr.store.positions
    msgs = [m for m, _ in tr.notify.links]
    assert any("已開倉" in m for m in msgs) and any("最晚平倉時間改成" in m for m in msgs) and any("已平倉" in m for m in msgs)
    assert {l for _, l in tr.notify.links} == {pid}
