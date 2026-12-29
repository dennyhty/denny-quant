"""崩潰 / 重啟壓力測試：程式在第 N 個交易所請求「送出前」或「執行後、收到回應前」被砍掉（SIGKILL），
用同一個狀態檔、同一個假交易所重開，記錄和交易所要一致：每個倉位剛好一張止損、不重複進場、不重複平倉、損益只記一次。
失敗的測試是目前程式真的有的問題，不要放寬。"""
import errno
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from chaos import Chaos, mismatches
from test_trader import LONG, SHORT, T0, F, FakeExchange, candles, make_signal

from denny_quant.trader.binance import BinanceError
from denny_quant.trader import bot as botmod
from denny_quant.trader.bot import Config, LiveBroker, Notifier, Trader

MUTATING = {"market_order", "limit_order", "conditional_order", "cancel_conditional", "cancel_order",
            "set_hedge_mode", "set_isolated", "set_leverage", "add_position_margin"}
SCAN = T0 + pd.Timedelta(seconds=20)


@pytest.fixture(autouse=True)
def fast_disk(monkeypatch):
    monkeypatch.setattr(botmod.os, "fsync", lambda fd: None)
    # 這裡的「重啟」是瞬間的；真的重啟要幾秒到幾十秒。進場單剛送出的查單寬限（30 秒內查無此單先不下結論）
    # 在這些掃描裡當作已經過了，寬限本身在 test_stress_entry.py 另外測
    monkeypatch.setattr(botmod, "ENTRY_LOOKUP_GRACE", 0.0)


class Killed(BaseException):
    """行程被砍：不是 Exception，程式自己的 except Exception 接不到。"""


class Exchange(Chaos):
    """進場限價單照開倉方向成交（Chaos 只處理平倉的），條件單照價格走到的順序觸發。"""

    def limit_order(self, symbol, side, ps, quantity, price, client_id, tif="GTX"):
        if (side == "BUY") != (ps == "LONG"):
            return super().limit_order(symbol, side, ps, quantity, price, client_id, tif)
        for oid, o in self.orders.items():      # 掛著的同 id：幣安拒絕，用戶端查回原單；已結束的 id 可以重用
            if o["cid"] == client_id and o["status"] in ("NEW", "PARTIALLY_FILLED"):
                return self._view(oid)
        d = 1 if ps == "LONG" else -1
        if tif == "GTX" and d * (self.px - float(price)) < 0:
            raise BinanceError(400, -5022, "Post Only order will be rejected")
        return FakeExchange.limit_order(self, symbol, side, ps, quantity, price, client_id, tif)

    def _opening(self, o):
        return (o["side"] == "BUY") == (o["ps"] == "LONG")

    def move(self, px):
        entries = {k: o for k, o in self.orders.items() if self._opening(o)}
        for oid, o in entries.items():
            d = 1 if o["ps"] == "LONG" else -1
            if o["status"] in ("NEW", "PARTIALLY_FILLED") and d * (px - o["price"]) < 0:
                self.fill_limit(oid)
        everything = self.orders
        self.orders = {k: o for k, o in everything.items() if k not in entries}
        algo = self.algo
        self.algo = dict(sorted(algo.items(), key=lambda kv: abs(kv[1]["trigger"] - self.px)))
        try:
            super().move(px)
        finally:
            self.orders = {**everything, **self.orders}

    def cash(self):
        """交易所上真正的損益（全部成交，含手續費；還有倉位時照現價）。"""
        out = 0.0
        for oid, rows in self.trades.items():
            for t in rows:
                q, p = float(t["qty"]), float(t["price"])
                d = 1 if t["positionSide"] == "LONG" else -1
                out += (-d if oid in self.opened else d) * q * p - float(t["commission"])
        for (_, ps), q in self.pos.items():
            out += (1 if ps == "LONG" else -1) * q * self.px
        return out

    def market_order(self, symbol, side, ps, quantity, client_id, check_first=False):
        r = super().market_order(symbol, side, ps, quantity, client_id, check_first)
        if (side == "BUY") == (ps == "LONG"):
            self.opened.add(r["orderId"])
        return r

    def fill_limit(self, oid, qty=None):
        super().fill_limit(oid, qty)
        if self._opening(self.orders[oid]):
            self.opened.add(oid)

    opened = None


class Wire:
    """程式和交易所之間的線：數請求，在第 at 個請求送出前（before）或執行後（after）把行程砍掉。"""

    def __init__(self, ex):
        self.ex, self.n, self.at, self.when, self.calls = ex, 0, None, "before", []

    def __getattr__(self, name):
        fn = getattr(self.ex, name)
        if not callable(fn):
            return fn

        def call(*a, **k):
            i, self.n = self.n, self.n + 1
            self.calls.append(name)
            if i == self.at and self.when == "before":
                raise Killed(name)
            out = err = None
            try:
                out = fn(*a, **k)
            except Exception as e:
                err = e
            if i == self.at:
                raise Killed(name)
            if err:
                raise err
            return out
        return call


class Bot:
    """一台 VPS：狀態資料夾 + 交易所。start() = systemd 重開（照 Trader.run 的啟動順序）。"""

    def __init__(self, path, side=LONG, maker_entry=False, maker_tp=True, signals=(), entry_wait=600.0):
        self.path, self.side, self.d = path, side, 1 if side == LONG else -1
        self.ex = Exchange()
        self.ex.opened = set()
        self.ex.df = candles([(101, 99, 100)] * 3)
        self.wire = Wire(self.ex)
        self.cfg = Config(mode="testnet", state_dir=path, coins=["X"], maker_entry=maker_entry, maker_tp=maker_tp,
                          entry_wait=entry_wait)
        self.signals, self.sink, self.now = list(signals), [], SCAN
        self.tr = None

    def px(self, long_price):
        return long_price if self.d > 0 else 200 - long_price

    def find(self, interval, close, strategy="vegas_trend"):
        return [s for s in self.signals if s.interval == interval and s.strategy == strategy and s.time == close]

    def start(self):
        tr = Trader(self.cfg, self.wire, LiveBroker(self.wire, self.wire, self.cfg),
                    Notifier("t", sink=self.sink), {"XUSDT": F})
        tr.find_signals = self.find
        if not tr.store.processed:      # 不是第一次啟動：T0 之前的收盤都處理過了
            tr.store.processed = {k: int((T0 - pd.Timedelta(days=1)).timestamp() * 1000)
                                  for k in ("2H", "4H", "engulf_1d|1D", "engulf_1d")}
        self.tr = tr
        for text in tr.store.notices:
            tr.notify(text)
        try:
            tr.broker.reconcile(tr.store, tr.notify)
        except Exception as e:
            print("啟動檢查失敗", e)
        tr._audit_at = self.now.timestamp()
        tr.store.save()

    def round(self, n=1):
        for _ in range(n):
            self.now += pd.Timedelta(seconds=5)
            self.tr.run_once(self.now)

    def step(self, action):
        """price（做多的價位，空單自動鏡射）、("bar", 高)、("hours", n)。"""
        if isinstance(action, tuple):
            kind, x = action
            if kind == "bar":        # 又收一根 K 線，做多最高 x
                hi, lo = (x, x - 12) if self.d > 0 else (200 - x + 12, 200 - x)
                self.ex.df = candles([(101, 99, 100), (hi, lo, (hi + lo) / 2)], start=T0)
                self.now = T0 + pd.Timedelta(hours=4, seconds=20)
            elif kind == "hours":
                self.now += pd.Timedelta(hours=x)
        else:
            self.ex.move(self.px(action))

    def stop_level(self, tag="2H"):
        """這張單在交易所上最緊的止損（做多換算；沒有就 None）。"""
        lv = [self.d * o["trigger"] for o in self.ex.stops() if tag in o["cid"]]
        return max(lv) if lv else None

    def wrong(self):
        """記錄和交易所對不上的地方。還在等成交的限價進場單另外看：要剛好有一張掛著、還沒有倉位。"""
        ex, positions = self.ex, self.tr.store.positions
        wait = [p for p in positions.values() if p.get("pending")]
        entries = {k: o for k, o in ex.orders.items() if ex._opening(o)}
        live = sorted(k for k, o in entries.items() if o["status"] == "NEW")
        out = [] if live == sorted(p["pending"]["order"] for p in wait) else [f"進場單：掛著 {live}，記錄 {len(wait)} 張"]
        orders, self.tr.store.positions = ex.orders, {k: p for k, p in positions.items() if not p.get("pending")}
        ex.orders = {k: o for k, o in orders.items() if k not in entries}
        try:
            return out + mismatches(self.tr, ex, ("XUSDT", self.side))
        finally:
            self.tr.store.positions, ex.orders = positions, orders


SCRIPTS = {
    "full": [104.5, 112.5, 120.5, ("bar", 130.0), 121.0],
    "be": [104.5, 99.0],
    "sl": [95.0],
    "time": [104.5, ("hours", 25)],
}


def sig(side, script="full", **k):
    s = make_signal(side=side, **k)
    if script == "time":
        s.exit.update({"max_bars": 12, "bar_ms": 7_200_000})
    return s


def life(path, script, side, maker_entry, maker_tp, sibling, at=None, when="before", gap=False):
    """跑完一張單的一生；第 at 個請求被砍，重開後接著跑。gap：停機期間價格走到下一步。回傳 (bot, 問題清單)。"""
    b = Bot(path, side, maker_entry, maker_tp)
    b.start()
    if sibling:
        b.cfg.maker_entry, b.cfg.risk, b.cfg.max_risk = False, 0.02, 0.05     # 另一張比較大：多平時合併倉位夠它平
        b.tr.try_open(make_signal(side=side, interval="4H", risk=25.0, t=T0 - pd.Timedelta(hours=4)))
        b.cfg.maker_entry, b.cfg.risk = maker_entry, 0.0025
    b.signals = [sig(side, script)]
    b.wire.n, b.wire.calls, b.wire.at, b.wire.when = 0, [], at, when
    todo = [None] + ([99.9] if maker_entry else []) + SCRIPTS[script] + [70.0]
    bad = []
    while todo:
        a = todo.pop(0)
        if a is not None:
            b.step(a)
        try:
            b.round(2)
        except Killed as k:
            level = b.stop_level()
            if gap and todo:
                b.step(todo.pop(0))
            b.start()
            b.round(4)
            w = b.wrong()
            if w:
                bad.append(f"重開後：{w}")
            now = b.stop_level()
            if level is not None and now is not None and now < level - 0.011:
                bad.append(f"止損變鬆：{level} → {now}")
        w = b.wrong()
        if w and not bad:
            bad.append(f"{a}：{w}")
    b.round(2)
    w = b.wrong()
    if w or b.tr.store.positions:
        bad.append(f"結束：{w} {list(b.tr.store.positions)}")
    led = b.tr.store.ledger
    if len(led) != 1 + sibling:
        bad.append(f"帳本 {len(led)} 筆")
    if abs(sum(r["pnl"] for r in led) - b.ex.cash()) > 0.08:
        bad.append(f"損益：帳本 {sum(r['pnl'] for r in led):.3f}，交易所 {b.ex.cash():.3f}")
    return b, bad


LIVE = {"maker_entry": True, "maker_tp": True}       # binance_trader.py 的預設


def sweep(tmp_path, points=None, **kw):
    """每個請求都砍一次（會改變狀態的請求另外測「執行後才砍」），回傳出問題的。"""
    base, bad = life(tmp_path / "base", **kw)
    assert bad == []            # 沒被砍時本來就要對
    out = []
    for n, name in enumerate(base.wire.calls):
        for when in ("before", "after") if name in MUTATING else ("before",):
            _, bad = life(tmp_path / f"{n}{when}", at=n, when=when, **kw)
            if bad:
                out.append(f"#{n} {name} {when}：{' | '.join(bad)}")
    return out


def orders_sent(b):
    return [c for c in b.wire.calls if c in MUTATING]


# ---------- 全部掃一遍 ----------
@pytest.mark.parametrize("side,sibling,gap", [
    pytest.param(LONG, False, False, id="long-alone-same_price"),
    pytest.param(LONG, False, True, id="long-alone-price_moves_while_down"),
    pytest.param(SHORT, True, False, id="short-sibling-same_price"),
    pytest.param(SHORT, True, True, id="short-sibling-price_moves_while_down")])
@pytest.mark.parametrize("script", list(SCRIPTS))
def test_kill_at_every_request(tmp_path, script, side, sibling, gap):
    """實盤設定（掛單進場、限價止盈）：任何一個請求前後被砍，重開後記錄都要和交易所一致。"""
    bad = sweep(tmp_path, script=script, side=side, sibling=sibling, gap=gap, **LIVE)
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("side,maker_tp", [(LONG, False), (SHORT, True)])
def test_kill_at_every_request_taker_entry(tmp_path, side, maker_tp):
    bad = sweep(tmp_path, script="full", side=side, sibling=False, maker_entry=False, maker_tp=maker_tp)
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("sibling", [False, True])
@pytest.mark.parametrize("script", list(SCRIPTS))
def test_kill_at_every_save(tmp_path, monkeypatch, script, sibling):
    """存狀態檔時被砍（暫存檔寫到一半，或剛改完名）：狀態檔不會壞，記錄照樣對得上。
    改名之前就被砍，等於上一個請求執行後才砍，上面的測試已經掃過；這裡砍在改名之後，並留下半個暫存檔。"""
    real, count = botmod._write_atomic, {"n": 0, "at": None}

    def write(path, text):
        if path.name != "testnet.json":
            return real(path, text)
        real(path, text)
        count["n"] += 1
        if count["n"] - 1 == count["at"]:
            path.with_suffix(".tmp").write_text(text[:len(text) // 2])
            raise Killed("save")

    monkeypatch.setattr(botmod, "_write_atomic", write)
    kw = dict(script=script, side=LONG, sibling=sibling, **LIVE)
    first, orig = {}, Bot.round

    def round_(self, n=1):      # 開機和另一張單的存檔不算
        first.setdefault("n", count["n"])
        orig(self, n)
    monkeypatch.setattr(Bot, "round", round_)
    _, bad = life(tmp_path / "base", **kw)
    assert bad == []
    total, skip = count["n"], first["n"]
    assert total > skip + 5
    out = []
    for at in range(skip, total):
        count.update(n=0, at=at)
        _, bad = life(tmp_path / str(at), **kw)
        out += [f"存檔 {at}：{bad}"] if bad else []
    assert not out, "\n".join(out)


@pytest.mark.parametrize("script", list(SCRIPTS))
def test_extra_rounds_do_nothing(tmp_path, script):
    """推播重複、亂序、晚到都只是多跑幾輪：沒有新變化時不可以送出任何會改變狀態的請求。"""
    b = Bot(tmp_path, signals=[sig(LONG, script)], **LIVE)
    b.start()
    for a in [None, 99.9, *SCRIPTS[script]]:
        if a is not None:
            b.step(a)
        b.round(2)
        n = len(orders_sent(b))
        b.round(3)
        assert len(orders_sent(b)) == n and b.wrong() == []


# ---------- 進場 ----------
def killed(b, name, nth=0, when="after"):
    """跑一輪，在這輪第 nth 個 name 請求時被砍。"""
    seen, orig = [0], getattr(b.ex, name)

    def fn(*a, **k):
        seen[0] += 1
        if seen[0] - 1 != nth:
            return orig(*a, **k)
        delattr(b.ex, name)
        if when == "after":
            orig(*a, **k)
        raise Killed(name)

    setattr(b.ex, name, fn)
    with pytest.raises(Killed):
        b.round()


@pytest.mark.parametrize("side", [LONG, SHORT])
def test_market_entry_killed_before_save_is_not_bought_again(tmp_path, side):
    """價格已比訊號價好 → 只掛單被拒 → 改市價成交 → 還沒存檔就被砍。重開後同一根收盤再掃一次，不能再買一次。"""
    b = Bot(tmp_path, side, signals=[make_signal(side=side)], **LIVE)
    b.start()
    b.step(99.5)
    killed(b, "market_order")
    b.start()
    b.round(4)
    assert b.ex.positions() == {("XUSDT", side): pytest.approx(0.625)}, b.sink
    assert b.wrong() == []


@pytest.mark.parametrize("side", [LONG, SHORT])
def test_limit_entry_filled_while_down_is_not_bought_again(tmp_path, side):
    """限價進場單掛上、還沒存檔就被砍，停機時成交。client id 在成交後可以重用，不能再進場一次。"""
    b = Bot(tmp_path, side, signals=[make_signal(side=side)], **LIVE)
    b.start()
    killed(b, "limit_order")
    b.step(99.9)
    b.start()
    b.round(4)
    assert b.ex.positions() == {("XUSDT", side): pytest.approx(0.625)}, b.sink
    assert b.wrong() == []


def test_entry_that_is_not_scanned_again_is_still_managed(tmp_path):
    """下架做空下單前就記成「處理過」，新幣做空過 30 分鐘不追：重開後不會再看到同一個訊號。
    市價成交、止損還沒掛就被砍的話，倉位要有人管（掛止損或平掉），不能只推一次提醒。"""
    s = replace(make_signal(side=SHORT), strategy="delist_short", tps=[],
                exit={"portions": [], "market": True, "exit_at": int((T0 + pd.Timedelta(days=7)).timestamp() * 1000)})
    b = Bot(tmp_path, SHORT, **LIVE)
    b.start()
    orig = b.ex.market_order
    b.ex.market_order = lambda *a, **k: (orig(*a, **k), (_ for _ in ()).throw(Killed()))
    with pytest.raises(Killed):
        b.tr.try_open(s)
    b.ex.market_order = orig
    b.start()
    b.round(6)
    assert not b.ex.positions() or b.ex.stops(), b.sink


@pytest.mark.parametrize("sibling", [False, True])
def test_tp1_filled_while_down_is_not_sold_twice(tmp_path, sibling):
    """限價進場成交、止損和三個止盈都掛好、還沒存檔就被砍，停機時 TP1 成交：重開後不能再掛一張 TP1（會馬上再平一份）。"""
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    if sibling:
        b.cfg.maker_entry = False
        b.tr.try_open(make_signal(interval="4H", risk=25.0, t=T0 - pd.Timedelta(hours=4)))
        b.cfg.maker_entry = True
    b.round()
    b.step(99.9)
    killed(b, "limit_order", nth=2)
    have = b.ex.positions()[("XUSDT", LONG)]
    b.step(104.5)
    b.start()
    b.round(4)
    assert b.ex.positions()[("XUSDT", LONG)] == pytest.approx(have - 0.156), b.sink
    assert b.wrong() == []


def test_stop_out_while_down_is_booked(tmp_path):
    """同上，但停機時打到止損：這筆虧損要進帳本，不能當成「這張不做」。"""
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    b.round()
    b.step(99.9)
    killed(b, "limit_order", nth=2)
    b.step(95.0)
    b.start()
    b.round(4)
    assert not b.ex.positions() and not b.tr.store.positions
    assert [r["pnl"] for r in b.tr.store.ledger] == [pytest.approx(b.ex.cash(), abs=0.08)], b.sink


# ---------- 移止損 ----------
def test_orphan_stop_after_move_never_closes_another_trade(tmp_path):
    """TP1 後新止損掛上、舊的撤掉、還沒存檔就被砍。重開後第一張新止損沒人記得，之後會平到同幣同向的下一張單。"""
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    b.round()
    b.step(99.9)
    b.round()
    b.step(104.5)
    killed(b, "cancel_conditional")
    b.start()
    b.round(4)
    b.step(112.5)
    b.round(2)
    b.cfg.maker_entry = False
    b.tr.try_open(make_signal(interval="4H", price=112.5, risk=25.0, t=T0 + pd.Timedelta(hours=4)))  # 止損 87.5
    qty = next(p["remaining"] for p in b.tr.store.positions.values() if p["interval"] == "4H")
    b.step(100.0)       # 2H 剩下的在 104 止損；4H 不該被動到
    b.round(4)
    assert b.ex.positions() == {("XUSDT", LONG): pytest.approx(qty)}, b.sink
    assert b.wrong() == []


def with_big_sibling(b):
    b.cfg.maker_entry, b.cfg.risk, b.cfg.max_risk = False, 0.02, 0.05
    b.tr.try_open(make_signal(side=b.side, interval="4H", risk=25.0, t=T0 - pd.Timedelta(hours=4)))
    b.cfg.maker_entry, b.cfg.risk = True, 0.0025


@pytest.mark.parametrize("side", [LONG, SHORT])
def test_new_stop_filled_while_down_does_not_sell_the_sibling(tmp_path, side):
    """保本止損掛上、還沒存檔就被砍，停機時它成交了：重開後不能再市價平一次（會平到同幣同向另一張單）。"""
    b = Bot(tmp_path, side, signals=[make_signal(side=side)], **LIVE)
    b.start()
    with_big_sibling(b)
    b.round()
    b.step(99.9)
    b.round()
    b.step(104.5)
    killed(b, "conditional_order")
    b.step(99.0)
    b.start()
    b.round(4)
    assert b.ex.positions() == {("XUSDT", side): pytest.approx(0.8)}, b.sink
    assert b.wrong() == []


# ---------- 市價平倉 ----------
@pytest.mark.parametrize("why", ["time", "trail"])
@pytest.mark.parametrize("side", [LONG, SHORT])
def test_market_close_killed_before_save_is_not_sent_again(tmp_path, side, why):
    """時間出場（或價格越過追蹤止損）的市價平倉成交了、還沒存檔就被砍：重開後不能再平一次，那會平到同幣同向另一張單。"""
    b = Bot(tmp_path, side, signals=[sig(side, "time" if why == "time" else "full")], **LIVE)
    b.start()
    with_big_sibling(b)
    b.round()
    b.step(99.9)
    b.round()
    *before, last = [104.5, ("hours", 25)] if why == "time" else [104.5, 112.5, 120.5, 121.0]
    for a in before:
        b.step(a)
        b.round(2)
    if why == "trail":
        b.step(("bar", 130.0))  # 這根收盤後追蹤止損該移到 122，但價格已經在 121
    b.step(last)
    killed(b, "market_order")
    b.start()
    b.round(4)
    assert b.ex.positions() == {("XUSDT", side): pytest.approx(0.8)}, b.sink
    assert b.wrong() == []


# ---------- 狀態檔 ----------
def running(tmp_path):
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    b.round()
    b.step(99.9)
    b.round(2)
    assert b.wrong() == [] and b.ex.positions()
    return b


@pytest.mark.parametrize("bad", ["", '{"positions": null}'])
def test_killed_while_recovering_a_bad_state_file(tmp_path, bad):
    """壞檔改名後、第一次存檔前（啟動時抓名單、查倉位要好幾秒）又被砍：再重開不能用空的記錄開始。"""
    b = running(tmp_path)
    path = tmp_path / "testnet.json"
    (tmp_path / "testnet.json.bak-20990101").write_text(path.read_text())
    path.write_text(bad)
    b.wire.at, b.wire.when = b.wire.n, "before"       # 啟動後的第一個請求
    with pytest.raises(Killed):
        b.start()
    b.start()
    b.round(2)
    assert len(b.tr.store.positions) == 1 and b.wrong() == [], b.sink


@pytest.mark.parametrize("bad", ["", "{", "null", "[]", '{"positions": []}', '{"positions": null}'])
def test_bad_state_file_continues_from_backup(tmp_path, bad):
    b = running(tmp_path)
    path = tmp_path / "testnet.json"
    (tmp_path / "testnet.json.bak-20990101").write_text(path.read_text())
    path.write_text(bad)
    b.start()
    b.round(2)
    assert len(b.tr.store.positions) == 1 and b.wrong() == [] and any("壞了" in x for x in b.sink)


@pytest.mark.parametrize("bad", ["", "{", '{"positions": null}'])
def test_bad_state_file_without_backup_never_trades(tmp_path, bad):
    b = running(tmp_path)
    for p in tmp_path.glob("*.bak-*"):
        p.write_text(bad)
    (tmp_path / "testnet.json").write_text(bad)
    n = b.wire.n
    for _ in range(2):
        with pytest.raises(SystemExit):
            b.start()
    assert b.wire.n == n and (tmp_path / "testnet.json").read_text() == bad


def test_backup_from_before_the_entry_does_not_buy_again(tmp_path):
    """改用進場前的備份開始，同一根收盤會再掃一次：交易所上已經有這張單，不能再買一次。"""
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    path = tmp_path / "testnet.json"
    before = path.read_text()
    b.round()
    b.step(99.9)
    b.round(2)
    for p in tmp_path.glob("*.bak-*"):
        p.write_text(before)
    path.write_text("")
    b.start()
    b.round(4)
    assert b.ex.positions() == {("XUSDT", LONG): pytest.approx(0.625)}, b.sink


def from_old_backup(b, before):
    """正式檔不見了，只剩進場前的備份。"""
    for p in b.path.glob("*.bak-*"):
        p.write_text(before)
    (b.path / "testnet.json").unlink()


def test_missing_state_file_continues_from_backup(tmp_path):
    b = running(tmp_path)
    (tmp_path / "testnet.json.bak-20990101").write_text((tmp_path / "testnet.json").read_text())
    (tmp_path / "testnet.json").unlink()
    b.start()
    b.round(2)
    assert len(b.tr.store.positions) == 1 and b.wrong() == [] and any("不見了" in x for x in b.sink)


def test_missing_state_file_with_only_bad_backups_never_trades(tmp_path):
    b = running(tmp_path)
    from_old_backup(b, "{")
    n, m = b.wire.n, len(b.sink)
    for _ in range(3):
        with pytest.raises(SystemExit):
            b.start()
    assert b.wire.n == n and len(b.sink) == m + 1       # 每 30 秒重開一次，只推播一次


def test_first_start_is_not_treated_as_a_recovery(tmp_path):
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    assert not b.sink and not b.tr.store.recovered
    b.round()
    assert "order" not in b.wire.calls and b.ex.open_orders()       # 平常開倉不多查單


@pytest.mark.parametrize("side", [LONG, SHORT])
def test_resting_entry_missing_from_the_backup_is_adopted(tmp_path, side):
    """備份之後送出的限價進場單還掛著：接手那一張，不再送，成交後照常有止損止盈。"""
    b = Bot(tmp_path, side, signals=[make_signal(side=side)], **LIVE)
    b.start()
    before = (tmp_path / "testnet.json").read_text()
    b.round()
    from_old_backup(b, before)
    b.start()
    b.wire.calls.clear()
    b.round(3)
    assert orders_sent(b) == [] and len(b.tr.store.positions) == 1 and b.wrong() == []
    b.step(99.9)
    b.round(3)
    assert b.ex.positions() == {("XUSDT", side): pytest.approx(0.625)} and len(b.ex.stops()) == 1 and b.wrong() == []


def test_trade_closed_after_the_backup_is_not_opened_again(tmp_path):
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    before = (tmp_path / "testnet.json").read_text()
    b.round()
    b.step(99.9)
    b.round()
    b.step(95.0)
    b.round(2)
    assert not b.ex.positions()
    from_old_backup(b, before)
    b.start()
    b.wire.calls.clear()
    b.round(3)
    assert orders_sent(b) == [] and sum("不重複開倉" in x for x in b.sink) == 1


def test_after_a_recovery_entries_wait_until_the_exchange_answers(tmp_path):
    """查不到以前有沒有做過就先不開倉，查得到、確定沒做過才開；還原之後的新訊號不受影響。"""
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    from_old_backup(b, (tmp_path / "testnet.json").read_text())
    b.start()
    b.ex.plan["q_order"] = ["503"] * 2
    b.round(2)
    assert not b.ex.open_orders() and not b.tr.store.positions
    b.round(2)
    assert len(b.ex.open_orders()) == 1 and len(b.tr.store.positions) == 1
    b.tr.store.recovered = int(T0.timestamp() * 1000) - 1
    b.wire.calls.clear()
    b.tr.try_open(make_signal(interval="4H"))
    assert "order" not in b.wire.calls and len(b.tr.store.positions) == 2


def test_limit_entry_past_its_stop_is_booked(tmp_path):
    """限價進場成交後價格已越過止損：掛不上止損、市價平掉，這筆虧損要進帳本，之後同一個訊號不再做。"""
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    b.round()
    b.step(95.0)
    b.round(3)
    assert not b.ex.positions() and not b.tr.store.positions and not b.ex.stops()
    assert [r["pnl"] for r in b.tr.store.ledger] == [pytest.approx(b.ex.cash(), abs=0.08)]


# ---------- 磁碟滿了 ----------
class Disk:
    def __init__(self, monkeypatch):
        self.full, real = False, botmod._write_atomic

        def write(path: Path, text):
            if self.full:
                raise OSError(errno.ENOSPC, "No space left on device")
            real(path, text)
        monkeypatch.setattr(botmod, "_write_atomic", write)


def test_disk_full_still_manages_every_position(tmp_path, monkeypatch):
    """存檔失敗不能讓後面的持倉沒人管：兩張單的 TP1 都成交了，兩張的止損都要移到保本。"""
    disk = Disk(monkeypatch)
    b = Bot(tmp_path, signals=[make_signal()], **LIVE)
    b.start()
    b.round()
    b.step(99.9)
    b.round()
    b.cfg.maker_entry = False
    b.tr.try_open(make_signal(interval="4H", t=T0 + pd.Timedelta(hours=4)))
    disk.full = True
    b.step(104.5)
    b.round(5)
    assert sorted(o["trigger"] for o in b.ex.stops()) == [pytest.approx(100.1, abs=0.2)] * 2, b.sink
    assert "No space" in b.tr._loop_out.reason      # 存檔失敗還是算這輪有問題，超過 10 分鐘會推警報


@pytest.mark.parametrize("script", list(SCRIPTS))
def test_disk_full_with_one_position_then_recovers(tmp_path, monkeypatch, script):
    """只有一張單：存不了檔時照常移止損、出場，有空間後存回去；期間不開新倉。"""
    disk = Disk(monkeypatch)
    b = Bot(tmp_path, signals=[sig(LONG, script)], **LIVE)
    b.start()
    b.round()
    b.step(99.9)
    b.round()
    disk.full = True
    b.signals.append(make_signal(interval="4H", t=T0 + pd.Timedelta(hours=4)))
    for a in SCRIPTS[script]:
        b.step(a)
        b.round(3)
        assert b.wrong() == []
    assert "4H" not in {p["interval"] for p in b.tr.store.positions.values()}
    disk.full = False
    b.signals.clear()
    b.round(2)
    saved = json.loads((tmp_path / "testnet.json").read_text())
    assert saved["positions"] == json.loads(json.dumps(b.tr.store.positions))
    assert len(saved["ledger"]) == len(b.tr.store.ledger) == 1
    assert b.tr.store.ledger[0]["pnl"] == pytest.approx(b.ex.cash(), abs=0.08)
