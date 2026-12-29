"""每筆實盤的成本明細（帳本 cost，全部以 R 計）：理想 + 進場滑價 + 出場滑價 + 手續費 = 實際 R；資金費用另列。
記錄用的東西壞了，不能擋住平倉入帳，也不能把金額放進公開的 feed。"""
import json

import pandas as pd
import pytest
from test_trader import FakeExchange, candles, make_signal, make_trader

from denny_quant.trader.bot import Config, LiveBroker
from scripts.sanitize_trader_feed import sanitize

T1 = pd.Timestamp("2026-01-01 00:30", tz="UTC")


def run_stop_loss(tmp_path, fill=95.5, funding=None):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    ex.fee = 0.0002
    if funding is not None:
        ex.funding_income = funding
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.trigger("", oid=pos["stop_id"], fill=fill)
    return tr, ex


def test_cost_adds_up_to_r_and_funding_is_separate(tmp_path):
    tr, ex = run_stop_loss(tmp_path, funding=lambda sym, a, b: -0.0125)
    tr.step_manage(T1)
    row = tr.store.ledger[-1]
    c = row["cost"]
    assert c["source"] == "fills" and c["funding_shared"] is False
    assert c["ideal"] + c["slip_entry"] + c["slip_exit"] + c["fee"] == pytest.approx(row["r"], abs=2e-3)
    assert c["slip_exit"] == pytest.approx(-0.125)  # 止損 96、成交 95.5：-0.125R
    assert c["fee"] < 0
    assert c["slip_entry"] == pytest.approx(0, abs=1e-9)  # 進場價就是訊號價
    assert c["funding"] == pytest.approx(-0.0125 / (row["pnl"] / row["r"]), abs=1e-3)
    assert "pnl" in row and "cost_usdt" not in tr.store.positions  # 金額在帳本內部，公開前才拿掉
    assert all(not isinstance(v, str) or k == "source" for k, v in c.items())


def test_entry_slippage_is_signal_vs_fill(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3), price=100.4)  # 市價追進場：成交價比訊號價 100 高
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    assert pos["entry"] == pytest.approx(100.4)
    ex.trigger("", oid=pos["stop_id"])
    tr.step_manage(T1)
    c = tr.store.ledger[-1]["cost"]
    assert c["slip_entry"] < 0  # 多單買貴 = 成本


def test_estimate_path_still_records_entry_and_fee(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))

    def broken(symbol, order_id):
        raise RuntimeError("HTTP 500")

    ex.order_trades = broken
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.trigger("", oid=pos["stop_id"])
    tr.step_manage(T1)
    row = tr.store.ledger[-1]
    assert row["pnl_source"] == "estimate" and row["cost"]["source"] == "estimate"
    assert row["cost"]["slip_exit"] == 0 and row["cost"]["fee"] < 0


def test_funding_failure_never_blocks_the_close(tmp_path):
    def boom(sym, a, b):
        raise RuntimeError("HTTP 500")

    tr, ex = run_stop_loss(tmp_path, funding=boom)
    tr.step_manage(T1)
    assert not tr.store.positions and len(tr.store.ledger) == 1
    c = tr.store.ledger[-1]["cost"]
    assert c["funding"] is None and c["funding_shared"] is False


def test_cost_failure_never_blocks_the_close(tmp_path, monkeypatch):
    tr, ex = run_stop_loss(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("壞了")

    monkeypatch.setattr(type(tr), "_cost_row", boom)
    tr.step_manage(T1)
    assert not tr.store.positions and len(tr.store.ledger) == 1
    assert "cost" not in tr.store.ledger[-1] and tr.store.ledger[-1]["r"] < -1


def test_two_positions_same_coin_funding_is_shared(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))
    ex.funding_income = lambda sym, a, b: -0.01
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal(interval="2H"))
    tr.try_open(make_signal(interval="4H", t=T1 + pd.Timedelta(hours=4)))
    p2h = next(p for p in tr.store.positions.values() if p["interval"] == "2H")
    ex.trigger("", oid=p2h["stop_id"])
    tr.step_manage(T1 + pd.Timedelta(hours=5))
    c = next(r for r in tr.store.ledger if r["interval"] == "2H")["cost"]
    assert c["funding"] is None and c["funding_shared"] is True  # 另一張還在：資金費用分不開，不亂分


def test_public_feed_only_keeps_r_fields():
    feed = {"books": {"live": {"positions": [], "ledger": [{"symbol": "X", "r": 1.0, "pnl": 2.0, "cost": {
        "ideal": 1.1, "fee": -0.05, "slip_entry": 0.0, "slip_exit": -0.02, "funding": 0.01, "funding_shared": False,
        "entry_maker": 1.0, "exit_maker": 0.0, "source": "fills", "fee_usdt": -0.3, "base_usdt": 7.5}}]}}}
    out = sanitize(json.loads(json.dumps(feed)))
    cost = out["books"]["live"]["ledger"][0]["cost"]
    assert "fee_usdt" not in cost and "base_usdt" not in cost and cost["fee"] == -0.05
    assert "pnl" not in out["books"]["live"]["ledger"][0]


def test_ideal_is_backtest_result_when_entry_slips(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3), price=100.4)
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.trigger("", oid=pos["stop_id"])
    tr.step_manage(T1)
    row = tr.store.ledger[-1]
    c = row["cost"]
    assert c["ideal"] == pytest.approx(-1.0, abs=0.02)   # 回測：止損 = -1R
    assert c["slip_entry"] < 0
    assert c["ideal"] + c["slip_entry"] + c["slip_exit"] + c["fee"] == pytest.approx(row["r"], abs=2e-3)


def test_estimate_path_components_add_up(tmp_path):
    ex = FakeExchange(df=candles([(101, 99, 100)] * 3))

    def broken(symbol, order_id):
        raise RuntimeError("HTTP 500")

    ex.order_trades = broken
    tr, sink = make_trader(tmp_path, LiveBroker(ex, ex, Config()), ex)
    tr.try_open(make_signal())
    pos = next(iter(tr.store.positions.values()))
    ex.trigger("", oid=pos["stop_id"], fill=95.5)
    tr.step_manage(T1)
    row = tr.store.ledger[-1]
    c = row["cost"]
    assert c["slip_exit"] == pytest.approx(-0.125)
    assert c["ideal"] + c["slip_entry"] + c["slip_exit"] + c["fee"] == pytest.approx(row["r"], abs=2e-3)


def test_slow_funding_lookup_runs_after_close_is_saved(tmp_path):
    seen = {}

    def spy(sym, a, b):
        seen["closed_in_ledger"] = bool(tr.store.ledger) and not tr.store.positions
        return -0.01

    tr, ex = run_stop_loss(tmp_path, funding=spy)
    tr.step_manage(T1)
    assert seen["closed_in_ledger"] is True
