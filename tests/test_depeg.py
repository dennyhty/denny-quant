import json

from denny_quant.alerts import depeg
from denny_quant.alerts.depeg import Monitor

NOW = 1_800_000_000_000
OK = {"USDC": 1.0, "FDUSD": 0.9995, "USD1": 1.0001}


def run(mon, *prices):
    out = []
    for p in prices:
        out += mon.step(p, NOW)
    return out


def test_no_alert_when_pegged():
    assert run(Monitor(), OK, OK, OK) == []


def test_single_bad_tick_does_not_alert():
    assert run(Monitor(), OK, OK | {"USDC": 0.90}, OK) == []  # 應該失敗的情況：只有一次壞報價


def test_two_polls_below_alerts_once_and_text_is_honest():
    m = Monitor()
    bad = OK | {"USDC": 0.93}
    out = run(m, bad, bad)
    assert len(out) == 1 and out[0][0] == "USDC" and out[0][2] == 0.93
    text = out[0][1]
    assert "低於 1 7.0%" in text and "只通知，程式不會下單" in text
    assert "程式查不到可靠的原因" in text  # 不編原因
    assert "幣安公告這次抓不到" in text  # get_news 預設回 None
    m.confirm_sent("USDC", 0.93, NOW)
    assert run(m, bad, bad, bad) == []  # 通知過不洗版


def test_failed_send_retries_next_poll():
    m = Monitor()
    bad = OK | {"USDC": 0.93}
    assert len(run(m, bad, bad)) == 1  # 沒呼叫 confirm_sent = 送失敗
    assert len(run(m, bad)) == 1


def test_deeper_update_and_recovery():
    m = Monitor()
    run(m, OK | {"USDC": 0.95}, OK | {"USDC": 0.95})
    m.confirm_sent("USDC", 0.95, NOW)
    assert run(m, OK | {"USDC": 0.93}, OK | {"USDC": 0.93}) == []  # 才差 2 個點
    d = run(m, OK | {"USDC": 0.91}, OK | {"USDC": 0.91})
    assert len(d) == 1 and "脫鉤更深" in d[0][1]
    m.confirm_sent("USDC", 0.91, NOW)
    r = run(m, OK | {"USDC": 0.98})
    assert r == []  # 0.98 還沒回到 0.985
    r = run(m, OK)
    assert len(r) == 1 and "脫鉤結束" in r[0][1]
    m.confirm_sent("USDC", None, NOW)
    assert run(m, OK) == []


def test_zero_price_ignored_but_crash_to_015_alerts():
    assert run(Monitor(), OK | {"USDC": 0.0}, OK | {"USDC": 0.0}) == []
    assert len(run(Monitor(), OK | {"USDC": 0.15}, OK | {"USDC": 0.15})) == 1


def test_failed_recovery_message_is_retried():
    m = Monitor()
    run(m, OK | {"USDC": 0.9}, OK | {"USDC": 0.9})
    m.confirm_sent("USDC", 0.9, NOW)
    assert len(run(m, OK)) == 1  # 回復通知，送失敗（不呼叫 confirm_sent）
    assert len(run(m, OK)) == 1  # 下一輪再送
    m.confirm_sent("USDC", None, NOW)
    assert run(m, OK) == []


def test_deeper_update_needs_consecutive_polls():
    m = Monitor()
    run(m, OK | {"USDC": 0.95}, OK | {"USDC": 0.95})
    m.confirm_sent("USDC", 0.95, NOW)
    assert run(m, OK | {"USDC": 0.91}, OK | {"USDC": 0.94}, OK | {"USDC": 0.94}, OK | {"USDC": 0.91}) == []


def test_unwritable_state_does_not_block_alerts(tmp_path):
    m = Monitor(tmp_path / "file" / "x.json")
    (tmp_path / "file").write_text("擋住目錄")
    bad = OK | {"USDC": 0.9}
    assert len(run(m, bad, bad)) == 1


def test_send_strict_treats_timeout_as_failure(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    def boom(*a, **k): raise TimeoutError()
    monkeypatch.setattr("urllib.request.urlopen", boom)
    assert depeg.send_strict("x", "T", "1") is False


def test_state_survives_restart(tmp_path):
    f = tmp_path / "s.json"
    m = Monitor(f)
    bad = OK | {"USDC": 0.9}
    run(m, bad, bad)
    m.confirm_sent("USDC", 0.9, NOW)
    assert run(Monitor(f), bad, bad) == []
    f.write_text("{壞檔")
    assert Monitor(f).state == {"alerted": {}, "below": {}}


def test_reason_peers_news_and_missing_news():
    prices = {"USDC": 0.93, "FDUSD": 0.97, "USD1": 1.0}
    news = [{"title": "Binance Will Delist USDC on 2027-01-05", "catalog": "下架", "release": NOW},
            {"title": "Hold USD1 to share", "catalog": "最新消息", "release": NOW}]
    t = "\n".join(depeg.reason_lines("USDC", prices, news, -9.0))
    assert "FDUSD 0.9700" in t and "整個市場" in t and "Will Delist USDC" in t and "市場在大跌" in t
    assert "USD1" not in t.split("提到 USDC")[1]  # 只列提到這個幣的
    only = "\n".join(depeg.reason_lines("USDC", prices | {"FDUSD": 1.0}, [], None))
    assert "只有這一個幣出事" in only and "沒有提到 USDC" in only


def test_mentions_whole_word_only():
    n = [{"title": "Binance Will List USDCX", "catalog": "x", "release": 1}, {"title": "Add USDC pairs", "catalog": "x", "release": 1}]
    assert [x["title"] for x in depeg.mentions("USDC", n)] == ["Add USDC pairs"]


class R:
    def __init__(self, data): self.data = data
    def raise_for_status(self): pass
    def json(self): return self.data


class S:
    def __init__(self, data): self.data = data
    def get(self, *a, **k): return R(self.data)


def test_fetch_prices_filters_and_rejects_garbage():
    s = S([{"symbol": "USDCUSDT", "bidPrice": "0.9910", "askPrice": "0.9914"}, {"symbol": "BTCUSDT", "bidPrice": "9", "askPrice": "9"},
           {"symbol": "TUSDUSDT", "bidPrice": "0.00000000", "askPrice": "0.00000000"}])  # 下架的對買賣盤是 0
    assert depeg.fetch_prices(s) == {"USDC": 0.9912}
    import pytest
    with pytest.raises(ValueError):
        depeg.fetch_prices(S([{"symbol": "BTCUSDT", "bidPrice": "1", "askPrice": "1"}]))


def test_fetch_news_failure_is_none_not_empty():
    class Bad:
        def get(self, *a, **k): raise OSError("x")
    assert depeg.fetch_news(NOW, Bad()) is None
    ok = S({"data": {"catalogs": [{"catalogId": 49, "articles": [{"title": "T", "releaseDate": NOW}]},
                                  {"catalogId": 161, "articles": []}]}})
    assert depeg.fetch_news(NOW, ok) == [{"title": "T", "catalog": "最新消息", "release": NOW}]


def test_run_send_failure_not_marked(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(depeg, "fetch_prices", lambda: OK | {"USDC": 0.9})
    monkeypatch.setattr(depeg, "fetch_news", lambda now: [])
    monkeypatch.setattr(depeg, "fetch_btc_24h", lambda: 0.0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(depeg, "send_strict", lambda text, t, c: sent.append(text) and False)
    depeg.run("t", "c", tmp_path / "d.json", once=True)
    depeg.run("t", "c", tmp_path / "d.json", once=True)
    assert sent and not json.loads((tmp_path / "d.json").read_text())["alerted"]
