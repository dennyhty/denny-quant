import math

import pytest

import research.trader_report as tr
from research.trader_report import account_risk, build, day_cluster_se, stats, stop_r, to_md

DAY = 86_400_000
NOW = 100 * DAY


def row(closed_days_ago, r, side="LONG"):
    return {"id": f"x{closed_days_ago}{r}", "symbol": "BTCUSDT", "interval": "4H", "side": side,
            "opened": NOW - (closed_days_ago + 0.1) * DAY, "closed": NOW - closed_days_ago * DAY, "pnl": r, "r": r}


def feed(ledger, updated_ago_min=1, paused=False):
    return {"generated": NOW, "books": {"paper": {"updated": NOW - updated_ago_min * 60_000, "paused": paused,
                                                  "positions": [], "ledger": ledger, "processed": {}}}}


def test_stats_basic():
    s = stats([row(1, 1.0), row(1, -1.0, "SHORT"), row(1, 2.0)])
    assert s["trades"] == 3 and abs(s["mean_r"] - 2 / 3) < 1e-9
    assert s["long"]["trades"] == 2 and s["short"]["trades"] == 1
    assert stats([]) == {"trades": 0}


def test_window_filters_old_trades():
    rep = build(feed([row(0.5, 1.0), row(3, -1.0), row(20, 1.0)]), "day", NOW)
    assert rep["books"]["paper"]["window"]["trades"] == 1
    assert rep["books"]["paper"]["all_time"]["trades"] == 3
    assert build(feed([row(0.5, 1.0), row(3, -1.0), row(20, 1.0)]), "week", NOW)["books"]["paper"]["window"]["trades"] == 2


def test_stale_and_paused_notes():
    rep = build(feed([row(0.5, 1.0)], updated_ago_min=120, paused=True), "day", NOW)
    notes = rep["books"]["paper"]["notes"]
    assert any("沒更新" in n for n in notes) and any("暫停" in n for n in notes)


def spread(n_days, per_day, r_of):
    """n_days 個平倉日，每天 per_day 筆；r_of(day, i) 給每筆的 R。"""
    return [row(d + 1, r_of(d, i)) for d in range(n_days) for i in range(per_day)]


def notes_of(ledger):
    return build(feed(ledger), "all", NOW)["books"]["paper"]["notes"]


def test_day_cluster_se_counts_a_day_as_one_sample():
    one_day = [row(1, 1.0), row(1, -1.0), row(1, 2.0)]
    assert day_cluster_se(one_day)[1] == 1 and math.isnan(day_cluster_se(one_day)[0])
    # 每天內的單全同一個 R：分群標準誤遠大於逐筆標準誤
    rows = spread(10, 10, lambda d, i: 1.0 if d % 2 else -1.0)
    se_day, days = day_cluster_se(rows)
    assert days == 10 and se_day > stats(rows)["se"] * 2


def test_demotion_notice_needs_100_trades_30_days_and_low_mean():
    bad = spread(40, 3, lambda d, i: -1.0 if (d + i) % 3 else 0.5)  # 120 筆、40 天、平均遠低於基準
    assert any("降級" in n for n in notes_of(bad))
    assert not any("降級" in n for n in notes_of(bad[:50]))  # 筆數不夠
    assert not any("降級" in n for n in notes_of(spread(10, 12, lambda d, i: -1.0 if (d + i) % 3 else 0.5)))  # 天數不夠
    good = spread(40, 3, lambda d, i: 1.0 if (d + i) % 2 else -0.5)
    assert not any("降級" in n for n in notes_of(good))


def test_demotion_is_looser_when_days_are_correlated():
    # 同樣的平均 R、同樣 120 筆：一天內全贏或全輸（相關）時，分群標準誤大，不該被誤判為低於基準
    corr = spread(40, 3, lambda d, i: 1.0 if d % 2 else -1.4)
    assert not any("降級" in n for n in notes_of(corr))


def test_markdown_renders_empty_window():
    md = to_md(build(feed([]), "day", NOW))
    assert "沒有已平倉的單" in md and "## paper" in md


def pos(side="LONG", entry=100.0, stop=90.0, tps=(110.0, 130.0, 150.0), hits=0, **kw):
    return {"symbol": "BTCUSDT", "side": side, "entry": entry, "stop": stop, "tps": list(tps), "tps_hit": hits,
            "strategy": "vegas_trend", "r_est": 0.0, "mark": entry} | kw


def test_stop_r_before_any_take_profit():
    assert stop_r(pos()) == -1
    assert stop_r(pos("SHORT", stop=130.0, tps=(), strategy="delist_short")) == -1
    assert stop_r(pos(mark=105.0, r_est=0.5)) == pytest.approx(-1)
    assert stop_r(pos(stop=101.0)) is None   # 止損在獲利側卻說沒到過止盈：資料不對，不猜


def test_stop_r_uses_real_position_size():
    # 回撤減半：現在漲 2R 只賺 1R → 打到止損賠 0.5R；靠近進場推不準時用 risk_mult
    assert stop_r(pos(mark=120.0, r_est=1.0, risk_mult=0.5)) == pytest.approx(-0.5)
    assert stop_r(pos(mark=100.1, r_est=0.005, risk_mult=0.5)) == pytest.approx(-0.5, abs=0.01)
    # 最小下單量被放大成 3 倍
    assert stop_r(pos("SHORT", stop=130.0, tps=(), strategy="upbit_listing", mark=85.0, r_est=1.5)) == pytest.approx(-3)
    assert stop_r(pos(stop=100.0, hits=1, mark=120.0, r_est=0.875, risk_mult=0.5)) == pytest.approx(0.125)


def test_stop_r_after_take_profits_keeps_booked_gain():
    # 到過 1R：平 1/4 賺 0.25R；剩 3/4 現在 +2R，共 1.75R；止損在保本 → 只剩 0.25R
    assert stop_r(pos(stop=100.0, hits=1, mark=120.0, r_est=1.75)) == pytest.approx(0.25)
    # 空單到過 1R、3R：0.25 + 0.75，剩一半現在 +4R，共 3R；止損移到 1R → 1 + 0.5
    assert stop_r(pos("SHORT", stop=90.0, tps=(90.0, 70.0, 50.0), hits=2, mark=60.0, r_est=3.0)) == pytest.approx(1.5)
    # 日線吞沒平一半
    assert stop_r(pos(stop=100.0, tps=(110.0,), hits=1, mark=140.0, r_est=2.5, strategy="engulf_1d")) == pytest.approx(0.5)


def test_stop_r_unknown_when_data_missing():
    assert stop_r(pos(hits=1, mark=None)) is None
    assert stop_r(pos(hits=1, strategy="new_listing")) is None


def test_account_risk_separates_pending_and_unknown():
    k = account_risk([pos(), pos("SHORT", stop=110.0), pos(pending=True), pos(hits=1, strategy="x", symbol="AUSDT"),
                      pos(stop=100.0, hits=1, mark=120.0, r_est=1.75)])
    assert (k["long"], k["short"], k["pending"], k["before_first_tp"]) == (3, 1, 1, 2)
    assert k["now_r"] == pytest.approx(1.75) and k["all_stops_r"] == pytest.approx(-1.75) and k["unknown"] == ["AUSDT"]


def test_markdown_shows_account_risk():
    f = feed([])
    f["books"]["paper"]["positions"] = [pos(), pos(hits=1, strategy="x", symbol="AUSDT"), pos(pending=True)]
    md = to_md(build(f, "day", NOW))
    assert "多單 2 張、空單 0 張" in md and "少約 1.0R" in md and "AUSDT" in md and "1 張掛單" in md
    assert "帳戶總風險" not in to_md(build(feed([]), "day", NOW))


def strat(name, rows):
    return [r | {"strategy": name} for r in rows]


def other(name, rows):
    return [n for n in notes_of(strat(name, rows)) if name in n]


@pytest.mark.parametrize("name", list(tr.OTHERS))
def test_other_strategies_have_a_baseline_matching_the_site(name):
    import json
    base = tr.other_baseline(name)
    key = {"engulf_1d": "1D"}.get(name, name)
    summary = json.loads((tr.PERF / "summary.json").read_text(encoding="utf-8"))
    assert base["mean_r"] == pytest.approx(summary[key]["avg_r"]) and base["mean_r"] > 0
    assert base["sd"] > 0.5  # 一筆的波動；太小就會亂提醒


def test_every_non_vegas_live_strategy_is_registered():
    from denny_quant.trader import bot
    assert set(bot.STRATEGY_TEXT) == set(tr.OTHERS)


@pytest.mark.parametrize("name", list(tr.OTHERS))
def test_other_strategy_alert_fires_only_when_clearly_worse(name):
    _, _, trades, days = tr.OTHERS[name]
    per_day = math.ceil(trades / days)
    bad = spread(days, per_day, lambda d, i: -1.0 if d % 5 else -0.8)
    assert any("變差提醒" in n for n in other(name, bad))
    assert not other(name, bad[:-per_day])  # 差一天就還不判斷
    assert not other(name, spread(days - 1, per_day * 3, lambda d, i: -1.0))  # 筆數夠、天數不夠
    base = tr.other_baseline(name)["mean_r"]
    assert not other(name, spread(days, per_day, lambda d, i: base - 0.1 + (0.5 if d % 2 else -0.5)))  # 只差一點


def test_other_strategy_alert_does_not_trust_a_tiny_live_spread():
    # 20 筆都剛好 0R：實盤自己算的標準誤是 0，不能因此就說變差
    rows = spread(10, 2, lambda d, i: 0.0)
    assert day_cluster_se(rows)[0] == 0 and not other("upbit_listing", rows)


def test_unknown_strategy_or_broken_baseline_is_reported(tmp_path):
    assert any("找不到回測基準" in n for n in other("brand_new", [row(1, 1.0)]))
    (tmp_path / "upbit_backtest.json").write_text('{"books": {"upbit_listing": {"metrics": {"avg_r": null}}}}')
    assert tr.other_baseline("upbit_listing", tmp_path) is None and tr.other_baseline("delist_short", tmp_path) is None


def test_other_strategies_do_not_touch_the_vegas_alert():
    bad = spread(40, 3, lambda d, i: -1.0 if (d + i) % 3 else 0.5)
    notes = notes_of(strat("engulf_1d", bad))
    assert len(notes) == 1 and "engulf_1d" in notes[0]
    assert len(notes_of(strat("vegas_trend", bad))) == 1 and "維加斯" in notes_of(strat("vegas_trend", bad))[0]


def fake_perf(tmp_path, avg_r, t, trades):
    """自訂回測基準：標準誤 = avg_r / t。"""
    import json
    m = {"avg_r": avg_r, "t_cluster": t, "trades": trades}
    (tmp_path / "upbit_backtest.json").write_text(json.dumps({"books": {"upbit_listing": {"metrics": m}}}))
    return lambda rows: tr.other_strategy_note("upbit_listing", rows, tmp_path)


def test_alert_line_is_exactly_two_standard_errors_including_backtest_error(tmp_path):
    # 回測 +0.5R、標準誤 0.1、100 筆 → 每筆波動 1.0；實盤 25 筆 → 0.2；合起來 sqrt(0.2² + 0.1²) = 0.2236；線在 0.0528R
    note = fake_perf(tmp_path, 0.5, 5.0, 100)
    assert note(spread(25, 1, lambda d, i: 0.043)) and not note(spread(25, 1, lambda d, i: 0.063))
    # 少算回測誤差（線會在 0.10R）或改成 3 個標準誤（線會在 -0.17R），上面兩個斷言就會有一個失敗


def test_alert_line_widens_with_real_live_day_to_day_spread(tmp_path):
    # 平均 -0.2R，遠低於只用回測波動的線；但實盤一天全贏、一天全輸，波動大很多 → 還不能說變差
    note = fake_perf(tmp_path, 0.5, 5.0, 100)
    assert note(spread(20, 2, lambda d, i: -0.2))
    assert not note(spread(20, 2, lambda d, i: 1.8 if d % 2 else -2.2))


def test_alert_counts_funding_like_the_backtest_does():
    rows = strat("delist_short", spread(10, 2, lambda d, i: 0.2))
    assert not [n for n in notes_of(rows) if "變差" in n]
    paid = [x | {"cost": {"funding": -0.8}} for x in rows]  # 付了很多資金費率，實際是 -0.6R
    notes = notes_of(paid)
    assert len(notes) == 1 and "-0.600R" in notes[0] and "沒有資金費率紀錄" not in notes[0]
    half = [x | {"cost": {"funding": None}} if i < 3 else x | {"cost": {"funding": -1.2}} for i, x in enumerate(rows)]
    assert "3 筆沒有資金費率紀錄" in notes_of(half)[0]
