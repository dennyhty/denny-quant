"""第二批事件做空：公告解析（真實公告原文節錄）、偷看未來、同幣去重、下架排除、重疊排除。不連網路。"""

import numpy as np
import pandas as pd
import pytest

import research.event_shorts2 as es
import research.events_xsec as ex

H, D = es.HOUR, es.DAY

FET = ("The Fetch.ai (FET) network upgrade will take place at the  block height of 14,699,873 , or approximately at 2024-01-15 12:00 (UTC). "
       "Binance will suspend the deposits and withdrawals of token(s) on the Fetch.ai (FET) network starting from approximately  2024-01-15 11:00 (UTC) . "
       "The MultiversX (EGLD) network upgrade will take place at the  epoch 1,265 , or approximately at 2024-01-16 16:05 (UTC). ")
FLOW = ("The Flow (FLOW) network upgrade and hard fork will take place a t  approximately  2022-08-24 15:00 (UTC) . "
        "Deposits and withdrawals of FLOW will be suspended approximately starting from 2022-08-24 14:00 (UTC).")
BTS = "BTS deposits and withdrawals will be suspended starting from 2020/09/10 1:00 PM (UTC) and will reopen after the hard fork is complete."


def test_upgrade_time_per_coin_and_not_suspension_time():
    assert es.upgrade_time(FET, "FET") == es.ms("2024-01-15 12:00")
    assert es.upgrade_time(FET, "EGLD") == es.ms("2024-01-16 16:05")
    assert es.upgrade_time(FLOW, "FLOW") == es.ms("2022-08-24 15:00")
    assert es.upgrade_time(BTS, "BTS") is None
    assert es.upgrade_time("The upgrade will take place on 2023-05-01.") == es.ms("2023-05-01 23:59")


def test_removed_pairs_skips_margin_section():
    kmd = ("Binance will remove and cease trading on the following trading pairs at  2022-02-24 03:00 AM (UTC) : Spot Pairs : "
           "KMD/ETH, MDX/BNB, TORN/BNB Binance will remove and cease trading on the following trading pair at  2022-02-22 02:00 AM (UTC) : "
           "Margin Pair : SPELL/BTC Please note: Users can still trade the above assets. At 2022-02-17 02:00 (UTC), Binance suspended "
           "SPELL/BTC isolated margin borrowing. Risk warning:  Cryptocurrency trading is subject to high market risk.")
    assert [b for b, _ in es.removed_pairs(kmd)] == ["KMD", "MDX", "TORN"]
    spot = ("Binance will remove and cease trading on the following spot trading pairs: At  2025-10-03 03:00 (UTC): 1000CAT/FDUSD, "
            "HYPER/BNB and RVN/BTC Please Note: The delisting of a spot trading pair does  not  affect the availability of the tokens.")
    assert es.removed_pairs(spot) == [("1000CAT", "FDUSD"), ("HYPER", "BNB"), ("RVN", "BTC")]


def test_titles():
    assert es.is_removal_title("Notice of Removal of Spot Trading Pairs - 2026-12-18")
    assert es.is_removal_title("Notice of Removal of Trading Pairs - 2022-02-24")
    assert not es.is_removal_title("Notice of Removal of Margin Trading Pairs - 2026-01-02")
    assert es.is_upgrade_title("Binance Will Support the Filecoin (FIL) Network Upgrade & Hard Fork - 2026-10-19")
    assert not es.is_upgrade_title("Binance Will Support Scheduled Upgrade for HK Stock Trading Services - 2026-12-26")
    assert not es.is_swap_title("Binance Has Completed the Gala (GALA) Contract Swap")
    assert es.swap_old_tickers("Binance Will Support the Fantom (FTM) Token Swap and Rebranding to Sonic (S)") == ["FTM"]
    assert es.swap_old_tickers("Binance Will Support the Axie Infinity (AXS) & Smooth Love Potion (SLP) Contract Swap") == ["AXS", "SLP"]
    assert es.swap_old_tickers("Binance Will Support the IOTX Mainnet Token Swap") == ["IOTX"]
    assert es.paren_tickers("Binance Will Support the BNB Smart Chain (BEP20) Network Upgrade & Hard Fork") == []


def test_hack_symbol_mapping():
    by_id = {"1": {"symbol": "AAA"}, "2": {"symbol": "-", "parentProtocol": "parent#b"}}
    kids = {"parent#b": [{"symbol": "BBB"}, {"symbol": "-"}]}
    assert es.hack_symbol({"defillamaId": "1"}, by_id, kids)[0] == "AAA"
    assert es.hack_symbol({"defillamaId": 2}, by_id, kids)[0] == "BBB"
    assert es.hack_symbol({"defillamaId": None}, by_id, kids)[0] is None


@pytest.fixture
def market(monkeypatch):
    """假行情：AAA 一個永續，2000 小時的 1H K；沒有下架公告。"""
    t = np.arange(2000) * H
    bars = pd.DataFrame({"time": t, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0})
    fund = pd.DataFrame({"time": t[::8], "rate": 0.0})
    state = {"delist": pd.DataFrame({"sym": pd.Series([], dtype=str), "release": pd.Series([], dtype="int64")})}
    monkeypatch.setattr(ex, "perp_syms", lambda b, when, age=0: [f"{b}USDT"] if when >= age else [])
    monkeypatch.setattr(ex, "load_bars", lambda s, iv="1h": bars)
    monkeypatch.setattr(ex, "day1m", lambda s, day: bars[(bars["time"] >= es.ms(day)) & (bars["time"] < es.ms(day) + D)])
    monkeypatch.setattr(ex, "load_fund", lambda s: fund)
    monkeypatch.setattr(ex, "data_end", lambda: int(t[-1]) + H)
    monkeypatch.setattr(ex, "spot_delists", lambda: state["delist"])
    return bars, state


CFG = es.Cfg("T", "D", "x", hold_h=72, delay_min=60, slip_in=0.0025)


def ev(*hours):
    return pd.DataFrame({"release": [h * H for h in hours], "base": "AAA", "ann": [str(h) for h in hours]})


def test_same_coin_skipped_until_previous_exit(market):
    tr = es.run_config(CFG, ev(500, 520, 700), controls=False)
    assert list(tr["ann"]) == ["500", "700"]
    assert list(tr["entry"]) == [501 * H, 701 * H]


def test_delist_exclusion_and_flag(market):
    _, state = market
    state["delist"] = pd.DataFrame({"sym": ["AAAUSDT"], "release": [530 * H]})
    tr = es.run_config(CFG, ev(500, 900, 1600), controls=False)
    assert list(tr["ann"]) == ["500", "1600"]          # 900：30 天內有下架公告
    assert list(tr["delist_during"]) == [True, False]  # 500：持有期間才公告，照抱但標記


def test_entries_ignore_future_prices(market):
    bars, _ = market
    events = ev(500, 700, 900)
    base = es.run_config(CFG, events, controls=False)
    for cut in (501 * H, 800 * H):
        restore = es.scrambled(cut)
        try:
            alt = es.run_config(CFG, events, controls=False)
        finally:
            restore()
        assert es.entries(alt, cut) == es.entries(base, cut) != []
    restore = es.scrambled(501 * H)   # 打亂要真的有作用：之後的結果會變
    try:
        alt = es.run_config(CFG, events, controls=False)
    finally:
        restore()
    assert not np.allclose(alt["r"].to_numpy()[:1], base["r"].to_numpy()[:1])


def test_c2_holds_until_upgrade_and_needs_six_hours(market):
    c = es.Cfg("C2", "C", "x", side=1, stop=0.15, delay_min=60, until="upgrade")
    e = ev(500, 700).assign(upgrade=[600 * H, 703 * H])
    tr = es.run_config(c, e, controls=False)
    assert list(tr["ann"]) == ["500"]                  # 700 那件離升級不到 6 小時
    assert tr["exit"].iat[0] == 600 * H


def test_upbit_overlap(monkeypatch):
    monkeypatch.setattr(ex, "upbit_t0", lambda: pd.DataFrame({"market": ["KRW-AAA"], "t0": [100 * D]}))
    tr = pd.DataFrame({"base": ["AAA", "AAA", "BBB"], "release": [106 * D, 108 * D, 100 * D]})
    assert list(es.upbit_overlap(tr)) == [True, False, False]


def test_price_jump(monkeypatch):
    t = np.arange(100) * H
    d = pd.DataFrame({"time": t, "open": 10.0, "close": 10.0})
    d.loc[50:, ["open", "close"]] = 1.0     # 股數重新計價
    monkeypatch.setattr(ex, "load_bars", lambda s, iv="1h": d)
    assert es.price_jump("X", 40 * H, 60 * H)
    assert not es.price_jump("X", 0, 20 * H)


def test_live_only_drops_dead_tail_but_keeps_short_quiet():
    d = pd.DataFrame({"time": np.arange(100) * H, "volume": 1.0})
    d.loc[10:12, "volume"] = 0      # 短暫沒成交：保留
    d.loc[60:, "volume"] = 0        # 下架後的假 K：拿掉
    assert list(es.live_only(d)["time"]) == list(np.arange(60) * H)
