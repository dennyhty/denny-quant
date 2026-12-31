import types

import numpy as np
import pandas as pd
import pytest

from research import events3 as e3
from research.events3_data import kinds


def test_promo_period_formats():
    f = lambda s: [pd.Timestamp(x, unit="ms").strftime("%Y-%m-%d %H:%M") for x in e3.promo_period(s)]
    assert f("Promotion Period: 2025-06-29 13:00 (UTC) to 2025-07-13 13:00 (UTC) General") == ["2025-06-29 13:00", "2025-07-13 13:00"]
    assert f("Competition Period:  2021-05-21 0:00 AM to 2021-05-27  11:59 PM (UTC)") == ["2021-05-21 00:00", "2021-05-27 23:59"]
    assert e3.promo_period("no dates here") is None


def test_coins_from_titles():
    assert e3.promo_coins("RE Trading Tournament: Trade to Share Up to 1,000,000 RE Token Vouchers", {"RE"}) == {"RE"}
    assert e3.promo_coins("Trade to Share Up to 400 BNB Token Vouchers", {"BNB"}) == set()
    assert e3.promo_coins("Taiko Trading Competition: Trade Taiko (TAIKO) and Share", set()) == {"TAIKO"}
    # 抵押資產不是可借資產
    assert e3.loan_coins("Binance Loans Adds Borrowable Assets CHZ, DOT, LTC and Collateral Assets EGLD, USDT", "") == {"CHZ", "DOT", "LTC"}
    assert e3.loan_coins("Binance Loans Adds Collateral Assets DOGE & SOL", "") == set()
    k = kinds(pd.Series(["RE Trading Tournament: Trade to Share", "Binance Alpha Trading Competition: Trade X", "Binance Adds FIO on Cross Margin",
                         "Binance Margin Will Delist X", "Binance Loans Adds BOND as Borrowable Asset"]))
    assert list(k) == ["promo", "", "margin", "", "loan"]


def flat(n=60, px=100.0):
    ix = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px}, index=ix)   # ATR = 2，1R = 6%


def test_stock_trade_costs_stop_and_gap():
    d = flat()
    r = e3.Px(d).trade(30, 34, -1, True, 10)
    days = (d.index[34] - d.index[30]).days + 1
    assert r["gross_r"] == 0 and r["r_net"] == pytest.approx(-(0.003 + days * 2e-4) / 0.06)
    assert r["r_slip2"] == pytest.approx(-(0.005 + days * 2e-4) / 0.06)
    d.iloc[32, :] = [120, 121, 119, 120]                      # 跳空越過止損 106：用開盤 120 出場
    r = e3.Px(d).trade(30, 34, -1, True, 10)
    assert r["stopped"] and r["gross_r"] == pytest.approx(-20 / 6) and r["exit_t"].date() == d.index[32].date()
    d = flat()
    d.iloc[30, 1] = 110                                       # 開盤進場當天就碰止損：用止損價
    assert e3.Px(d).trade(30, 34, -1, True, 10)["gross_r"] == pytest.approx(-1)


def test_stock_entry_uses_only_past_atr():
    d = flat()
    a = e3.Px(d).trade(30, 30, -1, True, 10)
    d.iloc[30, 2] = 50                                        # 進場當天的低點不能影響 1R
    assert e3.Px(d).trade(30, 30, -1, True, 10)["r_net"] == a["r_net"]


def test_reaction_and_expected_days():
    d = flat(600)
    p = e3.Px(d)
    after = d.index[50].strftime("%Y-%m-%dT21:30:00Z")        # 收盤後公布 → 下一個交易日
    before = d.index[60].strftime("%Y-%m-%dT12:00:00Z")       # 盤前公布 → 當天
    assert list(e3.reaction_days(p, [after, before])) == [51, 60]
    got = e3.expected_days(p, np.array([51]))
    assert p.ix[got[0]] == p.ix[51] + pd.Timedelta(days=364)


def test_fee_score_ignores_sunday_and_later():
    days = pd.date_range("2022-01-01", periods=200, tz="UTC")
    sun = int(np.flatnonzero(days.dayofweek == 6)[-3])
    m = types.SimpleNamespace(p=types.SimpleNamespace(days=days, syms=["AAAUSDT"], close=np.ones((200, 1))), reb=np.array([sun]))
    fee = pd.Series(5000.0, index=days)
    fee.iloc[sun - 30:sun] = 10000.0
    sup = pd.DataFrame({"date": [days[sun] - pd.Timedelta(days=7)], "symbol": ["AAA"], "slug": ["aaa"], "supply": [1e6], "rank": [1]})
    a = e3.fee_scores(m, {"AAA": fee}, sup)
    assert a["g30_90"][0, 0] == pytest.approx(2.0) and a["y30"][0, 0] == pytest.approx(3.65)
    fee.iloc[sun:] = 1e9
    assert e3.fee_scores(m, {"AAA": fee}, sup)["g30_90"][0, 0] == pytest.approx(2.0)
