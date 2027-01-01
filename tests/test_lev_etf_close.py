import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from research import lev_etf_close as m  # noqa: E402
from research.crypto_st import Bars  # noqa: E402

DAYS = ["2024-11-26", "2024-11-27", "2024-11-29", "2024-12-02", "2024-12-03"]  # 11-28 休市、11-29 提早收盤


def bars(px=lambda t: np.full(len(t), 100.0)):
    t = pd.date_range("2024-11-24", "2024-12-05", freq="5min", tz="UTC")
    c = px(t)
    ms = ((t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")).to_numpy()
    return Bars(ms, c, c + 0.1, c - 0.1, c, np.ones(len(t)), np.ones(len(t)), np.zeros(len(t)))


def after(ts, v, base=100.0):
    cut = pd.Timestamp(ts, tz="America/New_York")
    return lambda t: np.where(t >= cut, v, base)


def ny(d, col="t_in"):
    return pd.to_datetime(d[col], unit="ms", utc=True).dt.tz_convert("America/New_York").dt.strftime("%m-%d %H:%M").tolist()


def test_entry_exit_side():
    d = m.signals("BTCUSDT", bars(after("2024-11-27 12:00", 95.0)), DAYS, 0.03, 900)
    assert ny(d) == ["11-27 15:00"] and ny(d, "t_out") == ["11-27 16:00"] and d["side"].tolist() == [-1]


def test_price_at_entry_bar_is_not_used():
    assert m.signals("BTCUSDT", bars(after("2024-11-27 15:00", 105.0)), DAYS, 0.03, 900).query("t_in < 1732750000000").empty
    d = m.signals("BTCUSDT", bars(after("2024-11-27 14:55", 105.0)), DAYS, 0.03, 900)
    assert ny(d) == ["11-27 15:00"]


def test_early_close_day_skipped_but_used_as_base():
    # 11-29 13:30 才漲：當天不做；週一從 13:00 收盤算起，要有訊號
    d = m.signals("BTCUSDT", bars(after("2024-11-29 13:30", 105.0)), DAYS, 0.03, 900)
    assert ny(d) == ["12-02 15:00"]
    # 11-29 12:00 就漲：已含在 13:00 收盤裡，週一沒訊號
    assert m.signals("BTCUSDT", bars(after("2024-11-29 12:00", 105.0)), DAYS, 0.03, 900).empty


def test_samples_split_at_etf_launch():
    t = lambda s: pd.Timestamp(s, tz="UTC").value // 10**6
    d = pd.DataFrame({"symbol": ["BTCUSDT", "BTCUSDT", "ETHUSDT"], "t_in": [t("2023-06-27 19:00"), t("2023-06-28 19:00"), t("2023-06-28 19:00")]})
    assert m.in_sample(d, "main").index.size == 1 and m.in_sample(d, "pre").index.size == 2


def test_controls_keep_clock_time_and_trading_days():
    d = m.signals("BTCUSDT", bars(after("2024-11-27 12:00", 95.0)), DAYS, 0.03, 900)
    c = m.random_controls(pd.concat([d] * 40, ignore_index=True), DAYS, 1)
    got = set(ny(c["day"]))
    assert got <= {"11-26 15:00", "12-02 15:00", "12-03 15:00"} and got
    assert set(c["side"]["side"]) == {-1, 1}
