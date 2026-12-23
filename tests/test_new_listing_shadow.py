import pytest

import new_listing_shadow as n

T0 = n.START  # 上架時間


def bars(closes, highs=None, opens=None):
    highs, opens = highs or {}, opens or {}
    return [[T0 + i * n.BAR, str(opens.get(i, c)), str(highs.get(i, c)), str(c), str(c), "1"] for i, c in enumerate(closes)]


NOW = T0 + 100 * n.BAR


def test_waits_one_day_and_ignores_unfinished_bar():
    assert n.track("A", bars([100] * 6), T0 + 6 * n.BAR - 1) is None
    e = n.track("A", bars([100] * 6), T0 + 6 * n.BAR)
    assert e["status"] == "OPEN" and e["entry_time"] == T0 + 6 * n.BAR and e["entry"] == 100


def test_time_exit_after_seven_days():
    e = n.result(n.track("A", bars([100] * 47 + [80] + [50] * 5), NOW), [])
    assert e["status"] == "CLOSED" and e["reason"] == "time" and e["exit"] == 80
    assert e["exit_time"] - e["entry_time"] == 7 * 86_400_000
    assert e["r"] == pytest.approx((0.20 - n.COST) / 0.30)


def test_stop_and_gap():
    assert n.track("A", bars([100] * 50, highs={10: 131}), NOW)["exit"] == 130
    assert n.track("A", bars([100] * 50, highs={10: 150}, opens={10: 145}), NOW)["exit"] == 145


def test_take_profit_and_stop_first_in_same_bar():
    e = n.track("A", bars([100] * 10 + [65] * 40), NOW)
    assert (e["exit"], e["reason"]) == (70, "tp")
    assert n.track("A", bars([100] * 10 + [65] * 40, highs={10: 131}), NOW)["reason"] == "stop"


def test_entry_before_start_not_recorded():
    old = [[r[0] - 30 * n.BAR, *r[1:]] for r in bars([100] * 50)]
    assert n.track("A", old, NOW) is None


def test_funding_only_inside_holding_and_missing():
    e = n.track("A", bars([100] * 60), NOW)
    f = [{"fundingTime": e["entry_time"], "fundingRate": "1"}, {"fundingTime": e["entry_time"] + 1, "fundingRate": "-0.03"}]
    assert n.result(e, f)["r"] == pytest.approx((-0.03 - n.COST) / 0.30)
    assert n.result(e, None)["funding"] is None


class Api:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def _get(self, path, params=None):
        self.calls.append(path)
        if path.endswith("exchangeInfo"):
            base = {"contractType": "PERPETUAL", "quoteAsset": "USDT", "status": "TRADING", "onboardDate": T0}
            return {"symbols": [base | {"symbol": "AUSDT", "underlyingType": "COIN"}, base | {"symbol": "TSLAUSDT", "underlyingType": "EQUITY"},
                                base | {"symbol": "OLDUSDT", "underlyingType": "COIN", "onboardDate": 1}]}
        if self.fail:
            raise RuntimeError
        return [] if path.endswith("fundingRate") else bars([100] * 60)


def test_update_filters_continues_and_keeps_previous():
    now = T0 + 20 * n.BAR
    a = n.update([], Api(), now)
    assert [t["symbol"] for t in a] == ["AUSDT"] and a[0]["status"] == "OPEN"
    assert n.update(a, Api(fail=True), now) == a
    b = n.update(a, Api(), T0 + 50 * n.BAR)
    assert len(b) == 1 and b[0]["status"] == "CLOSED"
    api = Api()
    assert n.update(b, api, T0 + 51 * n.BAR) == b and len(api.calls) == 1
    assert n.summarize(b)["closed"] == 1
