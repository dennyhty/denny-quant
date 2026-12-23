import pytest

import delist_shadow as d

R0 = d.START + 30_000
FAR = 4_133_404_800_000
E = {"id": "X", "symbol": "AUSDT", "release": R0, "swap": False, "status": "PENDING"}


def bars(px, highs=None):
    return [[R0 + i * d.MIN, str(p), str((highs or {}).get(i, p)), str(p), str(p), "1"] for i, p in enumerate(px)]


def test_title_parsing():
    assert d.coins("Binance Will Delist GLMR, GNS, HEI, MOVR on 2026-12-22") == ["GLMR", "GNS", "HEI", "MOVR"]
    assert d.coins("Binance Futures Will Delist Multiple USDⓈ-M Perpetual Contracts") == []
    assert d.coins("Binance Margin Will Delist PNUT on 2026-12-16") == []


def test_time_exit_one_hour_before_delivery_and_costs():
    e = d.track(E, bars([100.0] * 180 + [70.0] * 100), R0 + 240 * d.MIN, R0 + 10**9)
    assert (e["status"], e["reason"], e["exit"]) == ("CLOSED", "time", 70.0) and e["exit_time"] == R0 + 180 * d.MIN
    e = d.result(e, [{"fundingRate": "-0.01", "fundingTime": R0 + 60 * d.MIN}])
    assert e["r"] == pytest.approx((0.30 - 0.01 - d.FEE - d.SLIP_IN - d.SLIP_OUT * 0.7) / 0.30)


def test_stop_gap_open_and_skip():
    assert d.track(E, bars([100.0] * 5 + [140.0]), FAR, R0 + 10**9)["exit"] == 140
    assert d.track(E, bars([100.0] * 5, {3: 131.0}), FAR, R0 + 10**9)["exit"] == 130
    assert d.track(E, bars([100.0] * 5), FAR, R0 + 10**9)["status"] == "OPEN"
    assert d.track(E, bars([100.0] * 5), R0 + 90 * d.MIN, R0 + 10**9)["status"] == "SKIPPED"


class Api:
    title = "Binance Will Delist AAA, BBB on 2027-01-10"

    def _get(self, path, params=None):
        if path.endswith("list/query"):
            old = {"title": self.title, "releaseDate": d.START - 1, "code": "o"}
            return {"data": {"catalogs": [{"articles": [{"title": self.title, "releaseDate": R0, "code": "c"}, old]}]}}
        if path.endswith("detail/query"):
            return {"data": {"body": "Binance will not support the AAA token swap"}}
        if path.endswith("exchangeInfo"):
            x = {"contractType": "PERPETUAL", "underlyingType": "COIN", "status": "TRADING", "deliveryDate": FAR}
            return {"symbols": [x | {"symbol": "1000AAAUSDT"}]}
        if path.endswith("klines"):
            return [[t, "100", "100", "100", "100", "1"] for t in range(params["startTime"], params["startTime"] + 50 * d.MIN, d.MIN)]
        return []


def test_update_only_new_perps_and_keeps_first_seen():
    now = R0 + 20 * d.MIN
    a = d.update([], Api(), now)
    assert [t["symbol"] for t in a] == ["1000AAAUSDT"] and a[0]["status"] == "OPEN" and not a[0]["swap"]
    assert a[0]["entry_time"] >= R0 + d.DELAY
    b = d.update(a, Api(), now + d.MIN)
    assert len(b) == 1 and b[0]["first_seen"] == now and d.summarize(b)["open"] == 1


def test_skips_coin_whose_perp_delisting_was_announced_first():
    class Prior(Api):
        def _get(self, path, params=None):
            if path.endswith("list/query"):
                r = super()._get(path, params)
                r["data"]["catalogs"][0]["articles"].append(
                    {"title": "Binance Futures Will Delist Multiple Contracts", "releaseDate": R0 - 6 * d.HOUR, "code": "f"})
                return r
            if params and params.get("articleCode") == "f":
                return {"data": {"body": "USDⓈ-M 1000AAAUSDT and CCCUSDT"}}
            return super()._get(path, params)
    assert d.update([], Prior(), R0 + 20 * d.MIN) == []
