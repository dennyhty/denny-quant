"""live_book 要擋掉：成交額 < 30M、空單單幣費率 < 0、空單全市場負費率 >= 40%；多單不受費率濾網影響。"""
import pandas as pd

from research.vegas_live_rules import live_book


def _tr():
    t0 = pd.Timestamp("2025-01-01", tz="UTC")
    rows = [  # symbol, side, adv, fund_last, B
        ("AUSDT", 1, 5e7, -0.001, 0.9),   # 多單：費率濾網不管 -> 留
        ("BUSDT", -1, 5e7, 0.0001, 0.1),  # 全過 -> 留
        ("CUSDT", -1, 1e7, 0.0001, 0.1),  # 成交額不足 -> 擋
        ("DUSDT", -1, 5e7, -0.0001, 0.1), # 單幣費率為負 -> 擋
        ("EUSDT", -1, 5e7, 0.0001, 0.4),  # 全市場 40% -> 擋
    ]
    return pd.DataFrame({"symbol": [r[0] for r in rows], "coin": [r[0][:1] for r in rows], "interval": "4H",
                         "side": [r[1] for r in rows], "adv_usdt": [r[2] for r in rows], "fund_last": [r[3] for r in rows],
                         "B": [r[4] for r in rows], "i": range(5), "j": [10] * 5, "kind": 0, "r": 1.0, "r_net": 0.5,
                         "time": t0, "exit_t": t0 + pd.Timedelta(hours=8)})


def test_live_filters():
    b = live_book(_tr(), "r_net")
    assert sorted(b["symbol"]) == ["AUSDT", "BUSDT"]
    assert (b["r"] == 0.5).all()  # 用扣成本後的 R
