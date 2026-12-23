"""網站「績效」頁的新幣做空回測（web/perf/new_listing_backtest.json），並把摘要加進 web/perf/summary.json。

python -m research.new_listing_tp                    # 先產生 output/new_listing_tp_trades.csv
python -m research.site_performance_new_listing

規則 = 實盤（denny_quant/signals/new_listing.py）：上架滿 1 天做空、止損 +30%、止盈 −30%、最多抱 7 天。R 已扣手續費、滑價、資金費率；
每筆 0.25% 風險（和其他策略的回測頁一樣，方便比較）；損益記在出場那天。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research import site_performance as sp

TRADES, CFG = Path("output/new_listing_tp_trades.csv"), "跌 30%"
OUT = Path("web/perf/new_listing_backtest.json")


def main() -> None:
    tr = pd.read_csv(TRADES, parse_dates=["time", "exit_t"])
    tr = tr[tr["cfg"] == CFG].assign(side=-1, coin=lambda x: x["sym"], symbol=lambda x: x["sym"], interval="4H")
    tr = tr.sort_values(["exit_t", "time"]).reset_index(drop=True)
    days = pd.date_range(tr["time"].min().floor("D"), tr["exit_t"].max().floor("D"), freq="D")
    btc = sp.btc_daily(days)
    norm = (btc / btc.dropna().iloc[0] - 1) * 100 if btc.notna().any() else btc
    d = sp.daily_returns(tr, days)
    comp = (1 + d).cumprod()
    book = {"metrics": sp.metrics(tr, days), "yearly": sp.yearly(tr, btc), "monthly": sp.monthly(tr), "recent": sp.recent(tr, days),
            "rolling_avg_r": sp.rolling(tr, n=100, every=3), "histogram": sp.histogram(tr["r"].to_numpy()),
            "curve": {"simple_pct": (d.cumsum() * 100).round(2).tolist(), "compound_pct": ((comp - 1) * 100).round(2).tolist(),
                      "dd_pct": ((comp / comp.cummax() - 1) * 100).round(2).tolist()}}
    out = {"source": "binance_um_new_listings", "risk": sp.RISK, "net_costs": True, "generated": str(pd.Timestamp.now(tz="UTC").date()),
           "dates": [str(x.date()) for x in days], "books": {"new_listing": book},
           "btc_pct": [None if pd.isna(v) else round(float(v), 1) for v in norm]}
    OUT.write_text(json.dumps(sp.clean(out), ensure_ascii=False, separators=(",", ":")))
    keys = ("trades", "win_rate", "avg_r", "profit_factor", "max_dd_pct", "cagr_pct", "simple_per_year_pct", "start", "end")
    path = OUT.with_name("summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["new_listing"] = sp.clean({k: book["metrics"].get(k) for k in keys})
    path.write_text(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(sp.clean({k: v for k, v in book["metrics"].items()}), ensure_ascii=False))


if __name__ == "__main__":
    main()
