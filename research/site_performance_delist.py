"""網站「績效」頁的下架做空回測（web/perf/delist_backtest.json），並把摘要加進 web/perf/summary.json。

python -m research.delist_short                 # 先產生 output/delist_short_trades.csv
python -m research.site_performance_delist

規則 = 實盤（denny_quant/signals/delist_short.py）：公告現貨下架 5 分鐘後做空永續、止損 +30%、沒有止盈、最多抱 7 天、
合約結算前 1 小時平倉。只用當時真的有永續合約、能做空的單（不含 2018~2023 現貨價格那組驗證樣本）。
R 已扣手續費、滑價（進場 0.5%、出場 0.25%、止損 1%）和實際資金費率；每筆 0.3% 風險；損益記在出場那天。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from research import site_performance as sp

TRADES = Path("output/delist_short_trades.csv")
OUT = Path("web/perf/delist_backtest.json")


def main() -> None:
    tr = pd.read_csv(TRADES)
    tr = tr[(tr["kind"] == "A") & ~tr["nofund"] & (tr["src"] == "real") & (tr["delay"] == 5) & (tr["hold"] == "7d")]
    tr = tr.assign(time=pd.to_datetime(tr["entry"], utc=True, format="ISO8601"), exit_t=pd.to_datetime(tr["exit"], utc=True, format="ISO8601"),
                   side=-1, coin=tr["sym"], symbol=tr["sym"], interval="4H")
    tr = tr.sort_values(["exit_t", "time"]).reset_index(drop=True)
    days = pd.date_range(tr["time"].min().floor("D"), tr["exit_t"].max().floor("D"), freq="D")
    btc = sp.btc_daily(days)
    norm = (btc / btc.dropna().iloc[0] - 1) * 100 if btc.notna().any() else btc
    d = sp.daily_returns(tr, days)
    comp = (1 + d).cumprod()
    metrics = sp.metrics(tr, days) | {"announcements": int(tr["release"].nunique())}
    book = {"metrics": metrics, "yearly": sp.yearly(tr, btc), "monthly": sp.monthly(tr), "recent": sp.recent(tr, days),
            "rolling_avg_r": sp.rolling(tr, n=20, every=1), "histogram": sp.histogram(tr["r"].to_numpy()),
            "curve": {"simple_pct": (d.cumsum() * 100).round(2).tolist(), "compound_pct": ((comp - 1) * 100).round(2).tolist(),
                      "dd_pct": ((comp / comp.cummax() - 1) * 100).round(2).tolist()}}
    out = {"source": "binance_um_delistings", "risk": sp.RISK, "net_costs": True, "generated": str(pd.Timestamp.now(tz="UTC").date()),
           "dates": [str(x.date()) for x in days], "books": {"delist_short": book},
           "btc_pct": [None if pd.isna(v) else round(float(v), 1) for v in norm]}
    OUT.write_text(json.dumps(sp.clean(out), ensure_ascii=False, separators=(",", ":")))
    keys = ("trades", "win_rate", "avg_r", "profit_factor", "max_dd_pct", "cagr_pct", "simple_per_year_pct", "start", "end")
    path = OUT.with_name("summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["delist_short"] = sp.clean({k: metrics.get(k) for k in keys})
    path.write_text(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(sp.clean(metrics), ensure_ascii=False))


if __name__ == "__main__":
    main()
