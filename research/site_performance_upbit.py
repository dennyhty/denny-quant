"""網站「績效」頁的 Upbit 開盤做空回測（web/perf/upbit_backtest.json），並把摘要加進 web/perf/summary.json。

python -m research.site_performance_upbit

規則 = 實盤（denny_quant/signals/upbit_listing.py）= 事先登記的 K1（research/events_xsec.py 的 upbit）：幣在 Upbit 開韓元市場（第一根 1 分 K）
後 60 分鐘做空幣安永續，止損 +30%、沒有止盈、最多抱 7 天。只用當時幣安合約已上架滿 14 天、非穩定幣、前 30 天沒有現貨下架公告的事件。
R 已扣手續費、滑價（進場 0.25%、出場 0.25%、止損 1%）和實際資金費率；每筆 0.3% 風險；損益記在出場那天。
價格資料到快取的終點（2026-10-31）為止，之後的事件還沒納入；重跑會用到網路（Upbit K 線、幣安 1 分 K）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from research import events_xsec as ev
from research import site_performance as sp

OUT = Path("web/perf/upbit_backtest.json")


def trades() -> pd.DataFrame:
    ev.TMP.mkdir(exist_ok=True)
    ev.meta()
    events = ev.upbit_events()
    tr = ev.run_events(events, ev.Spec("K1", -1, 0.30, 7 * 24, 60, 0.0025, ""), 14 * ev.DAY)
    tr = tr[(tr["src"] == "real") & ~tr["nofund"]].copy()
    tr["time"] = pd.to_datetime(tr["entry"], unit="ms", utc=True)
    tr["exit_t"] = pd.to_datetime(tr["exit"], unit="ms", utc=True)
    return tr.assign(side=-1, coin=tr["base"], symbol=tr["sym"], interval="4H").sort_values(["exit_t", "time"]).reset_index(drop=True)


def build(tr: pd.DataFrame) -> dict:
    days = pd.date_range(tr["time"].min().floor("D"), tr["exit_t"].max().floor("D"), freq="D")
    btc = sp.btc_daily(days)
    norm = (btc / btc.dropna().iloc[0] - 1) * 100 if btc.notna().any() else btc
    d = sp.daily_returns(tr, days)
    comp = (1 + d).cumprod()
    metrics = sp.metrics(tr, days) | {"events": int(tr["release"].nunique())}
    book = {"metrics": metrics, "yearly": sp.yearly(tr, btc), "monthly": sp.monthly(tr), "recent": sp.recent(tr, days),
            "rolling_avg_r": sp.rolling(tr, n=20, every=1), "histogram": sp.histogram(tr["r"].to_numpy()),
            "curve": {"simple_pct": (d.cumsum() * 100).round(2).tolist(), "compound_pct": ((comp - 1) * 100).round(2).tolist(),
                      "dd_pct": ((comp / comp.cummax() - 1) * 100).round(2).tolist()}}
    return {"source": "upbit_krw_listings", "risk": sp.RISK, "net_costs": True, "generated": str(pd.Timestamp.now(tz="UTC").date()),
            "dates": [str(x.date()) for x in days], "books": {"upbit_listing": book},
            "btc_pct": [None if pd.isna(v) else round(float(v), 1) for v in norm]}


def main() -> None:
    tr = trades()
    out = build(tr)
    OUT.write_text(json.dumps(sp.clean(out), ensure_ascii=False, separators=(",", ":")))
    metrics = out["books"]["upbit_listing"]["metrics"]
    keys = ("trades", "win_rate", "avg_r", "profit_factor", "max_dd_pct", "cagr_pct", "simple_per_year_pct", "start", "end")
    path = OUT.with_name("summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["upbit_listing"] = sp.clean({k: metrics.get(k) for k in keys})
    path.write_text(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(sp.clean(metrics), ensure_ascii=False))
    tr.to_csv("/tmp/upbit_k1_trades.csv", index=False)


if __name__ == "__main__":
    main()
