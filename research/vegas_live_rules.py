"""用實盤規則重算維加斯 2H+4H 回測，和網站現在的數字、降級基準 +0.094R 並排（2026-12-29，只重新量測，不新增試驗）。

網站現在的回測（web/perf/vegas_backtest.json）：固定今天的前 100 名、從 2017 年起、沒有成交額門檻、沒扣滑價和資金費率。
這裡改成實盤的樣子：每月 CMC 前 100 的時點幣池、近 30 天日均成交額 >= 30M、空單單幣最近已結算費率 < 0 不做、
空單全市場負費率比例 >= 40% 不做，扣手續費 0.05%/邊、滑價、資金費率，每筆 0.3% 風險，2H+4H 同幣同向兩張都做。
費率一律用「已結算」的（和 /fapi/v1/fundingRate 一致，不是 premiumIndex 的即時預估）。

python -c "import research.vegas_divergence as v; v.ADV_FLOOR = 0; v.run().to_csv('output/vd_trades.csv.gz', index=False)"
python -m research.funding_rs_filter run
python -c "from research.funding_breadth import breadth; breadth().to_csv('output/fb_breadth.csv.gz', index=False)"
python -m research.vegas_live_rules [--write-site]   → output/vegas_live_rules.json、reports/signals/report_vegas_live_rules_20261229.md 用的數字
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.filter_compare import flags
from research.funding_breadth import attach_b
from research.pit_backtest import book
from research.site_performance import btc_daily, clean, metrics, recent, write_site, yearly
from research.vegas_extras import OUT

SITE = Path("web/perf/vegas_backtest.json")


def live_book(tr: pd.DataFrame, rcol: str) -> pd.DataFrame:
    f = flags(tr)
    keep = ~(f["adv"] | f["fund"] | f["breadth"])
    b = book(tr.assign(_m=keep), "_m")
    b = b.assign(r_orig=b["r"])
    b["r"] = b[rcol]  # site_performance 的函式讀 r
    return b.sort_values(["exit_t", "time"]).reset_index(drop=True)


def site_books(tr: pd.DataFrame) -> dict[str, pd.DataFrame]:
    b = live_book(tr, "r_net")
    return {"4H+2H": b, "4H": b[b["interval"] == "4H"].reset_index(drop=True), "2H": b[b["interval"] == "2H"].reset_index(drop=True)}


def load() -> pd.DataFrame:
    tr = pd.read_csv(OUT / "frs_trades.csv.gz", parse_dates=["time", "exit_t"])
    br = pd.read_csv(OUT / "fb_breadth.csv.gz", parse_dates=["t"])
    tr["B"] = attach_b(tr, br)
    return tr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-site", action="store_true", help="同時產生網站用的 web/perf/vegas_backtest.json 和 summary.json 的維加斯三項")
    ap.add_argument("--site-out", type=Path, default=Path("web/perf/vegas_backtest.json"))
    a = ap.parse_args()
    tr = load()
    if a.write_site:
        write_site(site_books(tr), a.site_out, {"source": "live_rules", "skip_neg_funding_short": True,
                                                "market_neg_funding_max": 0.40, "min_adv": 30e6, "costs": True})
    res = {"signals": len(tr)}
    for name, col in (("net", "r_net"), ("gross", "r")):
        b = live_book(tr, col)
        days = pd.date_range(b["time"].min().floor("D"), b["exit_t"].max().floor("D"), freq="D")
        m = metrics(b, days)
        res[name] = {"metrics": m, "recent": recent(b, days), "yearly": yearly(b, btc_daily(days)),
                     "by_interval": {iv: {k: metrics(g, days).get(k) for k in ("trades", "win_rate", "avg_r")} for iv, g in b.groupby("interval")}}
    site = json.loads(SITE.read_text())["books"]["4H+2H"]
    res["site"] = {"metrics": site["metrics"], "recent": site["recent"], "yearly": site["yearly"]}
    Path("output").mkdir(exist_ok=True)
    Path("output/vegas_live_rules.json").write_text(json.dumps(clean(res), ensure_ascii=False, indent=1))
    keys = ("trades", "coins", "start", "end", "win_rate", "avg_r", "t_cluster", "simple_per_year_pct", "cagr_pct", "max_dd_pct", "sharpe", "profit_factor")
    for k in ("site", "gross", "net"):
        m = res[k]["metrics"]
        print(k, {x: (round(m[x], 3) if isinstance(m[x], float) else m[x]) for x in keys}, "long", round(m["long"]["avg_r"], 3), m["long"]["trades"], "short", round(m["short"]["avg_r"], 3), m["short"]["trades"])
    for k in ("site", "net"):
        print(k, "recent", [(r["name"], r["trades"], round(r["avg_r"], 3)) for r in res[k]["recent"]])
        print(k, "yearly", [(r["year"], r["trades"], round(r["avg_r"], 3)) for r in res[k]["yearly"]])
    print("by_interval net", res["net"]["by_interval"])


if __name__ == "__main__":
    main()
