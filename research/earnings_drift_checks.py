"""財報後順勢的覆核：倖存者偏差、持有成本、更嚴的分群。先跑 python -m research.earnings_drift。

1. 換名單：2015 年初的標普 100 成分股（憑公開名單整理，仍上市的才有資料），只看 2015 之後；
2. 換名單：從目前所有美國上市公司隨機抽 300 檔、排除幣安名單；
3. 幣安美股合約上架以來的實際資金費率，換成 60 個交易日的 R；
4. 依月、依股票分群的 t。

python -m research.earnings_drift_checks
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from denny_quant.costs import fetch_funding
from denny_quant.data_cache import data_dir
from research.binance_stock_perps import load_universe
from research.earnings_drift import HOLDS, SPLIT, Z_MIN, Book, filings, prices
from research.token_unlock import tweek

SP100_2015 = """AAPL ABBV ABT ACN ALL AMGN AMZN AXP BA BAC BIIB BK BMY BRK-B C CAT CL CMCSA COF COP COST CSCO CVS CVX DIS
DVN EBAY EMR EXC F FCX FDX GD GE GILD GM GOOGL GS HAL HD HON IBM INTC JNJ JPM KO LLY LMT LOW MA MCD MDLZ MDT MET MMM MO MRK MS
MSFT NKE NOV NSC ORCL OXY PEP PFE PG PM QCOM RTX SBUX SLB SO SPG T TGT TXN UNH UNP UPS USB V VZ WFC WMT XOM""".split()  # noqa: SIM905


def cl_t(x: pd.DataFrame, key) -> float:
    m = x["r"].mean()
    return float(m * len(x) / np.sqrt(((x["r"] - m).groupby(key).sum() ** 2).sum()))


def run(tks: list[str], cik: pd.Series, spy: pd.DataFrame, start: str) -> pd.DataFrame:
    def data(t):
        try:
            return filings(t, int(cik[t])), prices(t)
        except (ValueError, KeyError, TypeError):
            return pd.DatetimeIndex([]), pd.DataFrame()

    with ThreadPoolExecutor(4) as ex:
        got = dict(zip(tks, ex.map(data, tks)))
    rng, rows = np.random.default_rng(20261223), []
    for t, (fl, d) in got.items():
        if len(fl) < 4 or len(d) < 150:
            continue
        b = Book(d, spy)
        opens = (b.ix + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").tz_convert("UTC")
        re = np.unique(opens.searchsorted(fl))
        re = re[(re < len(b.ix)) & (re > 0)]
        lo = max(80, int(b.ix.searchsorted(pd.Timestamp(start))))
        for i in re[re >= lo]:
            # 股價低於 5 元的不做（隨機名單裡有很多水餃股）
            if not abs(b.z[i]) >= Z_MIN or b.c[i] < 5:
                continue
            s = float(np.sign(b.z[i]))
            pool = [int(x) for x in rng.integers(lo, len(b.ix), 8) if np.abs(re - x).min() > 5] if lo < len(b.ix) else []
            for h in HOLDS:
                if a := b.trade(int(i), s, h):
                    q = [c["r"] for x in pool if (c := b.trade(x, s, h))]
                    rows.append({"cfg": f"持有{h}日", "sym": t, **a, "ctl": np.mean(q) if q else np.nan})
    return pd.DataFrame(rows)


def table(tr: pd.DataFrame, name: str) -> list[dict]:
    out = []
    for c, g in tr.groupby("cfg", sort=False):
        b, q = g[g["time"] >= SPLIT], g.dropna(subset=["ctl"])
        out.append({"名單": name, "cfg": c, "n": len(g), "stocks": g["sym"].nunique(), "mean_r": g["r"].mean(), "t_week": tweek(g["r"], g["time"]),
                    "t_month": cl_t(g, g["time"].dt.strftime("%Y-%m")), "t_stock": cl_t(g, g["sym"]),
                    "long": g.loc[g["side"] > 0, "r"].mean(), "short": g.loc[g["side"] < 0, "r"].mean(), "post2024": b["r"].mean(),
                    "ctl_r": q["ctl"].mean(), "z_vs_ctl": tweek(q["r"] - q["ctl"], q["time"]), "risk_pct": g["risk_pct"].median()})
    return out


def main() -> None:
    cik = pd.read_csv(data_dir("sec_8k") / "_cik.csv").dropna().drop_duplicates("ticker").set_index("ticker")["cik"]
    spy, u = prices("SPY"), load_universe()
    pool = [t for t in cik.index if t.isalpha() and len(t) <= 4 and t not in set(u["ticker"]) | set(SP100_2015)]
    names = [t for t in SP100_2015 if t in cik.index], list(np.random.default_rng(1).choice(sorted(pool), 300, replace=False))
    if "--prefetch" in sys.argv:  # 分段先抓資料：--prefetch 起 迄
        a, b = map(int, sys.argv[-2:])
        run((names[0] + names[1])[a:b], cik, spy, "2015-01-01")
        return
    rows = table(pd.read_csv("output/earnings_trades.csv", parse_dates=["time"]), "幣安名單（主測）")
    rows += table(run(names[0], cik, spy, "2015-01-01"), "2015 標普100")
    rows += table(run(names[1], cik, spy, "2000-01-01"), "隨機 300 檔")
    res = pd.DataFrame(rows)
    res.to_csv("reports/signals/earnings_drift_checks_20261223.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(res.round(3).to_string(index=False))
    with ThreadPoolExecutor(6) as ex:
        f = list(ex.map(fetch_funding, u["symbol"]))
    d = pd.Series([q["rate"].sum() / max((q["time"].max() - q["time"].min()).total_seconds() / 86400, 1) for q in f if len(q) > 30])
    print("美股合約資金費率/日 中位", round(d.median() * 100, 4), "% 平均", round(d.mean() * 100, 4), "% 檔數", len(d))


if __name__ == "__main__":
    main()
