"""每筆風險 0.3/0.4/0.5/0.75% 比較：報酬、回撤、資金利用率、月收益達標（只做分析，不改實盤規則）。2026-12-23。

python -m research.pit_backtest && python -m research.engulf_1d_tp   # 先產生帳本
python -m research.risk_util      → output/risk_util_*.csv

帳本：維加斯 2H+4H（時點前 100、近 30 天日均成交額 >= 3,000 萬、空單負資金費率和全市場負費率 >=40% 不做、扣滑價與資金費率）
＋日線吞沒 W2（現行出場）。倉位面額 = 風險% × 進場時資金 ÷ 止損距離%；保證金 = 面額 ÷ 槓桿（5 倍，止損 > 10% 用 3 倍）。
資金用「已平倉資金」（損益記在出場時），所以資金利用率沒有算進浮動損益。TP 平掉的部位不減面額（偏保守）。
固定 500U 版：每筆都用 500U 算倉位、不滾入獲利，對應「每月賺 20U」的目標。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research import site_performance as sp
from research.pit_backtest import book

RISKS = (0.003, 0.004, 0.005, 0.0075)
MIN_ADV = 3e7


def vegas_book() -> pd.DataFrame:
    tr = pd.read_csv("output/pit_trades.csv.gz")
    for c in ("time", "exit_t"):
        tr[c] = pd.to_datetime(tr[c], utc=True)
    tr = tr[tr["in_pit"] & (tr["adv_usdt"] >= MIN_ADV)].reset_index(drop=True)
    tr = tr[~sp.neg_funding_short(tr)].reset_index(drop=True)
    tr = tr[~sp.market_block(tr, 0.40)].reset_index(drop=True)
    tr["in_pit"] = True
    b = book(tr, "in_pit")
    return b[["symbol", "side", "time", "exit_t", "r_net", "risk_pct"]].assign(strat="vegas")


def engulf_book() -> pd.DataFrame:
    led = pd.read_pickle("output/cv_ledgers/engulf_1d_tp.pkl")
    g = led[led["config"] == "W2"].copy()
    for c in ("time", "exit_t"):
        g[c] = pd.to_datetime(g[c], utc=True)
    return g[["symbol", "side", "time", "exit_t", "r_net", "risk_pct"]].assign(strat="engulf")


def lev_of(stop):
    return np.where(stop > 0.10, 3.0, 5.0)


def simulate(tr: pd.DataFrame, risk: float, base: float, compound: bool):
    """依時間跑：進場時按當時已平倉資金定倉位。回傳每筆的 pnl(U)、面額、保證金。"""
    tr = tr.sort_values("time").reset_index(drop=True)
    tr["exit_t"] = tr["exit_t"].where(tr["exit_t"] > tr["time"], tr["time"] + pd.Timedelta(1, "ns"))  # 同根 K 棒進出：先進場再出場
    n = len(tr)
    ev = [(t, 1, i) for i, t in enumerate(tr["time"])] + [(t, 0, i) for i, t in enumerate(tr["exit_t"])]
    ev.sort(key=lambda x: (x[0], x[1]))   # 同時刻先平倉再進場
    eq = base
    notional, margin, pnl = np.zeros(n), np.zeros(n), np.zeros(n)
    stop = tr["risk_pct"].to_numpy(float)
    rr = tr["r_net"].to_numpy(float)
    lev = lev_of(stop)
    rows = []
    cur_n = cur_m = 0.0
    prev_t = ev[0][0]
    open_ = 0
    for t, kind, i in ev:
        rows.append((t, eq, cur_n, cur_m, open_))
        if kind == 1:
            e = eq if compound else base
            notional[i] = risk * e / stop[i]
            margin[i] = notional[i] / lev[i]
            cur_n += notional[i]; cur_m += margin[i]; open_ += 1
        else:
            pnl[i] = risk * (eq if False else (notional[i] * stop[i] / risk)) * rr[i]  # 風險金額 × R
            if compound:
                eq += pnl[i]
            cur_n -= notional[i]; cur_m -= margin[i]; open_ -= 1
    tl = pd.DataFrame(rows, columns=["t", "eq", "notional", "margin", "open"])
    tl["dur"] = tl["t"].shift(-1).sub(tl["t"]).dt.total_seconds().fillna(0)
    return pnl, notional, margin, tl


def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, q * c[-1])]


def main():
    tr = pd.concat([vegas_book(), engulf_book()], ignore_index=True)
    tr = tr[tr["time"] >= "2020-01-01"]
    print(len(tr), "筆", tr.groupby("strat").size().to_dict())
    out, mon_rows, rec = [], [], []
    for compound in (True, False):
        for risk in RISKS:
            pnl, notional, margin, tl = simulate(tr.reset_index(drop=True), risk, 500.0, compound)
            t2 = tr.sort_values("time").reset_index(drop=True)
            t2["pnl"] = pnl
            d = t2.groupby(t2["exit_t"].dt.floor("D"))["pnl"].sum()
            days = pd.date_range(d.index.min(), d.index.max(), freq="D")
            d = d.reindex(days, fill_value=0.0)
            if compound:
                eq = 500 + d.cumsum()
            else:
                eq = 500 + d.cumsum()
            dd = (eq / eq.cummax() - 1).min() * 100
            yrs = len(days) / 365.25
            cagr = ((eq.iloc[-1] / 500) ** (1 / yrs) - 1) * 100 if compound else d.sum() / 500 / yrs * 100
            w = tl["dur"].to_numpy()
            nr = tl["notional"].to_numpy() / np.where(compound, tl["eq"].to_numpy(), 500.0)
            mr = tl["margin"].to_numpy() / np.where(compound, tl["eq"].to_numpy(), 500.0)
            ok = w > 0
            for per, m in (("全期", np.ones(len(tl), bool)), ("2026", (tl["t"] >= "2026-01-01").to_numpy())):
                k = ok & m
                out.append({"mode": "滾入獲利" if compound else "固定500U", "risk%": risk * 100, "period": per,
                            "年化%": cagr if per == "全期" else np.nan, "最大回撤%": dd if per == "全期" else np.nan,
                            "最差一天%": d.min() / 500 * 100 if per == "全期" else np.nan,
                            "面額/資金 中位": wq(nr[k], w[k], .5), "面額/資金 p95": wq(nr[k], w[k], .95), "面額/資金 最大": nr[k].max(),
                            "保證金/資金 中位": wq(mr[k], w[k], .5), "保證金/資金 p95": wq(mr[k], w[k], .95), "保證金/資金 最大": mr[k].max(),
                            "保證金>資金 時間%": (w[k][mr[k] > 1].sum() / w[k].sum() * 100),
                            "同時張數 中位": wq(tl["open"].to_numpy()[k].astype(float), w[k], .5),
                            "同時張數 p95": wq(tl["open"].to_numpy()[k].astype(float), w[k], .95), "同時張數 最大": tl["open"].to_numpy()[k].max()})
            if not compound:
                m = d.groupby(d.index.to_period("M")).sum()
                m = m[(m.index >= "2020-03")]
                run = best = 0
                for v in (m < 20):
                    run = run + 1 if v else 0; best = max(best, run)
                mon_rows.append({"risk%": risk * 100, "月數": len(m), "平均月賺U": m.mean(), "中位月賺U": m.median(),
                                 "月賺>=20U %": (m >= 20).mean() * 100, "虧損月 %": (m < 0).mean() * 100, "最長連續<20U月數": best,
                                 "最差月U": m.min(), "2026月賺>=20U %": (m[m.index >= "2026-01"] >= 20).mean() * 100,
                                 "2026平均月賺U": m[m.index >= "2026-01"].mean()})
    # 每張單的平均保證金（505U、0.3%）
    for lab, g in (("全期", tr), ("2026", tr[tr["time"] >= "2026-01-01"])):
        s = g["risk_pct"].to_numpy(float)
        nt = 0.003 * 505 / s
        mg = nt / lev_of(s)
        rec.append({"期間": lab, "止損距離中位%": np.median(s) * 100, "平均面額U(505U,0.3%)": nt.mean(), "平均保證金U": mg.mean(),
                    "保證金用滿可開張": 505 / mg.mean(), "中位數估": 505 / np.median(mg)})
    o = pd.DataFrame(out); mo = pd.DataFrame(mon_rows); rc = pd.DataFrame(rec)
    o.to_csv("output/risk_util_main.csv", index=False); mo.to_csv("output/risk_util_months.csv", index=False); rc.to_csv("output/risk_util_cap.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(o.round(2).to_string()); print(mo.round(2).to_string()); print(rc.round(2).to_string())


if __name__ == "__main__":
    main()
