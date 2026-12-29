"""維加斯多單為什麼賺得少：拆解（2026-12-29，只做描述性分析，不新增試驗，不改實盤）。

帳本和 research.vegas_live_rules 一樣（實盤規則、扣成本）。先照該檔開頭的三行指令產生 output/ 的中間檔，再跑：
python -m research.vegas_long_diag
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.site_performance import btc_daily
from research.vegas_live_rules import live_book, load


def tstat(r: pd.Series, day: pd.Series) -> float:
    d = r.groupby(day).sum()
    n = len(d)
    return float(r.sum() / (d.std(ddof=1) * np.sqrt(n))) if n > 2 and d.std() > 0 else float("nan")


def tab(b: pd.DataFrame, key, name: str) -> None:
    g = b.groupby(key, observed=True)
    out = pd.DataFrame({"筆數": g.size(), "未扣R": g["r_orig"].mean().round(3), "滑價R": g["slip_r"].mean().round(3),
                        "費率R": g["funding_r"].mean().round(3), "淨R": g["r_net"].mean().round(3),
                        "勝率%": (g["r_net"].apply(lambda x: (x > 0).mean()) * 100).round(1),
                        "總淨R": g["r_net"].sum().round(0)})
    out["t"] = [round(tstat(x["r_net"], x["time"].dt.floor("D")), 2) for _, x in g]
    print(f"\n### {name}\n{out.to_string()}")


def main() -> None:
    b = live_book(load(), "r_net")
    b["year"] = b["time"].dt.year
    b["hold_d"] = (b["exit_t"] - b["time"]).dt.total_seconds() / 86400
    days = pd.date_range(b["time"].min().floor("D") - pd.Timedelta(days=400), b["exit_t"].max().floor("D"), freq="D", tz="UTC")
    btc = btc_daily(days)
    prev = btc.shift(1)  # 進場日前一天收盤，不偷看
    d0 = b["time"].dt.floor("D")
    b["btc_gt_ema200"] = (prev > prev.ewm(span=200).mean()).reindex(d0).to_numpy()
    b["btc_ret30"] = (prev / prev.shift(30) - 1).reindex(d0).to_numpy()
    b["btc_ret7"] = (prev / prev.shift(7) - 1).reindex(d0).to_numpy()
    b["btc_dd90"] = (prev / prev.rolling(90).max() - 1).reindex(d0).to_numpy()
    b["sideN"] = np.where(b["side"] > 0, "多", "空")
    n_same = b.groupby([d0, "side"])["r"].transform("size")
    b["same_day_n"] = n_same
    L, S = b[b["side"] > 0].copy(), b[b["side"] < 0].copy()
    print(f"帳本 {len(b):,} 筆；多 {len(L):,}，空 {len(S):,}；{b.time.min():%Y-%m}～{b.time.max():%Y-%m}")
    tab(b, "sideN", "多空總表")
    tab(b, ["sideN", "interval"], "週期")
    tab(b, ["sideN", "year"], "逐年")
    tab(b, ["sideN", "kind"], "出場類型 kind")
    tab(b, ["sideN", "hit"], "打到幾個止盈 hit")
    for nm, d in (("多", L), ("空", S)):
        print(f"\n## {nm}單持倉天數：中位 {d.hold_d.median():.2f} 平均 {d.hold_d.mean():.2f}；止損距離 risk_pct 中位 {d.risk_pct.median():.4f}")
        print(f"每天費率成本（R/天）：{d.funding_r.sum() / d.hold_d.sum():+.4f}")
    q = lambda s, k: pd.qcut(s, k, duplicates="drop")
    tab(L, q(L["hold_d"], 5), "多單：持倉天數五分位")
    for c in [x for x in ("fund_last", "fund_24h", "fund_72h", "B", "rs_7", "rs_14", "rs_30") if x in L.columns]:
        tab(L, q(L[c], 5), f"多單：{c} 五分位")
    if "fund_last" in L:
        tab(L, pd.cut(L["fund_last"], [-1, 0, 0.00005, 0.0001, 0.0002, 0.0005, 1]), "多單：fund_last 固定切點（每 8h）")
        tab(S, pd.cut(S["fund_last"], [-1, 0, 0.00005, 0.0001, 0.0002, 0.0005, 1]), "空單（過濾後）：fund_last 固定切點")
    tab(L, "btc_gt_ema200", "多單：BTC 在日線 EMA200 之上")
    tab(S, "btc_gt_ema200", "空單：BTC 在日線 EMA200 之上")
    tab(L, pd.cut(L["btc_ret30"], [-1, -0.15, -0.05, 0.05, 0.15, 0.3, 9]), "多單：BTC 前 30 天漲跌")
    tab(L, pd.cut(L["btc_ret7"], [-1, -0.07, -0.02, 0.02, 0.07, 9]), "多單：BTC 前 7 天漲跌")
    tab(L, pd.cut(L["btc_dd90"], [-1, -0.3, -0.2, -0.1, -0.03, 0.001]), "多單：BTC 距 90 日高點")
    tab(L, pd.cut(L["mcap_rank"], [0, 2, 10, 30, 60, 100]), "多單：市值排名")
    tab(S, pd.cut(S["mcap_rank"], [0, 2, 10, 30, 60, 100]), "空單：市值排名")
    tab(L, pd.cut(L["adv_usdt"] / 1e6, [30, 60, 150, 500, 2000, 1e6]), "多單：30 日均成交額（M）")
    tab(L, pd.cut(L["risk_pct"], [0, 0.02, 0.03, 0.045, 0.07, 1]), "多單：止損距離")
    tab(L, pd.cut(L["same_day_n"], [0, 1, 3, 6, 12, 999]), "多單：同日同向訊號數（事後，僅描述）")
    L["recent"] = np.where(L["time"] >= pd.Timestamp("2024-01-01", tz="UTC"), "2024+", "2020-23")
    for c in ("btc_gt_ema200",):
        tab(L, ["recent", c], f"多單：{c} × 前後半")
    if "fund_last" in L:
        tab(L, ["recent", pd.cut(L["fund_last"], [-1, 0.00005, 0.0001, 0.0002, 1])], "多單：fund_last × 前後半")
        tab(L, ["interval", pd.cut(L["fund_last"], [-1, 0.00005, 0.0001, 0.0002, 1])], "多單：fund_last × 週期")
    tab(L, ["recent", pd.cut(L["mcap_rank"], [0, 10, 30, 100])], "多單：市值排名 × 前後半")
    tab(L, ["recent", pd.cut(L["btc_ret30"], [-1, -0.05, 0.05, 0.15, 9])], "多單：BTC 前 30 天 × 前後半")
    # 多單的毛利分解：若完全沒有費率
    print(f"\n多單：未扣 {L.r_orig.mean():+.3f}，滑價 {L.slip_r.mean():+.3f}，費率 {L.funding_r.mean():+.3f}，淨 {L.r_net.mean():+.3f}")
    print(f"空單：未扣 {S.r_orig.mean():+.3f}，滑價 {S.slip_r.mean():+.3f}，費率 {S.funding_r.mean():+.3f}，淨 {S.r_net.mean():+.3f}")
    big = L[L["hit"] >= 3]
    print(f"多單打到 TP3 的 {len(big)} 筆：費率合計 {big.funding_r.sum():+.0f}R（全部多單費率 {L.funding_r.sum():+.0f}R），平均持倉 {big.hold_d.mean():.1f} 天")


if __name__ == "__main__":
    main()
