"""三個實盤過濾條件（成交額門檻、單幣資金費率、全市場資金費率）各自的回測績效。2026-12-04，只做分析。

交易明細：時點幣池前 100 的維加斯 2H+4H 訊號，這次「不先套」成交額門檻（才看得到被門檻擋掉的單），
其他和 research.vegas_divergence 一樣（同出場、扣滑價＋資金費率）。

python -c "import research.vegas_divergence as v; v.ADV_FLOOR = 0; v.run().to_csv('output/vd_trades.csv.gz', index=False)"
python -m research.funding_rs_filter run
python -c "from research.funding_breadth import breadth; breadth().to_csv('output/fb_breadth.csv.gz', index=False)"
python -m research.filter_compare
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from research.funding_breadth import attach_b
from research.pit_backtest import book
from research.vegas_divergence_report import daily, perf
from research.vegas_extras import OUT

ADV = 30e6
B_MAX = 0.40  # 2026-12-04 PR #96 起（之前 0.30）
RECENT = pd.Timestamp("2024-01-01", tz="UTC")


def flags(tr: pd.DataFrame, b_max: float = B_MAX) -> dict[str, np.ndarray]:
    sh = (tr["side"] < 0).to_numpy()
    return {"adv": (tr["adv_usdt"] < ADV).to_numpy(),
            "fund": sh & (tr["fund_last"] < 0).fillna(False).to_numpy(),
            "breadth": sh & (tr["B"] >= b_max).fillna(False).to_numpy()}


def seg(r: pd.Series) -> str:
    if not len(r):
        return "0 筆"
    return f"{len(r):,} 筆 {r.mean():+.3f}R 勝率 {(r > 0).mean():.0%}"


def main() -> None:
    tr = pd.read_csv(OUT / "frs_trades.csv.gz", parse_dates=["time", "exit_t"])
    br = pd.read_csv(OUT / "fb_breadth.csv.gz", parse_dates=["t"])
    tr["B"] = attach_b(tr, br)
    f = flags(tr)
    names = {"adv": "成交額 < 30M", "fund": "單幣費率 < 0（空單）", "breadth": f"全市場負費率 ≥ {B_MAX:.0%}（空單）"}
    print(f"訊號 {len(tr):,} 筆 {tr.time.min():%Y-%m}～{tr.time.max():%Y-%m}")
    print("\n## 訊號層：其他兩個條件都照用時，這個條件「多擋掉的」vs 三個都過的（每筆 r_net）")
    allpass = ~(f["adv"] | f["fund"] | f["breadth"])
    print(f"三個都過：{seg(tr.r_net[allpass])}；2024 起 {seg(tr.r_net[allpass & (tr.time >= RECENT)])}")
    for k, nm in names.items():
        others = np.logical_or.reduce([f[o] for o in f if o != k])
        only = f[k] & ~others
        print(f"{nm}：只被它擋 {seg(tr.r_net[only])}；2024 起 {seg(tr.r_net[only & (tr.time >= RECENT)])}；"
              f"它單獨擋的全部 {seg(tr.r_net[f[k]])}")
    sh = tr.side < 0
    print(f"（參考）空單三個都過 {seg(tr.r_net[allpass & sh])}；多單 {seg(tr.r_net[allpass & ~sh])}")

    print("\n## 帳本層（同合約同時一張，2H+4H，風險 0.3%/筆以 RISK 計）")
    combos = {"三個都用（現行）": ("adv", "fund", "breadth"), "拿掉成交額": ("fund", "breadth"),
              "拿掉單幣費率": ("adv", "breadth"), "拿掉全市場費率": ("adv", "fund"), "全都不用": ()}
    days = pd.date_range(tr["time"].min().floor("D"), tr["exit_t"].max().floor("D"), freq="D", tz="UTC")
    rows = []
    for nm, use in combos.items():
        skip = np.zeros(len(tr), bool)
        for k in use:
            skip |= f[k]
        b = book(tr.assign(_m=~skip), "_m")
        p = perf(daily(b, days))
        rec = b[b.time >= RECENT]
        rows.append({"組合": nm, "筆數": len(b), "每筆R": round(b.r_net.mean(), 3), "2024起每筆R": round(rec.r_net.mean(), 3),
                     "年化%": round(p["yr_pct"], 1), "夏普": round(p["sharpe"], 2), "回撤%": round(p["dd_pct"], 1)})
    print(pd.DataFrame(rows).to_string(index=False))
    # 舊門檻 30% 對照
    f30 = flags(tr, 0.30)
    b = book(tr.assign(_m=~(f30["adv"] | f30["fund"] | f30["breadth"])), "_m")
    p = perf(daily(b, days))
    print(f"（參考）全市場門檻 30%：{len(b)} 筆 {b.r_net.mean():+.3f}R 年化 {p['yr_pct']:.1f}% 夏普 {p['sharpe']:.2f} 回撤 {p['dd_pct']:.1f}%")


if __name__ == "__main__":
    main()
