"""用逐筆成交估 XAUUSDT 掛單進出的實際成本（2026-12-29）。規格：reports/signals/prereg_gold_shortterm_20261229.md。

做法：抽樣日每 5 分鐘各模擬一張買單和一張賣單。掛在當時的買一（賣單掛賣一），每 5 秒沒成交就改掛到新的買一；
60 秒還沒成交就市價吃單（付吃單費）。成交認定（保守）：要有主動賣單成交在「比我的價格更低」的價位才算我成交。
成本 = 成交價相對下單當時中間價差多少（bp，正的是不利），買賣平均後行情方向互相抵銷。

python -m research.gold_st_exec
"""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir

TAKER_BP, REPEG_MS, GIVE_UP_MS, LATENCY_MS = 4.0, 5_000, 60_000, 300


def one_day(path: str, strict: bool = True) -> pd.DataFrame:
    d = pd.read_csv(path)
    t, p, bm = d["t"].to_numpy(np.int64), d["p"].to_numpy(float), d["bm"].to_numpy(bool)
    bid = pd.Series(np.where(bm, p, np.nan)).ffill().to_numpy()   # 最近一筆主動賣的價 = 買一
    ask = pd.Series(np.where(~bm, p, np.nan)).ffill().to_numpy()  # 最近一筆主動買的價 = 賣一
    rows = []
    for t0 in range(int(t[0]) + 600_000, int(t[-1]) - 600_000, 300_000):
        i0 = max(np.searchsorted(t, t0, side="right") - 1, 0)    # 下單當時已知的最後一筆
        if not (bid[i0] == bid[i0] and ask[i0] == ask[i0]):
            continue
        mid = (bid[i0] + ask[i0]) / 2
        for s in (1, -1):  # 1 買、-1 賣
            fill, taker, tt = np.nan, False, t0
            while tt < t0 + GIVE_UP_MS:
                a = max(np.searchsorted(t, tt, side="right") - 1, 0)
                px = bid[a] if s > 0 else ask[a]
                lo, hi = np.searchsorted(t, tt + LATENCY_MS), np.searchsorted(t, tt + REPEG_MS)
                seg_p, seg_bm = p[lo:hi], bm[lo:hi]
                if s > 0:
                    hit = seg_bm & ((seg_p < px) if strict else (seg_p <= px))
                else:
                    hit = (~seg_bm) & ((seg_p > px) if strict else (seg_p >= px))
                if hit.any():
                    fill = px
                    break
                tt += REPEG_MS
            if fill != fill:
                a = np.searchsorted(t, t0 + GIVE_UP_MS)
                fill, taker = (ask[a] if s > 0 else bid[a]), True
            rows.append((t0, s, s * (fill / mid - 1) * 1e4 + (TAKER_BP if taker else 0.0), taker, (tt - t0) / 1000))
    return pd.DataFrame(rows, columns=["t", "side", "cost_bp", "taker", "wait_s"])


def main() -> None:
    out = []
    for f in sorted(glob.glob(str(data_dir("gold_st") / "ticks" / "*.csv.gz"))):
        day = pd.Timestamp(f[-15:-7])
        for strict in (True, False):
            r = one_day(f, strict)
            out.append({"day": day.date(), "週末": day.dayofweek >= 5, "保守": strict, "n": len(r), "成本bp": r["cost_bp"].mean(),
                        "se": r["cost_bp"].std() / np.sqrt(len(r)), "吃單比例": r["taker"].mean(), "等待秒": r["wait_s"].mean()})
    o = pd.DataFrame(out)
    o.to_csv("reports/signals/gold_st_exec_20261229.csv", index=False)
    print(o.round(3).to_string(index=False))
    print(o.groupby(["保守", "週末"])[["成本bp", "吃單比例", "等待秒"]].mean().round(3))


if __name__ == "__main__":
    main()
