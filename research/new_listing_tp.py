"""新上架做空的止盈比較（2026-12-23）。規格：reports/signals/prereg_new_listing_tp_20261223.md。

python -m research.new_listing_tp   → reports/signals/new_listing_tp_20261223.csv、output/new_listing_tp_trades.csv
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir
from denny_quant.pit_universe import TRADFI
from research.new_listing import COST, SPLIT, STOP, is_stocklike, tweek

BAR, WAIT, HOLD = 14_400_000, 6, 42
CFG = {"無止盈（抱 7 天）": (None, 1.0), "跌 15%": (0.15, 1.0), "跌 20%": (0.20, 1.0), "跌 30%": (0.30, 1.0), "跌 45%": (0.45, 1.0),
       "跌 60%": (0.60, 1.0), "跌 30% 平一半＋保本": (0.30, 0.5)}


def trade(d: pd.DataFrame, f: pd.DataFrame, tp: float | None, part: float) -> dict:
    """第 WAIT 根收盤做空。part = 止盈平掉的比例；小於 1 時剩下的止損移到進場價（下一根起算）。"""
    e = d["close"].iat[WAIT - 1]
    w = d.iloc[WAIT:WAIT + HOLD]
    stop, left, r, kind = e * (1 + STOP), 1.0, 0.0, "time"
    t0 = d["time"].iat[WAIT - 1] + BAR

    def fund(t1):
        return f.loc[(f["time"] > t0) & (f["time"] <= t1), "rate"].sum()

    for t, o, h, lo, c in w[["time", "open", "high", "low", "close"]].itertuples(index=False):
        if h >= stop:
            r += left * (1 - max(stop, o) / e + fund(t + BAR))
            left, kind = 0.0, "stop" if left == 1.0 else "tp+be"
            break
        if tp is not None and left == 1.0 and lo <= e * (1 - tp):
            r += part * (tp + fund(t + BAR))
            left, stop, kind = 1.0 - part, e, "tp"
            if left == 0:
                break
    if left > 0:
        r += left * (1 - c / e + fund(t + BAR))
    return {"time": pd.Timestamp(t0, unit="ms", tz="UTC"), "exit_t": pd.Timestamp(t + BAR, unit="ms", tz="UTC"),
            "r": (r - COST) / STOP, "kind": kind}


def one(p) -> list:
    s = p.name[:-10]
    fp = data_dir("binance_funding") / f"{s}.csv.gz"
    if s.removesuffix("USDT") in TRADFI or not s.endswith("USDT") or not fp.exists():
        return []
    d = pd.read_csv(p).sort_values("time", ignore_index=True)
    if (d["time"].iat[0] < pd.Timestamp("2020-03-01", tz="UTC").timestamp() * 1000 or is_stocklike(d)
            or len(d) <= WAIT - 1 + HOLD):
        return []
    f = pd.read_csv(fp)
    return [{"sym": s, "cfg": k, **trade(d, f, *v)} for k, v in CFG.items()]


def main() -> None:
    with ThreadPoolExecutor(4) as ex:
        tr = pd.DataFrame([r for o in ex.map(one, sorted(data_dir("binance_sym").glob("*_4h.csv.gz"))) for r in o])
    tr.to_csv("output/new_listing_tp_trades.csv", index=False)
    base = tr[tr["cfg"] == next(iter(CFG))].set_index("sym")
    rows = []
    for k in CFG:
        x = tr[tr["cfg"] == k].set_index("sym")
        df = pd.DataFrame({"time": x["time"], "r": x["r"] - base["r"]})
        eq = x.sort_values("exit_t")["r"].cumsum()
        a = x["time"] < SPLIT
        rows.append({"cfg": k, "n": len(x), "win": (x["r"] > 0).mean(), "mean_r": x["r"].mean(), "t": tweek(x), "sum_r": x["r"].sum(),
                     "dd_r": (eq - eq.cummax()).min(), "std": x["r"].std(), "pre2024": x.loc[a, "r"].mean(), "post2024": x.loc[~a, "r"].mean(),
                     "tp_hit": x["kind"].str.startswith("tp").mean(), "stopped": (x["kind"] == "stop").mean(),
                     "diff": df["r"].mean(), "t_diff": tweek(df) if k != next(iter(CFG)) else np.nan,
                     "diff_pre": df.loc[a, "r"].mean(), "diff_post": df.loc[~a, "r"].mean(),
                     **{str(y): v for y, v in x.groupby(x["time"].dt.year)["r"].mean().items()}})
    out = pd.DataFrame(rows)
    out.to_csv("reports/signals/new_listing_tp_20261223.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
