"""幣安公告下架後做空（2026-12-23，只做研究）。規格：reports/signals/prereg_delist_short_20261223.md。

python -m research.delist_data && python -m research.delist_short
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STOP, FEE = 0.30, 0.0010
MIN = 60_000
SLIP_IN = {1: 0.0050, 5: 0.0050, 60: 0.0025}
SLIP_OUT, SLIP_STOP = 0.0025, 0.0100
HOLDS = {"24h": 1440, "7d": 10080}


def short_1m(d: pd.DataFrame, f: pd.DataFrame, t_pub: int, delay: int, hold: int, close_by: int | None = None,
             slip_mult: float = 1.0) -> dict | None:
    """公告後 delay 分鐘的下一根開盤做空，持有 hold 分鐘；close_by（毫秒）前一定平倉。做不了回傳 None。"""
    t = d["time"].to_numpy()
    i = int(np.searchsorted(t, t_pub + delay * MIN))
    if i >= len(t) or t[i] > t_pub + (delay + 5) * MIN:  # 當下沒在交易
        return None
    end = t[i] + hold * MIN
    if close_by is not None:
        if close_by - t[i] < 120 * MIN:
            return None
        end = min(end, close_by)
    j = int(np.searchsorted(t, end))  # 出場 = 第一根時間 >= end 的開盤
    if j >= len(t):
        return None
    e, o, h = d["open"].iat[i], d["open"].to_numpy(), d["high"].to_numpy()
    stop = e * (1 + STOP)
    hit = np.flatnonzero(h[i:j] >= stop)
    if len(hit):
        k = i + hit[0]
        x, slip = max(stop, o[k]) if hit[0] else stop, SLIP_STOP
    else:
        k, x, slip = j, o[j], SLIP_OUT
    fund = float(f.loc[(f["time"] > t[i]) & (f["time"] <= t[k]), "rate"].sum())
    cost = FEE + slip_mult * (SLIP_IN[delay] + slip * x / e)
    return {"entry": pd.Timestamp(t[i], unit="ms", tz="UTC"), "exit": pd.Timestamp(t[k], unit="ms", tz="UTC"),
            "r": (1 - x / e + fund - cost) / STOP, "gross_r": (1 - x / e) / STOP, "fund_r": fund / STOP, "stopped": bool(len(hit))}


def cluster_t(r: pd.Series, key: pd.Series) -> float:
    g = (r - r.mean()).groupby(key).sum()
    return float(r.mean() * len(r) / np.sqrt((g ** 2).sum())) if len(g) > 1 else float("nan")
