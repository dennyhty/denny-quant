"""短線型態第二輪（2026-12-31，只做研究）。規格：docs/prereg/prereg_chart_patterns2_20261231.md（凍結）。

python -m research.chart_patterns2 merge A目錄 B目錄   # 前 30 名與 31～100 名的 5 分 K 按幣合併到 CRYPTO_ST_LOCAL
CRYPTO_ST_LOCAL=/tmp/cstm python -m research.chart_patterns2

訊號、模擬、成本、對照、關卡都沿用第一輪 chart_patterns.py，這裡只加兩種型態、週期與幣池。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from research import chart_patterns as m
from research.crypto_st import LOCAL, MAIN, in_pool, load, within

TF = {"1h": 12, "2h": 24, "4h": 48}
HOLD = {"1h": 576, "2h": 864, "4h": 1152}
GROUPS = {("HS", "1h"): (2.0, 1.5, 2.5), ("HS", "2h"): (2.0, 1.5, 2.5), ("HS", "4h"): (2.0, 1.5, 2.5), ("DT", "2h"): (3.0, 2.5, 4.0),
          ("TT", "1h"): (2.0, 1.5, 2.5), ("TT", "2h"): (2.0, 1.5, 2.5), ("WG", "1h"): (2.0, 1.5, 2.5), ("WG", "2h"): (2.0, 1.5, 2.5)}
FAMILY = dict.fromkeys(("HS", "DT", "TT", "WG"), 12)


@njit(cache=True)
def tt_sig(o, h, l, c, q, atr, k):
    """三重頂／底。"""
    pi, pp, pt, pc = m.zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    pend = np.full(2, -1)
    n = 0
    for t in range(len(c)):
        while n < len(pc) and pc[n] <= t:
            if n >= 5:
                pend[0 if pt[n] > 0 else 1] = n
            n += 1
        for z in range(2):
            j = pend[z]
            if j < 0:
                continue
            s = 1.0 if z == 0 else -1.0
            a1, a2, a3 = s * pp[j - 4], s * pp[j - 2], s * pp[j]
            top, neck, span = max(a1, a2, a3), min(s * pp[j - 3], s * pp[j - 1]), pi[j] - pi[j - 4]
            if t > pc[j] + span or (h[t] if s > 0 else -l[t]) > top:
                pend[z] = -1
                continue
            if s * c[t] < neck:
                pend[z] = -1
                a = atr[t]
                if top - min(a1, a2, a3) <= a and s * pp[j - 5] <= neck and 20 <= span <= 150:
                    out.append((float(t), -s, s * (top + 0.1 * a), np.nan, s * (2 * neck - top), np.nan, np.nan))
    return out


@njit(cache=True)
def wg_sig(o, h, l, c, q, atr, k):
    """上升楔形跌破做空；下降楔形鏡像。"""
    pi, pp, pt, pc = m.zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    n, j = 0, -1
    for t in range(len(c)):
        while n < len(pc) and pc[n] <= t:
            if n >= 3:
                j = n
            n += 1
        if j < 0:
            continue
        a = atr[t]
        for z in range(2):
            s = 1 if z == 0 else -1
            hb = j if pt[j] == s else j - 1  # s=-1 時高低互換
            lb = 2 * j - 1 - hb
            dh, dl = s * (pp[hb] - pp[hb - 2]), s * (pp[lb] - pp[lb - 2])
            su, sd = dh / (pi[hb] - pi[hb - 2]), dl / (pi[lb] - pi[lb - 2])
            if not (dh > 0.5 * a and dl > 0.5 * a and sd > su):
                continue
            x0 = pi[j - 3]
            u, d = s * pp[hb] + su * (t - pi[hb]), s * pp[lb] + sd * (t - pi[lb])
            base = s * pp[lb] + sd * (x0 - pi[lb])
            w0 = s * pp[hb] + su * (x0 - pi[hb]) - base
            if t - x0 >= 20 and 0 < u - d <= 0.7 * w0 and s * c[t] < d - 0.1 * a:
                out.append((float(t), -float(s), pp[hb] + s * 0.1 * a, np.nan, s * base, np.nan, np.nan))
                j = -1
                break
    return out


KERNEL = {"HS": m.hs_sig, "DT": m.dt_sig, "TT": tt_sig, "WG": wg_sig}


def signals(b) -> dict[str, pd.DataFrame]:
    fr, out = {n: m.Frame(b, k) for n, k in TF.items()}, {}
    for (rule, tf), ps in GROUPS.items():
        f = fr[tf]
        for p in ps:
            r = m.rows_of(KERNEL[rule](*f.arr, p))
            k = r[:, 0].astype(np.int64)
            out[m.key(rule, tf, p)] = m.table(b, f.end[k], f.end[k] + HOLD[tf], f.c[k], r)
    return out


def _coin(arg) -> dict[str, pd.DataFrame]:
    sym, pool = arg
    b, out = load(sym), {}
    for k, s in signals(b).items():
        od = m.within_ms(m.to_orders(sym, b, s))
        d = m.execute(sym, in_pool(od, pool, 100), b) if len(od) else od
        if len(d):
            out[k] = d
    return out


def merge(a: str, b: str) -> None:
    """同一幣兩邊的月份拼起來；重疊的根取第一份。"""
    LOCAL.mkdir(parents=True, exist_ok=True)
    pd.concat([pd.read_csv(Path(p) / "pool.csv") for p in (a, b)]).to_csv(LOCAL / "pool.csv", index=False)
    for sym in {p.stem for d in (a, b) for p in Path(d).glob("*.npz")}:
        zs = [np.load(p) for p in (Path(a) / f"{sym}.npz", Path(b) / f"{sym}.npz") if p.exists()]
        t, i = np.unique(np.concatenate([z["t"] for z in zs]), return_index=True)
        np.savez(LOCAL / f"{sym}.npz", t=t, **{k: np.concatenate([z[k] for z in zs])[i] for k in "ohlcqbp"})


def main() -> None:
    pool, syms = m.universe()
    m.GROUPS, m.FAMILY = GROUPS, FAMILY
    m.KEEP = Path("output/chart_patterns2")
    m.OUT = m.KEEP / "tables"
    m.OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        parts: dict[str, list] = {}
        for r in ex.map(_coin, [(s, pool) for s in syms], chunksize=4):
            for k, d in r.items():
                parts.setdefault(k, []).append(d)
        tr = {k: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
        m.evaluate_all(tr, list(GROUPS), ex, "rules")
    for nm in ("summary", "gate", "yearly"):
        (m.OUT / f"chart_patterns_{nm}_20261231.csv").replace(Path("reports/signals") / f"chart_patterns2_{nm}_20261231.csv")
    rows = []
    for (rule, tf), ps in GROUPS.items():  # 依排名分開：前 30 名看過，31～100 名沒看過
        for p in ps:
            d = tr[m.key(rule, tf, p)]
            lo = d.index.isin(in_pool(d, pool, 30).index)
            for nm, g in (("1-30", d[lo]), ("31-100", d[~lo]), ("31-100 近兩年", within(d[~lo], MAIN))):
                rows.append({"cfg": m.key(rule, tf, p), "rank": nm, "n": len(g), "win": (g["r_net"] > 0).mean(), "r_net": g["r_net"].mean(),
                             "t": m.tday(g), "r_slip2": g["r_slip2"].mean()})
    pd.DataFrame(rows).to_csv("reports/signals/chart_patterns2_rank_20261231.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    merge(*sys.argv[2:4]) if sys.argv[1:2] == ["merge"] else main()
