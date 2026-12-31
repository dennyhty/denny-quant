"""兩組 4 小時訂單流規則在沒看過的幣（每月排名 31～100）上的驗證。規格：docs/prereg/prereg_orderflow_holdout_20261231.md（凍結）。

TICK_POOL=.../crypto_st_31_100/pool.csv python -m research.tick_flow_data ticks / fix   # 先彙整
CRYPTO_ST_LOCAL=/tmp/cstm TICK_LOCAL=/tmp/tick python -m research.orderflow_holdout     # cstm = chart_patterns2 merge 的結果
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from research import chart_patterns as m
from research import orderflow_smc as x
from research.crypto_st import in_pool, load

RULES, TF = ("LS", "CD"), "4h"
GROUPS = {(r, TF): x.P[r] for r in RULES}
FAMILY_NEW, FAMILY_ALL = 2, 156


def _coin(arg):
    sym, pool = arg
    b = load(sym)
    out = {}
    sig = x.signals(sym, b, x.Flow(sym, b), only=RULES)
    for (r, t), ps in GROUPS.items():
        for p in ps:
            k = m.key(r, t, p)
            od = m.within_ms(m.to_orders(sym, b, sig[k]))
            d = m.execute(sym, in_pool(od, pool, 100), b) if len(od) else od
            if len(d):
                out[k] = d
    return out


def main() -> None:
    pool, syms = m.universe()
    pool = pool[pool["rank"] > 30]
    syms = [s for s in syms if s in set(pool["symbol"])]
    m.GROUPS, m.FAMILY = GROUPS, dict.fromkeys(RULES, FAMILY_NEW)
    m.KEEP = Path("output/orderflow_holdout")
    m.OUT = m.KEEP / "tables"
    m.OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        parts: dict[str, list] = {}
        for r in ex.map(_coin, [(s, pool) for s in syms], chunksize=2):
            for k, d in r.items():
                parts.setdefault(k, []).append(d)
        tr = {k: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
        m.evaluate_all(tr, list(GROUPS), ex, "rules")
    for nm in ("summary", "gate", "yearly"):
        (m.OUT / f"chart_patterns_{nm}_20261231.csv").replace(Path("reports/signals") / f"orderflow_holdout_{nm}_20261231.csv")


if __name__ == "__main__":
    main()
