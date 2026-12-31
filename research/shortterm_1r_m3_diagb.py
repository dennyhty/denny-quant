"""事後描述（不算設定）：下架幣、同一小時訊號多寡、同時 5 張的接單順序。"""
import numpy as np, pandas as pd
from denny_quant.pit_universe import _load_table
from research import shortterm_1r as m, shortterm_1r_m3 as m3
pit = _load_table()
alive = set(pit[(pit["month"] == "2026-11") & (pit["days"] >= 28)]["symbol"])
for s in "AB":
    t = pd.read_csv(m.TRADES / f"m3_{s}.csv.gz", parse_dates=["time", "exit_t"]).sort_values(["t_in", "symbol"]).reset_index(drop=True)
    dead = ~t["symbol"].isin(alive)
    print(f"== {s} 2026-11 已沒完整交易的幣：{t.loc[dead,'symbol'].nunique()} 個、{dead.sum()} 筆、淨R {t.loc[dead,'r_net'].mean():+.4f}；其餘 {t.loc[~dead,'r_net'].mean():+.4f}")
    n = t.groupby("t_in")["r_net"].transform("size")
    for a, z in ((1, 1), (2, 3), (4, 10), (11, 30), (31, 999)):
        k = (n >= a) & (n <= z)
        print(f"同一小時進場 {a}～{z} 張：{k.sum()} 筆、淨R {t.loc[k,'r_net'].mean():+.4f}" if k.any() else f"{a}~{z} 無")
    print(f"每個進場小時等權：{t.groupby('t_in')['r_net'].mean().mean():+.4f}；每個進場日等權：{t.groupby(t['time'].dt.floor('D'))['r_net'].mean().mean():+.4f}")
    rng = np.random.default_rng(0); res = []
    for _ in range(30):
        o = t.iloc[np.lexsort((rng.random(len(t)), t["t_in"].to_numpy()))]
        keep, _ = m3.cap_open(o, 5)
        res.append((o.loc[keep, "r_net"].mean(), keep.sum()))
    r = np.array(res)
    print(f"同時最多 5 張、同一小時隨機挑（30 次）：淨R 平均 {r[:,0].mean():+.4f}（{r[:,0].min():+.4f}～{r[:,0].max():+.4f}），筆數約 {r[:,1].mean():.0f}")
