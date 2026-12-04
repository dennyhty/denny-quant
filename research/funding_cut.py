"""單幣資金費率門檻的切點（2026-12-04，只做研究）。

事先登記：reports/signals/prereg_funding_cut_20261204.md（跑數字前 commit）。
實盤空單規則＝最近一次費率 < 0 不做＋S30；這裡只換掉單幣那一條，和實盤比日報酬。

python -m research.vegas_divergence run        # output/vd_trades.csv.gz
python -m research.funding_rs_filter run       # output/frs_trades.csv.gz（fund_last / fund_24h / fund_72h）
python -c "from research.funding_breadth import breadth; breadth().to_csv('output/fb_breadth.csv.gz', index=False)"
python -m research.funding_cut [--log]
報告：reports/signals/report_funding_cut_20261204.md
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.funding_breadth import attach_b
from research.vegas_combos import compare
from research.vegas_divergence_report import daily, diff, perf
from research.vegas_extras import OUT, SPLIT

N_NEW = 6
REPORT = "signals/report_funding_cut_20261204.md"
EPS = 1e-9
# 代號 → (欄位, 切點)：空單在 欄位 < 切點 時不做
CFG = {"C1": ("fund_last", -0.0001), "C2": ("fund_last", -0.00005), "C3": ("fund_last", 0.00005),
       "C4": ("fund_last", 0.0001 - EPS), "M1": ("fund_24h", 0.0), "M2": ("fund_72h", 0.0)}
LIVE = ("fund_last", 0.0)
HYP = {"C1": "維加斯空單：最近一次費率 < -0.01%/8h 才不做（取代 < 0）", "C2": "維加斯空單：最近一次費率 < -0.005%/8h 才不做",
       "C3": "維加斯空單：最近一次費率 < +0.005%/8h 就不做", "C4": "維加斯空單：最近一次費率 < 0.01%/8h（預設值）就不做",
       "M1": "維加斯空單：近 24 小時平均費率 < 0 不做（取代最近一次）", "M2": "維加斯空單：近 72 小時平均費率 < 0 不做"}


def skip(tr: pd.DataFrame, col: str | None, cut: float | None) -> pd.Series:
    """True＝這筆不做（實盤 S30 都照留）。缺費率資料＝照做（同實盤查不到就照做）。"""
    sh = tr["side"] < 0
    s = sh & (tr["B"] >= 0.30)
    if col is not None:
        s |= sh & (tr[col] < cut)
    return s


def run():
    from research.experiments import required_t, trials
    from research.pit_backtest import book
    from research.validation_gate import GateConfig, evaluate
    tr = pd.read_csv(OUT / "frs_trades.csv.gz", parse_dates=["time", "exit_t"])
    br = pd.read_csv(OUT / "fb_breadth.csv.gz", parse_dates=["t"])
    tr["B"] = attach_b(tr, br)
    tr["all"] = True

    def bk(col, cut):
        return book(tr.assign(_m=(~skip(tr, col, cut)).to_numpy()), "_m")

    base = bk(*LIVE)
    days = pd.date_range(base["time"].min().floor("D"), base["exit_t"].max().floor("D"), freq="D", tz="UTC")
    d0 = daily(base, days)
    p0 = perf(d0)
    print(f"實盤基準：{len(base)} 筆 {base['r_net'].mean():+.3f}R，空單 {(base.side < 0).sum()} 筆 "
          f"{base.loc[base.side < 0, 'r_net'].mean():+.3f}R，{ {k: round(v, 3) for k, v in p0.items()} }")

    # 參考：S30 之後的全部空單，依最近一次費率分段
    sh = tr[(tr["side"] < 0) & ~(tr["B"] >= 0.30)]
    shb = sh  # 沒經過「同合約同時一張」的原始訊號，只當分段參考
    bins = [-1, -0.0001, -0.00005, 0, 0.00005, 0.0001 - EPS, 1]
    seg = shb.groupby(pd.cut(shb["fund_last"], bins, right=False), observed=False)["r_net"]
    seg_is = shb[shb.time < SPLIT].groupby(pd.cut(shb.loc[shb.time < SPLIT, "fund_last"], bins, right=False), observed=False)["r_net"].mean()
    seg_oos = shb[shb.time >= SPLIT].groupby(pd.cut(shb.loc[shb.time >= SPLIT, "fund_last"], bins, right=False), observed=False)["r_net"].mean()
    segs = pd.DataFrame({"n": seg.size(), "r": seg.mean(), "win": seg.apply(lambda x: (x > 0).mean()), "is_r": seg_is, "oos_r": seg_oos})
    print("缺費率的空單：", int(shb["fund_last"].isna().sum()))

    rows, gates, marg, yrs = [], [], [], {}
    yrs["實盤"] = base.groupby(base["exit_t"].dt.year)["r_net"].mean()
    n_before = trials(count_configs=True)
    gcfg = GateConfig(n_trials=n_before + N_NEW)
    books = {k: bk(*v) for k, v in CFG.items()}
    books_ref = {"不用單幣規則（只留 S30）": bk(None, None)}
    for k, b in {**books, **books_ref}.items():
        r = compare(k, d0, daily(b, days))
        r.update({"trades": len(b), "shorts": int((b.side < 0).sum()), "exp_r": b["r_net"].mean(),
                  "short_r": b.loc[b.side < 0, "r_net"].mean()})
        rows.append(r)
        yrs[k] = b.groupby(b["exit_t"].dt.year)["r_net"].mean()
        if k in CFG:
            # 只差在這組和實盤不一樣的那些空單（用 S30 後的全部空單比：差異段 vs 兩邊都做的段）
            col, cut = CFG[k]
            s_live = skip(sh, *LIVE).to_numpy()
            s_new = skip(sh, col, cut).to_numpy()
            delta = s_live != s_new
            both = ~s_live & ~s_new
            m = delta | both
            sub = sh[m]
            if True:
                f = delta[m]
                dif, t = diff(sub, f)
                i_ = (sub["time"] < SPLIT).to_numpy()
                marg.append({"cfg": k, "changed": "放回" if (s_live & ~s_new).any() and not (s_new & ~s_live).any() else
                             ("多擋" if not (s_live & ~s_new).any() else "兩邊都有"),
                             "n_changed": int(delta.sum()), "r_changed": sub.loc[f, "r_net"].mean(),
                             "r_kept": sub.loc[~f, "r_net"].mean(), "diff": dif, "t": t,
                             "diff_is": diff(sub[i_], f[i_])[0], "diff_oos": diff(sub[~i_], f[~i_])[0]})
            nb = [books[x] for x in CFG if x != k and x[0] == k[0]]
            res = evaluate(b, baseline=base, cfg=gcfg, rcol="r_net", neighbors=nb)
            gates.append({"cfg": k, "verdict": res["verdict"], **{c: v["status"] for c, v in res["checks"].items()}})
    s, g, mg = pd.DataFrame(rows), pd.DataFrame(gates), pd.DataFrame(marg)
    y = pd.DataFrame(yrs).T
    s.to_csv(OUT / "fcut_summary.csv", index=False)
    with pd.option_context("display.width", 400, "display.max_columns", 40, "display.max_colwidth", 120):
        print(segs.round(3).to_string())
        print(s.drop(columns=["year_diff"]).round(3).to_string())
        print(s[["cfg", "year_diff"]].to_string())
        print(mg.round(3).to_string())
        print(y.round(3).to_string())
        print(g.to_string())
    print(f"trials {n_before}+{N_NEW} → required t {required_t(n_before + N_NEW):.2f}")
    return s


def log(s: pd.DataFrame) -> None:
    from research.experiments import log_experiment
    for _, r in s[s["cfg"].isin(list(CFG))].iterrows():
        log_experiment(family="funding_cut", hypothesis=HYP[r["cfg"]], params={"cfg": r["cfg"]}, data_source="binance",
                       period="2020-2026", trades=int(r["trades"]), exp_r=round(float(r["exp_r"]), 3),
                       t_stat=round(float(r["z"]), 2), sharpe=round(float(r["sharpe"]), 2), verdict=r["verdict"],
                       report=REPORT, notes=f"configs=1; daily-return vs live (fund_last<0 + S30); fails={r['fails']}")


def main() -> None:
    s = run()
    if "--log" in sys.argv:
        log(s)


if __name__ == "__main__":
    main()
