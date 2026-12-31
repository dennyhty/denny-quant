"""事後檢查（不算設定）：B 的漏洞／假象排查、獨立重算、擴大樣本的偷看抽查。"""
import numpy as np, pandas as pd
from research import shortterm_1r as m, shortterm_1r_m3 as m3
from research.validation_gate import GateConfig, evaluate, cluster_t_values

def load(s):
    d = pd.read_csv(m.TRADES / f"m3_{s}.csv.gz", parse_dates=["time", "exit_t"])
    return d

members_a = m.read_pool()
for s in "AB":
    t = load(s)
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    ctl = [pd.read_csv(m.TRADES / f"m3_{s}_ctl{j}.csv.gz", parse_dates=["time", "exit_t"])[c] for j in (1, 2)]
    nb = [pd.read_csv(m.TRADES / f"m3_{s}_nb{k}.csv.gz", parse_dates=["time", "exit_t"])[c] for k in (8, 12)]
    res = evaluate(t[c + ["r_slip2"]], random_baseline=ctl, neighbors=nb, cfg=GateConfig(family_trials=26, risk=.003))
    print(f"== {s} 家族 p：", res["checks"]["family_p"]["detail"])
    print("分群 t", {k: round(v, 2) for k, v in cluster_t_values(t, "r_net").items()})
    # 集中度
    d = t.groupby(t["time"].dt.floor("D"))["r_net"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    tot = d["sum"].sum()
    for k in (5, 20, 50, 100):
        keep = ~t["time"].dt.floor("D").isin(d.index[:k])
        print(f"拿掉最好 {k} 個進場日：n {keep.sum()} 淨R {t.loc[keep,'r_net'].mean():+.4f}；這些天占總 R {d['sum'].iloc[:k].sum()/tot:.0%}")
    both = t["time"].dt.floor("D").isin(d.index[:20]) | t["time"].dt.floor("D").isin(d.index[-20:])
    print(f"最好最差各 20 天都拿掉：{t.loc[~both,'r_net'].mean():+.4f}；賺錢日占比 {(d['sum']>0).mean():.0%}")
    mo = t.groupby(t["time"].dt.strftime("%Y-%m"))["r_net"].agg(["mean", "count"])
    print(f"月份：{(mo['mean']>0).sum()}/{len(mo)} 為正，最差 {mo['mean'].min():+.3f}，中位 {mo['mean'].median():+.3f}")
    cs = t.groupby("symbol")["r_net"].sum().sort_values(ascending=False)
    for k in (10, 30):
        print(f"拿掉總 R 最高 {k} 個幣：{t.loc[~t['symbol'].isin(cs.index[:k]),'r_net'].mean():+.4f}")
    # 成交量 / 停滯 K
    sub = m3.SUB[s]
    q_in, q_prev, q_exit, stale, gapstop = (np.full(len(t), np.nan) for _ in range(5))
    last_bar = {}
    for sym, g in t.groupby("symbol"):
        for b in m.load(sym, sub):
            i = b.pos(g["t_in"]); ok = i > 0
            k, i = g.index[ok], i[ok]
            q_in[k] = b.q[i]; q_prev[k] = np.array([b.q[max(a-12, 0):a].sum() for a in i])
            flat = pd.Series((b.h == b.l) | ~b.real).astype(float)
            stale[k] = np.array([flat.values[max(a-12, 0):a].mean() for a in i])
            j = b.pos(g.loc[k, "t_exit"] - np.where(g.loc[k, "kind"] > 0, m.STEP, 0))
            q_exit[k] = np.where(j >= 0, b.q[np.maximum(j, 0)], np.nan)
    x = t.assign(q_in=q_in, q_prev=q_prev, q_exit=q_exit, stale=stale)
    print("進場根成交額 USDT 分位 1/10/50%：", np.nanquantile(q_in, [.01, .1, .5]).round(0))
    print("出場根成交額 USDT 分位 1/10/50%：", np.nanquantile(q_exit, [.01, .1, .5]).round(0))
    print(f"前 1 小時有平盤／缺 K 超過 25% 的交易：{(stale>0.25).sum()} 筆")
    for lo in (1e4, 5e4, 2e5):
        ok = (x["q_in"] >= lo) & (x["q_exit"] >= lo)
        print(f"進出場根成交額都 >= {lo:.0f}：n {ok.sum()} 淨R {x.loc[ok,'r_net'].mean():+.4f}")
    q = pd.qcut(x["q_prev"], 5, labels=False)
    print("依前 1 小時成交額 5 等分（小→大）淨R：", x.groupby(q)["r_net"].mean().round(4).tolist())
    print("依止損距離 5 等分淨R：", t.groupby(pd.qcut(t["d"].rank(method="first"), 5, labels=False))["r_net"].mean().round(4).tolist())
    # 下架幣
    last = {sym: m.load(sym, sub)[-1].t[-1] for sym in t["symbol"].unique()}
    dead = t["symbol"].map(last) < m.ms("2026-11-30")
    print(f"資料在 2026-11 底前就結束的幣（下架等）：{t.loc[dead,'symbol'].nunique()} 個、{dead.sum()} 筆、淨R {t.loc[dead,'r_net'].mean():+.4f}；其餘 {t.loc[~dead,'r_net'].mean():+.4f}")
    was = np.array([sym in members_a for sym in t["symbol"]])
    print(f"曾進過前 30 的幣 {was.sum()} 筆 {t.loc[was,'r_net'].mean():+.4f}；從沒進過 {(~was).sum()} 筆 {t.loc[~was,'r_net'].mean():+.4f}")
    cost = ((t["gross_bp"] - t["net_bp"]) / 1e4 / t["d"]).mean()
    per_bp = (t["r_net"] - t["r_slip2"]).mean() / (5 if s == "B" else 2.9)
    print(f"毛 R {(t['gross_bp']/1e4/t['d']).mean():+.4f}、成本 R {cost:.4f}；每邊再多 1bp 約少 {per_bp:.4f}R，淨 R 歸零的每邊滑價約 {(5 if s=='B' else 3) + t['r_net'].mean()/per_bp:.1f}bp")
    # 獨立重算（自己的迴圈，不用模擬器）
    pick = t.sample(1000, random_state=1)
    bad = 0
    for sym, g in pick.groupby("symbol"):
        z = np.load(m.npz_path(sym, sub)); zt, o, h, l = z["t"], z["o"], z["h"], z["l"]
        for r in g.itertuples():
            a = np.searchsorted(zt, r.t_in); assert zt[a] == r.t_in
            e = o[a]; sp, tp = e*(1-r.side*r.d), e*(1+r.side*r.d); px = None
            for k in range(a, len(zt)):
                if zt[k] >= r.t_in + 144*300_000: px = o[k]; break
                if (l[k] <= sp if r.side > 0 else h[k] >= sp): px = min(sp, o[k]) if r.side > 0 else max(sp, o[k]); break
                if (h[k] > tp if r.side > 0 else l[k] < tp): px = tp; break
            if px is None: continue
            bad += abs(r.side*(px/e-1)*1e4 - r.gross_bp) > 0.01
    print(f"獨立重算 1000 筆毛報酬，不符 {bad}（缺 K 補平或資料到底的情況可能不同）")
