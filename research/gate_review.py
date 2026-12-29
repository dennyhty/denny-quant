"""過關門檻的錯誤率模擬（2026-12-29，只做研究，不改關卡）。規格：reports/signals/prereg_gate_review_20261229.md

python -m research.gate_review size     # 分群 t 的實際誤過率
python -m research.gate_review gate     # 現行關卡與第一輪條件：擋掉真策略、放過假策略的比率
python -m research.gate_review cond     # t 已過時，其他檢查分別擋掉多少真的／沒用的
python -m research.gate_review boot     # 罕見事件：t 分配與自助法的實際誤過率
python -m research.gate_review cv       # 時間交叉驗證的翻案條件
python -m research.gate_review e2e      # 整套新規則的通過率
python -m research.gate_review retro    # 鎖定規則後套回四個實盤策略與 Upbit K1
python -m research.gate_review program  # 往後 50 個家族，各規則的結果與挑選

輸入是逐筆交易（output/ 不進 git）：vl.pkl（vegas_live_rules.live_book）、engulf_tp_ledger（engulf_1d_tp.export）、
new_listing_tp_trades.csv、delist_short_trades.csv、events_xsec_trades.csv（events_xsec U）。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from research import time_cv, validation_gate as vg
from research.experiments import expected_max_sharpe, read_ledger, required_t

OUT = Path("output")
TYPES = ("vegas", "engulf", "new_listing", "delist", "upbit")
NAMES = {"vegas": "維加斯", "engulf": "日線吞沒", "new_listing": "新幣做空", "delist": "下架做空", "upbit": "Upbit K1"}
EVENT = ("delist", "upbit")          # 以事件群重抽；其他以月重抽
KEYS = ("day", "exit", "week", "month")
N_NOW = 2181                         # 三個未合併的 PR 都合併後的帳本累計（events 報告的估計，含第二份鏈上規格 13 組、不含多單 5 組）


@lru_cache(None)
def ledger(name: str) -> pd.DataFrame:
    """symbol、side、time、exit_t、r_net、block（重抽單位）。"""
    if name == "vegas":
        d = pd.read_pickle(OUT / "vl.pkl")
    elif name == "engulf":
        d = pd.read_pickle(OUT / "engulf_led.pkl")
        d = d[d["config"].astype(str) == "W2"]
    elif name == "new_listing":
        d = pd.read_csv(OUT / "new_listing_tp_trades.csv")
        d = d[d["cfg"] == "跌 30%"].assign(side=-1, symbol=lambda x: x["sym"], r_net=lambda x: x["r"])
    elif name == "delist":
        d = pd.read_csv(OUT / "delist_short_trades.csv")
        d = d[(d["kind"] == "A") & ~d["nofund"].astype(bool) & (d["src"] == "real") & (d["delay"] == 5) & (d["hold"] == "7d")]
        d = d.assign(time=d["entry"], exit_t=d["exit"], side=-1, symbol=d["sym"], r_net=d["r"], block=d["release"])
    else:
        d = pd.read_csv(OUT / "events_xsec_trades.csv")
        d = d[(d["config"] == "K1") & (d["src"] == "real") & (d["nofund"].astype(str) != "True")]
        d = d.assign(time=pd.to_datetime(d["entry"], unit="ms", utc=True), exit_t=pd.to_datetime(d["exit"], unit="ms", utc=True),
                     side=-1, symbol=d["sym"], r_net=d["r"], block=d["ann"].astype(str))
    d = d.copy()
    for c in ("time", "exit_t"):
        d[c] = pd.to_datetime(d[c], utc=True, format="ISO8601") if d[c].dtype == object or str(d[c].dtype) == "str" else pd.to_datetime(d[c], utc=True)
    if name not in EVENT:
        d["block"] = d["time"].dt.strftime("%Y-%m")
    return d[["symbol", "side", "time", "exit_t", "r_net", "block"]].sort_values("time").reset_index(drop=True)


@lru_cache(None)
def pieces(name: str):
    """每個來源區塊的交易（相對區塊起點的時間），和時間軸上的格子起點。"""
    d = ledger(name).copy()
    d["e"] = d["r_net"] - d["r_net"].mean()
    if name in EVENT:
        t0 = d.groupby("block")["time"].transform("min")
    else:
        t0 = d["time"].dt.floor("D") - pd.to_timedelta(d["time"].dt.day - 1, unit="D")
    d["off"], d["dur"] = d["time"] - t0, d["exit_t"] - d["time"]
    slots = np.sort(t0.unique())
    return [g for _, g in d.groupby("block")], pd.DatetimeIndex(slots)


def draw(name: str, rng, mu: float, src=None) -> pd.DataFrame:
    blocks, slots = pieces(name)
    src = rng.integers(0, len(blocks), len(slots)) if src is None else src
    g = pd.concat([blocks[k].assign(_t0=s) for k, s in zip(src, slots)], ignore_index=True)
    g["time"] = g["_t0"] + g["off"]
    g["exit_t"] = g["time"] + g["dur"]
    g["r_net"] = g["e"] + mu
    return g[["symbol", "side", "time", "exit_t", "r_net"]]


def big_random(name: str, rng) -> pd.DataFrame:
    """隨機進場基準：平均 0。大帳本同樣大小，小樣本（< 1,000 筆）用 10 份，接近實際做法（每件 5～10 次）。"""
    return pd.concat([draw(name, rng, 0.0) for _ in range(10 if len(ledger(name)) < 1000 else 1)], ignore_index=True)


# ---------------------------------------------------------------- 向量化的分群 t

@lru_cache(None)
def group_arrays(name: str):
    """每個來源區塊、每種分群的 (Σs²、Σs·n、Σn²)，以及 (Σs、Σn、群數)。月內的群互不跨月（ISO 週跨月處切開）。"""
    blocks, _ = pieces(name)
    base = np.array([[b["e"].sum(), len(b)] for b in blocks])
    q = {}
    for k, fn in zip(KEYS, vg.CLUSTERINGS.values()):
        rows = []
        for b in blocks:
            g = b["e"].groupby(fn(b)).agg(["sum", "count"]).to_numpy(float)
            rows.append([(g[:, 0] ** 2).sum(), (g[:, 0] * g[:, 1]).sum(), (g[:, 1] ** 2).sum(), len(g)])
        q[k] = np.array(rows)
    return base, q


def sim_t(name: str, reps: int, rng, mu: float = 0.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """分群方式 -> (t, 群數)。事件型的週／月分群把同週／同月的事件合併；t 沒做小樣本修正（和現行程式相同）。"""
    base, q = group_arrays(name)
    _, slots = pieces(name)
    n_s = len(slots)
    src = rng.integers(0, len(base), (reps, n_s))
    S, N = base[src, 0], base[src, 1]
    tot_n = N.sum(1)
    m = S.sum(1) / tot_n
    out = {}
    for k in KEYS:
        if name in EVENT:
            lab = {"day": np.arange(n_s), "exit": np.arange(n_s), "week": pd.factorize(slots.strftime("%G-%V"))[0],
                   "month": pd.factorize(slots.strftime("%Y-%m"))[0]}[k]
            one = np.eye(lab.max() + 1)[lab]
            s, c = S @ one, N @ one
            ss, sc, cc, G = (s ** 2).sum(1), (s * c).sum(1), (c ** 2).sum(1), np.full(reps, lab.max() + 1)
        else:
            a = q[k][src]
            ss, sc, cc, G = a[..., 0].sum(1), a[..., 1].sum(1), a[..., 2].sum(1), a[..., 3].sum(1)
        se = np.sqrt(np.maximum(ss - 2 * m * sc + m ** 2 * cc, 1e-12)) / tot_n
        out[k] = ((m + mu) / se, G)
    return out


def adj(t, G):
    """小樣本修正：標準誤乘 √(G/(G−1))。"""
    return t * np.sqrt((G - 1) / G)


ALPHAS = {"1%": 0.01, "0.36%": 0.05 / 14, "0.1%": 0.001}


def size(reps: int = 60_000) -> pd.DataFrame:
    """真實平均 0 時，各做法的實際誤過率 ÷ 名目；以及 μ = 回測平均一半時的通過率。"""
    rows = []
    for name in TYPES:
        rng = np.random.default_rng(1)
        mu = ledger(name)["r_net"].mean() / 2
        null, alt = [sim_t(name, reps, rng, m) for m in (0.0, mu)]
        unit = "month" if name not in EVENT else "day"
        for lab, a in ALPHAS.items():
            z = stats.norm.ppf(1 - a)
            for how in (*KEYS, "min4"):
                for crit in ("normal", "tdist"):
                    r = []
                    for sim in (null, alt):
                        ks = KEYS if how == "min4" else (how,)
                        r.append(np.logical_and.reduce([sim[k][0] >= z if crit == "normal" else
                                                        adj(*sim[k]) >= stats.t.ppf(1 - a, sim[k][1] - 1) for k in ks]).mean())
                    rows.append(dict(type=name, alpha=lab, cluster=how, crit=crit, G=int(np.median(null[how if how != "min4" else unit][1])),
                                     ratio=r[0] / a, power_half=r[1]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 罕見事件：自助法 t

def boot_p(S: np.ndarray, N: np.ndarray, rng, B: int = 2000) -> np.ndarray:
    """每列一個樣本（每個事件群的 R 合計、筆數）。以群為單位重抽，t* = (m* − m)/se*；p = t* ≥ t 的比率。"""
    def tm(s, n, c=0.0):
        m = s.sum(-1) / n.sum(-1)
        se = np.sqrt((((s - n * m[..., None])) ** 2).sum(-1)) / n.sum(-1)
        return (m - c) / np.maximum(se, 1e-9)
    G = S.shape[-1]
    p = np.empty(len(S))
    for i in range(len(S)):
        k = rng.integers(0, G, (B, G))
        p[i] = (1 + (tm(S[i][k], N[i][k], S[i].sum() / N[i].sum()) >= tm(S[i], N[i])).sum()) / (B + 1)
    return p


def _boot_job(a) -> list:
    """一批「真實平均 = mu」的樣本，回傳 (t 分配 p, 自助法 p)。非事件型以月為群。"""
    name, frac, seed, reps, g_n = a
    rng = np.random.default_rng([seed, 5, int(frac * 10)])
    base, _ = group_arrays(name)
    G = g_n or len(pieces(name)[1])
    src = rng.integers(0, len(base), (reps, G))
    mu = ledger(name)["r_net"].mean() * frac
    S, N = base[src, 0] + mu * base[src, 1], base[src, 1]
    m = S.sum(1) / N.sum(1)
    t = m / (np.sqrt(((S - N * m[:, None]) ** 2).sum(1)) / N.sum(1))
    return list(zip([name] * reps, [frac] * reps, [G] * reps, stats.t.sf(adj(t, G), G - 1), boot_p(S, N, rng)))


def boot(chunks: int = 24, reps: int = 250) -> pd.DataFrame:
    cases = [(n, f, None) for n in TYPES for f in (0.0, 0.5)] + [("delist", 0.0, 50), ("delist", 0.0, 100), ("upbit", 0.0, 25)]
    jobs = [(n, f, s, reps, g) for n, f, g in cases for s in range(chunks)]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame([x for r in ex.map(_boot_job, jobs) for x in r], columns=["type", "frac", "G", "p_t", "p_boot"])
    d["p_both"] = d[["p_t", "p_boot"]].max(axis=1)
    g = d.groupby(["type", "G", "frac"], sort=False)
    return pd.concat({f"{c} ≤ {a:g}": g[c].agg(lambda x, a=a: (x <= a).mean()) for a in (0.01, 0.005) for c in ("p_t", "p_boot", "p_both")}, axis=1)


# ---------------------------------------------------------------- 現行關卡

# 這份研究量的是 2026-12-29 以前的舊關卡。關卡換成新規則後，舊條件降為參考（meets），這裡用它還原舊結果。
OLD = (*vg.INFO_CHECKS, "plateau", "robust_drop_coins", "robust_drop_year", "robust_drop_days")


def old_checks(res: dict) -> dict:
    return {k: bool(res["checks"][k]["meets"] if k in vg.INFO_CHECKS else res["checks"][k]["passed"]) for k in OLD}


def _one_gate(a) -> dict:
    name, frac, seed = a
    rng = np.random.default_rng([seed, TYPES.index(name), int(frac * 100)])
    mu = ledger(name)["r_net"].mean() * frac
    blocks, slots = pieces(name)
    src = rng.integers(0, len(blocks), len(slots))
    tr = draw(name, rng, mu, src)
    nb = []
    for _ in range(2):
        alt = np.where(rng.random(len(slots)) < 0.6, src, rng.integers(0, len(blocks), len(slots)))
        nb.append(draw(name, rng, mu, alt))
    rnd = big_random(name, rng)
    res = vg.evaluate(tr, random_baseline=rnd, neighbors=nb, cfg=vg.GateConfig(n_trials=N_NOW, risk=0.003))
    c = old_checks(res)
    # 第一輪條件：單一分群（事件群／週）、前後兩半、贏對照（對照取獨立重抽的平均）
    ts = res["checks"]["cluster_t"]["per_clustering"]
    t1 = ts["進場日+方向"] if name in EVENT else ts["ISO週(進場)"]
    order = tr.sort_values("time")["r_net"].to_numpy()
    h = len(order) // 2
    c["halves"] = bool(order[:h].mean() > 0 and order[h:].mean() > 0)
    c["beats_ctrl_mean"] = bool(tr["r_net"].mean() > max(0.0, rnd["r_net"].mean()))
    return dict(type=name, frac=frac, t1=t1, t_min=res["checks"]["cluster_t"]["value"], full=all(c[k] for k in OLD), **c)


def gate(reps: int = 150) -> pd.DataFrame:
    jobs = [(n, f, s) for n in TYPES for f in (0.0, 0.5, 1.0) for s in range(reps)]
    with ProcessPoolExecutor(4) as ex:
        return pd.DataFrame(ex.map(_one_gate, jobs, chunksize=25))


def _one_cond(a) -> dict:
    """在「t 已經過（z ≥ 2.33）」的樣本上跑全部檢查：先用向量化的 t 挑出過關的抽樣，再逐個跑現行程式。"""
    name, frac, seed, want = a
    rng = np.random.default_rng([seed, 9, TYPES.index(name), int(frac * 100)])
    mu = ledger(name)["r_net"].mean() * frac
    blocks, slots = pieces(name)
    out = []
    while len(out) < want:
        st = rng.bit_generator.state
        z = z_equiv(sim_t(name, 4000, rng, mu))
        r2 = np.random.default_rng()
        r2.bit_generator.state = st
        srcs = r2.integers(0, len(blocks), (4000, len(slots)))
        for src in srcs[z >= 2.33][: want - len(out)]:
            tr = draw(name, rng, mu, src)
            nb = [draw(name, rng, mu, np.where(rng.random(len(slots)) < 0.6, src, rng.integers(0, len(blocks), len(slots)))) for _ in range(2)]
            res = vg.evaluate(tr, random_baseline=big_random(name, rng), neighbors=nb, cfg=vg.GateConfig(n_trials=N_NOW, risk=0.003))
            c = old_checks(res)
            o = tr.sort_values("time")["r_net"].to_numpy()
            out.append(dict(type=name, frac=frac, halves=bool(o[: len(o) // 2].mean() > 0 and o[len(o) // 2:].mean() > 0), **c))
    return out


def cond(chunks: int = 8, want: int = 25) -> pd.DataFrame:
    jobs = [(n, f, s, want) for n in TYPES for f in (0.0, 0.5) for s in range(chunks)]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame([x for r in ex.map(_one_cond, jobs) for x in r])
    g = 1 - d.groupby(["type", "frac"], sort=False).mean()
    return g.T


def _one_cv(a) -> dict:
    name, frac, seed, m = a
    rng = np.random.default_rng([seed, 77, int(frac * 100), m])
    mu = ledger(name)["r_net"].mean() * frac
    blocks, slots = pieces(name)
    src = rng.integers(0, len(blocks), len(slots))
    parts = [draw(name, rng, mu, src).assign(config="0")]
    for j in range(1, m):
        parts.append(draw(name, rng, mu, np.where(rng.random(len(slots)) < 0.7, src, rng.integers(0, len(blocks), len(slots)))).assign(config=str(j)))
    r = time_cv.evaluate_family(pd.concat(parts, ignore_index=True))
    return dict(type=name, frac=frac, configs=m, flip=r["flip"], **r["checks"])


def cv(reps: int = 60) -> pd.DataFrame:
    jobs = [(n, f, s, m) for n in ("vegas", "engulf") for f in (0.0, 0.5, 1.0) for m in (1, 5) for s in range(reps)]
    with ProcessPoolExecutor(4) as ex:
        return pd.DataFrame(ex.map(_one_cv, jobs, chunksize=10))


# ---------------------------------------------------------------- 往後 50 個家族

def family_sizes() -> np.ndarray:
    import re
    f = {}
    for x in read_ledger():
        m = re.search(r"configs=(\d+)", x["notes"] or "")
        f[x["family"]] = f.get(x["family"], 0) + (int(m.group(1)) if m else 1)
    return np.array(list(f.values()))


FAM_ALPHA = (0.05, 0.025, 0.01, 0.005, 0.001)
HORIZON = 50


def z_equiv(sim: dict, ks=KEYS) -> np.ndarray:
    """各分群的修正 t 換成同樣 p 值的常態 z，再取最小（= 挑定的分群做法：四種取最小、t 分配門檻）。"""
    return np.minimum.reduce([stats.norm.isf(np.clip(stats.t.sf(adj(*sim[k]), sim[k][1] - 1), 1e-15, 1 - 1e-15)) for k in ks])


def program(reps: int = 3000, sr_lo: float = 0.5, sr_hi: float = 2.0, cap: int | None = None, shrink: float = 1.0,
            seed: int = 3) -> pd.DataFrame:
    """shrink：同家族各組的真實優勢 = 家族夏普 × U(shrink, 1)。登記的是 1.0（全組一樣）；0.5 是第一版程式多加的假設。"""
    rng = np.random.default_rng(seed)
    sizes = family_sizes()
    if cap:
        sizes = np.minimum(sizes, cap)
    null = {n: np.sort(z_equiv(sim_t(n, 100_000, rng))) for n in TYPES}
    F = reps * HORIZON
    ty = rng.integers(0, 5, F)
    c = rng.choice(sizes, F)
    yrs = rng.uniform(2.5, 6.7, F)
    sr = rng.uniform(sr_lo, sr_hi, F)
    isev = np.isin(ty, [TYPES.index(x) for x in EVENT])
    mx = int(sizes.max())
    best0, best1 = np.empty(F), np.empty(F)     # 沒優勢／有優勢時，家族裡最好的 t
    for lo in range(0, F, 5000):
        sl = slice(lo, min(lo + 5000, F))
        m = sl.stop - sl.start
        z = np.sqrt(0.7) * rng.standard_normal((m, 1)) + np.sqrt(0.3) * rng.standard_normal((m, mx))
        u = stats.norm.cdf(z)
        e = np.empty_like(z)
        for i, n in enumerate(TYPES):
            w = ty[sl] == i
            e[w] = null[n][np.minimum((u[w] * len(null[n])).astype(int), len(null[n]) - 1)]
        off = np.arange(mx) >= c[sl][:, None]
        d = (sr[sl] * np.sqrt(yrs[sl]))[:, None] * rng.uniform(shrink, 1.0, (m, mx))
        e0, e1 = np.where(off, -np.inf, e), np.where(off, -np.inf, e + d)
        best0[sl], best1[sl] = e0.max(1), e1.max(1)
    idx = np.tile(np.arange(HORIZON), reps)
    n_fam0 = len(sizes)
    cum = np.cumsum(c.reshape(reps, HORIZON), 1).reshape(-1) + N_NOW
    crit = lambda a: stats.norm.isf(a)
    zcrit = np.array([required_t(int(x)) for x in cum])
    dsr = np.array([expected_max_sharpe(int(x), 1.0) for x in cum]) + 1.645
    bars = {"A 現行關卡（t＋DSR＋300 筆）": np.where(isev, np.inf, np.maximum(zcrit, dsr)), "B 只用帳本累計 t": zcrit,
            "C 同批 5%（第一輪）": crit(0.05 / c), "D 家族數×組數": crit(0.05 / ((n_fam0 + idx + 1) * c))}
    for a in FAM_ALPHA:
        bars[f"E 每家族 {a:.1%}"] = crit(a / c)
    rows = []
    for name, b in bars.items():
        p0, p1 = (best0 >= b).mean(), (best1 >= b).mean()
        for pi in (0.05, 0.10, 0.20):
            good, bad = HORIZON * pi * p1, HORIZON * (1 - pi) * p0
            rows.append(dict(rule=name, pi=pi, false_pass=p0, missed=1 - p1, good=good, bad=bad, dud_share=bad / max(good + bad, 1e-12)))
    return pd.DataFrame(rows)


def pick(p: pd.DataFrame, lim: float = 0.20) -> str:
    """預先登記的挑法：π=10% 時沒用的占比 <= lim、π=5% 時 <= 1/3；找到最多真的，差不到 0.1 個選較嚴的。"""
    w = p.pivot(index="rule", columns="pi")
    ok = w[(w["dud_share"][0.10] <= lim) & (w["dud_share"][0.05] <= 1 / 3)]
    g = ok["good"][0.10]
    near = ok[g >= g.max() - 0.1]
    return str(near["false_pass"][0.10].idxmin())


# ---------------------------------------------------------------- 鎖定的新規則

def new_p(name: str, d: pd.DataFrame, rng, B: int = 20_000) -> tuple[float, int, dict]:
    """新規則的 p：四種分群 t 分配取最大，再和自助法取較大者。回傳 (p, 獨立群數, 明細)。d 要有 block 欄。"""
    x = d["r_net"].to_numpy(float)
    det = {}
    for k, fn in zip(KEYS, vg.CLUSTERINGS.values()):
        mean, se, _, _, G = vg.cluster_stats(x, fn(d))
        det[k] = float(stats.t.sf(adj(mean / se, G), G - 1))
    b = d.groupby("block")["r_net"].agg(["sum", "count"]).to_numpy(float)
    p = boot_p(b[None, :, 0], b[None, :, 1], rng, B)[0]
    det["boot"] = float(p)
    return max(det.values()), len(b), det


def new_other(tr: pd.DataFrame, ctrl: float, nb: list[pd.DataFrame]) -> bool:
    cfg = vg.GateConfig(n_trials=N_NOW)
    df = vg._prepare(tr, "r_net")
    o = df.sort_values("time")["r_net"].to_numpy()
    h = len(o) // 2
    return bool(o[:h].mean() > 0 and o[h:].mean() > 0 and o.mean() > max(0.0, ctrl)
                and vg._check_plateau(o.mean(), nb, "r_net", cfg)["passed"]
                and all(c["passed"] for c in vg._check_robustness(df, "r_net", cfg).values()))


def _e2e_job(a) -> tuple:
    """整套新規則的通過率：先用便宜的 t 篩，過了才跑自助法、高原與穩健性。"""
    name, frac, m, seed, n = a
    rng = np.random.default_rng([seed, 21, TYPES.index(name), int(frac * 100), m])
    mu = ledger(name)["r_net"].mean() * frac
    base, _ = group_arrays(name)
    blocks, slots = pieces(name)
    lim = (0.005 if len(slots) <= 50 else 0.01) / m
    st = rng.bit_generator.state
    sim = sim_t(name, n, rng, mu)
    z = z_equiv(sim)
    r2 = np.random.default_rng()
    r2.bit_generator.state = st
    srcs = r2.integers(0, len(blocks), (n, len(slots)))
    k = "day" if name in EVENT else "week"
    first = (sim[k][0] >= stats.norm.isf(0.05 / m)).mean()      # 現行第一輪只看 t 的通過率
    ok = 0
    for src in srcs[z >= stats.norm.isf(lim)]:
        S, N = base[src, 0] + mu * base[src, 1], base[src, 1]
        if boot_p(S[None], N[None], rng, 4000)[0] > lim:
            continue
        tr = draw(name, rng, mu, src)
        nb = [draw(name, rng, mu, np.where(rng.random(len(slots)) < 0.6, src, rng.integers(0, len(blocks), len(slots)))) for _ in range(2)]
        ok += new_other(tr, draw(name, rng, 0.0)["r_net"].mean(), nb)
    return name, frac, m, first, ok / n


def e2e() -> pd.DataFrame:
    jobs = [(n, f, m, s, 5000 if f == 0 else 150) for n in TYPES for f in (0.0, 0.5, 1.0) for m in (2, 14) for s in range(4)]
    with ProcessPoolExecutor(4) as ex:
        d = pd.DataFrame(ex.map(_e2e_job, jobs), columns=["type", "true_frac", "configs", "first_round_t_only", "new_rule"])
    return d.groupby(["configs", "true_frac", "type"], sort=False).mean()


def retro() -> pd.DataFrame:
    """鎖定規則後才套回：四個實盤策略與 Upbit K1。只算 p 與穩健性；高原、對照看各自報告。"""
    sizes = {"vegas": (1, 800), "engulf": (21, 2000), "new_listing": (10,), "delist": (12,), "upbit": (2, 4)}
    rng = np.random.default_rng(11)
    rows = []
    for n in TYPES:
        d = ledger(n)
        p, G, det = new_p(n, d, rng)
        lim = 0.005 if G <= 50 else 0.01
        ch = vg._check_robustness(d, "r_net", vg.GateConfig(n_trials=N_NOW))
        o = d["r_net"].to_numpy()
        old = vg._check_cluster_t(d, "r_net", vg.GateConfig(n_trials=N_NOW))
        for m in sizes[n]:
            rows.append(dict(type=n, n=len(d), G=G, mean_r=o.mean(), old_t=old["value"], old_need=old["threshold"], **det, p=p, configs=m, p_family=min(p * m, 1),
                             limit=lim, stat_pass=p * m <= lim, halves=o[: len(o) // 2].mean() > 0 and o[len(o) // 2:].mean() > 0,
                             robust=all(c["passed"] for c in ch.values())))
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 40)
    what = sys.argv[1]
    if what == "size":
        d = size()
        d.to_csv("reports/signals/gate_review_size_20261229.csv", index=False, float_format="%.4f")
        print(d.pivot_table(index=["alpha", "crit", "cluster"], columns="type", values=["ratio", "power_half"], sort=False).round(2).to_string())
    elif what == "gate":
        d = gate()
        d.to_pickle(OUT / "gate_review_gate.pkl")
        num = d.drop(columns=["t1", "t_min"]).groupby(["type", "frac"], sort=False).mean()
        num.to_csv("reports/signals/gate_review_checks_20261229.csv", float_format="%.4f")
        print(num.T.round(2).to_string())
    elif what == "e2e":
        d = e2e()
        d.to_csv("reports/signals/gate_review_e2e_20261229.csv", float_format="%.5f")
        print(d.round(4).to_string())
    elif what == "retro":
        d = retro()
        d.to_csv("reports/signals/gate_review_retro_20261229.csv", index=False, float_format="%.5f")
        print(d.round(4).T.to_string())
    elif what == "boot":
        d = boot()
        d.to_csv("reports/signals/gate_review_boot_20261229.csv", float_format="%.4f")
        print(d.round(4).to_string())
    elif what == "cond":
        d = cond()
        d.to_csv("reports/signals/gate_review_cond_20261229.csv", float_format="%.4f")
        print(d.round(2).to_string())
    elif what == "cv":
        d = cv().astype({k: float for k in ("flip", "wf_t", "wf_years", "cpcv_splits", "cpcv_paths", "pbo")})
        g = d.groupby(["type", "configs", "frac"]).mean()
        g.to_csv("reports/signals/gate_review_cv_20261229.csv", float_format="%.4f")
        print(g.round(2).to_string())
    elif what == "program":
        out = []
        for lab, kw in {"主要（照登記）": {}, "主要，換亂數": dict(seed=4), "同家族優勢打 5～10 折（第一版）": dict(shrink=0.5),
                        "夏普 0.5～1.2": dict(sr_hi=1.2), "每家族最多 14 組": dict(cap=14)}.items():
            p = program(**kw)
            out.append(p.assign(world=lab))
            print("==", lab); print(p.round(3).to_string(index=False))
            print("挑到：", {x: pick(p, x) for x in (0.10, 0.20, 0.30)})
        pd.concat(out).to_csv("reports/signals/gate_review_program_20261229.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
