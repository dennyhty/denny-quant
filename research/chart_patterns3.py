"""短線第三輪：1 小時以上 K 線、最長抱 72 小時（2026-12-31，只做研究）。規格：docs/prereg/prereg_chart_patterns3_20261231.md（凍結）。

CRYPTO_ST_LOCAL=/tmp/cstm python -m research.chart_patterns3 [SYM ...]   # 給幣名 = 試跑（廣度仍用全部幣），不寫報告

模擬、成本、關卡沿用第一輪 chart_patterns.py；資料是第二輪合併好的每月前 100 名。
規格沒寫死的地方（取最直接的讀法）：
- ATR、容許誤差都用訊號 K 收盤時的值；量度目標上限 = 訊號收盤到止盈價最多 3 倍（訊號收盤到止損價）。
- TL：「同一條線」= 同一對連線的轉折；跨度 = 第一到最後碰點。
- CU：柄 = R2 後到這根（含），回檔從 R2 量；收盤第一次越過杯緣才算。
- W3：同方向有更新的 (L0,H1) 就換掉舊的；進場要在確認根之後；第一次收盤與回檔都符合就用掉這個 H1。
- DF：止損的日 ATR 含訊號當天。PS：「過去 5 天」= 含當天 5 根；創新高 = 最高價超過上一次做過的那段暴漲的最高價。
- 廣度：幣要有至少 72 根真實 1 小時 K、當根也是真實的；月份用進場時間。BT/BW 事件 = 同一個進場時間。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from research import chart_patterns as m
from research.crypto_st import DAY, LOCAL, in_pool, load, within

HOLD = 864  # 72 小時（5 分根數）
HMS = 12 * m.STEP
TF = {"1h": 12, "4h": 48}
# (規則, 週期) -> (主參數, 鄰居, 鄰居)
GROUPS = {("TL", "1h"): (2.0, 1.5, 2.5), ("TL", "4h"): (2.0, 1.5, 2.5), ("CU", "1h"): (3.0, 2.5, 4.0), ("CU", "4h"): (3.0, 2.5, 4.0),
          ("WK", "1h"): (3.0, 2.0, 4.0), ("W3", "1h"): (3.0, 2.5, 4.0), ("W3", "4h"): (3.0, 2.5, 4.0), ("DF", "1d"): (2.0, 1.5, 3.0),
          ("PS", "1d"): (0.5, 0.3, 0.75), ("BT", "1h"): (0.2, 0.15, 0.25), ("BW", "1h"): (0.05, 0.03, 0.10)}
FAMILY = {"TL": 61, "CU": 61, "WK": 61, "W3": 32, "DF": 23, "PS": 23, "BT": 12, "BW": 12}
BREADTH = ("BT", "BW")
_CONTROLS, _GATE = m.controls, m.gate


# ---------------------------------------------------------------- 訊號核心（列格式同第一輪）

@njit(cache=True)
def tl_sig(o, h, l, c, q, atr, k):
    """斜趨勢線突破。s=+1 下降壓力線做多，s=-1 上升支撐線做空。"""
    pi, pp, pt, pc = m.zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    used = {-1}
    big = 1_000_000
    idx = np.zeros(len(pi), np.int64)
    n, first = 0, 0
    for t in range(len(c)):
        while n < len(pc) and pc[n] <= t:
            n += 1
        while first < n and pi[first] <= t - 200:
            first += 1
        a = atr[t]
        if not a > 0:
            continue
        for z in range(2):
            s = 1 if z == 0 else -1
            nh = 0
            for j in range(first, n):
                if pt[j] == s:
                    idx[nh] = j
                    nh += 1
            if nh < 3:
                continue
            best, bcnt, bspan = -1, 0, 0
            for x in range(nh - 1):
                ia = idx[x]
                for y in range(x + 1, nh):
                    ib = idx[y]
                    va, vb = s * pp[ia], s * pp[ib]
                    if not vb <= va - 0.5 * a:
                        continue
                    slope = (vb - va) / (pi[ib] - pi[ia])
                    if not s * c[t] > va + slope * (t - pi[ia]) + 0.3 * a or ia * big + ib in used:
                        continue
                    cnt, p0, p1 = 0, -1, -1
                    for w in range(nh):
                        e = idx[w]
                        if abs(s * pp[e] - (va + slope * (pi[e] - pi[ia]))) <= 0.3 * a:
                            cnt += 1
                            p1 = pi[e]
                            if p0 < 0:
                                p0 = pi[e]
                    if cnt < 3 or t - p0 < 40 or cnt < bcnt or (cnt == bcnt and p1 - p0 <= bspan):
                        continue
                    clean = True
                    for u in range(t - 1, p0, -1):
                        if s * c[u] > va + slope * (u - pi[ia]) + 0.3 * a:
                            clean = False
                            break
                    if clean:
                        best, bcnt, bspan = ia * big + ib, cnt, p1 - p0
            if best >= 0:
                used.add(best)
                stop = l[t - 9:t + 1].min() - 0.1 * a if s > 0 else h[t - 9:t + 1].max() + 0.1 * a
                out.append((float(t), float(s), stop, np.nan, np.nan, np.nan, 2.0))
    return out


@njit(cache=True)
def cu_sig(o, h, l, c, q, atr, k):
    """杯柄。s=+1 多；s=-1 倒杯柄做空。"""
    pi, pp, pt, pc = m.zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    live = np.zeros(len(pi), np.bool_)  # 等突破的 R2
    n, first = 0, 0
    for t in range(len(c)):
        while n < len(pc) and pc[n] <= t:
            live[n] = True
            n += 1
        while first < n and t - pi[first] > 100:
            first += 1
        a = atr[t]
        if not a > 0:
            continue
        for z in range(2):
            s = 1 if z == 0 else -1
            hi, lo = (h, l) if z == 0 else (l, h)  # 乘上 s 後：hi 是順向極值、lo 是反向極值
            for j in range(n - 1, first - 1, -1):
                if not (live[j] and pt[j] == s):
                    continue
                p2, v2 = pi[j], s * pp[j]
                if t - p2 < 5:
                    continue
                hl = np.inf
                for u in range(p2 + 1, t + 1):
                    hl = min(hl, s * lo[u])
                u, mx, bot, at = p2 - 1, -np.inf, np.inf, p2
                fired = False
                for i in range(j - 2, -1, -2):
                    p1, v1 = pi[i], s * pp[i]
                    if p2 - p1 > 200:
                        break
                    while u > p1:
                        mx = max(mx, s * hi[u])
                        if s * lo[u] < bot:
                            bot, at = s * lo[u], u
                        u -= 1
                    if mx >= v2:
                        break
                    w = p2 - p1
                    rim = min(v1, v2)
                    depth = rim - bot
                    if not (w >= 30 and abs(v1 - v2) <= a and mx < rim and 0.25 <= (at - p1) / w <= 0.75 and depth >= 4 * a):
                        continue
                    level = max(v1, v2) + 0.1 * a
                    if not (t - p2 <= 0.5 * w and 0.2 * depth <= v2 - hl <= 0.5 * depth and s * c[t] > level):
                        continue
                    early = False
                    for e in range(p2 + 1, t):
                        if s * c[e] > level:
                            early = True
                    if early:
                        continue
                    out.append((float(t), float(s), s * (hl - 0.1 * a), np.nan, np.nan, depth, np.nan))
                    live[j] = False
                    fired = True
                    break
                if fired:
                    break  # 同一根同方向只做一次
    return out


@njit(cache=True)
def w3_sig(o, h, l, c, q, atr, k):
    """1-2-3 回檔順勢。s=+1 多（L0、H1、L2），s=-1 鏡像。"""
    pi, pp, pt, pc = m.zigzag(h, l, c, atr, k)
    out = [(0.0,) * 7][:0]
    pend = np.full(2, -1)
    low, top = np.zeros(2), np.zeros(2)
    n = 0
    for t in range(len(c)):
        while n < len(pc) and pc[n] <= t:
            if n >= 1:
                z = 0 if pt[n] > 0 else 1
                s = 1.0 if z == 0 else -1.0
                pend[z] = n
                low[z], top[z] = np.inf, -np.inf
                for u in range(pi[n] + 1, t):
                    low[z] = min(low[z], l[u] if z == 0 else -h[u])
                    top[z] = max(top[z], h[u] if z == 0 else -l[u])
            n += 1
        for z in range(2):
            j = pend[z]
            if j < 0:
                continue
            s = 1.0 if z == 0 else -1.0
            if t > pi[j]:
                low[z] = min(low[z], l[t] if z == 0 else -h[t])
                top[z] = max(top[z], h[t] if z == 0 else -l[t])
            h1, l0, a = s * pp[j], s * pp[j - 1], atr[t]
            ret = (h1 - low[z]) / (h1 - l0)
            if top[z] > h1 or ret > 0.618:
                pend[z] = -1
                continue
            if t > pc[j] and a > 0 and ret >= 0.382 and s * c[t] >= low[z] + 1.5 * a:
                pend[z] = -1
                if h1 - l0 >= 6 * a:
                    out.append((float(t), s, s * (low[z] - 0.25 * a), np.nan, s * (low[z] + h1 - l0), np.nan, np.nan))
    return out


def wk_sig(f: m.Frame, mult: float) -> np.ndarray:
    """每週第一次收盤突破上週高低點。週一 00:00 UTC 起算（1970-01-05 是週一）。"""
    week = (f.t - 4 * 24 * HMS) // (7 * 24 * HMS)
    g = pd.DataFrame({"w": week, "h": f.h, "l": f.l, "real": f.real}).groupby("w").agg(
        h=("h", "max"), l=("l", "min"), n=("real", "sum"))
    prev = g[g["n"] == 168].copy()
    prev.index += 1
    out = []
    for side, hit in ((1, f.c > prev["h"].reindex(week).to_numpy()), (-1, f.c < prev["l"].reindex(week).to_numpy())):
        k = np.flatnonzero(hit)
        for t in k[np.unique(week[k], return_index=True)[1]]:
            if f.atr[t] > 0:
                out.append((t, side, np.nan, mult * f.atr[t], np.nan, np.nan, 2.0))
    return m.rows_of(sorted(out))


def day_atr(d: m.Frame) -> np.ndarray:
    pc = np.r_[np.nan, d.c[:-1]]
    tr = np.fmax(d.h - d.l, np.fmax(np.abs(d.h - pc), np.abs(d.l - pc)))
    return pd.Series(tr).rolling(14).mean().to_numpy()


def df_sig(d: m.Frame, mult: float) -> np.ndarray:
    atr, rng = day_atr(d), d.h - d.l
    big = (rng >= 1.5 * np.r_[np.nan, atr[:-1]]) & (d.q >= mult * pd.Series(d.q).rolling(14).mean().shift(1).to_numpy()) & d.real
    side = np.where(d.c >= d.h - 0.15 * rng, 1, np.where(d.c <= d.l + 0.15 * rng, -1, 0))
    return m.rows_of([(k, side[k], np.nan, 0.5 * atr[k], np.nan, np.nan, 2.0) for k in np.flatnonzero(big & (side != 0))])


def ps_sig(d: m.Frame, gain: float) -> np.ndarray:
    """暴漲後第一次收盤跌破前一天低點做空。"""
    atr, out = day_atr(d), []
    armed, peak = -10, -np.inf  # armed = 最近一次合格暴漲日；peak = 上一次做過的那段最高價
    for t in range(5, len(d.c)):
        if d.c[t] / d.c[t - 5] - 1 >= gain and d.h[t] > peak:
            armed = t
        if t - armed <= 4 and d.real[t] and d.c[t] < d.l[t - 1]:
            peak = d.h[max(armed - 5, 0):t + 1].max()
            armed = -10
            if atr[t] > 0:
                out.append((t, -1, np.nan, atr[t], np.nan, np.nan, 2.0))
    return m.rows_of(out)


# ---------------------------------------------------------------- 廣度（跨幣）

def flags(b: m.Bars) -> pd.DataFrame:
    """每根已收的 1 小時 K：收盤是否高於自己的 72 小時 EMA。只留有效的（當根有資料、累計 >= 72 根）。"""
    f = m.Frame(b, 12)
    ok = f.real & (np.cumsum(f.real) >= 72)
    up = f.c > pd.Series(f.c).ewm(span=72, adjust=False).mean().to_numpy()
    return pd.DataFrame({"hour": f.t[ok] // HMS, "up": up[ok]})


def breadth(fl: dict[str, pd.DataFrame], pool: pd.DataFrame, top: int = 100, min_n: int = 30) -> pd.Series:
    """index = 小時編號（開盤時間 // 1 小時），連續；成員用收盤時刻（= 進場時間）的月份。"""
    d = pd.concat([x.assign(symbol=s) for s, x in fl.items()], ignore_index=True)
    d = in_pool(d.assign(t_in=(d["hour"] + 1) * HMS), pool, top)
    g = d.groupby("hour")["up"].agg(["mean", "count"])
    b = g["mean"].where(g["count"] >= min_n)
    return b.reindex(np.arange(b.index[0], b.index[-1] + 1))


def triggers(br: pd.Series) -> dict[str, pd.DataFrame]:
    """BT／BW 各參數的觸發表（t_in = 下一小時開盤毫秒，side）。"""
    x, hours, e = br.to_numpy(float), br.index.to_numpy(), 1e-9
    out = {}
    for rule in BREADTH:
        for p in GROUPS[rule, "1h"]:
            rows = []
            for side in (1, -1):
                y = x if side > 0 else 1 - x  # 做空就把廣度倒過來看
                armed = rule == "BT"
                for i, v in enumerate(y):
                    if rule == "BT":
                        if v <= p + e:
                            armed = True
                        if armed and v >= 1 - p - e and (y[max(i - 48, 0):i] <= p + e).any():
                            rows.append(((hours[i] + 1) * HMS, side))
                            armed = False
                    else:
                        if v >= 0.2 - e:
                            armed = True
                        if armed and v <= p + e:
                            rows.append(((hours[i] + 1) * HMS, side))
                            armed = False
            out[m.key(rule, "1h", p)] = pd.DataFrame(sorted(rows), columns=["t_in", "side"])
    return out


# ---------------------------------------------------------------- 單幣訊號

def cap3(r: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """量度目標超過 3R（以訊號收盤量）改成 3R。CU 用價距欄、W3 用價位欄。"""
    r = r.copy()
    side, risk = r[:, 1], r[:, 1] * (ref - r[:, 2])
    r[:, 5] = np.minimum(r[:, 5], 3 * risk)  # nan 仍是 nan
    far = side * (r[:, 4] - ref) > 3 * risk
    r[far, 4] = (ref + side * 3 * risk)[far]
    return r


def _table(b, f, r, rmax: float = 0.08) -> pd.DataFrame:
    k = r[:, 0].astype(np.int64)
    return m.table(b, f.end[k], f.end[k] + HOLD, f.c[k], r, rmax=rmax)


def signals(b: m.Bars, trig: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    fr, d, out = {n: m.Frame(b, k) for n, k in TF.items()}, m.Frame(b, DAY), {}
    for (rule, tf), ps in GROUPS.items():
        for p in ps:
            k = m.key(rule, tf, p)
            if rule in BREADTH:
                if trig is None:
                    continue
                f, tg = fr["1h"], trig[k]
                i = (tg["t_in"].to_numpy(np.int64) - HMS - f.t[0]) // HMS
                ok = (i >= 0) & (i < len(f.c))
                ok[ok] = f.real[i[ok]] & (f.atr[i[ok]] > 0)
                r = np.full((ok.sum(), 7), np.nan)
                r[:, 0], r[:, 1] = i[ok], tg["side"].to_numpy(float)[ok]
                r[:, 3], r[:, 6] = 4 * f.atr[i[ok]], 3.0
                out[k] = _table(b, f, r)
            elif rule == "DF":
                out[k] = _table(b, d, df_sig(d, p))
            elif rule == "PS":
                out[k] = _table(b, d, ps_sig(d, p), rmax=0.30)
            elif rule == "WK":
                out[k] = _table(b, fr[tf], wk_sig(fr[tf], p))
            else:
                f = fr[tf]
                r = m.rows_of({"TL": tl_sig, "CU": cu_sig, "W3": w3_sig}[rule](*f.arr, p))
                if rule != "TL":
                    r = cap3(r, f.c[r[:, 0].astype(np.int64)])
                out[k] = _table(b, f, r)
    return out


# ---------------------------------------------------------------- 對照與關卡（只有 BT／BW 不同）

def controls(name: str, tr: pd.DataFrame, seed: int) -> list[pd.DataFrame]:
    """BT／BW 的對照二：同一事件（同一進場時間）的單一起挪同樣天數。"""
    one, two = _CONTROLS(name, tr, seed)
    if name.split("|")[0] in BREADTH:
        rng = np.random.default_rng(seed + 1000)
        ev = pd.factorize(tr["t_in"])[0]
        sh = rng.choice(np.r_[-30:0, 1:31], (ev.max() + 1, 5))[ev].ravel() * DAY * m.STEP
        base = tr["t_in"].to_numpy().repeat(5)
        two["t_in"] = base + sh
        two["t_out"] = two["t_in"] + tr["plan"].to_numpy().repeat(5) * m.STEP
    return [one, two]


def gate(rule: str, mains: list[pd.DataFrame], ctl: list[pd.DataFrame]) -> dict:
    if rule in BREADTH:
        from research.validation_gate import GateConfig, evaluate
        c = ["symbol", "side", "time", "exit_t", "r_net"]
        main = mains[0][c + ["r_slip2"]].assign(event=mains[0]["time"].astype(str))
        return evaluate(main, random_baseline=ctl, cfg=GateConfig(family_trials=FAMILY[rule], risk=0.003), neighbors=[x[c] for x in mains[1:]])
    return _GATE(rule, mains, ctl)


# ---------------------------------------------------------------- 流程

def _flags(sym: str) -> tuple[str, pd.DataFrame]:
    return sym, flags(load(sym))


def _coin(arg) -> dict[str, pd.DataFrame]:
    sym, pool, trig = arg
    b, out = load(sym), {}
    for k, s in signals(b, trig).items():
        od = m.within_ms(m.to_orders(sym, b, s))
        top = 10 if k.split("|")[0] in BREADTH else 100
        d = m.execute(sym, in_pool(od, pool, top), b) if len(od) else od
        if len(d):
            out[k] = d
    return out


def main(argv: list[str]) -> None:
    pool, syms = m.universe()
    m.GROUPS, m.FAMILY, m.controls, m.gate = GROUPS, FAMILY, controls, gate
    m.KEEP = Path("output/chart_patterns3")
    m.OUT = m.KEEP / "tables"
    m.OUT.mkdir(parents=True, exist_ok=True)
    every = [s for s in sorted(pool["symbol"].unique()) if (LOCAL / f"{s}.npz").exists()]  # 廣度不需要資金費用
    with ProcessPoolExecutor(4) as ex:
        br = breadth(dict(ex.map(_flags, every, chunksize=4)), pool)
        trig = triggers(br)
        parts: dict[str, list] = {}
        for r in ex.map(_coin, [(s, pool, trig) for s in argv or syms], chunksize=4):
            for k, d in r.items():
                parts.setdefault(k, []).append(d)
        tr = {k: pd.concat(v, ignore_index=True).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
        if argv:
            for (rule, tf), ps in GROUPS.items():
                for p in ps:
                    d = tr.get(m.key(rule, tf, p))
                    print(m.key(rule, tf, p), 0 if d is None else (len(d), round(d["r_net"].mean(), 3), d["kind"].value_counts().to_dict()))
            return
        m.evaluate_all(tr, list(GROUPS), ex, "rules")
    for nm in ("summary", "gate", "yearly"):
        (m.OUT / f"chart_patterns_{nm}_20261231.csv").replace(Path("reports/signals") / f"chart_patterns3_{nm}_20261231.csv")
    br.rename("breadth").to_csv(m.KEEP / "breadth.csv.gz")
    rows = []  # 事件／分群數
    for rule, tf in GROUPS:
        if rule not in ("DF", "PS", *BREADTH):
            continue
        for p in GROUPS[rule, tf]:
            k = m.key(rule, tf, p)
            d = within(tr[k], m.FULL) if k in tr else pd.DataFrame(columns=["time", "side", "symbol"])
            t = pd.to_datetime(d["time"], utc=True)
            rows.append({"cfg": k, "trades": len(d), "events": t.nunique(), "day_side": len(d.assign(x=t.dt.floor("D"))[["x", "side"]].drop_duplicates()),
                         "months": t.dt.strftime("%Y-%m").nunique(), "symbols": d["symbol"].nunique(),
                         "triggers": len(m.within_ms(trig[k])) if rule in BREADTH else np.nan})
    pd.DataFrame(rows).to_csv("reports/signals/chart_patterns3_clusters_20261231.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
