"""先選強股再等回踩、弱反彈做空、拋物線做空（2026-12-31，只做研究）。規格：docs/prereg/prereg_leader_pullback_20261231.md（凍結）。

CRYPTO_ST_LOCAL=/tmp/cstm python -m research.leader_pullback fetch       # 補美股 1 小時 K
CRYPTO_ST_LOCAL=/tmp/cstm python -m research.leader_pullback [C|S|D|V]   # V 要先照 vegas_live_rules 產生 output/ 的帳本

模擬、成本、資料讀法沿用 ema_pullback。規格沒寫死的地方：
- 「N 天前」從今天往回數：昨天是 1 天前；同值取最近的一天。漲幅用收盤價。
- 每天第一個訊號因止損距離不合而不做時，當天就不再做。止盈價已經比進場價更不利時不做。
- W、P 的對照沿用原單的止盈距離（比例）。P 的「第一根 K」= 幣：UTC 當天第一根 15 分；美股：開盤第一根 1 小時。
- 日線版從隔天開始算止損與出場；隔天開盤跳過止損就用開盤價出。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

from denny_quant.data_cache import data_dir
from research import chart_patterns as m
from research import ema_pullback as ep
from research.crypto_st import LOCAL, in_pool, load, tday, within

DMS, OUT, KEEP = ep.DMS, ep.OUT, ep.KEEP.with_name("leader_pullback")
ADR_MIN, VOL_MIN = 0.05, 1e8
PARAM = {"L": (0.30, 0.20, 0.40), "W": (4, 3, 6), "P": (10, 8, 12)}
FAMILY = {"L": 52, "W": 52, "P": 44, "V": 802}
# 代號 -> (規則, 要不要廣度)
GROUPS = {"CL1": ("L", 0), "CL2": ("L", 1), "CW1": ("W", 0), "CW2": ("W", 1), "CP": ("P", 0),
          "SL1": ("L", 0), "SL2": ("L", 1), "SW1": ("W", 0), "SW2": ("W", 1), "SP": ("P", 0), "DL1": ("L", 0), "DL2": ("L", 1)}
EXIT = {"L": {"span": 9, "maxd": 60}, "W": {"span": 9, "maxd": 60}, "P": {"span": None, "maxd": 5}}
SIDE = {"L": 1, "W": -1, "P": -1}


def lag(x, n=1):
    x = np.asarray(x, float)
    return np.r_[np.full(min(n, len(x)), np.nan), x[:-n]][:len(x)]


class Setup:
    """第 k 天能不能做；全部只用到第 k-1 天。"""

    def __init__(self, d: ep.Daily, turnover):
        self.d = d
        s = pd.Series
        self.adr = lag(s(d.h / d.l - 1).rolling(20).mean())
        self.vol = lag(s(np.asarray(turnover, float)).rolling(20).mean())
        self.runup = np.fmax(lag(d.c / lag(d.c, 21) - 1), lag(d.c / lag(d.c, 63) - 1))
        ago = lambda x, n: lag(s(x).rolling(n).apply(lambda w: np.argmax(w[::-1]) + 1, raw=True))  # 1 = 昨天
        self.hi_ago, self.lo_ago = ago(d.h, 20), ago(-d.l, 10)
        self.lo10 = lag(s(d.l).rolling(10).min())
        c, e9, e21, e50, e150 = (lag(x) for x in (d.c, *(d.ema[n] for n in (9, 21, 50, 150))))
        self.e9, old = e9, np.arange(len(d.c)) >= 150
        with np.errstate(divide="ignore", invalid="ignore"):  # 完全沒波動的標的 ADR = 0
            self.ext = (c / e50 - 1) / self.adr
        self.state = np.where(old, np.where((c > e50) & (c > e150), 1, np.where((c < e50) & (c < e150), -1, 0)), 0)
        self.liquid = self.vol >= VOL_MIN
        self.trend = {"L": (self.state == 1) & (e9 > e21) & (e21 > e50), "W": old & (c < e21) & (e9 < e21) & (e21 < lag(d.ema[21], 6)), "P": old & (self.adr >= ADR_MIN)}

    def select(self, rule: str, p) -> np.ndarray:
        """選股條件（不含回踩）。"""
        x = self.trend[rule] & (self.adr >= ADR_MIN) & self.liquid
        return x & (self.runup >= p) if rule == "L" else x & (self.ext >= p) if rule == "P" else x

    def ready(self, rule: str, p, market: np.ndarray | None) -> np.ndarray:
        x = self.select(rule, PARAM["W"][0] if rule == "W" else p)
        if rule == "L":
            x &= (self.hi_ago >= 3) & (self.hi_ago <= 7)
        if rule == "W":
            x &= (self.lo_ago >= 2) & (self.lo_ago <= p)
        return x if market is None else x & (market == SIDE[rule])


def signals(f: ep.Intra, z: Setup, rule: str, p, market, daily=False) -> pd.DataFrame:
    """at（訊號根）、side、stop（價）、cap（最大止損距離）、tp（價，nan = 沒有）。"""
    ok, k = z.ready(rule, p, market), np.maximum(f.k, 0)
    pre = lambda x: np.r_[np.nan, x[:-1]]
    lv = z.e9[k]
    if rule == "L":
        hit = (f.lo <= lv) & (f.c > lv) & ((f.c >= f.l + 0.6 * (f.h - f.l)) if daily else (f.c > pre(f.h)))
    elif rule == "W":
        hit = (f.hi >= lv) & (f.c < lv) & (f.c < pre(f.l))
    else:
        start = np.r_[True, f.k[1:] != f.k[:-1]]
        hit = (f.c < f.l[np.maximum.accumulate(np.where(start, np.arange(len(start)), 0))]) & ~start
    at = np.flatnonzero(hit & ok[k] & (f.k >= 0))
    at = at[np.unique(f.k[at], return_index=True)[1]]
    kk = f.k[at]
    s = pd.DataFrame({"at": at, "side": SIDE[rule], "stop": f.lo[at] if rule == "L" else f.hi[at], "cap": np.fmin(0.05, 0.5 * z.adr[kk]),
                      "tp": {"L": np.full(len(at), np.nan), "W": z.lo10[kk], "P": z.e9[kk]}[rule]})
    return size(s, f.c[at])


def size(s: pd.DataFrame, e) -> pd.DataFrame:
    """用價格 e 量止損與止盈距離（比例），不合格的丟掉。"""
    risk = s["side"] * (e - s["stop"]) / e
    tpd = (s["side"] * (s["tp"] - e) / e).fillna(100.0)
    return s.assign(risk=risk, tpd=tpd, e=e)[(risk >= ep.RMIN) & (risk <= s["cap"]) & (tpd > 0)].reset_index(drop=True)


# ---------------------------------------------------------------- 模擬

@njit(cache=True)
def sim_close(o, h, l, at, x, e, risk, seq):
    """收盤進場的做多單：從 at+1 根開始看止損，第 x 根開盤出。"""
    n = len(at)
    keep, px, ex, kind = np.zeros(n, np.bool_), np.zeros(n), np.zeros(n, np.int64), np.zeros(n, np.int64)
    free = -1
    for i in range(n):
        if seq and at[i] < free:
            continue
        sp = e[i] * (1 - risk[i])
        p, j, r = o[x[i]], x[i], 0
        for u in range(at[i] + 1, x[i]):
            if l[u] <= sp:
                p, j, r = min(sp, o[u]), u, 1
                break
        if r == 0 and p < sp:  # 出場那根開盤就跳過止損
            r = 1
        keep[i], px[i], ex[i], kind[i] = True, p, j, r
        free = j
    return keep, px, ex, kind


def close_exec(tk, f: ep.Intra, d: ep.Daily, at, risk, seq=True) -> pd.DataFrame:
    at, risk = np.asarray(at, np.int64), np.asarray(risk, float)
    ok = at < len(f.t) - 1
    at, risk = at[ok], risk[ok]
    if not len(at):
        return pd.DataFrame()
    x = np.minimum(d.exit_day(at + 1, np.ones(len(at), np.int64), **EXIT["L"]) + 1, len(f.t) - 1)
    e = f.c[at]
    keep, px, j, kind = sim_close(f.o, f.h, f.l, at, x, e, risk, seq)
    at, risk, e, px, j, kind = (a[keep] for a in (at, risk, e, px, j, kind))
    gross, slip = px / e - 1, ep.SLIP * np.where(kind == 1, 3, 2)
    net = gross - 2 * ep.FEE - slip
    ts = lambda t: pd.to_datetime(t, unit="ms", utc=True)
    return pd.DataFrame({"symbol": tk, "side": 1, "time": ts(f.t[at]), "exit_t": ts(f.t[j]), "t_in": f.t[at], "risk": risk, "tpd": 100.0, "kind": kind,
                         "gross_bp": gross * 1e4, "net_bp": net * 1e4, "r_net": net / risk, "r_slip2": (net - slip) / risk, "hold": (j - at) * 288})


# ---------------------------------------------------------------- 各市場

def coin(sym: str) -> tuple[ep.Daily, Setup]:
    p = LOCAL / "sym4" / f"{sym}_4h.csv.gz"
    x = pd.read_csv(p if p.exists() else data_dir("binance_sym") / f"{sym}_4h.csv.gz")
    d = ep.coin_daily(sym)
    v = (x["close"] * x["volume"]).groupby(x["time"] // DMS).sum()
    assert (v.index == d.key).all()
    return d, Setup(d, v)


def stock(tk: str) -> tuple[ep.Daily, Setup]:
    r = ep.us_daily_raw(tk)
    d = ep.Daily(r["key"], r["open"], r["high"], r["low"], r["close"])
    return d, Setup(d, r["close"] * r["volume"])


def member(sym, d, z, pool) -> np.ndarray:
    """第 k 天在不在池內（成交額夠；幣還要在當月前 100 名）。"""
    if pool is None:
        return z.liquid
    x = pd.DataFrame({"symbol": sym, "t_in": d.key * DMS, "k": np.arange(len(d.key))})
    out = np.zeros(len(d.key), bool)
    out[in_pool(x, pool, 100)["k"]] = True
    return out & z.liquid


def _scan(arg):
    """只用日線：每天的強弱狀態、對照用的名單。"""
    sym, pool = arg
    try:
        d, z = coin(sym) if pool is not None else stock(sym)
    except pd.errors.EmptyDataError:
        return sym, None
    ok = member(sym, d, z, pool)
    t = pd.DataFrame({"key": d.key, "state": z.state})
    for r in "LWP":
        t[r + "0"], t[r + "1"] = z.trend[r], z.select(r, PARAM[r][0])
    return sym, t[ok]


def _run(arg):
    sym, kind, pool, mk = arg
    d, z = coin(sym) if kind == "C" else stock(sym)
    if kind == "C":
        b = load(sym)
        f = ep.coin_frame(b, d)
    else:
        f = ep.us_bars(sym, kind)[0]
        if f is None:
            return {}
    market, ok = mk.reindex(d.key).fillna(0).to_numpy(), member(sym, d, z, pool)
    lo, hi = (int(t.timestamp() * 1000) for t in ep.WIN[kind])
    out = {}
    for g, (rule, br) in GROUPS.items():
        if g[0] != kind:
            continue
        for q, p in enumerate(PARAM[rule]):
            s = signals(f, z, rule, p, market if br else None, kind == "D")
            s = s[ok[f.k[s["at"]]]].reset_index(drop=True)
            if kind == "D":
                s = s[(f.t[s["at"]] >= lo) & (f.t[s["at"]] < hi)]
                r = close_exec(sym, f, d, s["at"], s["risk"]) if len(s) else s
            else:
                i = f.end[s["at"]] if kind == "C" else s["at"].to_numpy() + 1
                src, tt = (b.o, b.t) if kind == "C" else (f.o, f.t)
                s, i = s[i < len(tt)].reset_index(drop=True), i[i < len(tt)]
                s = size(s.assign(t_in=tt[i], i=i), src[i])
                s = s[(s["t_in"] >= lo) & (s["t_in"] < hi)]
                r = run_orders(sym, kind, d, b if kind == "C" else f, s, rule) if len(s) else s
            if len(r):
                out[g, q] = r
    return out


def run_orders(sym, kind, d, x, s, rule, seq=True) -> pd.DataFrame:
    """s：t_in、side、risk、tpd（美股另要 i）。"""
    kw = EXIT[rule]
    if kind == "C":
        od = pd.DataFrame({"symbol": sym, "t_in": s["t_in"], "side": s["side"], "risk": s["risk"], "tp": s["tpd"]})
        od["t_out"] = ep.coin_out(x, d, od["t_in"], od["side"], **kw)
        r = m.execute(sym, od, x, seq=seq)
    else:
        r = ep.us_exec(sym, x, d, s["i"], s["side"], s["risk"], seq, tp=s["tpd"], **kw)
    if len(r):  # 對照要用到原單的止盈距離
        r["tpd"] = r[["t_in"]].merge(s[["t_in", "tpd"]].drop_duplicates("t_in"), on="t_in", how="left")["tpd"].to_numpy() if seq else np.nan
    return r


def _ctl(arg):
    sym, kind, jobs = arg
    d, _ = coin(sym) if kind == "C" else stock(sym)
    x = load(sym) if kind == "C" else ep.us_bars(sym, kind)[0]
    if x is None:
        return []
    out = []
    for key, s in jobs:
        i = np.searchsorted(x.t, s["t_in"])
        ok = (i > 0) & (i < len(x.t))
        ok &= x.t[np.minimum(i, len(x.t) - 1)] == s["t_in"].to_numpy()
        if kind == "C":
            ok &= x.real[np.minimum(i, len(x.t) - 1)]
        s = s.assign(i=i)[ok]
        if not len(s):
            continue
        r = close_exec(sym, x, d, s["i"], s["risk"], seq=False) if kind == "D" else run_orders(sym, kind, d, x, s, GROUPS[key[0]][0], seq=False)
        if len(r):
            out.append((key, r[["symbol", "side", "time", "exit_t", "r_net"]]))
    return out


def controls(g: str, tr: pd.DataFrame, lists: dict, seed: int) -> list[pd.DataFrame]:
    """同時間換池內另一檔。lists[規則 + '0'／'1'][日] = 名單。"""
    rng, rule, t = np.random.default_rng(seed), GROUPS[g][0], pd.to_datetime(tr["t_in"], unit="ms")
    if g[0] == "S":
        t = t.dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    day = ((t.dt.normalize() - pd.Timestamp(0)) // pd.Timedelta("1D")).to_numpy()
    out = []
    for j in "01":
        rows = []
        for s, k, side, risk, tpd, ti in zip(tr["symbol"], day, tr["side"], tr["risk"], tr["tpd"], tr["t_in"]):
            c = [x for x in lists[rule + j].get(k, ()) if x != s]
            if c:
                rows += [(x, ti, side, risk, tpd) for x in rng.choice(c, 5)]
        out.append(pd.DataFrame(rows, columns=["symbol", "t_in", "side", "risk", "tpd"]))
    return out


def scan_all(kind: str, ex):
    if kind == "C":
        pool, syms = m.universe()
    else:
        pool, syms = None, [p.name[:-10] for p in sorted(data_dir("yahoo_us").glob("*_1d.csv.gz"))]
    t = pd.concat([x.assign(symbol=s) for s, x in ex.map(_scan, [(s, pool) for s in syms], chunksize=8) if x is not None and len(x)])
    g = t.groupby("key")["state"]
    mk = np.sign(g.apply(lambda x: (x == 1).sum() - (x == -1).sum()))
    return pool, sorted(t["symbol"].unique()), t, mk


def run(kind: str, ex):
    from research.validation_gate import GateConfig, evaluate
    pool, syms, t, mk = scan_all(kind, ex)
    if kind == "S":
        first = int(ep.WIN["S"][0].timestamp()) // 86_400
        syms = sorted(t[t["key"] >= first]["symbol"].unique())
    lists = {r + j: t[t[r + j]].groupby("key")["symbol"].apply(list).to_dict() for r in "LWP" for j in "01"}
    parts: dict = {}
    for out in ex.map(_run, [(s, kind, pool, mk) for s in syms], chunksize=4):
        for k, d in out.items():
            parts.setdefault(k, []).append(d)
    tr = {k: within(pd.concat(v, ignore_index=True), ep.WIN[kind]).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
    by: dict = {}
    for z, g in enumerate(GROUPS):
        if g[0] == kind and (g, 0) in tr:
            for j, c in enumerate(controls(g, tr[g, 0], lists, 20261231 + z)):
                for s, x in c.groupby("symbol"):
                    by.setdefault(s, []).append(((g, j), x))
    co: dict = {}
    for res in ex.map(_ctl, [(s, kind, v) for s, v in by.items()], chunksize=4):
        for k, d in res:
            co.setdefault(k, []).append(d)
    co = {k: pd.concat(v, ignore_index=True) for k, v in co.items()}
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    empty = pd.DataFrame({"symbol": [], "side": [], "time": pd.to_datetime([], utc=True), "exit_t": pd.to_datetime([], utc=True), "r_net": []})
    rows, gates, years, slices = [], [], [], []
    KEEP.mkdir(parents=True, exist_ok=True)
    for g, (rule, _) in GROUPS.items():
        if g[0] != kind:
            continue
        ctl = [co.get((g, j), empty) for j in (0, 1)]
        for q, p in enumerate(PARAM[rule]):
            x = ep.row(tr.get((g, q), empty), ctl if not q else [empty, empty])
            x["ctl_trend"], x["ctl_select"] = x.pop("ctl_day", np.nan), x.pop("ctl_swap", np.nan)
            d = tr.get((g, q), empty)
            rows.append({"cfg": g, "param": p, "role": "nb" if q else "main"} | x | {"months": d["time"].dt.strftime("%Y-%m").nunique(), "symbols": d["symbol"].nunique()})
        if (g, 0) not in tr:
            gates.append({"cfg": g, "verdict": "沒有交易"})
            continue
        d = tr[g, 0]
        d.to_csv(KEEP / f"{g}.csv.gz", index=False, float_format="%.6g")
        res = evaluate(d[c + ["r_slip2"]], random_baseline=[x for x in ctl if len(x)], cfg=GateConfig(family_trials=FAMILY[rule], risk=0.003),
                       neighbors=[tr.get((g, q), empty)[c] for q in (1, 2)])
        fp = res["checks"]["family_p"]
        gates.append({"cfg": g, "n": len(d), "r_net": d["r_net"].mean(), "raw_p": fp["p"], "family_p": fp["value"], "failed": " ".join(res["failed"]),
                      "skipped": " ".join(res["skipped"]), "verdict": res["ledger_verdict"]})
        years += [{"cfg": g, "year": y, "n": len(x), "win": (x["r_net"] > 0).mean(), "r_net": x["r_net"].mean(), "r_sum": x["r_net"].sum()}
                  for y, x in d.groupby(d["time"].dt.year)]
        cut = {"止損 ≤1.65%": d["risk"] <= 0.0165, "止損 >1.65%": d["risk"] > 0.0165}
        if kind == "S":  # 1 小時 K：第一根收盤後進場 = 10:30
            h = d["time"].dt.tz_convert("America/New_York")
            am = h.dt.hour * 60 + h.dt.minute <= 630
            cut |= {"10:30 以前進場": am, "10:30 以後進場": ~am}
        slices += [{"cfg": g, "slice": n, "n": int(w.sum()), "r_net": d["r_net"][w].mean(), "t": tday(d[w]) if w.sum() > 1 else np.nan} for n, w in cut.items()]
    return {"summary": rows, "gate": gates, "yearly": years, "slices": slices}


# ---------------------------------------------------------------- 套在實盤維加斯

def vegas(ex) -> pd.DataFrame:
    """V1、V2：進場當下（訊號收盤）用前一天的日線狀態。先在原帳本標記，再各自重組帳本。"""
    from research.pit_backtest import book
    from research.validation_gate import GateConfig, family_p
    from research.filter_compare import flags
    from research.vegas_live_rules import load as load_v
    v = load_v()
    f = flags(v)
    live = ~(f["adv"] | f["fund"] | f["breadth"])
    _, _, _, mk = scan_all("C", ex)
    day = v["time"].dt.floor("D").astype("datetime64[ns, UTC]").astype("int64") // (86_400 * 10**9)
    state = np.zeros(len(v))
    for s, i in v.groupby("symbol").indices.items():
        try:
            d, z = coin(s)
        except FileNotFoundError:
            state[i] = np.nan
            continue
        state[i] = pd.Series(z.state, d.key).reindex(day.iloc[i]).to_numpy()
    mkt = mk.reindex(day).to_numpy()
    keep = {"V1": state == v["side"], "V2": mkt == v["side"]}
    print("維加斯沒有日線狀態的筆數", int(np.isnan(state).sum()), "沒有廣度", int(np.isnan(mkt).sum()))

    def sharpe(b):
        x = b.groupby(b["exit_t"].dt.floor("D"))["r_net"].sum().mul(0.003)
        x = x.reindex(pd.date_range(x.index[0], x.index[-1], freq="D"), fill_value=0)
        return x.mean() / x.std() * np.sqrt(365), x

    rows = []
    # 廣度要有每月幣池才算得出來（2022 起），所以 V2 只和同一段期間的實盤比
    for g, w in keep.items():
        base = live & (np.ones(len(v), bool) if g == "V1" else ~np.isnan(mkt))
        b0 = book(v.assign(_m=base), "_m")
        s0, _ = sharpe(b0)
        rows.append({"cfg": f"實盤（{g} 期間）", "n": len(b0), "r_net": b0["r_net"].mean(), "sharpe": s0, "r_sum": b0["r_net"].sum(), "dd_r": (b0["r_net"].cumsum().cummax() - b0["r_net"].cumsum()).max()})
        b = book(v.assign(_m=base & w), "_m")
        k = v.assign(_w=w)[["symbol", "interval", "side", "time", "_w"]]
        a = b0.merge(k, on=["symbol", "interval", "side", "time"], how="left", validate="1:1")
        on, off = a[a["_w"]], a[~a["_w"]]
        # 差的 p：每筆減掉另一邊的平均再加權，等同「留下 − 擋掉」的均值，沿用家族 p 的分群
        n1, n0, n = len(on), len(off), len(a)
        y = np.where(a["_w"], (a["r_net"] - on["r_net"].mean()) * n / n1, -(a["r_net"] - off["r_net"].mean()) * n / n0) + on["r_net"].mean() - off["r_net"].mean()
        fp = family_p(a.assign(dif=y), FAMILY["V"], GateConfig(family_trials=FAMILY["V"]), "dif")
        half = a["time"].sort_values().iloc[n // 2]
        hs = [on[h(on["time"])]["r_net"].mean() - off[h(off["time"])]["r_net"].mean() for h in (lambda t: t < half, lambda t: t >= half)]
        s1, _ = sharpe(b)
        rows.append({"cfg": g, "n": len(b), "r_net": b["r_net"].mean(), "sharpe": s1, "r_sum": b["r_net"].sum(), "dd_r": (b["r_net"].cumsum().cummax() - b["r_net"].cumsum()).max(),
                     "kept_r": on["r_net"].mean(), "blocked_n": n0, "blocked_r": off["r_net"].mean(), "raw_p": fp["p"], "family_p": fp["value"], "diff_h1": hs[0], "diff_h2": hs[1],
                     **{f"{nm}_{'多' if sd > 0 else '空'}": x[x["side"] == sd]["r_net"].mean() for nm, x in (("留", on), ("擋", off)) for sd in (1, -1)},
                     "pass": bool(fp["value"] <= 0.025 and min(hs) > 0 and s1 > s0)})
    return pd.DataFrame(rows)


def main(argv: list[str]) -> None:
    with ProcessPoolExecutor(4) as ex:
        if argv == ["fetch"]:
            _, _, t, _ = scan_all("S", ex)
            tks = sorted(t[t["key"] >= int(ep.WIN["S"][0].timestamp()) // 86_400]["symbol"].unique())
            with ThreadPoolExecutor(4) as th:
                list(th.map(ep.fetch_1h, tks))
            print(len(tks), "檔")
            return
        KEEP.mkdir(parents=True, exist_ok=True)
        for k in argv or list("CSDV"):
            if k == "V":
                x = vegas(ex)
                x.to_csv(OUT / "leader_pullback_vegas_20261231.csv", index=False, float_format="%.5g")
                print(x.round(3).to_string(index=False))
                continue
            for nm, d in run(k, ex).items():
                pd.DataFrame(d).to_csv(KEEP / f"part_{nm}_{k}.csv", index=False, float_format="%.5g")
    for nm in ("summary", "gate", "yearly", "slices"):
        ps = [p for k in "CSD" if (p := KEEP / f"part_{nm}_{k}.csv").exists()]
        if ps:
            d = pd.concat([pd.read_csv(p) for p in ps])
            d.to_csv(OUT / f"leader_pullback_{nm}_20261231.csv", index=False)
            if nm != "yearly":
                print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
