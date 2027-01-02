"""收斂三角跌破做空、3 日線空頭吞噬（2027-01-02，只做研究）。規格：docs/prereg/prereg_triangle_engulf_20270102.md（凍結）。

CRYPTO_ST_LOCAL=/tmp/cstm python -m research.triangle_engulf [TC TU EC EU]   # /tmp/cstm/sym4 = binance_sym 的 4h K 複本（沒有就讀共用快取）

規格沒寫死的地方（取最直接的讀法）：
- 止損距離在訊號收盤量一次、實際進場價再量一次；不合就不做，那個訊號作廢。
- 幣的 4h K 有缺：三角只看真實的根（缺的直接接起來），持倉中缺超過 1 天就在缺口前最後一根開盤出場。
- 3 日 K 只用滿 3 天的；幣要 18 根 4h 都在。
- 對照二的「池內另一檔」要在同一個進場時間有 K。
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from denny_quant.data_cache import data_dir
from research import chart_patterns as m
from research.crypto_st import LOCAL, cs, in_pool, tday, within
from research.ema_pullback import us_bars, us_pool

H = 3_600_000
DMS = 24 * H
OUT, KEEP = Path("reports/signals"), Path("output/triangle_engulf")
END = m.FULL[1]
WIN = {"TC": (pd.Timestamp("2020-01-01", tz="UTC"), END), "TU": (pd.Timestamp("2024-02-02", tz="UTC"), END),
       "EC": (pd.Timestamp("2020-01-01", tz="UTC"), END), "EU": (pd.Timestamp("2014-01-01", tz="UTC"), END)}
FAMILY = {"T": 76, "E": 102}
# T：(zigzag, 止盈 R)；E：(高檔根數, 止盈 R)。第一個是主設定
CFG = {"T": [(2.0, 5.0), (2.0, 3.0), (2.0, 8.0), (1.5, 5.0), (2.5, 5.0)], "E": [(10, 2.0), (10, 1.5), (10, 3.0), (5, 2.0), (20, 2.0)]}
RISK = {"TC": (0.01, 0.15), "TU": (0.005, 0.10), "EC": (0.02, 0.40), "EU": (0.01, 0.20)}
MAXMS = 30 * DMS
FEE, SLIP = 5e-4, 3e-4
NOT_COIN = {"USDCUSDT", "BUSDUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT"}
INDEX = ("QQQ", "SPY")
COLS = ["symbol", "side", "time", "exit_t", "r_net"]


def atr(h, l, c, n) -> np.ndarray:
    pc = np.r_[np.nan, c[:-1]]
    return pd.Series(np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))).rolling(n).mean().to_numpy()


@njit(cache=True)
def tri(h, l, c, a_, k):
    """三角末端跌破。回傳 (訊號根, 止損價)。"""
    pi, pp, pt, pc = m.zigzag(h, l, c, a_, k)
    out = [(0, 0.0)][:0]
    n, j = 0, -1
    for t in range(len(c)):
        while n < len(pc) and pc[n] <= t:
            if n >= 3:
                j = n
            n += 1
        a = a_[t]
        if j < 0 or t < 10 or not a > 0:
            continue
        hb, lb = (j, j - 1) if pt[j] > 0 else (j - 1, j)
        ha, la = hb - 2, lb - 2
        dh, dl = pp[hb] - pp[ha], pp[lb] - pp[la]
        if not (dh < -0.5 * a and dl > 0.5 * a):
            continue
        x0 = pi[j - 3]
        su, sd = dh / (pi[hb] - pi[ha]), dl / (pi[lb] - pi[la])
        up, dn = pp[hb] + su * (t - pi[hb]), pp[lb] + sd * (t - pi[lb])
        if c[t] > up + 0.1 * a:
            j = -1
            continue
        if not c[t] < dn - 0.1 * a:
            continue
        w0 = (pp[hb] + su * (x0 - pi[hb])) - (pp[lb] + sd * (x0 - pi[lb]))
        w = up - dn
        if t - x0 >= 20 and 0 < w <= 0.5 * w0:
            out.append((t, h[t - 9:t + 1].max() + 0.1 * a))
        j = -1  # 跌破過就用掉，末端與否都一樣
    return out


def engulf(o, h, l, c, look) -> list[tuple[int, float]]:
    a = atr(h, l, c, 14)
    hh = pd.Series(h).rolling(look).max().to_numpy()
    two = np.r_[np.nan, np.maximum(h[1:], h[:-1])]
    po, pc = np.r_[np.nan, o[:-1]], np.r_[np.nan, c[:-1]]
    ok = (pc > po) & (c < o) & (o >= pc - 0.1 * a) & (c < po) & (two >= hh)
    return [(int(t), two[t] + 0.1 * a[t]) for t in np.flatnonzero(ok)]


def group(key, o, h, l, c, end, size) -> tuple:
    """連續根按 key 合成一根，只留滿 size 根的；end = 最後一根的位置。"""
    g = pd.DataFrame({"k": key, "o": o, "h": h, "l": l, "c": c, "e": end}).groupby("k").agg(
        o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), e=("e", "last"), n=("e", "size"))
    g = g[g["n"] >= size]
    return tuple(g[x].to_numpy() for x in "ohlce")


class Sym:
    """t,o,h,l,c = 模擬用 K（開盤時間毫秒）；step = 一根多長。"""

    def __init__(self, sym: str, kind: str):
        self.sym, self.kind, self.fund = sym, kind, None
        if kind in ("TC", "EC"):
            p = LOCAL / "sym4" / f"{sym}_4h.csv.gz"
            d = pd.read_csv(p if p.exists() else data_dir("binance_sym") / f"{sym}_4h.csv.gz").drop_duplicates("time").sort_values("time")
            self.t, self.step = d["time"].to_numpy(np.int64), 4 * H
            self.o, self.h, self.l, self.c = (d[x].to_numpy(float) for x in ("open", "high", "low", "close"))
            self.day = self.t // DMS
            f = data_dir("binance_funding") / f"{sym}.csv.gz"
            if f.exists():
                self.fund = pd.read_csv(f).dropna()
        else:
            f, _ = us_bars(sym, "S" if kind == "TU" else "D")
            if f is None:
                raise FileNotFoundError(sym)
            self.t, self.o, self.h, self.l, self.c, self.step = f.t, f.o, f.h, f.l, f.c, H if kind == "TU" else DMS
            loc = pd.to_datetime(f.t, unit="ms", utc=True)
            loc = loc.tz_convert("America/New_York") if kind == "TU" else loc
            self.day = ((loc.tz_localize(None).normalize() - pd.Timestamp(0)) // pd.Timedelta("1D")).to_numpy()
            self.hour = loc.hour.to_numpy() * 60 + loc.minute.to_numpy()

    def signals(self, cfg, phase: int = 0) -> list[tuple[int, float]]:
        """(模擬 K 裡訊號收盤那根的位置, 止損價)。"""
        pos = np.arange(len(self.t))
        if self.kind[0] == "T":
            if self.kind == "TC":
                o, h, l, c, e = self.o, self.h, self.l, self.c, pos
            else:
                o, h, l, c, e = group(self.day * 2 + (self.hour >= 13 * 60 + 30), self.o, self.h, self.l, self.c, pos, 1)
            return [(int(e[t]), s) for t, s in tri(h, l, c, atr(h, l, c, 24), cfg[0])] if len(c) > 30 else []
        if self.kind == "EC":
            b = group((self.day + phase) // 3, self.o, self.h, self.l, self.c, pos, 18)
        else:
            b = group((pos + phase) // 3, self.o, self.h, self.l, self.c, pos, 3)
        o, h, l, c, e = b
        return [(int(e[t]), s) for t, s in engulf(o, h, l, c, cfg[0])] if len(c) > 15 else []

    def orders(self, cfg, pool, phase: int = 0) -> pd.DataFrame:
        s = [(i, x) for i, x in self.signals(cfg, phase) if i + 1 < len(self.t) and self.t[i + 1] - self.t[i] <= (self.step if self.kind in ("TC", "EC") else 5 * DMS)]
        if not s:
            return pd.DataFrame()
        i, stop = np.array([x[0] for x in s]), np.array([x[1] for x in s])
        lo, hi = RISK[self.kind]
        r0, r = stop / self.c[i] - 1, stop / self.o[i + 1] - 1
        od = pd.DataFrame({"symbol": self.sym, "t_in": self.t[i + 1], "side": -1, "risk": r, "tp": cfg[1] * r})[(r0 >= lo) & (r0 <= hi) & (r >= lo) & (r <= hi)]
        a, b = (int(x.timestamp() * 1000) for x in WIN[self.kind])
        od = od[(od["t_in"] >= a) & (od["t_in"] < b)]
        return in_pool(od, pool, 100) if len(od) else od

    def run(self, od: pd.DataFrame, seq: bool = True) -> pd.DataFrame:
        i = np.searchsorted(self.t, od["t_in"])
        ok = (i < len(self.t) - 1) & (self.t[np.minimum(i, len(self.t) - 1)] == od["t_in"].to_numpy())
        od, i = od[ok], i[ok]
        x = np.minimum(np.searchsorted(self.t, od["t_in"].to_numpy() + MAXMS), len(self.t) - 1)
        if self.kind in ("TC", "EC"):
            gap = np.flatnonzero(np.diff(self.t) > DMS)  # 缺口前最後一根
            ends = np.r_[gap, len(self.t) - 1]
            x = np.minimum(x, ends[np.searchsorted(ends, i)])
        g = x > i
        od, i, x = od[g], i[g], x[g]
        if od.empty:
            return pd.DataFrame()
        side, risk, tp = od["side"].to_numpy(np.int64), od["risk"].to_numpy(float), od["tp"].to_numpy(float)
        keep, px, j, kind = m.sim(self.o, self.h, self.l, i, x, side, risk, tp, seq)
        i, side, risk, tp, px, j, kind = (a[keep] for a in (i, side, risk, tp, px, j, kind))
        t_exit = self.t[j] + np.where(kind > 0, self.step, 0)
        fund = np.zeros(len(i))
        if self.fund is not None:
            ft, fr = self.fund["time"].to_numpy(np.int64) // 60_000 * 60_000, cs(self.fund["rate"].to_numpy(float))
            fund = (fr[np.searchsorted(ft, t_exit, "right")] - fr[np.searchsorted(ft, self.t[i], "right")]) * -side
        gross = side * (px / self.o[i] - 1)
        slip = SLIP * np.where(kind == 1, 3, np.where(kind == 2, 1, 2))
        net = gross + fund - FEE - np.where(kind == 2, m.MAKER, FEE) - slip
        return pd.DataFrame({"symbol": self.sym, "side": side, "time": pd.to_datetime(self.t[i], unit="ms", utc=True), "exit_t": pd.to_datetime(t_exit, unit="ms", utc=True),
                             "t_in": self.t[i], "risk": risk, "tp": tp, "kind": kind, "hold_d": (t_exit - self.t[i]) / DMS, "gross_r": gross / risk, "fund_r": fund / risk,
                             "r_net": net / risk, "r_slip2": (net - slip) / risk})


def coin_pool() -> pd.DataFrame:
    inv = Path("/mnt/project-files/reports/tradfi_swing_20261230/inventory.csv")
    skip = NOT_COIN | set(pd.read_csv(inv)["symbol"])
    src = LOCAL / "sym4" if (LOCAL / "sym4").exists() else data_dir("binance_sym")
    syms = sorted({p.name[:-10] for p in src.glob("*USDT_4h.csv.gz")} - skip)
    with ProcessPoolExecutor(4) as ex:
        x = pd.concat(ex.map(_turnover, [(s, src) for s in syms], chunksize=16))
    x["rank"] = x.groupby("month")["v"].rank(ascending=False, method="first")
    return x[x["rank"] <= 100][["month", "symbol", "rank"]].reset_index(drop=True)


def stock_pool() -> pd.DataFrame:
    """ema_pullback 的股池只掃 yahoo_us，QQQ 放在別的資料夾會漏掉。QQQ 成交額一直在前 100，直接補進每個月（第 101 檔）。"""
    p = us_pool()
    return pd.concat([p[p["symbol"] != "QQQ"], pd.DataFrame({"month": p["month"].unique(), "symbol": "QQQ", "rank": 100.0})], ignore_index=True)


def _turnover(arg) -> pd.DataFrame:
    s, src = arg
    d = pd.read_csv(src / f"{s}_4h.csv.gz", usecols=["time", "close", "volume"])
    mo = pd.to_datetime(d["time"], unit="ms").dt.to_period("M")
    g = (d["close"] * d["volume"]).groupby(mo).agg(["sum", "size"])
    g = g[g["size"] >= 90]
    return pd.DataFrame({"month": (g.index + 1).astype(str), "symbol": s, "v": g["sum"].to_numpy()})


def _one(arg):
    s, kind, pool = arg
    try:
        y = Sym(s, kind)
    except FileNotFoundError:
        return s, None, {}, set()
    out = {}
    for z, cfg in enumerate(CFG[kind[0]]):
        od = y.orders(cfg, pool)
        if len(od) and len(r := y.run(od)):
            out[z] = r
    if kind[0] == "E":
        for ph in (1, 2):
            od = y.orders(CFG["E"][0], pool, ph)
            if len(od) and len(r := y.run(od)):
                out[f"phase{ph}"] = r
    return s, y.fund is not None, out, y.t


def _ctl(arg):
    s, kind, jobs = arg
    y = Sym(s, kind)
    return [(j, r[COLS]) for j, od in jobs if len(r := y.run(od, seq=False))]


def controls(tr: pd.DataFrame, times: dict[str, np.ndarray], pool: pd.DataFrame, kind: str, seed: int) -> dict[int, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    mem = {mo: sorted(set(g) & set(times)) for mo, g in pool.groupby("month")["symbol"]}
    has = lambda s, t: (i := np.searchsorted(times[s], t)) < len(times[s]) and times[s][i] == t
    a, b = [], []
    for s, t, side, risk, tp in tr[["symbol", "t_in", "side", "risk", "tp"]].itertuples(index=False):
        ts = pd.Timestamp(t, unit="ms", tz="UTC")
        loc = ts.tz_convert("America/New_York").tz_localize(None) if kind == "TU" else None
        sh = [int((loc + pd.Timedelta(days=int(q))).tz_localize("America/New_York").timestamp() * 1000) if loc is not None else t + int(q) * DMS
              for q in np.r_[-30:0, 1:31]]
        sh = [q for q in sh if has(s, q)]
        if sh:
            a += [(s, q, side, risk, tp) for q in rng.choice(sh, 5)]
        oth = [q for q in mem.get(ts.strftime("%Y-%m"), []) if q != s and has(q, t)]
        if oth:
            b += [(q, t, side, risk, tp) for q in rng.choice(oth, 5)]
    return {j: pd.DataFrame(x, columns=["symbol", "t_in", "side", "risk", "tp"]) for j, x in enumerate((a, b))}


def row(d: pd.DataFrame) -> dict:
    if d.empty:
        return {"n": 0}
    r = d["r_net"]
    return {"n": len(d), "win": (r > 0).mean(), "r_net": r.mean(), "t": tday(d), "gross_r": d["gross_r"].mean(), "fund_r": d["fund_r"].mean(), "r_slip2": d["r_slip2"].mean(),
            "stop": (d["kind"] == 1).mean(), "tp_hit": (d["kind"] == 2).mean(), "risk_med": d["risk"].median(), "hold_d": d["hold_d"].mean()}


def run(kind: str, ex, pool: pd.DataFrame) -> None:
    from research.validation_gate import GateConfig, evaluate
    parts, times, nofund = {}, {}, []
    syms = sorted(pool[pool["month"] >= WIN[kind][0].strftime("%Y-%m")]["symbol"].unique())
    for s, fund, out, t in ex.map(_one, [(s, kind, pool) for s in syms], chunksize=4):
        if fund is None:
            continue
        times[s] = t
        if kind.endswith("C") and not fund:
            nofund.append(s)
        for k, d in out.items():
            parts.setdefault(k, []).append(d)
    if nofund:
        print(kind, "缺資金費率（當 0）：", nofund)
    tr = {k: within(pd.concat(v, ignore_index=True), WIN[kind]).sort_values(["time", "symbol"], ignore_index=True) for k, v in parts.items()}
    by: dict[str, list] = {}
    for j, c in controls(tr[0], times, pool, kind, 20270102).items():
        for s, x in c.groupby("symbol"):
            by.setdefault(s, []).append((j, x))
    co: dict[int, list] = {0: [], 1: []}
    for res in ex.map(_ctl, [(s, kind, v) for s, v in by.items()], chunksize=4):
        for j, d in res:
            co[j].append(d)
    ctl = [within(pd.concat(co[j], ignore_index=True), WIN[kind]) for j in (0, 1)]
    KEEP.mkdir(parents=True, exist_ok=True)
    tr[0].to_csv(KEEP / f"{kind}.csv.gz", index=False, float_format="%.6g")
    rows = [{"cfg": kind, "param": str(CFG[kind[0]][z]) if isinstance(z, int) else z, "role": "main" if z == 0 else "nb" if isinstance(z, int) else "phase"} | row(tr[z])
            for z in sorted(tr, key=str)]
    rows[0] |= {"ctl_day": ctl[0]["r_net"].mean(), "ctl_swap": ctl[1]["r_net"].mean()}
    if kind.endswith("U"):
        rows.append({"cfg": kind, "param": "只看 " + "/".join(INDEX), "role": "index"} | row(tr[0][tr[0]["symbol"].isin(INDEX)]))
    res = evaluate(tr[0][COLS + ["r_slip2"]], random_baseline=ctl, cfg=GateConfig(family_trials=FAMILY[kind[0]], risk=0.003),
                   neighbors=[tr[z][COLS] if z in tr else tr[0][COLS].iloc[:0] for z in (1, 2, 3, 4)])
    fp = res["checks"]["family_p"]
    gate = [{"cfg": kind, "n": len(tr[0]), "r_net": tr[0]["r_net"].mean(), "raw_p": fp["p"], "family_p": fp["value"], "failed": " ".join(res["failed"]),
             "skipped": " ".join(res["skipped"]), "verdict": res["ledger_verdict"]}]
    years = [{"cfg": kind, "year": y, "n": len(x), "win": (x["r_net"] > 0).mean(), "r_net": x["r_net"].mean()} for y, x in tr[0].groupby(tr[0]["time"].dt.year)]
    for nm, d in (("summary", rows), ("gate", gate), ("yearly", years)):
        pd.DataFrame(d).to_csv(KEEP / f"part_{nm}_{kind}.csv", index=False, float_format="%.5g")


def main(argv: list[str]) -> None:
    kinds = argv or list(WIN)
    pools = {}
    with ProcessPoolExecutor(4) as ex:
        for k in kinds:
            if k[1] not in pools:
                pools[k[1]] = coin_pool() if k[1] == "C" else stock_pool()
            run(k, ex, pools[k[1]])
    for nm in ("summary", "gate", "yearly"):
        d = pd.concat([pd.read_csv(p) for k in WIN if (p := KEEP / f"part_{nm}_{k}.csv").exists()])
        d.to_csv(OUT / f"triangle_engulf_{nm}_20270102.csv", index=False)
        print(d.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
