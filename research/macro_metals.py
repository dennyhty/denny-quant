"""黃金白銀慢速順勢（G）與美元指數左側信號（D）。規格：reports/signals/prereg_events_macro_20261223.md。

python -m research.macro_metals
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from denny_quant.costs import fetch_funding
from denny_quant.data_cache import data_dir
from research import rwa_underlying as ru

SPLIT = pd.Timestamp("2024-01-01")
SIDE_COST = 0.0010
OUT = "reports/signals/"
RNG = np.random.default_rng(20261223)


def yahoo(tk: str) -> pd.DataFrame:
    p = data_dir("yahoo_macro") / f"{tk.replace('=', '_').replace('^', '_')}.csv.gz"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        ru._get(tk, {"interval": "1d", "period1": 0, "period2": int(pd.Timestamp("2026-12-23").timestamp())}).to_csv(p, index=False)
    d = pd.read_csv(p, parse_dates=["time"])
    tz = "UTC" if tk == "BTC-USD" else "America/New_York"
    d.index = pd.DatetimeIndex(d["time"].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize(), name="day")
    d = d[~d.index.duplicated(keep="last")][["open", "high", "low", "close"]]
    return d[d["close"] > 0]


def nw_t(x, lag: int = 20) -> float:
    x = np.asarray(x, float)
    e, n = x - x.mean(), len(x)
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    return float(x.mean() / np.sqrt(v / n))


def sharpe(x) -> float:
    return float(np.mean(x) / np.std(x) * np.sqrt(252))


def max_dd(x) -> float:
    c = np.cumsum(x)
    return float((np.maximum.accumulate(np.r_[0, c])[1:] - c).max())


# ---------------------------------------------------------------- G 慢速順勢

def donchian(c: pd.Series, n_in: int = 100, n_out: int = 50) -> pd.Series:
    hi, lo = c.rolling(n_in).max().shift(), c.rolling(n_in).min().shift()
    xh, xl = c.rolling(n_out).max().shift(), c.rolling(n_out).min().shift()
    pos, out = 0, []
    for v, a, b, p, q in zip(c, hi, lo, xh, xl):
        pos = 0 if (pos > 0 and v < q) or (pos < 0 and v > p) else pos
        pos = 1 if v > a else -1 if v < b else pos
        out.append(pos)
    return pd.Series(out, c.index, dtype=float)


SIGNALS = {
    "G1 12個月動能": lambda c: np.sign(c / c.shift(252) - 1).fillna(0),
    "G2 50/200均線": lambda c: np.sign(c.rolling(50).mean() - c.rolling(200).mean()).fillna(0),
    "G3 唐奇安100/50": donchian,
}


def sleeve(c: pd.Series, sig: pd.Series, carry: float) -> pd.Series:
    """收盤訊號、隔天起持有的每日淨報酬。carry = 多單每日付出的資金費率；空單只在它為負時付錢。"""
    r = c.pct_change().fillna(0)
    lev = (0.10 / np.sqrt(252) / r.rolling(60).std()).clip(upper=2)
    w = (sig * lev).shift().fillna(0)
    hold = w.clip(lower=0) * carry + (-w).clip(lower=0) * max(-carry, 0)
    return w * r - w.diff().abs().fillna(0) * SIDE_COST - hold


def port(px: dict, sigs: dict, carry: dict) -> pd.Series:
    x = pd.concat([sleeve(px[k], sigs[k], carry[k]) for k in px], axis=1, sort=True)
    return x.dropna(how="all").fillna(0).mean(axis=1).iloc[252:]


def perf(x: pd.Series) -> dict:
    a, b = x[x.index < SPLIT], x[x.index >= SPLIT]
    return {"ann": x.mean() * 252, "sharpe": sharpe(x), "t_nw": nw_t(x), "sh_pre": sharpe(a), "sh_post": sharpe(b),
            "ann_pre": a.mean() * 252, "ann_post": b.mean() * 252, "dd": max_dd(x)}


def run_g(px: dict, carry: dict, shuffles: int = 1000) -> pd.DataFrame:
    bh = port(px, {k: pd.Series(1.0, c.index) for k, c in px.items()}, carry)
    rows = [{"cfg": "一直做多（基準）", **perf(bh)}]
    for name, fn in SIGNALS.items():
        raw = {k: fn(c) for k, c in px.items()}
        for tag, tr in (("多空", lambda s: s), ("只做多", lambda s: s.clip(lower=0))):
            sg = {k: tr(s) for k, s in raw.items()}
            x = port(px, sg, carry)
            n = min(map(len, px.values()))
            null = [sharpe(port(px, {k: pd.Series(np.roll(s.to_numpy(), j), s.index) for k, s in sg.items()}, carry))
                    for j in RNG.integers(252, n - 252, shuffles)] if shuffles else [np.nan]
            d = (x - bh * x.std() / bh.std()).dropna()
            flips = sum((s.diff().abs() > 0).sum() for s in sg.values())
            rows.append({"cfg": f"{name} {tag}", **perf(x), "p_shift": float(np.mean(np.array(null) >= sharpe(x))) if shuffles else np.nan,
                         "z_vs_bh": nw_t(d), "flips": int(flips)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D 美元指數

def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up, dn = (s.ewm(alpha=1 / n, adjust=False).mean() for s in (d.clip(lower=0), (-d).clip(lower=0)))
    return 100 - 100 / (1 + up / dn)


def zscore(x: pd.Series, n: int = 250) -> pd.Series:
    return (x - x.rolling(n).mean()) / x.rolling(n).std()


def signals_d(a: pd.Series, dxy: pd.Series) -> dict:
    """a、dxy：同一組交易日的收盤。回傳 {組: (含美元條件的方向, 拿掉美元條件的對照方向)}。"""
    r20, z = np.log(a).diff(20), zscore(np.log(dxy).diff(20))
    rs, prev = rsi(dxy), rsi(dxy).shift()
    ra, rd = np.log(a).diff(), np.log(dxy).diff()
    beta = ra.rolling(250).cov(rd) / rd.rolling(250).var()
    r10 = np.log(a).diff(10)
    res = zscore(r10 - beta * np.log(dxy).diff(10))
    only = -np.sign(r20)
    ls = lambda up, dn: pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), a.index)  # noqa: E731
    return {
        "D1 美元先動": (ls((z <= -1.5) & (r20 < 0), (z >= 1.5) & (r20 > 0)), only, 20),
        "D2 美元力竭": (ls((prev >= 70) & (rs < 70) & (r20 < 0), (prev <= 30) & (rs > 30) & (r20 > 0)), only, 20),
        "D3 補漲": (ls(res <= -2, res >= 2), ls(zscore(r10) <= -2, zscore(r10) >= 2), 10),
    }


def trades(d: pd.DataFrame, sig: pd.Series, hold: int, carry: float, entry: str = "open", overlap: bool = False) -> pd.DataFrame:
    """entry：open = 下一日開盤；next_close = 下一日收盤；close = 訊號日收盤。停損 3×ATR(20) = 1R，跳空用開盤價。"""
    pc = d["close"].shift()
    atr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1).rolling(20).mean()
    o, h, l, c, a = (x.to_numpy(float) for x in (d["open"], d["high"], d["low"], d["close"], atr))
    free, out = -1, []
    for i in np.flatnonzero(sig.reindex(d.index).fillna(0).to_numpy()):
        if (i <= free and not overlap) or i + hold + 1 >= len(d) or not a[i] > 0:
            continue
        s = sig.iloc[i] if len(sig) == len(d) else sig.reindex(d.index).iloc[i]
        e = {"open": o[i + 1], "next_close": c[i + 1], "close": c[i]}[entry]
        j0 = i + 1 if entry != "next_close" else i + 2
        stop, x, j = e - s * 3 * a[i], None, i + hold
        for k in range(j0, i + hold + 1):
            if (l[k] <= stop) if s > 0 else (h[k] >= stop):
                x, j = (min(stop, o[k]) if s > 0 else max(stop, o[k])), k
                break
        x = c[j] if x is None else x
        rp = 3 * a[i] / e
        days = (d.index[j] - d.index[i]).days
        cost = 2 * SIDE_COST + days * (carry if s > 0 else max(-carry, 0))
        out.append({"time": d.index[i], "exit_t": d.index[j], "side": s, "r": s * (x / e - 1) / rp, "r_net": (s * (x / e - 1) - cost) / rp,
                    "risk_pct": rp})
        free = j - 1
    return pd.DataFrame(out)


def t_week(x: pd.DataFrame) -> float:
    m = x["r_net"].mean()
    g = (x["r_net"] - m).groupby(x["time"].dt.strftime("%G%V")).sum()
    return float(m * len(x) / np.sqrt((g ** 2).sum()))


def stat(x: pd.DataFrame) -> dict:
    a, b = x[x["time"] < SPLIT], x[x["time"] >= SPLIT]
    lo, sh = x[x["side"] > 0], x[x["side"] < 0]
    return {"n": len(x), "mean_r": x["r_net"].mean(), "win": (x["r_net"] > 0).mean(), "t_week": t_week(x), "n_post": len(b),
            "pre": a["r_net"].mean(), "post": b["r_net"].mean(), "long": lo["r_net"].mean(), "short": sh["r_net"].mean()}


def aligned(asset: str, dxy: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """商品自己的交易日曆只留美元也有報價的日子（訊號日）；BTC 週末併入下一個交易日的高低價。"""
    d = yahoo(asset)
    if asset != "BTC-USD":
        ix = d.index.intersection(dxy.index)
        return d.loc[ix], dxy.loc[ix]
    days = dxy.index[(dxy.index >= d.index[0]) & (dxy.index <= d.index[-1])]
    lab = days[np.minimum(days.searchsorted(d.index), len(days) - 1)]
    g = d.groupby(lab).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    return g, dxy.loc[g.index]


def run_d(carry: dict) -> pd.DataFrame:
    dxy, rows, keep = yahoo("DX-Y.NYB")["close"], [], []
    for asset, name, entry in (("GC=F", "黃金", "open"), ("BTC-USD", "BTC", "close")):
        d, x = aligned(asset, dxy)
        for cfg, (sig, ctl, hold) in signals_d(d["close"], x).items():
            t = trades(d, sig, hold, carry[asset], entry)
            # 對照：商品自己的條件相同、沒有美元條件的所有日子（允許重疊），同方向比例加權
            q = trades(d, ctl, hold, carry[asset], entry, overlap=True)
            w = t["side"].value_counts(normalize=True)
            cm = sum(w[s] * q.loc[q["side"] == s, "r_net"].mean() for s in w.index)
            alt = trades(d, sig, hold, carry[asset], "next_close" if entry == "open" else "open")
            se = t["r_net"].mean() / t_week(t)
            rows.append({"cfg": f"{cfg}｜{name}", **stat(t), "ctl_r": cm, "z_vs_ctl": (t["r_net"].mean() - cm) / abs(se),
                         "alt_entry_r": alt["r_net"].mean()})
            keep.append(t.assign(cfg=cfg, symbol=name))
    pd.concat(keep).to_csv("output/dxy_trades.csv", index=False)
    return pd.DataFrame(rows)


def run_x(carry: float, shuffles: int = 1000) -> pd.DataFrame:
    """追加登記 X1/X2：美元 60 日方向當 BTC 的環境訊號，含 40／90 日與「BTC 自己 60 日動能」對照。"""
    d, x = aligned("BTC-USD", yahoo("DX-Y.NYB")["close"])
    r = d["close"].pct_change().fillna(0)
    lev = (0.30 / np.sqrt(252) / r.rolling(60).std()).clip(upper=1)

    def book(sig, c=carry):
        w = (sig * lev).shift().fillna(0)
        gap = pd.Series(d.index, d.index).diff().dt.days.fillna(1)
        return (w * r - w.diff().abs().fillna(0) * SIDE_COST - w.clip(lower=0) * c * gap).iloc[91:]

    bh, rows = book(pd.Series(1.0, d.index)), []
    rows.append({"cfg": "一直做多（基準）", **perf(bh)})
    for n in (60, 40, 90):
        for tag, src in (("美元", -np.log(x).diff(n)), ("BTC自己動能", np.log(d["close"]).diff(n))):
            if tag != "美元" and n != 60:
                continue
            for mode in ("只做多", "多空"):
                s = np.sign(src).fillna(0)
                s = s.clip(lower=0) if mode == "只做多" else s
                b = book(s)
                null = [sharpe(book(pd.Series(np.roll(s, j), s.index))) for j in RNG.integers(120, len(s) - 120, shuffles)]
                dif = b - bh * b.std() / bh.std()
                rows.append({"cfg": f"{tag}{n}日 {mode}", **perf(b), "p_shift": float(np.mean(np.array(null) >= sharpe(b))),
                             "z_vs_bh": nw_t(dif), "flips": int((s.diff().abs() > 0).sum())})
    return pd.DataFrame(rows)


def lead_lag() -> tuple[pd.DataFrame, pd.DataFrame]:
    dxy, rows, yr = yahoo("DX-Y.NYB")["close"], [], {}
    for asset, name in (("GC=F", "黃金"), ("BTC-USD", "BTC")):
        d, x = aligned(asset, dxy)
        la, lx = np.log(d["close"]), np.log(x)
        for w, ww in ((1, "同日"), (5, "同週")):
            a, b = la.diff(w), lx.diff(w)
            yr[f"{name} {ww}"] = pd.Series({y: a[a.index.year == y].corr(b[b.index.year == y]) for y in sorted(set(a.index.year))})
        for k in (1, 5, 20, 60):
            for h in (1, 5, 20):
                # 黃金收盤早於美元收盤：未來報酬從下一日收盤起算，避免同日資料偷看
                skip = 1 if asset == "GC=F" else 0
                p = pd.concat([lx.diff(k), la.shift(-h - skip) - la.shift(-skip)], axis=1).dropna()
                p.columns = ["x", "y"]
                z = (p - p.mean()) / p.std()
                b = z[z.index >= SPLIT]
                rows.append({"asset": name, "k": k, "h": h, "corr": z["x"].corr(z["y"]), "t_nw": nw_t(z["x"] * z["y"], k + h),
                             "corr_post": b["x"].corr(b["y"])})
    return pd.DataFrame(rows), pd.DataFrame(yr)


def main() -> None:
    f = {}
    for s in ("XAUUSDT", "XAGUSDT", "BTCUSDT"):
        q = fetch_funding(s)
        days = (q["time"].max() - q["time"].min()).total_seconds() / 86400
        f[s] = q["rate"].sum() / days
        print(s, "資金費率/日", round(f[s] * 100, 4), "% 自", q["time"].min().date(), "至", q["time"].max().date())
    carry = {"GC=F": f["XAUUSDT"], "SI=F": f["XAGUSDT"], "BTC-USD": 0.0003}
    metals = {k: yahoo(k)["close"] for k in ("GC=F", "SI=F")}
    g = run_g(metals, carry)
    other = {k: yahoo(k)["close"].where(lambda s: s > 1).dropna() for k in ("CL=F", "HG=F", "PL=F", "NG=F")}
    o = run_g(other, dict.fromkeys(other, f["XAUUSDT"]), 0)
    ll, yr = lead_lag()
    zero = dict.fromkeys(carry, 0.0)
    g0, d0, xx = run_g(metals, zero, 0), run_d(zero), run_x(carry["BTC-USD"])
    dd = run_d(carry)
    for n, t in (("metals_trend", g), ("metals_trend_other", o), ("dxy_leadlag", ll), ("dxy_corr_yearly", yr), ("dxy_signal", dd),
                 ("metals_trend_nocarry", g0), ("dxy_signal_nocarry", d0), ("dxy_regime_btc", xx)):
        t.to_csv(f"{OUT}{n}_20261223.csv", index=n == "dxy_corr_yearly")
        print(f"\n== {n}")
        with pd.option_context("display.width", 260, "display.max_columns", 40):
            print(t.round(3).to_string())


if __name__ == "__main__":
    main()
