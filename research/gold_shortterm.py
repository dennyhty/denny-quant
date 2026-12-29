"""黃金短線（2026-12-29，只做研究）。規格：docs/prereg/prereg_gold_shortterm_20261229.md。

python -m research.gold_shortterm download   # 5 分 K 存到 data/gold（本機，不進 git）
python -m research.gold_shortterm
"""

from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numba import njit

ROOT = Path("data/gold")
BASE = "https://data.binance.vision/data/"
FILES = {"PAXG_5m": ("spot/monthly/klines/PAXGUSDT/5m/PAXGUSDT-5m-{m}.zip", "2020-08", 6),
         "XAU_5m": ("futures/um/monthly/klines/XAUUSDT/5m/XAUUSDT-5m-{m}.zip", "2025-12", 6),
         "XAU_fund": ("futures/um/monthly/fundingRate/XAUUSDT/XAUUSDT-fundingRate-{m}.zip", "2025-12", 3)}
SPLICE = pd.Timestamp("2025-12-12", tz="UTC")
RECENT = pd.Timestamp("2024-12-01", tz="UTC")
OLD = pd.Timestamp("2021-01-01", tz="UTC")
MAKER, TAKER, SLIP, STOP_SLIP, THRU = 0.0, 4e-4, 1e-4, 2e-4, 1e-4
FAMILY = {"S1": 4, "S2": 4, "B1": 15, "B2": 15, "B3": 15, "M1": 2, "M2": 2, "V1": 10, "V2": 10, "W1": 3}
BAR = pd.Timedelta("5min")


def _month(url: str, cols: int):
    r = requests.get(BASE + url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    d = pd.read_csv(z.open(z.namelist()[0]), header=None, low_memory=False)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].iloc[:, :cols].astype(float)
    d[0] = d[0].where(d[0] < 1e14, d[0] // 1000)   # 現貨 2025 起時間是微秒
    return d


def download() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, start, cols) in FILES.items():
        months = [str(p) for p in pd.period_range(start, "2026-11", freq="M")]
        with ThreadPoolExecutor(12) as ex:
            d = pd.concat([x for x in ex.map(lambda m: _month(url.format(m=m), cols), months) if x is not None])
        if cols == 6:
            d.columns = list("tohlcv")
            d = d.drop_duplicates("t").sort_values("t")
        d.to_csv(ROOT / f"{name}.csv.gz", index=False)
        print(name, len(d))


def load() -> tuple[pd.DataFrame, pd.Series]:
    """接起來的 5 分 K（缺的根用前收補平）、每根的資金費率（多單付出為正）。"""
    def rd(n):
        d = pd.read_csv(ROOT / f"{n}.csv.gz")
        d.index = pd.to_datetime(d.pop("t"), unit="ms", utc=True)
        return d
    p, x = rd("PAXG_5m"), rd("XAU_5m")
    k = x.loc[SPLICE:, "o"].iloc[0] / p.loc[:SPLICE - BAR, "c"].iloc[-1]
    p = p.loc[pd.Timestamp("2020-09-01", tz="UTC"):SPLICE - BAR]
    p[list("ohlc")] *= k
    d = pd.concat([p, x.loc[SPLICE:]])
    d = d.reindex(pd.date_range(d.index[0], d.index[-1], freq="5min"))
    d["c"] = d["c"].ffill()
    for q in "ohl":
        d[q] = d[q].fillna(d["c"])
    f = pd.read_csv(ROOT / "XAU_fund.csv.gz")
    f = pd.Series(f.iloc[:, 2].to_numpy(), pd.to_datetime(f.iloc[:, 0], unit="ms", utc=True).dt.round("5min"))
    f = f[f.index >= SPLICE]
    per_bar = f.sum() / ((d.index[-1] - SPLICE) / BAR)
    fund = pd.Series(np.where(d.index < SPLICE, per_bar, 0.0), index=d.index)
    fund.loc[f.index.intersection(d.index)] = f.reindex(f.index.intersection(d.index)).to_numpy()
    return d, fund


@njit(cache=True)
def sim(o, h, l, c, fund, sig, side, sdist, tdist, hold, maker, one_at_a_time, maker_exit):
    """sig = 訊號根（收盤時才知道）；hold = 從訊號收盤起算的持有根數。
    回傳欄位：訊號序、進場根、出場根、毛報酬、手續費、滑價、資金費（都是對進場價的比例）、出場原因(0 止損 1 止盈 2 時間)、進場是否吃單。"""
    n, out, busy = len(c), [], -1
    for q in range(len(sig)):
        i, s = sig[q], side[q]
        if i + 3 + hold[q] + 3 >= n or (one_at_a_time and i < busy):
            continue
        fee = slip = 0.0
        k, e, mk = i + 1, o[i + 1], False
        if maker:
            k = i + 3
            for j in (i + 1, i + 2):
                if (s > 0 and l[j] <= c[i] * (1 - THRU)) or (s < 0 and h[j] >= c[i] * (1 + THRU)):
                    k, e, mk = j, c[i], True
                    break
            if not mk:
                e = o[k]
        fee += MAKER if mk else TAKER
        slip += 0.0 if mk else SLIP
        stop, tp = e - s * sdist[q], e + s * tdist[q]
        end, j, x, why, lim = i + hold[q], k, 0.0, 2, 0.0
        while True:
            if s * ((l[j] if s > 0 else h[j]) - stop) <= 0:
                x = stop if (j == k or s * (o[j] - stop) > 0) else o[j]
                fee, slip, why = fee + TAKER, slip + STOP_SLIP, 0
                break
            if tdist[q] > 0 and not (mk and j == k) and s * ((h[j] if s > 0 else l[j]) - tp * (1 + s * THRU)) >= 0:
                x, fee, why = tp, fee + MAKER, 1
                break
            if maker_exit and j > end and s * ((h[j] if s > 0 else l[j]) - lim * (1 + s * THRU)) >= 0:
                x, fee = lim, fee + MAKER
                break
            if j == end:
                lim = c[j]
            if j == end + (2 if maker_exit else 0):
                x, fee, slip, j = o[j + 1], fee + TAKER, slip + SLIP, j + 1
                break
            j += 1
        f = 0.0
        for m in range(k + 1, j + 1):
            f += fund[m]
        out.append((q, k, j, s * (x / e - 1), fee, slip, s * f, why, 0 if mk else 1))
        busy = j
    return out


class Gold:
    def __init__(self):
        self.d, self.fund = load()
        d = self.d
        self.idx = d.index
        self.et = d.index.tz_convert("America/New_York")
        self.sess = pd.Series((self.et + pd.Timedelta("7h")).tz_localize(None).normalize(), index=d.index)   # ET 17:00 換日
        self.wk = (self.sess.dt.dayofweek < 5).to_numpy()
        g = d[self.wk].groupby(self.sess[self.wk].to_numpy())
        day = pd.DataFrame({"h": g["h"].max(), "l": g["l"].min(), "c": g["c"].last()})
        pc = day["c"].shift(1)
        tr = pd.concat([day["h"] - day["l"], (day["h"] - pc).abs(), (day["l"] - pc).abs()], axis=1).max(axis=1)
        self.day = day
        self.atrd = tr.rolling(20).mean().shift(1)     # 只用已收盤的日子

    def at(self, days, hhmm: str, tz="America/New_York", plus=0) -> np.ndarray:
        """當地時間 hhmm 剛收盤的那根 5 分 K 的位置（-1 = 沒有）。"""
        t = pd.DatetimeIndex(days) + pd.Timedelta(days=plus) + pd.Timedelta(hhmm + ":00")
        t = t.tz_localize(tz, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC") - BAR
        return self.idx.get_indexer(t)

    def orders(self, name: str, shift=0, th=None, ch=24, orb=30):
        """回傳 (訊號根, 方向, 止損距離, 止盈距離, 持有根數, 是否同時一張)。鄰近參數用 shift（分）、th、ch、orb。"""
        days, atr, c = self.day.index, self.atrd.to_numpy(), self.d["c"].to_numpy()
        hm = lambda s: str(pd.Timedelta(s + ":00") + pd.Timedelta(minutes=shift))[-8:-3]
        zero = lambda a: np.zeros(len(a))
        if name in ("S1", "S2"):
            i, j = (self.at(days, hm("18:00"), plus=-1), self.at(days, hm("03:00"))) if name == "S1" else \
                   (self.at(days, hm("03:00")), self.at(days, hm("12:00")))
            s, stop = np.full(len(i), 1 if name == "S1" else -1), atr
        elif name in ("M1", "M2"):
            prev = self.at(days[:-1], "13:30")
            look = self.at(days[1:], hm("08:50" if name == "M1" else "10:00"))
            i = self.at(days[1:], "13:00") if name == "M1" else look
            j = self.at(days[1:], "13:30" if name == "M1" else "16:00")
            s, stop = np.sign(c[look] - c[prev]).astype(int) * (prev >= 0) * (look >= 0), atr[1:]
        elif name == "W1":
            mon = days[days.dayofweek == 0]
            fri, i = self.at(mon, "17:00", plus=-3), self.at(mon, "17:55", plus=-1)
            j, stop = self.at(mon, "03:00"), self.atrd.reindex(mon).to_numpy()
            mv = c[i - 1] / c[fri] - 1
            s = np.where(np.abs(mv) >= (th or 0.003), -np.sign(mv), 0).astype(int) * (fri >= 0)
        elif name in ("B1", "B2"):
            return self._box(name, shift, orb)
        elif name == "B3":
            h1 = self.d.resample("1h").agg({"h": "max", "l": "min", "c": "last"})
            pc = h1["c"].shift(1)
            a = pd.concat([h1["h"] - h1["l"], (h1["h"] - pc).abs(), (h1["l"] - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean()
            ema = h1["c"].ewm(span=200, adjust=False).mean()
            up = (h1["c"] > h1["h"].rolling(ch).max().shift(1)) & (h1["c"] > ema)
            dn = (h1["c"] < h1["l"].rolling(ch).min().shift(1)) & (h1["c"] < ema)
            sel = (up | dn).to_numpy()
            i = self.idx.get_indexer(h1.index[sel] + pd.Timedelta("55min"))
            s, stop = np.where(up[sel], 1, -1), 2 * a[sel].to_numpy()
            ok = (i >= 0) & self.wk[i]
            return i[ok], s[ok], stop[ok], 3 * stop[ok], np.full(ok.sum(), 576), True
        elif name in ("V1", "V2"):
            r = self.d["c"].pct_change(12)
            sd = r.where(self.wk).rolling(12 * 24 * 28, min_periods=12 * 24 * 14).std().shift(12)   # 28 曆日 = 20 個交易日
            z = (r / sd).to_numpy()
            i = np.flatnonzero((np.abs(z) > (th or 3)) & self.wk)
            s = (np.sign(z[i]) * (-1 if name == "V1" else 1)).astype(int)
            stop = self.atrd.reindex(self.sess.iloc[i]).to_numpy()
            ok = stop > 0
            return i[ok], s[ok], stop[ok], zero(i[ok]), np.full(ok.sum(), 48), True
        ok = (i >= 0) & (j > i) & (s != 0) & (stop > 0)
        return i[ok], s[ok], stop[ok], zero(i[ok]), (j - i)[ok], False

    def _box(self, name, shift, orb):
        days, d = self.day.index, self.d
        if name == "B1":
            a, b = self.at(days, "00:00", "Europe/London"), self.at(days, f"{8 + shift // 60:02d}:00", "Europe/London")
        else:
            a = self.at(days, "08:20")
            b = a + orb // 5
        last, end = self.at(days, "12:00"), self.at(days, "16:00")
        h, l, c, out = d["h"].to_numpy(), d["l"].to_numpy(), d["c"].to_numpy(), []
        if name == "B1":
            last = end - 1
        for q in range(len(days)):
            if a[q] < 0 or b[q] <= a[q] or end[q] < 0:
                continue
            hi, lo = h[a[q] + 1: b[q] + 1].max(), l[a[q] + 1: b[q] + 1].min()
            if name == "B1" and not 0.003 <= hi / lo - 1 <= 0.016:
                continue
            seg = c[b[q] + 1: last[q] + 1]
            hit = np.flatnonzero((seg > hi) | (seg < lo))
            if not len(hit):
                continue
            i = b[q] + 1 + hit[0]
            s = 1 if c[i] > hi else -1
            dist = c[i] - lo if s > 0 else hi - c[i]
            if name == "B1":
                dist = min(dist, 0.006 * c[i])
            out.append((i, s, dist, 2.5 * dist if name == "B1" else 0.0, end[q] - i))
        i, s, sd, td, ho = map(np.array, zip(*out))
        return i, s, sd, td, ho, False

    def run(self, od, maker: bool, maker_exit=True) -> pd.DataFrame:
        i, s, sd, td, ho, one = od
        a = [self.d[k].to_numpy(float) for k in "ohlc"]
        t = pd.DataFrame(sim(*a, self.fund.to_numpy(float), i.astype(np.int64), s.astype(np.int64), sd.astype(float), td.astype(float),
                             ho.astype(np.int64), maker, one, maker_exit),
                         columns=["q", "k", "x", "gross", "fee", "slip", "fund", "why", "taker_in"])
        q = t["q"].to_numpy(int)
        t["time"], t["exit_t"], t["side"] = self.idx[t["k"]], self.idx[t["x"]] + BAR, s[q]
        t["rp"] = sd[q] / a[0][t["k"].to_numpy(int)]      # 1R 佔價格的比例
        net = t["gross"] - t["fee"] - t["slip"] - t["fund"]
        t["net"], t["r_net"], t["r_slip2"], t["r_gross"] = net, net / t["rp"], (net - t["slip"]) / t["rp"], t["gross"] / t["rp"]
        t["symbol"] = np.where(t["time"] < SPLICE, "PAXG", "XAU")
        return t

    def random(self, od, maker: bool, reps=20, seed=7) -> pd.DataFrame:
        i, s, sd, td, ho, _ = od
        rng = np.random.default_rng(seed)
        i2 = np.tile(i, reps) + rng.integers(-1440, 1441, len(i) * reps)
        # 方向要打散：訊號方向是看過前面走勢才定的，原方向提早 5 天進場等於偷看未來（登記時沒想到，第一次跑出來才發現）
        s2 = np.concatenate([rng.permutation(s) for _ in range(reps)])
        ok = i2 > 0
        return self.run((i2[ok], s2[ok], *(np.tile(v, reps)[ok] for v in (sd, td, ho)), False), maker)


NEIGH = {"S1": [{"shift": -60}, {"shift": 60}], "S2": [{"shift": -60}, {"shift": 60}], "B1": [{"shift": -60}, {"shift": 60}],
         "B2": [{"orb": 15}, {"orb": 60}], "B3": [{"ch": 20}, {"ch": 36}], "M1": [{"shift": -30}, {"shift": 30}],
         "M2": [{"shift": -30}, {"shift": 30}], "V1": [{"th": 2.5}, {"th": 3.5}], "V2": [{"th": 2.5}, {"th": 3.5}],
         "W1": [{"th": .002}, {"th": .004}]}


def main() -> None:
    from research.validation_gate import GateConfig, evaluate
    g, rows = Gold(), []
    cut = lambda t, a, b=None: t[(t["time"] >= a) & ((t["time"] < b) if b is not None else True)]
    for name in FAMILY:
        mk = name[0] != "B"
        od = g.orders(name)
        t, alt = g.run(od, mk), g.run(od, not mk, not mk)   # 對照情境：突破類改掛單進場、其他類全吃單
        new, old = cut(t, RECENT), cut(t, OLD, RECENT)
        rnd = cut(g.random(od, mk), RECENT)
        ne = [cut(g.run(g.orders(name, **p), mk), RECENT) for p in NEIGH[name]]
        res = evaluate(new, None, [rnd], GateConfig(family_trials=FAMILY[name]), neighbors=ne)
        ck = res["checks"]
        rows.append({"策略": name, "筆": len(new), "勝率": (new["net"] > 0).mean(), "毛bp": new["gross"].mean() * 1e4, "成本bp": (new["fee"] + new["slip"] + new["fund"]).mean() * 1e4,
                     "淨bp": new["net"].mean() * 1e4, "淨R": new["r_net"].mean(), "p": ck["family_p"]["p"], "家族p": ck["family_p"]["value"],
                     "前半R": ck["halves"]["value"][0], "後半R": ck["halves"]["value"][1], "PAXG段bp": new.loc[new.symbol == "PAXG", "net"].mean() * 1e4,
                     "XAU段bp": new.loc[new.symbol == "XAU", "net"].mean() * 1e4, "隨機R": rnd["r_net"].mean(), "滑價2R": new["r_slip2"].mean(),
                     "鄰近R": "/".join(f"{x['r_net'].mean():+.3f}" for x in ne), "另一種進場淨bp": cut(alt, RECENT)["net"].mean() * 1e4,
                     "掛單進場比": 1 - new["taker_in"].mean(), "舊筆": len(old), "舊毛bp": old["gross"].mean() * 1e4, "舊淨bp": old["net"].mean() * 1e4,
                     "舊淨R": old["r_net"].mean(), "未過": ",".join([k for k in res["failed"] if k != "robust_drop_coins"] +
                                   ([] if (new.groupby("symbol")["r_net"].mean() > 0).all() else ["segments"]))})
        t.drop(columns=["q", "k", "x"]).to_csv(ROOT / f"trades_{name}.csv.gz", index=False)
    out = pd.DataFrame(rows)
    out.to_csv("reports/signals/gold_shortterm_20261229.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.set_index("策略").T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    download() if "download" in sys.argv else main()
