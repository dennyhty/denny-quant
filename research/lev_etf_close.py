"""槓桿 ETF 尾盤調倉順勢（2026-12 月報點子，只做研究）。規格：docs/prereg/prereg_etf_close_20270101.md。

python -m research.lev_etf_close count   # 只數訊號，不看報酬
python -m research.lev_etf_close         # 全部重跑

每天 2 倍 ETF 要在美股收盤前順著當天漲跌調倉。訊號 = 前一個美股交易日 16:00 到進場時的漲跌。
成本、止損、模擬都沿用 research/crypto_st.py。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from denny_quant.data_cache import data_dir
from research.crypto_st import OUT, Bars, load, orders, run_orders, tday

# 第一檔 2 倍 ETF 上市後的下一個交易日起：BITX 2023-06-27、ETHU 2024-06-04
START = {"BTCUSDT": "2023-06-28", "ETHUSDT": "2024-06-05"}
FIRST, END = "2022-01-01", "2026-12-01"
FAMILY = 24
HEAD = {"L1": dict(thr=0.03, at=900), "L2": dict(thr=0.03, at=930)}   # at = 進場時刻（紐約，分鐘）
NEIGHBOR = {"L1": [dict(thr=0.02, at=900), dict(thr=0.04, at=900), dict(thr=0.03, at=870)],
            "L2": [dict(thr=0.02, at=930), dict(thr=0.04, at=930), dict(thr=0.03, at=945)]}
PLACEBO_HOURS = (600, 660, 720, 780)   # 同一條規則改在 10、11、12、13 點進場
CLOSE = 960
# 提早 13:00 收盤的日子，整天不做
EARLY = {"2022-11-25", "2023-07-03", "2023-11-24", "2024-07-03", "2024-11-29", "2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24",
         "2026-11-27", "2026-12-24"}


def trading_days() -> list[str]:
    return pd.read_csv(data_dir("yahoo_tradfi") / "SPY.csv.gz")["date"].astype(str).tolist()


def signals(sym: str, b: Bars, days: list[str], thr: float, at: int, hold: int | None = None) -> pd.DataFrame:
    """每個交易日最多一筆；hold = 抱幾分鐘，None = 抱到 16:00。只用進場那根開盤以前收盤的 K。"""
    day = pd.DatetimeIndex(days)
    ms = lambda minute: ((day + pd.Timedelta(minutes=minute)).tz_localize("America/New_York").tz_convert("UTC") - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")
    i, x = b.pos(ms(at)), b.pos(ms(at + hold if hold else CLOSE))
    close = b.pos(ms(CLOSE))
    early = np.array([d in EARLY for d in days])
    close = np.where(early, b.pos(ms(780)), close)
    prev = np.r_[-1, close[:-1]]
    ok = (prev > 0) & (i > 0) & (x > i) & ~early
    i, x, prev = i[ok], x[ok], prev[ok]
    r = b.c[i - 1] / b.c[prev - 1] - 1
    k = (np.abs(r) >= thr) & np.isfinite(b.atr[i - 1])
    return orders(sym, b, i[k], x[k], np.sign(r[k]), 2 * b.atr[i[k] - 1])


def in_sample(d: pd.DataFrame, sample: str) -> pd.DataFrame:
    """main = 該幣的 2 倍 ETF 上市之後；pre = 上市之前。"""
    t = pd.to_datetime(d["t_in"], unit="ms", utc=True)
    st = pd.to_datetime(d["symbol"].map(START), utc=True)
    k = (t >= st) if sample == "main" else (t < st) & (t >= pd.Timestamp(FIRST, tz="UTC"))
    return d[k & (t < pd.Timestamp(END, tz="UTC"))].reset_index(drop=True)


def book(days: list[str]) -> dict[str, pd.DataFrame]:
    sets = {}
    for n in HEAD:
        for j, p in enumerate([HEAD[n], *NEIGHBOR[n]]):
            sets[f"{n}|{j}"] = [p]
        sets[f"{n}#hour"] = [dict(thr=HEAD[n]["thr"], at=h, hold=CLOSE - HEAD[n]["at"]) for h in PLACEBO_HOURS]
    return {k: pd.concat([signals(s, load(s), days, **p) for s in START for p in ps], ignore_index=True) for k, ps in sets.items()}


def random_controls(d: pd.DataFrame, days: list[str], seed: int) -> dict[str, pd.DataFrame]:
    """side = 同一筆、方向隨機；day = 同幣同方向同時刻、前後 30 個交易日內隨機另一天。每筆 5 次。"""
    rng = np.random.default_rng(seed)
    r = d.loc[d.index.repeat(5)].reset_index(drop=True)
    side = r.assign(side=rng.choice([-1, 1], len(r)))
    idx = pd.DatetimeIndex(days)
    loc = pd.to_datetime(r["t_in"], unit="ms", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    at = idx.get_indexer(loc.dt.normalize())
    to = at + rng.choice(np.r_[-30:0, 1:31], len(r))
    good = (to >= 0) & (to < len(days))
    to = np.where(good, to, 0)
    new = (idx[to] + (loc - loc.dt.normalize()).to_numpy()).tz_localize("America/New_York").tz_convert("UTC")
    t = np.asarray((new - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms"))
    day = r.assign(t_out=t + (r["t_out"] - r["t_in"]).to_numpy(), t_in=t)[good & ~np.isin(idx[to].strftime("%Y-%m-%d"), list(EARLY))]
    return {"side": side, "day": day.reset_index(drop=True)}


def stats(name: str, sample: str, d: pd.DataFrame) -> dict:
    return {"cfg": name, "sample": sample, "n": len(d), "days": d["time"].dt.floor("D").nunique(), "win": (d["net_bp"] > 0).mean(),
            "stopped": d["stopped"].mean(), "gross_bp": d["gross_bp"].mean(), "t_gross": tday(d, "gross_bp"), "net_bp": d["net_bp"].mean(),
            "r_net": d["r_net"].mean(), "t": tday(d), "r_slip2": d["r_slip2"].mean(), "r_maker": d["r_maker"].mean(),
            "long_r": d.loc[d["side"] > 0, "r_net"].mean(), "short_r": d.loc[d["side"] < 0, "r_net"].mean()}


def main(mode: str = "") -> None:
    from research.validation_gate import GateConfig, evaluate
    days = [d for d in trading_days() if "2021-12-02" <= d < END]
    sets = book(days)
    if mode == "count":
        for k, d in sets.items():
            for s in ("main", "pre"):
                x = in_sample(d, s)
                print(k, s, len(x), "筆", x["t_in"].floordiv(86_400_000).nunique(), "天", x["symbol"].value_counts().to_dict())
        return
    jobs = {f"{k}@{s}": in_sample(d, s) for k, d in sets.items() for s in ("main", "pre")}
    for z, n in enumerate(HEAD):
        for s in ("main", "pre"):
            for c, d in random_controls(jobs[f"{n}|0@{s}"], days, 20270101 + z).items():
                jobs[f"{n}#{c}@{s}"] = d
    tr = run_orders(jobs, _Serial)
    rows = [stats(*k.split("@"), d) for k, d in sorted(tr.items())]
    for n in HEAD:
        d = tr[f"{n}|0@main"]
        rows += [stats(f"{n}|0 {s}", "main", g) for s, g in d.groupby("symbol")]
        rows += [stats(f"{n}|0 {y}", "main", g) for y, g in d.groupby(d["time"].dt.year)]
    gates = []
    c = ["symbol", "side", "time", "exit_t", "r_net"]
    for n in HEAD:
        res = evaluate(tr[f"{n}|0@main"][c + ["r_slip2"]], random_baseline=[tr[f"{n}#{x}@main"][c] for x in ("side", "day", "hour")],
                       cfg=GateConfig(family_trials=FAMILY, risk=0.003), neighbors=[tr[f"{n}|{j}@main"][c] for j in (1, 2, 3)])
        gates += [{"cfg": n, "check": k, "status": v["status"], "detail": v["detail"]} for k, v in res["checks"].items()]
        print(n, res["verdict"], res["failed"])
    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 200)
    keep = Path("output/lev_etf_close")
    keep.mkdir(parents=True, exist_ok=True)
    for n in HEAD:
        tr[f"{n}|0@main"].to_csv(keep / f"{n}.csv.gz", index=False)
    for nm, d in (("summary", pd.DataFrame(rows)), ("gate", pd.DataFrame(gates))):
        d.to_csv(OUT / f"lev_etf_close_{nm}_20270101.csv", index=False, float_format="%.5g")
        print(d.round(4).to_string(index=False))


class _Serial:
    """只有兩個幣，不用開多行程。"""

    @staticmethod
    def map(f, it, chunksize=1):
        return map(f, it)


if __name__ == "__main__":
    main(*sys.argv[1:2])
