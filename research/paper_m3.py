"""M3 紙上記錄：模型凍結後，用幣安公開歷史檔事後重播。規則：docs/prereg/paper_m3_20261231.md。不下單、不發通知。

python -m research.paper_m3 freeze      # 只做一次：訓練兩個模型存進 research/paper_m3_model/（已有 manifest 就拒絕）
python -m research.paper_m3 update      # 每月約 3 號：結算還沒結算的完整月份
python -m research.paper_m3 report      # 印出並寫 report.md
python -m research.paper_m3 staleness   # 只描述：模型晚一季、兩季的回測

輸出：/mnt/project-files/paper_m3/（PAPER_M3_DIR 可改）。特徵、模擬、同幣一張、最多 5 張都直接用回測的函式。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from denny_quant import pit_universe as pit
from denny_quant.binance_history import _months, _read_zip, clean
from research import shortterm_1r as m
from research import shortterm_1r_data as sd
from research import shortterm_1r_m3 as m3
from research import shortterm_1r_ml as ml
from research.crypto_st import tday
from research.new_listing import is_stocklike

REPO = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO / "research" / "paper_m3_model"
SHARED = Path("/mnt/project-files")
DEFAULT_ROOT = SHARED / "paper_m3"

# ---------------------------------------------------------------- 凍結的設定（和 manifest 不一致就拒絕執行）
CUTOFF, START_MONTH = "2026-12-01", "2027-01"
MARGIN, MAX_OPEN, LATE_BARS, POOL_N, ROUNDS, MIN_LEAF, WARM_MONTHS = 10, 5, 1, 30, 400, 2000, 6
CHECK_DAYS, FINAL_DAYS, FINAL_T = 100, 270, 1.65
FILES = {1: "long.txt.gz", -1: "short.txt.gz"}
BARS = "tohlcqbp"
FRAMES = {"metrics": ["oi", "account_ratio", "top_position_ratio"], "depth": ["p-5", "p-1", "p1", "p5"], "spot": ["q", "b"]}
BOOKS = (("all", "全部訊號"), ("max5", "最多 5 張"), ("late", "晚 5 分鐘進場"))
DAY = m.DAY_MS


def config() -> dict:
    return {"cutoff": CUTOFF, "start_month": START_MONTH, "margin": MARGIN, "max_open": MAX_OPEN, "late_bars": LATE_BARS,
            "pool_n": POOL_N, "rounds": ROUNDS, "min_leaf": MIN_LEAF, "warm_months": WARM_MONTHS, "cap_bars": m.CAP["M1"],
            "stop_atr_floor": list(m.DIST["M1"]), "fee": m.FEE, "maker": m.MAKER, "slip_major": m.slip_of("M1", "BTCUSDT"),
            "slip_alt": m.slip_of("M1", "XXXUSDT"), "majors": list(m.MAJORS), "check_days": CHECK_DAYS, "final_days": FINAL_DAYS,
            "final_t": FINAL_T, "params": ml.PARAMS, "features": ml.FEATURES}


class NotReady(Exception):
    pass


def lightgbm():
    try:
        import lightgbm as lgb
    except ImportError as e:
        raise SystemExit("需要 lightgbm（刻意不放 requirements）：pip install lightgbm==4.7.0") from e
    return lgb


# ---------------------------------------------------------------- 凍結模型

def training_frame() -> tuple[pd.DataFrame, dict]:
    """樣本 A（和第二輪同一支程式），回傳 (特徵列, {side: (y, t_exit)})。要研究資料快取（ST1R_LOCAL）。"""
    with ProcessPoolExecutor(4) as ex:
        f = m3.build("A", m.read_pool(), ex)
    return f, {s: (f[f"y_M1_{s}"].to_numpy(float), f[f"x_M1_{s}"].to_numpy(float)) for s in (1, -1)}


def freeze(model_dir: Path = MODEL_DIR, cutoff: str = CUTOFF, data: tuple | None = None) -> dict:
    """和樣本 C 一樣：只用 cutoff 前已出場的樣本訓練一次。cutoff 不是 2026-12-01 只給驗證用，不能寫進正式目錄。"""
    path = model_dir / "manifest.json"
    if path.exists():
        raise SystemExit(f"{path} 已經存在：模型已凍結，不覆寫。")
    if cutoff != CUTOFF and model_dir.resolve() == MODEL_DIR:
        raise SystemExit("正式模型目錄只接受凍結的 cutoff。")
    lgb = lightgbm()
    f, labels = data or training_frame()
    a, models = m.ms(cutoff), []
    ml.walk_forward(f, labels, rounds=ROUNDS, min_leaf=MIN_LEAF, extra=f.iloc[:1].assign(t=a),
                    periods=[(a, a + DAY)], models=models, log="freeze")
    model_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for side, model in zip(labels, models):
        blob = gzip.compress(model.model_to_string().encode(), mtime=0)
        (model_dir / FILES[side]).write_bytes(blob)
        hashes[FILES[side]] = hashlib.sha256(blob).hexdigest()
    man = {"files": hashes, "lightgbm": lgb.__version__, "rows_in_sample": len(f),
           "train_rows": {FILES[s]: int((ml.train_mask(t, a) & np.isfinite(y)).sum()) for s, (y, t) in labels.items()},
           "trained_cutoff": cutoff, "config": config()}
    path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    return man


def verify(model_dir: Path = MODEL_DIR) -> dict:
    path = model_dir / "manifest.json"
    if not path.exists():
        raise SystemExit(f"沒有 {path}：模型還沒凍結。")
    man = json.loads(path.read_text())
    if man["config"] != config():
        bad = sorted(k for k in set(man["config"]) | set(config()) if man["config"].get(k) != config().get(k))
        raise SystemExit(f"拒絕執行：凍結設定和程式不一致 {bad}")
    for name in FILES.values():
        p = model_dir / name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != man["files"].get(name):
            raise SystemExit(f"拒絕執行：模型檔 {name} 雜湊和 manifest 不一致。")
    return man


def load_models(model_dir: Path = MODEL_DIR) -> dict:
    man = verify(model_dir)
    lgb = lightgbm()
    if lgb.__version__ != man["lightgbm"]:
        print(f"注意：lightgbm {lgb.__version__}，凍結時是 {man['lightgbm']}。", file=sys.stderr)
    return {s: lgb.Booster(model_str=gzip.decompress((model_dir / n).read_bytes()).decode()) for s, n in FILES.items()}


# ---------------------------------------------------------------- 下載（只有 data.binance.vision；代號清單用同一個 bucket 的 S3 列表）

def _days(month: str) -> list[str]:
    p = pd.Period(month, "M")
    return list(pd.date_range(p.start_time, p.end_time.floor("D")).strftime("%Y-%m-%d"))


def _empty(cols) -> dict:
    return {c: np.array([], float) for c in cols}


def _bars(sym: str, kind_dir: str, stamp: str) -> dict:
    """5 分 K（量 > 0）＋溢價指數；型別和研究快取 npz 相同（q、b、p 是 float32）。"""
    k, p = (sd.klines(f"futures/um/{kind_dir}/{x}/{sym}/5m/{sym}-5m-{stamp}.zip") for x in ("klines", "premiumIndexKlines"))
    if k is None:
        return _empty(BARS)
    k = k[k[5] > 0].drop_duplicates(0).sort_values(0)
    out = {"t": k[0].to_numpy(np.int64)} | {n: k[c].to_numpy(np.float64) for n, c in zip("ohlc", (1, 2, 3, 4))}
    prem = p.drop_duplicates(0).set_index(0)[4].reindex(k[0]).to_numpy() if p is not None else np.full(len(k), np.nan)
    return out | {"q": k[7].to_numpy(np.float32), "b": k[10].to_numpy(np.float32), "p": prem.astype(np.float32)}


class Vision:
    """data.binance.vision。測試用假的來源取代這個類別。"""

    def get(self, sym: str, month: str, kind: str) -> dict:
        if kind == "bars":
            return _bars(sym, "monthly", month)
        if kind == "head":  # 次月第一天：只給月底進場的單出場用
            return _bars(sym, "daily", f"{month}-01")
        if kind == "funding":
            d = sd.funding_month((sym, month))
        elif kind == "spot":
            d = sd.spot_month((sym, month))
        else:  # metrics / depth；*_end = 該月最後兩天（暖身）
            name, days = kind.split("_")[0], _days(month)
            with ThreadPoolExecutor(sd.WORKERS) as ex:
                got = list(ex.map({"metrics": sd.metrics_day, "depth": sd.depth_day}[name],
                                  [(sym, x) for x in (days[-2:] if kind.endswith("_end") else days)]))
            got = [x for x in got if x is not None]
            d = pd.concat(got).drop_duplicates("time").sort_values("time") if got else None
        cols = ["time", "rate"] if kind == "funding" else ["time", *FRAMES[kind.split("_")[0]]]
        return _empty(cols) if d is None else {c: d[c].to_numpy(np.int64 if c == "time" else float) for c in cols}

    def volumes(self, month: str) -> pd.DataFrame:
        """所有 USDT 永續在 month 的成交額（pit_universe 同一種加總與排除清單）。"""
        s = requests.Session()
        syms = pit.list_um_symbols(s)

        def one(sym):
            d = sd.get_csv(f"futures/um/monthly/klines/{sym}/1d/{sym}-1d-{month}.zip", header=None, low_memory=False)
            if d is None:
                return None
            return {"symbol": sym, "month": month} | pit.summarize_month(d.to_csv(index=False, header=False))

        with ThreadPoolExecutor(sd.WORKERS) as ex:
            return pd.DataFrame([x for x in ex.map(one, syms) if x], columns=pit.TABLE_COLUMNS)

    def stocklike(self, sym: str, upto: str) -> bool:
        """crypto_st_data._stock 同一判斷，但只用到 upto 月的 4h 月檔，不寫共用快取。"""
        for k in range(6):  # 列檔函式本身不重試
            try:
                s = requests.Session()
                keys = [x for x in _months(sym, "4h", s) if x[-11:-4] <= upto]
                if not keys:
                    return False
                with ThreadPoolExecutor(8) as ex:
                    d = clean(pd.concat(list(ex.map(lambda x: _read_zip(x, s), keys))))
                return bool(len(d)) and bool(is_stocklike(d))
            except (requests.RequestException, RuntimeError):
                if k == 5:
                    raise
                time.sleep(2 * (k + 1))


class Store:
    """原始資料每（月, 幣）一個 npz。下載的東西先放記憶體，結算成功才寫檔；寫過的永遠不重抓、不改。"""

    def __init__(self, root: Path, source):
        self.root, self.source, self.mem, self.dirty = root, source, {}, set()

    def path(self, sym: str, month: str) -> Path:
        return self.root / "raw" / month / f"{sym}.npz"

    def get(self, sym: str, month: str, kind: str) -> dict:
        key = (sym, month)
        if key not in self.mem:
            p = self.path(sym, month)
            have = {}
            if p.exists():
                with np.load(p) as z:
                    for name in z.files:
                        k, c = name.split("|")
                        have.setdefault(k, {})[c] = z[name]
            self.mem[key] = have
        if kind not in self.mem[key]:
            self.mem[key][kind] = self.source.get(sym, month, kind)
            self.dirty.add(key)
        return self.mem[key][kind]

    def keys(self) -> set:
        return {(key, kind) for key, have in self.mem.items() for kind in have}

    def forget(self, keep: set) -> None:
        """丟掉 keep 之後才下載的東西（還沒寫檔）。"""
        for key, have in self.mem.items():
            for kind in [k for k in have if (key, k) not in keep]:
                del have[kind]

    def commit(self) -> None:
        for sym, month in sorted(self.dirty):
            p = self.path(sym, month)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f"{sym}.tmp.npz")
            np.savez_compressed(tmp, **{f"{k}|{c}": v for k, d in self.mem[sym, month].items() for c, v in d.items()})
            tmp.replace(p)
        self.dirty.clear()


# ---------------------------------------------------------------- 幣池

def build_pool(month: str, table: pd.DataFrame, stocklike, n: int = POOL_N) -> pd.DataFrame:
    """shortterm_1r_data.dec_pool 的一般化：上月成交額、排除美股／商品、前 30。table = 上個月的成交額表。"""
    mem = pit.membership(n=60, table=table)
    mem = mem[mem["month"] == month]
    q = table[table["month"] == str(pd.Period(month, "M") - 1)].set_index("symbol")["quote_volume"]
    mem = mem.assign(q=mem["symbol"].map(q))
    bad = {s for s in mem["symbol"] if stocklike(s)}
    mem = mem[~mem["symbol"].isin(bad)].sort_values("q", ascending=False).head(n)
    if len(mem) != n:
        raise NotReady(f"{month} 幣池只有 {len(mem)} 個（上月成交額檔不齊？）")
    return mem.assign(rank=range(1, n + 1))[["month", "symbol", "rank"]].reset_index(drop=True)


def pool_of(root: Path, source, month: str) -> tuple[list[str], tuple | None]:
    """已結算過的月份讀存檔；否則新建，回傳 (代號, 要存的 (pool, 成交額表))。"""
    p = root / "pool" / f"{month}.csv"
    if p.exists():
        return pd.read_csv(p)["symbol"].tolist(), None
    table = source.volumes(str(pd.Period(month, "M") - 1))
    pool = build_pool(month, table, lambda s: source.stocklike(s, str(pd.Period(month, "M") - 1)))
    return pool["symbol"].tolist(), (pool, table)


# ---------------------------------------------------------------- 一個月的特徵、預測、交易

def check_published(store: Store, month: str) -> None:
    """官方月檔（資金費率、5 分 K、現貨）和次月第一天的日檔都在才結算。"""
    nxt = str(pd.Period(month, "M") + 1)
    for kind, mo in (("funding", month), ("bars", month), ("head", nxt), ("spot", month)):
        if not len(next(iter(store.get("BTCUSDT", mo, kind).values()))):
            raise NotReady(f"BTCUSDT {mo} 的 {kind} 檔還沒出來")


def check_funding(store: Store, month: str, pool: list[str], accept_missing: bool) -> list[str]:
    """回傳缺官方資金費率、記「缺」的幣。"""
    missing = [s for s in pool if len(store.get(s, month, "bars")["t"]) and not len(store.get(s, month, "funding")["time"])]
    if missing and not accept_missing:
        raise NotReady(f"{month} 這些幣有 K 線但沒有官方資金費率檔：{missing}。確定不會再發布才用 --accept-missing（記缺、不交易）")
    return missing


def coin_data(store: Store, sym: str, month: str, next_funding: bool) -> dict:
    p = pd.Period(month, "M")
    nxt, prev = str(p + 1), str(p - 1)
    raw = [store.get(sym, str(p - k), "bars") for k in range(WARM_MONTHS, -1, -1)] + [store.get(sym, nxt, "head")]
    cols = {k: np.concatenate([r[k] for r in raw]) for k in BARS}
    out = {"bars": m.segments(cols["t"].astype(np.int64), *(cols[k].astype(np.float64) for k in BARS[1:])) if len(cols["t"]) else []}
    fund = [store.get(sym, x, "funding") for x in [prev, month] + ([nxt] if next_funding else [])]
    ft = np.concatenate([x["time"] for x in fund]).astype(np.int64) // 60_000 * 60_000
    ft, first = np.unique(ft, return_index=True)
    out["fund"] = (ft, np.concatenate([x["rate"] for x in fund]).astype(float)[first]) if len(ft) else m3.NO_FUND
    for name, parts in (("metrics", [(prev, "metrics_end"), (month, "metrics")]), ("depth", [(prev, "depth_end"), (month, "depth")]),
                        ("spot", [(prev, "spot"), (month, "spot")])):
        got = [store.get(sym, mo, kind) for mo, kind in parts]
        d = pd.DataFrame({c: np.concatenate([g[c] for g in got]) for c in ["time", *FRAMES[name]]})
        d = d.drop_duplicates("time").sort_values("time")
        out[name] = d.set_index(d["time"].astype("int64"))[FRAMES[name]].astype(float)
    return out


def month_features(data: dict, month: str, start: int) -> pd.DataFrame:
    nxt = m.ms(f"{pd.Period(month, 'M') + 1}-01")
    btc = ml.btc_returns(data["BTCUSDT"]["bars"])
    members = {s: {month} for s in data}
    parts = [ml.symbol_features(s, d, btc, members, end=nxt + DAY) for s, d in sorted(data.items()) if d["bars"]]
    parts = [p for p in parts if len(p)]
    cols = ["symbol", "seg", "i", "t", "atr_exact"] + ml.FEATURES
    if not parts:
        return pd.DataFrame(columns=cols)
    f = pd.concat(parts, ignore_index=True)
    f = f[(f["t"] >= start) & (f["t"] < nxt)].reset_index(drop=True)
    return ml.add_cross(f)[cols].sort_values(["t", "symbol"], ignore_index=True)


def candidates(f: pd.DataFrame, side: np.ndarray, data: dict, lag: int = 0) -> pd.DataFrame:
    """ml.trade 的前半段（還沒做同幣一張；要跨月一起做）。lag = 晚幾根 5 分 K 進場。"""
    c = f.loc[side != 0, ["symbol", "seg", "i", "atr_exact"]].assign(side=side[side != 0])
    parts = []
    for (sym, s), g in c.groupby(["symbol", "seg"]):
        b = data[sym]["bars"][s]
        g = g[g["i"] + lag < len(b.t)]
        i = g["i"].to_numpy(np.int64) + lag
        cand = pd.DataFrame({"i": i, "x": i + m.CAP["M1"], "side": g["side"].to_numpy(), "d": m.stop_dist("M1", g["atr_exact"])})
        parts.append(m.simulate(b, sym, cand, data[sym]["fund"], m.slip_of("M1", sym)))
    return m.concat(parts)


def run_month(store: Store, models: dict, month: str, pool: list[str], missing: list[str], start: int, next_funding: bool):
    syms = sorted(set(pool) | {"BTCUSDT"})
    data = {s: coin_data(store, s, month, next_funding) for s in syms}
    f = month_features({s: d for s, d in data.items() if s in pool or s == "BTCUSDT"}, month, start)
    f = f[f["symbol"].isin(pool)].reset_index(drop=True)
    if not len(f):
        raise NotReady(f"{month} 沒有任何特徵列")
    X = f[ml.FEATURES].to_numpy(np.float32)
    pred = {s: np.asarray(models[s].predict(X), float) for s in (1, -1)}
    side = ml.choose(pred[1], pred[-1], m3.be_of(f, "A"), MARGIN)
    side = np.where(f["symbol"].isin(missing), 0, side)
    books = {name: candidates(f, side, data, lag) for name, lag in (("all", 0), ("late", LATE_BARS))}
    in_month = set(pd.date_range(f"{month}-01", periods=len(_days(month)), freq="D").to_numpy().astype("datetime64[D]").astype(np.int64))
    days = {k: len(in_month - set(np.concatenate([d[k].index.to_numpy(np.int64) for d in data.values()]) // DAY))
            for k in ("metrics", "depth", "spot")}
    cov = {"month": month, "pool": len(pool), "with_data": sorted(f["symbol"].unique().tolist()),
           "no_data": sorted(set(pool) - set(f["symbol"])), "missing_funding": missing, "rows": len(f),
           "days_without_any_file": days,
           "nan_share": {c: round(float(f[c].isna().mean()), 4) for c in ("prem", "fund_last", "oi1", "acct", "imb1", "stk4")}}
    preds = f[["symbol", "t", "atr_exact"]].assign(p_long=pred[1], p_short=pred[-1])
    return books, cov, preds, f


# ---------------------------------------------------------------- 結算

def check_out(root: Path, test: bool) -> Path:
    r = root.resolve()
    for name in ("web", "reports", "site"):
        if r.is_relative_to((REPO / name).resolve()):
            raise SystemExit(f"拒絕：輸出不能放在 repo 的 {name}/（會公開到網站）。")
    if test and r.is_relative_to(SHARED.resolve()):
        raise SystemExit("拒絕：測試用起始月份不能寫進專案資料夾。")
    return r


def read_state(root: Path) -> dict:
    p = root / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"months": [], "coverage": {}}


def read_ledger(root: Path) -> pd.DataFrame:
    p = root / "ledger.csv.gz"
    return pd.read_csv(p, dtype={"month": str}) if p.exists() else pd.DataFrame()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _csv(path: Path, d: pd.DataFrame) -> None:
    text = d.to_csv(index=False).encode()
    _write(path, gzip.compress(text, mtime=0) if path.suffix == ".gz" else text)


LEDGER = ["book", "month", "symbol", "side", "t_in", "t_exit", "free_t", "kind", "d", "be", "gross_bp", "fund_bp", "net_bp",
          "r_net", "r_slip2", "pending", "max5"]
FUND_COLS = ["fund_bp", "net_bp", "r_net", "r_slip2"]


def build_ledger(per_month: dict, months: list[str]) -> pd.DataFrame:
    """跨月一起做同幣一張與最多 5 張。最後一個月持有到次月的單，資金費率還沒有官方檔 → pending。"""
    out = []
    for name in ("all", "late"):
        tr = m.concat([per_month[mo][name] for mo in months])
        if not len(tr):
            continue
        tr = m.one_at_a_time(tr).sort_values(["t_in", "symbol"]).reset_index(drop=True)
        tr = tr.assign(book=name, month=m.month_of(tr["t_in"].to_numpy()))
        last_end = m.ms(f"{pd.Period(months[-1], 'M') + 1}-01")
        tr["pending"] = (tr["month"] == months[-1]) & (tr["t_exit"] >= last_end)
        tr.loc[tr["pending"], FUND_COLS] = np.nan
        tr["max5"] = m3.cap_open(tr, MAX_OPEN)[0] if name == "all" else False
        out.append(tr[LEDGER])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=LEDGER)


def assert_unchanged(old: pd.DataFrame, new: pd.DataFrame, months: list[str]) -> None:
    """已結算月份的單不可以變；唯一允許的是 pending 的單補上資金費率。"""
    if not len(old):
        return
    key = ["book", "t_in", "symbol"]
    a, b = (x[x["month"].astype(str).isin(months)].sort_values(key).reset_index(drop=True) for x in (old, new))
    if len(a) != len(b) or not (a[key].to_numpy() == b[key].to_numpy()).all():
        raise SystemExit(f"停止：已結算月份的單變了（舊 {len(a)} 筆、重算 {len(b)} 筆）。沒有寫入任何東西。")
    was_pending = a["pending"].astype(bool).to_numpy()
    for c in LEDGER:
        if c in ("book", "symbol", "month", "pending"):
            continue
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        same = np.isclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True)
        if c in FUND_COLS:
            same |= was_pending
        if not same.all():
            raise SystemExit(f"停止：已結算月份的欄位 {c} 有 {int((~same).sum())} 筆和重算不同。沒有寫入任何東西。")


def update(root: Path, month: str | None = None, model_dir: Path = MODEL_DIR, source=None, models=None,
           accept_missing: bool = False, test_start: str | None = None, now: pd.Timestamp | None = None) -> list[str]:
    """結算還沒結算的完整月份（依序），回傳這次結算的月份。test_start／now 只給驗證用，CLI 沒有。

    每次都從第一個月用存下來的資料重算整本帳，和已寫的帳比對（同幣一張、最多 5 張才能正確跨月）。
    """
    root = check_out(Path(root), test_start is not None)
    if models is None:
        cutoff_ok = verify(model_dir)["trained_cutoff"] == CUTOFF
        if not cutoff_ok and test_start is None:
            raise SystemExit("拒絕：這不是凍結的模型。")
        models = load_models(model_dir)
    source = source or Vision()
    first = test_start or START_MONTH
    start = m.ms(f"{first}-01")
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    done_until = str(now.tz_localize(None).to_period("M") - 1)
    if month is not None:
        if month < first:
            raise SystemExit(f"{month} 在開始月份 {first} 之前。")
        done_until = min(done_until, month)
    state = read_state(root)
    settled = state["months"]
    todo = [str(p) for p in pd.period_range(first, done_until, freq="M")][len(settled):] if done_until >= first else []
    if not todo:
        print(f"沒有要結算的月份（已結算到 {settled[-1] if settled else '無'}，開始月份 {first}）。")
        return []
    store, pools, new = Store(root, source), {}, []
    try:
        for mo in todo:
            seen = store.keys()
            check_published(store, mo)  # 先確認發布了，才用上月成交額建幣池
            syms, fresh = pool_of(root, source, mo)
            pools[mo] = (syms, fresh, check_funding(store, mo, syms, accept_missing))
            new.append(mo)
    except NotReady as e:
        store.forget(seen)  # 還沒發布的「空檔」不能存起來
        print(f"not ready：{e}")
    if not new:
        return []
    months, per_month, extra = settled + new, {}, {}
    for k, mo in enumerate(months):
        syms, _, missing = pools[mo] if mo in pools else (pool_of(root, source, mo)[0], None, state["coverage"][mo]["missing_funding"])
        books, cov, preds, _ = run_month(store, models, mo, syms, missing, start, next_funding=k + 1 < len(months))
        per_month[mo] = books
        extra[mo] = (cov, preds)
        print(f"{mo}：{cov['rows']} 列、{len(cov['with_data'])} 個幣", flush=True)
    ledger = build_ledger(per_month, months)
    old = read_ledger(root)
    assert_unchanged(old, ledger, settled)
    store.commit()
    for mo in new:
        _, fresh, _ = pools[mo]
        if fresh:
            _csv(root / "pool" / f"{mo}.csv", fresh[0])
            _csv(root / "pool" / f"{mo}_volume.csv.gz", fresh[1])
        _csv(root / "pred" / f"{mo}.csv.gz", extra[mo][1])
        state["coverage"][mo] = extra[mo][0]
    _csv(root / "ledger.csv.gz", ledger)
    state["months"] = months
    _write(root / "state.json", json.dumps(state, indent=1, ensure_ascii=False).encode())  # 最後寫：中斷就整月重來
    return new


# ---------------------------------------------------------------- 報告

def book_of(ledger: pd.DataFrame, name: str) -> pd.DataFrame:
    if not len(ledger):
        return pd.DataFrame(columns=LEDGER)
    g = ledger[ledger["book"] == ("late" if name == "late" else "all")]
    return g[g["max5"].astype(bool)] if name == "max5" else g


def stats(tr: pd.DataFrame) -> dict:
    """已定案的單。days = 有單的日子（含還在等資金費率的）。"""
    days = pd.to_datetime(tr["t_in"], unit="ms").dt.floor("D").nunique() if len(tr) else 0
    x = tr[~tr["pending"].astype(bool)] if len(tr) else tr
    if not len(x):
        return {"n": 0, "days": days, "win": np.nan, "be": np.nan, "r": np.nan, "sum_r": 0.0, "t": np.nan}
    x = x.assign(time=pd.to_datetime(x["t_in"].astype("int64"), unit="ms"), r_net=x["r_net"].astype(float))
    return {"n": len(x), "days": days, "win": (x["net_bp"] > 0).mean(), "be": x["be"].astype(float).mean(),
            "r": x["r_net"].mean(), "sum_r": x["r_net"].sum(), "t": tday(x) if len(x) > 1 else np.nan}


def decide(ledger: pd.DataFrame, months: list[str]) -> str:
    """凍結的判定表。只在月底判定：第一個累計有單日子達標的月份。"""
    passed_100 = None
    for mo in months:
        upto = ledger[ledger["month"].astype(str) <= mo] if len(ledger) else ledger
        a = book_of(upto, "all")
        s = stats(a)
        waiting = len(upto) and upto["pending"].astype(bool).any()
        if passed_100 is None and s["days"] >= CHECK_DAYS:
            if waiting:
                return f"{mo} 滿 {CHECK_DAYS} 天：待定（月底的單還在等次月資金費率檔）"
            if not s["r"] > 0:
                return f"停：{mo} 底 {s['days']} 個有單日，全部訊號平均淨 R {s['r']:+.3f} ≤ 0，這條線索結束。"
            passed_100 = f"{mo} 底 {s['days']} 天、平均淨 R {s['r']:+.3f} > 0，通過早停點"
        if s["days"] >= FINAL_DAYS:
            if waiting:
                return f"{mo} 滿 {FINAL_DAYS} 天：待定（月底的單還在等次月資金費率檔）"
            r5, rl = stats(book_of(upto, "max5"))["r"], stats(book_of(upto, "late"))["r"]
            head = f"{mo} 底 {s['days']} 天：按日 t {s['t']:.2f}、最多 5 張 {r5:+.3f}R、晚 5 分鐘 {rl:+.3f}R。"
            if s["t"] >= FINAL_T and r5 > 0 and rl > 0:
                return head + "達到條件：提出來給 Denny 決定（不自動上線）。"
            return head + "沒達到條件：停。"
    days = stats(book_of(ledger, "all"))["days"]
    if passed_100:
        return f"繼續（不提上線）：{passed_100}；目前 {days} / {FINAL_DAYS} 天。"
    return f"累積中：{days} / {CHECK_DAYS} 個有單的日子，還不下結論。"


def render(state: dict, ledger: pd.DataFrame) -> str:
    months = state["months"]
    out = ["# M3 紙上記錄", "", "只是紙上記錄：沒有下單。模型凍結在 2026-12-01 前的資料，之後不重訓（越後面越舊）。", ""]
    if not months:
        return "\n".join(out + ["還沒有任何結算的月份。", ""])
    out += [f"已結算：{months[0]}～{months[-1]}。", "", f"**判定狀態：{decide(ledger, months)}**", ""]
    pct = lambda x: "–" if pd.isna(x) else f"{x:.1%}"
    num = lambda x, f="+.3f": "–" if pd.isna(x) else format(x, f)
    for name, title in BOOKS:
        b = book_of(ledger, name)
        out += [f"## {title}", "", "| 期間 | 筆數 | 有單日 | 勝率 | 打平 | 平均淨 R | 合計 R | 按日 t |", "|---|---|---|---|---|---|---|---|"]
        rows = [(mo, b[b["month"].astype(str) == mo] if len(b) else b) for mo in months] + [("累計", b)]
        for label, g in rows:
            s = stats(g)
            out.append(f"| {label} | {s['n']} | {s['days']} | {pct(s['win'])} | {pct(s['be'])} | {num(s['r'])} | "
                       f"{num(s['sum_r'], '+.1f')} | {num(s['t'], '.2f')} |")
        out.append("")
    wait = int(ledger["pending"].astype(bool).sum()) if len(ledger) else 0
    if wait:
        out += [f"另有 {wait} 筆（含各本帳）持有到下個月，等次月資金費率檔出來才計入。", ""]
    out += ["## 資料缺漏", "", "| 月 | 有資料的幣 | 沒資料 | 缺資金費率（不交易） | 整天沒檔（持倉量／深度／現貨） | 特徵缺值比例（溢價／資金費／持倉量／深度／現貨） |",
            "|---|---|---|---|---|---|"]
    for mo in months:
        c = state["coverage"][mo]
        n, d = c["nan_share"], c["days_without_any_file"]
        out.append(f"| {mo} | {len(c['with_data'])}/{c['pool']} | {' '.join(c['no_data']) or '無'} | {' '.join(c['missing_funding']) or '無'} | "
                   f"{d['metrics']}／{d['depth']}／{d['spot']} | " + "／".join(f"{n[k]:.1%}" for k in ("prem", "fund_last", "oi1", "imb1", "stk4")) + " |")
    return "\n".join(out + [""])


def report(root: Path) -> str:
    root = check_out(Path(root), False)
    text = render(read_state(root), read_ledger(root))
    _write(root / "report.md", text.encode())
    return text


# ---------------------------------------------------------------- 模型變舊的影響（只描述）

def staleness(model_dir: Path = MODEL_DIR, data: tuple | None = None) -> pd.DataFrame:
    """樣本 A 2023Q3～2026Q4：每季改用當季／前一季／前兩季訓練的模型，其他完全相同。"""
    f, labels = data or training_frame()
    models: list = []
    ml.walk_forward(f, labels, models=models, log="stale")
    quarter = pd.to_datetime(f["t"], unit="ms").dt.to_period("Q").astype(str).to_numpy()
    names = [q for q in ml.QUARTERS if (quarter == q).any()]
    assert len(models) == 2 * len(names)
    X = f[ml.FEATURES].to_numpy(np.float32)
    coins = {s: {"bars": m.load(s), "fund": m3.funding("A", s)} for s in f["symbol"].unique()}
    rows = []
    for lag in (0, 1, 2):
        pred = {s: np.full(len(f), np.nan) for s in (1, -1)}
        for n in range(2, len(names)):
            here = quarter == names[n]
            for k, side in enumerate(labels):
                pred[side][here] = models[2 * (n - lag) + k].predict(X[here])
        tr = m3.book(f, pred, "A", coins)
        tr = tr[tr["time"] >= pd.Timestamp("2023-07-01", tz="UTC")]
        rows.append({"model_quarters_old": lag, "n": len(tr), "win": (tr["net_bp"] > 0).mean(), "be_win": tr["be"].mean(),
                     "r_net": tr["r_net"].mean(), "t_day": tday(tr)})
    d = pd.DataFrame(rows)
    model_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(model_dir / "staleness.csv", index=False, float_format="%.5g")
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="M3 紙上記錄（不下單）")
    ap.add_argument("command", choices=["freeze", "update", "report", "staleness"])
    ap.add_argument("--month", help="update：最多結算到這個月 YYYY-MM")
    ap.add_argument("--accept-missing", action="store_true", help="update：缺官方資金費率的幣記缺、不交易，照樣結算")
    a = ap.parse_args(argv)
    root = Path(os.environ.get("PAPER_M3_DIR") or DEFAULT_ROOT)
    if a.command == "freeze":
        print(json.dumps({k: v for k, v in freeze().items() if k != "config"}, indent=1))
    elif a.command == "staleness":
        print(staleness().round(4).to_string(index=False))
    elif a.command == "report":
        verify()
        print(report(root))
    else:
        verify()
        if root == DEFAULT_ROOT and not SHARED.is_dir():
            raise SystemExit("沒有 /mnt/project-files；用 PAPER_M3_DIR 指定輸出位置。")
        if update(root, a.month, accept_missing=a.accept_missing):
            print(report(root))


if __name__ == "__main__":
    main()
