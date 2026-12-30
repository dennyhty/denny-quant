"""M3 紙上記錄：全部用假的資料來源和假的模型，不連網。只有凍結的來回測試要 lightgbm。"""

import gzip
import hashlib
import json
import zlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
from research import paper_m3 as p  # noqa: E402
from research import shortterm_1r as m  # noqa: E402
from research import shortterm_1r_ml as ml  # noqa: E402

COINS = ["BTCUSDT"] + [f"C{k}USDT" for k in range(6)]
T0, T1 = m.ms("2026-12-01"), m.ms("2027-04-01")
JAN, FEB = m.ms("2027-01-01"), m.ms("2027-02-01")


class Source:
    """published：最後一個官方月檔已發布的月份。cut：這個時刻起的資料換掉（偷看檢查）。"""

    def __init__(self, published="2027-03", cut=None):
        self.published, self.cut = published, cut
        t = np.arange(T0, T1, m.STEP)
        self.bars = {}
        for s in COINS:
            rng = np.random.default_rng(zlib.crc32(s.encode()))
            c = 100 * np.exp(np.cumsum(rng.normal(0, .002, len(t))))
            o = np.r_[100, c[:-1]]
            wick = np.abs(rng.normal(0, .001, len(t)))
            q = rng.uniform(1e5, 2e5, len(t))
            d = {"t": t, "o": o, "h": np.maximum(o, c) * (1 + wick), "l": np.minimum(o, c) * (1 - wick), "c": c,
                 "q": q, "b": q * rng.uniform(.3, .7, len(t)), "p": rng.normal(0, 1e-3, len(t))}
            if cut:
                k = np.where(t >= cut, rng.lognormal(0, .5, len(t)), 1.0)
                d |= {x: d[x] * k for x in "ohlcqbp"}
            self.bars[s] = d

    def get(self, sym, month, kind):
        a = m.ms(f"{month}-01")
        z = m.ms(f"{pd.Period(month, 'M') + 1}-01")
        late = month > self.published
        if kind in ("bars", "head"):
            if kind == "head":
                z, late = a + m.DAY_MS, str(pd.Period(month, "M") - 1) > self.published
            d = self.bars[sym]
            k = (d["t"] >= a) & (d["t"] < z) & (not late)
            return {x: v[k] for x, v in d.items()}
        if kind == "funding":
            t = np.array([] if late else range(a, z, 8 * m.HOUR_MS), np.int64)
            return {"time": t, "rate": np.full(len(t), 1e-4)}
        if kind.endswith("_end"):
            a = z - 2 * m.DAY_MS
        t = np.array([] if late else range(max(a, T0), min(z, T1), m.HOUR_MS), np.int64)
        rng = np.random.default_rng(zlib.crc32(f"{sym}{month}{kind}".encode()))
        cols = p.FRAMES[kind.split("_")[0]]
        out = {"time": t} | {c: rng.uniform(1, 2, len(t)) for c in cols}
        if self.cut:
            out |= {c: np.where(t >= self.cut, out[c] * 3, out[c]) for c in cols}
        return out


class Model:
    def __init__(self, every):
        self.every = every

    def predict(self, X):
        hour = X[:, ml.FEATURES.index("hour")].astype(int)
        return np.where(hour % self.every == 3, .99, 0.0) if self.every else np.zeros(len(X))


MODELS = {1: Model(5), -1: Model(0)}


@pytest.fixture(autouse=True)
def short_warmup(monkeypatch):
    monkeypatch.setattr(p, "WARM_MONTHS", 1)


def make_root(path):
    (path / "pool").mkdir(parents=True)
    for month in ("2027-01", "2027-02", "2027-03"):
        pd.DataFrame({"month": month, "symbol": COINS, "rank": range(1, len(COINS) + 1)}).to_csv(path / "pool" / f"{month}.csv", index=False)
    return path


def run(root, month, source=None, now="2027-05-03", **kw):
    return p.update(root, month, models=MODELS, source=source or Source(), now=pd.Timestamp(now, tz="UTC"), **kw)


@pytest.fixture(scope="module")
def two_months(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(p, "WARM_MONTHS", 1)
    root = make_root(tmp_path_factory.mktemp("paper"))
    assert run(root, "2027-01") == ["2027-01"]
    first = p.read_ledger(root)
    assert run(root, "2027-02") == ["2027-02"]
    mp.undo()
    return root, first, p.read_ledger(root)


def test_boundary_pending_then_final_and_settled_rows_do_not_change(two_months):
    root, first, both = two_months
    waiting = first[first["pending"]]
    assert len(waiting) and (waiting["t_exit"] >= FEB).all() and waiting["r_net"].isna().all()
    key = ["book", "symbol", "t_in"]
    later = both.merge(waiting[key], on=key)
    assert len(later) == len(waiting) and not later["pending"].any() and later["r_net"].notna().all()
    done = first[~first["pending"]].sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(done, both.merge(done[key], on=key).sort_values(key)[done.columns].reset_index(drop=True))


def test_one_per_coin_and_max5_carry_over_month_boundary(two_months):
    _, _, led = two_months
    a = led[led["book"] == "all"].sort_values(["symbol", "t_in"])
    assert ((a["t_in"] < FEB) & (a["free_t"] > FEB)).any()  # 真的有跨月的單
    assert (a["t_in"] >= a.groupby("symbol")["free_t"].shift().fillna(0)).all()
    open_ = lambda g: max(((g["t_in"] <= t) & (g["t_exit"] > t)).sum() for t in g["t_in"])
    assert open_(a) > p.MAX_OPEN and open_(a[a["max5"]]) == p.MAX_OPEN
    across = a[(a["t_in"] < FEB) & (a["t_exit"] > FEB)]
    assert across["max5"].sum() <= p.MAX_OPEN


def test_start_date_is_respected(two_months, tmp_path):
    _, _, led = two_months
    assert led["t_in"].min() >= JAN
    with pytest.raises(SystemExit):
        run(make_root(tmp_path), "2026-12")
    assert run(tmp_path, None, now="2027-01-03") == []


def test_tampered_history_fails_loudly_and_writes_nothing(tmp_path):
    root = make_root(tmp_path)
    run(root, "2027-01")
    before = (root / "ledger.csv.gz").read_bytes(), (root / "state.json").read_bytes()
    path = root / "raw" / "2027-01" / "C0USDT.npz"
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["bars|h"] = d["bars|h"] * 1.2
    np.savez_compressed(path, **d)
    with pytest.raises(SystemExit, match="停止"):
        run(root, "2027-02")
    assert before == ((root / "ledger.csv.gz").read_bytes(), (root / "state.json").read_bytes())


def test_not_ready_funding_exits_cleanly_and_stores_no_empty_files(tmp_path, capsys):
    root = make_root(tmp_path)

    class NoFunding(Source):
        def get(self, sym, month, kind):
            d = super().get(sym, month, kind)
            return {k: v[:0] for k, v in d.items()} if kind == "funding" and month >= "2027-01" else d

    assert run(root, None, NoFunding()) == []
    assert "not ready" in capsys.readouterr().out
    assert not (root / "raw").exists() and not (root / "state.json").exists()
    # 只有第一個月發布時：結算一月，二月的空檔不能被存起來
    assert run(root, None, Source(published="2027-01")) == ["2027-01"]
    assert run(root, None) == ["2027-02"]  # 三月還缺四月第一天的日檔


def test_one_coin_without_funding_blocks_unless_accepted(tmp_path):
    root = make_root(tmp_path)

    class Gap(Source):
        def get(self, sym, month, kind):
            d = super().get(sym, month, kind)
            return {k: v[:0] for k, v in d.items()} if kind == "funding" and sym == "C1USDT" else d

    assert run(root, "2027-01", Gap()) == []
    assert run(root, "2027-01", Gap(), accept_missing=True) == ["2027-01"]
    assert "C1USDT" not in set(p.read_ledger(root)["symbol"])
    assert p.read_state(root)["coverage"]["2027-01"]["missing_funding"] == ["C1USDT"]
    assert "C1USDT" in p.render(p.read_state(root), p.read_ledger(root))


def test_no_lookahead():
    cut = m.ms("2027-01-20 07:00")
    store = lambda c: p.Store(p.Path("/nonexistent"), Source(cut=c))
    frames = []
    for c in (None, cut):
        s = store(c)
        data = {x: p.coin_data(s, x, "2027-01", False) for x in COINS[:3]}
        frames.append(p.month_features(data, "2027-01", JAN))
    a, b = (f[f["t"] <= cut][["symbol", "t"] + ml.FEATURES].reset_index(drop=True) for f in frames)
    assert len(a) > 1000
    pd.testing.assert_frame_equal(a, b)
    assert not frames[0].equals(frames[1])


def test_pool_rule_excludes_stocklike_and_keeps_top_n():
    table = pd.DataFrame({"symbol": [f"S{k:02d}USDT" for k in range(35)], "month": "2026-12", "quote_volume": np.arange(35, 0, -1.0),
                          "days": 30, "first_day": "", "last_day": ""})
    got = p.build_pool("2027-01", table, lambda s: s == "S00USDT", n=30)
    assert got["symbol"].tolist() == [f"S{k:02d}USDT" for k in range(1, 31)] and got["rank"].tolist() == list(range(1, 31))


# ---------------------------------------------------------------- 凍結與拒絕

def fake_model_dir(path):
    hashes = {}
    for name in p.FILES.values():
        blob = gzip.compress(name.encode(), mtime=0)
        (path / name).write_bytes(blob)
        hashes[name] = hashlib.sha256(blob).hexdigest()
    (path / "manifest.json").write_text(json.dumps({"files": hashes, "config": p.config(), "trained_cutoff": p.CUTOFF, "lightgbm": "x"}))
    return path


def test_tampered_model_or_threshold_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "WARM_MONTHS", 6)
    d = fake_model_dir(tmp_path)
    p.verify(d)
    (d / "long.txt.gz").write_bytes(b"other")
    with pytest.raises(SystemExit, match="雜湊"):
        p.load_models(d)
    fake_model_dir(d)
    monkeypatch.setattr(p, "MARGIN", 8)
    with pytest.raises(SystemExit, match="margin"):
        p.update(tmp_path / "out", model_dir=d, source=Source())
    assert not (tmp_path / "out").exists()
    with pytest.raises(SystemExit, match="不覆寫"):
        p.freeze(d)


def test_committed_model_matches_manifest(monkeypatch):
    monkeypatch.setattr(p, "WARM_MONTHS", 6)
    assert p.verify()["trained_cutoff"] == "2026-12-01"


@pytest.mark.parametrize("sub", ["web", "reports/signals", "site"])
def test_output_inside_published_folders_is_refused(sub):
    with pytest.raises(SystemExit, match="拒絕"):
        p.update(p.REPO / sub / "paper_m3", models=MODELS, source=Source())
    with pytest.raises(SystemExit):
        p.report(p.REPO / sub)


def test_test_start_can_not_write_to_project_folder():
    with pytest.raises(SystemExit, match="拒絕"):
        p.update(p.DEFAULT_ROOT, models=MODELS, source=Source(), test_start="2026-12")


def test_freeze_round_trip_is_deterministic(tmp_path):
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    t = np.sort(rng.integers(m.ms("2026-01-01"), m.ms("2026-12-01"), 6000))
    f = pd.DataFrame(rng.normal(size=(len(t), len(ml.FEATURES))), columns=ml.FEATURES).assign(t=t, symbol="X")
    data = (f, {s: ((rng.random(len(t)) < .5).astype(float), (t + m.HOUR_MS).astype(float)) for s in (1, -1)})
    a, b = (p.freeze(tmp_path / x, data=data) for x in "ab")
    assert a["files"] == b["files"]
    assert set(p.load_models(tmp_path / "a")) == {1, -1}


# ---------------------------------------------------------------- 判定表

def ledger(days, r=0.1, late=0.1, noise=0.0, pending_last=False):
    t = pd.date_range("2027-01-01 05:00", periods=days, freq="D")
    base = pd.DataFrame({"t_in": (t - pd.Timestamp(0)) // pd.Timedelta("1ms"), "month": t.strftime("%Y-%m"), "be": .5,
                         "r_net": r + noise * np.where(np.arange(days) % 2, 1, -1), "pending": False, "max5": True})
    base["net_bp"] = base["r_net"]
    out = pd.concat([base.assign(book="all"), base.assign(book="late", r_net=late, max5=False)], ignore_index=True)
    if pending_last:
        out.loc[out["t_in"] == out["t_in"].max(), ["pending", "r_net"]] = True, np.nan
    return out, sorted(base["month"].unique())


def test_decision_table_at_100_and_270_days():
    assert p.decide(*ledger(99)).startswith("累積中：99 / 100")
    assert p.decide(*ledger(100)).startswith("繼續")
    assert p.decide(*ledger(100, r=-0.01)).startswith("停")
    assert p.decide(*ledger(100, r=0.0)).startswith("停")
    assert p.decide(*ledger(269)).startswith("繼續")
    assert "提出來給 Denny" in p.decide(*ledger(270, noise=.5))
    assert p.decide(*ledger(270, noise=.5, late=-0.1)).endswith("停。")
    assert p.decide(*ledger(270, r=0.01, noise=1)).endswith("停。")  # t < 1.65
    assert "待定" in p.decide(*ledger(100, pending_last=True))


def test_decision_is_made_at_month_end_and_stop_is_final():
    led, months = ledger(300, noise=.5)
    led.loc[led["month"] <= "2027-04", "r_net"] = -0.1  # 早停點（4 月底）是負的，之後再好也不翻案
    assert p.decide(led, months).startswith("停：2027-04")
