"""策略驗證關卡的測試：全部用合成交易，不連網；帳本寫在 tmp 路徑。"""
import numpy as np
import pandas as pd
import pytest

from research.experiments import read_ledger
from research.validation_gate import GateConfig, evaluate, family_p, report_md, run_cli


def make_trades(n=2000, mean=0.2, seed=0, start="2021-01-01", end="2025-12-31", sd=1.0, n_symbols=40) -> pd.DataFrame:
    """合成交易：進場時間在區間內均勻分布，持有 4～96 小時，多空各半，散在 n_symbols 個幣。"""
    rng = np.random.default_rng(seed)
    lo, hi = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    secs = rng.uniform(0, (hi - lo).total_seconds(), n)
    t = (lo + pd.to_timedelta(secs, unit="s")).floor("h")
    hold = pd.to_timedelta(rng.integers(4, 97, n), unit="h")
    r = rng.normal(mean, sd, n)
    return pd.DataFrame({"symbol": [f"C{k}USDT" for k in rng.integers(0, n_symbols, n)],
                         "side": rng.choice([1, -1], n), "time": t, "exit_t": t + hold, "r": r, "r_net": r}
                        ).sort_values("exit_t").reset_index(drop=True)


CFG = GateConfig(n_trials=1, family_trials=1)


def status(res, name):
    return res["checks"][name]["status"]


def test_pure_noise_fails():
    res = evaluate(make_trades(mean=0.0, seed=1), cfg=CFG)
    assert not res["passed"]
    assert res["verdict"].startswith("FAIL")
    assert res["checks"]["cluster_t"]["meets"] is False
    assert status(res, "family_p") == "fail"


def test_clear_edge_passes_basic_checks_and_is_incomplete():
    res = evaluate(make_trades(mean=0.2, seed=2), cfg=CFG)
    for name in ("n_clusters", "family_p", "halves", "robust_drop_coins", "robust_drop_year", "robust_drop_days"):
        assert res["checks"][name]["passed"], (name, res["checks"][name])
    assert res["failed"] == []
    # 沒給對照／滑價加倍／高原／基準帳本：略過，不算通過，結論是 incomplete，passed 也必須是 False
    assert not res["passed"]
    assert set(res["skipped"]) == {"beats_control", "double_slippage", "plateau", "baseline_corr"}
    assert res["incomplete"] and res["verdict"].startswith("INCOMPLETE")
    assert res["checks"]["beats_control"]["passed"] is False
    c = res["checks"]["cluster_t"]
    assert set(c["per_clustering"]) == {"進場日+方向", "出場日+方向", "ISO週(進場)", "月(進場)"}
    assert c["value"] == min(c["per_clustering"].values())
    assert res["checks"]["sides"]["status"] == "info"


def test_family_count_tightens_but_ledger_total_does_not():
    tr = make_trades(mean=0.08, n=2000, seed=3)
    one = evaluate(tr, cfg=GateConfig(n_trials=1, family_trials=1))["checks"]["family_p"]
    assert one["passed"]
    assert not evaluate(tr, cfg=GateConfig(n_trials=1, family_trials=500))["checks"]["family_p"]["passed"]
    # 帳本累計很大時，family_p 完全不變；累計 t 只列出來
    big = evaluate(tr, cfg=GateConfig(n_trials=2181, family_trials=1))
    assert big["checks"]["family_p"]["value"] == one["value"]
    assert status(big, "cluster_t") == "info" and big["checks"]["cluster_t"]["meets"] is False
    assert "cluster_t" not in big["failed"]


def test_missing_family_count_can_never_pass():
    res = evaluate(**_complete(cfg=GateConfig(n_trials=1)))
    assert not res["passed"] and res["incomplete"] and res["skipped"] == ["family_p"]


def test_family_limit_is_2_5_percent_and_halved_for_few_clusters():
    cfg = GateConfig(n_trials=1, family_trials=1)
    assert (cfg.family_alpha, cfg.few_clusters, cfg.min_clusters) == (0.025, 50, 20)
    many = evaluate(make_trades(mean=0.3, seed=30), cfg=cfg)["checks"]["family_p"]            # 60 個月
    few = evaluate(make_trades(mean=0.3, seed=30, start="2023-01-01"), cfg=cfg)["checks"]["family_p"]   # 36 個月
    assert many["threshold"] == pytest.approx(0.025) and few["threshold"] == pytest.approx(0.0125)


def _events(n_ev, mean, seed, per=2, sd=0.6):
    """事件型：每個事件同時 per 筆，間隔 11 天，結果高度相關。"""
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2022-01-03", tz="UTC") + pd.to_timedelta(np.repeat(np.arange(n_ev) * 11, per), unit="D")
    x = np.repeat(rng.normal(mean, sd, n_ev), per) + rng.normal(0, 0.1, n_ev * per)
    return pd.DataFrame({"symbol": [f"E{k}USDT" for k in range(n_ev * per)], "side": -1, "time": t, "exit_t": t + pd.Timedelta(days=5),
                         "r_net": x, "event": np.repeat(np.arange(n_ev), per)})


def test_event_strategy_can_pass_with_few_trades_but_needs_20_events():
    ok = evaluate(_events(60, 0.6, 1), cfg=CFG)
    assert ok["info"]["trades"] == 120 and ok["failed"] == []      # 舊規則 300 筆會直接擋掉
    assert ok["checks"]["n_clusters"]["value"] == 60
    small = evaluate(_events(15, 0.9, 1), cfg=CFG)
    assert status(small, "n_clusters") == "fail" and not small["passed"]


def test_duplicated_trades_in_one_event_do_not_help():
    """同一事件的單複製 10 倍，p 不能變小（不能把相關的單當成獨立證據）。"""
    ev = _events(60, 0.12, 5, per=1)
    many = pd.concat([ev.assign(symbol=ev["symbol"] + str(k)) for k in range(10)], ignore_index=True)
    a, b = (evaluate(x, cfg=CFG)["checks"]["family_p"]["value"] for x in (ev, many))
    assert b == pytest.approx(a, rel=0.05)


def test_zero_edge_false_pass_rate_is_near_limit():
    """偏斜的事件（多數小賺、少數大賠）真實平均 0：20～50 群的實際混過率要壓在 2.5% 以下（名目 1.25%）。"""
    rng = np.random.default_rng(7)
    hit = 0
    for k in range(1000):
        ev = _events(30, 0.0, k)
        ev["r_net"] = np.repeat(rng.choice([0.5, -1.0], 30, p=[2 / 3, 1 / 3]), 2)
        hit += family_p(ev, 1, GateConfig(n_trials=1), boot=2000)["passed"]
    print(hit)
    assert hit / 1000 <= 0.025


def test_bootstrap_resolution_scales_with_family_size():
    """重抽次數固定時 p 有下限，組數多的家族會永遠過不了；很強的優勢配 700 組必須過得了。"""
    assert evaluate(make_trades(mean=0.3, seed=31), cfg=GateConfig(n_trials=1, family_trials=700))["checks"]["family_p"]["passed"]


def test_edge_only_in_first_half_fails_halves():
    a = make_trades(n=1000, mean=0.5, seed=4, start="2021-01-01", end="2023-06-30")
    b = make_trades(n=1000, mean=-0.15, seed=5, start="2023-07-01", end="2025-12-31")
    res = evaluate(pd.concat([a, b], ignore_index=True), cfg=CFG)
    assert status(res, "halves") == "fail" and not res["passed"]
    assert status(res, "mean_oos") == "info" and res["checks"]["mean_oos"]["meets"] is False


def test_edge_concentrated_in_one_crash_day_fails_robustness():
    base = make_trades(n=2000, mean=-0.05, seed=8)
    crash = make_trades(n=100, mean=3.0, seed=9, sd=0.3, start="2025-10-10", end="2025-10-10 06:00:00")
    crash["time"] = pd.Timestamp("2025-10-10 00:00", tz="UTC")
    crash["exit_t"] = pd.Timestamp("2025-10-10 12:00", tz="UTC")
    res = evaluate(pd.concat([base, crash], ignore_index=True), cfg=CFG)
    assert res["checks"]["n_trades"]["meets"]
    assert res["info"]["mean_r"] > 0
    assert status(res, "robust_drop_days") == "fail"
    assert res["checks"]["robust_drop_days"]["value"] < 0
    assert not res["passed"]


def test_dropping_top_coins_can_fail():
    base = make_trades(n=2000, mean=-0.05, seed=10, n_symbols=40)
    whale = make_trades(n=300, mean=1.0, seed=11, n_symbols=1).assign(symbol="WHALEUSDT")
    res = evaluate(pd.concat([base, whale], ignore_index=True), cfg=CFG)
    assert res["info"]["mean_r"] > 0
    assert status(res, "robust_drop_coins") == "fail"


def test_correlation_with_baseline_clone_fails():
    tr = make_trades(mean=0.2, seed=12)
    res = evaluate(tr, baseline=tr.copy(), cfg=CFG)
    c = res["checks"]["baseline_corr"]
    assert c["status"] == "fail" and c["value"] == pytest.approx(1.0)
    assert not res["passed"] and "baseline_corr" in res["failed"]
    # 獨立的基準帳本相關性低，通過
    other = evaluate(tr, baseline=make_trades(mean=0.2, seed=99), cfg=CFG)["checks"]["baseline_corr"]
    assert other["status"] == "pass" and abs(other["value"]) < 0.5


def test_random_baseline_paired_by_year():
    edge = make_trades(mean=0.2, seed=13)
    noise = make_trades(mean=0.0, seed=14)
    ok = evaluate(edge, random_baseline=noise, cfg=CFG)["checks"]["beats_random"]
    assert ok["status"] == "info" and ok["meets"] and ok["diff"] == pytest.approx(0.2, abs=0.1)
    bad = evaluate(noise, random_baseline=make_trades(mean=0.0, seed=15), cfg=CFG)["checks"]["beats_random"]
    assert bad["status"] == "info" and not bad["meets"]


def test_must_beat_every_control_and_survive_double_slippage():
    edge = make_trades(mean=0.2, seed=13)
    lo, hi = make_trades(mean=0.0, seed=14), make_trades(mean=0.4, seed=15)
    assert status(evaluate(edge, random_baseline=[lo], cfg=CFG), "beats_control") == "pass"
    assert status(evaluate(edge, random_baseline=[lo, hi], cfg=CFG), "beats_control") == "fail"
    assert status(evaluate(edge.assign(r_slip2=edge["r_net"] - 0.05), cfg=CFG), "double_slippage") == "pass"
    assert status(evaluate(edge.assign(r_slip2=edge["r_net"] - 0.5), cfg=CFG), "double_slippage") == "fail"


def test_plateau():
    main = make_trades(mean=0.2, seed=16)
    good = [make_trades(mean=0.18, seed=17), make_trades(mean=0.25, seed=18)]
    assert evaluate(main, neighbors=good, cfg=CFG)["checks"]["plateau"]["status"] == "pass"
    spike = good + [make_trades(mean=0.02, seed=19)]            # 鄰居掉到主設定的 50% 以下
    assert evaluate(main, neighbors=spike, cfg=CFG)["checks"]["plateau"]["status"] == "fail"
    neg = good + [make_trades(mean=-0.1, seed=20)]
    assert evaluate(main, neighbors=neg, cfg=CFG)["checks"]["plateau"]["status"] == "fail"


def _complete(cfg=CFG) -> dict:
    main = make_trades(mean=0.2, seed=21)
    return dict(trades=main.assign(r_slip2=main["r_net"] - 0.02), baseline=make_trades(mean=0.1, seed=22),
                random_baseline=make_trades(mean=0.0, seed=23), neighbors=[make_trades(mean=0.2, seed=24)], cfg=cfg)


def test_all_optional_checks_given_gives_full_verdict():
    res = evaluate(**_complete())
    assert res["skipped"] == [] and not res["incomplete"]
    assert res["passed"] and res["verdict"].startswith("PASS")


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        evaluate(make_trades().drop(columns=["exit_t"]), cfg=CFG)
    with pytest.raises(ValueError):
        evaluate(make_trades().drop(columns=["r_net"]), cfg=CFG)


def test_default_n_trials_reads_ledger():
    from research.experiments import trials
    assert GateConfig().n_trials == trials(count_configs=True)


def test_report_md_traditional_chinese_table():
    res = evaluate(make_trades(mean=0.2, seed=26), cfg=CFG)
    md = report_md(res, "demo")
    assert "策略驗證關卡：demo" in md and "| 結果 | 檢查 |" in md
    assert "✓" in md and "–" in md                 # 通過與略過都有
    fail_md = report_md(evaluate(make_trades(mean=0.0, seed=1), cfg=CFG), "noise")
    assert "✗" in fail_md


def test_cli_logs_to_tmp_ledger(tmp_path, capsys):
    p = tmp_path / "t.csv.gz"
    make_trades(mean=0.0, seed=27).to_csv(p, index=False)
    ledger = tmp_path / "ledger.csv"
    # 不帶 --log：不寫帳本
    res = run_cli(["--trades", str(p), "--name", "noise", "--pool", "none", "--n-trials", "5", "--family-trials", "3", "--ledger", str(ledger)])
    assert not res["passed"] and "策略驗證關卡：noise" in capsys.readouterr().out
    assert not ledger.exists()
    run_cli(["--trades", str(p), "--name", "noise", "--pool", "none", "--n-trials", "5", "--family-trials", "3", "--log", "--ledger", str(ledger)])
    rows = read_ledger(ledger)
    assert len(rows) == 1 and rows[0]["family"] == "noise" and rows[0]["verdict"] == "fail"
    assert rows[0]["trades"] == "2000"


def test_cli_incomplete_is_logged_as_info(tmp_path):
    q, led = tmp_path / "edge.csv.gz", tmp_path / "l2.csv"
    make_trades(mean=0.3, seed=28).to_csv(q, index=False)
    res = run_cli(["--trades", str(q), "--name", "edge", "--pool", "none", "--log", "--ledger", str(led)])
    assert not res["passed"] and read_ledger(led)[0]["verdict"] == "info"


# ---------------------------------------------------------------- 壞資料不可以默默過關

@pytest.mark.parametrize("col", ["r_net", "time", "exit_t"])
@pytest.mark.parametrize("which", ["trades", "random_baseline", "neighbors", "baseline"])
def test_blank_values_raise_instead_of_being_dropped(col, which):
    kw = _complete()
    df = (kw[which][0] if isinstance(kw[which], list) else kw[which]).copy()
    df.loc[df.index[:5], col] = pd.NaT if col != "r_net" else np.nan
    kw[which] = [df] if isinstance(kw[which], list) else df
    with pytest.raises(ValueError, match="空值"):
        evaluate(**kw)


def test_correlation_uses_only_the_overlap():
    tr = make_trades(mean=0.2, seed=41, start="2024-01-01")
    longer = pd.concat([make_trades(n=4000, mean=0.2, seed=42, start="2010-01-01", end="2023-12-31"), tr], ignore_index=True)
    c = evaluate(tr, baseline=longer, cfg=CFG)["checks"]["baseline_corr"]
    assert c["status"] == "fail" and c["value"] > 0.95
    old = make_trades(mean=0.2, seed=43, start="2010-01-01", end="2014-12-31")
    res = evaluate(tr, baseline=old, cfg=CFG)
    assert "baseline_corr" in res["skipped"] and not res["passed"]


def test_double_slippage_better_than_base_is_rejected():
    kw = _complete()
    kw["trades"] = kw["trades"].assign(r_slip2=kw["trades"]["r_net"] + 1)
    assert "double_slippage" in evaluate(**kw)["failed"]


@pytest.mark.parametrize("m", [0, -1, 1.9, True])
def test_bad_family_count_raises(m):
    with pytest.raises(ValueError):
        evaluate(make_trades(), cfg=GateConfig(n_trials=1, family_trials=m))


def test_cli_rejects_unknown_pool(tmp_path):
    f = tmp_path / "t.csv"
    make_trades(n=200).to_csv(f, index=False)
    with pytest.raises(ValueError, match="in_pitt"):
        run_cli(["--trades", str(f), "--name", "x", "--pool", "in_pitt", "--ledger", str(tmp_path / "l.csv")])


def test_cli_applies_pool_to_controls_and_warns_on_undercounted_family(tmp_path, capsys):
    def pit(df, inside):
        df = df.sort_values("time").reset_index(drop=True)
        return df.assign(in_pit=inside, interval="2H", kind=1, coin=df["symbol"], i=range(len(df)), j=range(1, len(df) + 1))
    tr = pit(make_trades(mean=0.2, seed=44), True)
    ctl = pd.concat([pit(make_trades(mean=0.6, seed=45), True),       # 幣池內的對照比策略好
                     pit(make_trades(n=20000, mean=-0.5, seed=46), False)], ignore_index=True)
    a, b, led = tmp_path / "t.csv", tmp_path / "c.csv", tmp_path / "l.csv"
    tr.to_csv(a, index=False), ctl.to_csv(b, index=False)
    args = ["--trades", str(a), "--name", "fam", "--random", str(b), "--family-trials", "1", "--ledger", str(led), "--log"]
    assert "beats_control" in run_cli(args)["failed"]
    run_cli(args), capsys.readouterr()
    run_cli(args)
    assert "請確認組數沒有少算" in capsys.readouterr().out
