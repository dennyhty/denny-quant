"""鏈上與衍生品訊號（research/onchain_signals.py）的驗收測試：合成資料，不連網。
對應 prereg_onchain_derivs_20261229.md 的「程式驗收」三項：沒有偷看未來、壞資料規則記 0、季度合約換月不跳空。"""
import numpy as np
import pandas as pd
import pytest

from research import onchain_signals as sg


def days(n, start="2024-01-01"):
    return pd.date_range(start, periods=n, freq="D", tz="UTC")


def frame(n, cols):
    d = days(n)
    return pd.DataFrame({c: np.full(n, 1000.0) for c in cols}, index=d)


def ex_data(n=300, coins=("AAA", "BBB", "CCC", "DDD", "EEE")):
    q = {e: frame(n, coins) for e in ("e1", "e2", "e3")}
    u = {e: q[e] * 2000 for e in q}   # 每個交易所每個幣 200 萬 U
    return q, u


# ---------------------------------------------------------------- 壞資料規則

def test_rule1_exchange_wallet_reshuffle_zeroes_all_flows_that_day():
    q, u = ex_data()
    # e1 在第 100 天：5 個幣裡 3 個（60% ≥ 20%）數量跳 +30%（新增錢包）
    for c in ("AAA", "BBB", "CCC"):
        q["e1"].iloc[100:, q["e1"].columns.get_loc(c)] *= 1.3
    # e1 的 DDD 同一天真的流入 +5%（單獨一個幣的真實流量，但同交易所當天被判壞資料）
    q["e1"].iloc[100:, q["e1"].columns.get_loc("DDD")] *= 1.05
    fl = sg.clean_flows(q, {e: q[e] * 2000 for e in q})
    d = fl["F"].index[100]
    assert fl["F"].loc[d].abs().sum() == 0          # 當天全部記 0
    assert fl["F"].loc[fl["F"].index[101]].abs().sum() == 0   # 之後沒有變化 → 0


def test_rule1_not_triggered_when_only_one_coin_moves():
    q, u = ex_data()
    q["e1"].iloc[100:, 0] = 1000.0 * 1.1       # 一個幣 +10%（< 15%）不算大幅變動
    fl = sg.clean_flows(q, {e: q[e] * 2000 for e in q})
    assert fl["F"].iloc[100, 0] == pytest.approx(100.0)


def test_rule2_missing_day_gives_zero_flow_no_interpolation():
    q, u = ex_data()
    q["e1"].iloc[50, 0] = np.nan               # e1 的 AAA 缺一天
    fl = sg.clean_flows(q, {e: q[e] * 2000 for e in q})
    assert fl["F"].iloc[50, 0] == 0 and fl["F"].iloc[51, 0] == 0   # 缺的那天與隔天都記 0


def test_rule3_coin_total_jump_zeroes_flow_and_suppresses_7_days():
    coins = [f"C{i}" for i in range(10)]
    q = {e: frame(300, coins) for e in ("e1", "e2", "e3")}
    for e in q:
        q[e].iloc[120:, 0] *= 1.8             # 單所 +80%；10 個幣只有 1 個（10% < 20%）不觸發規則 1
    fl = sg.clean_flows(q, {e: q[e] * 2000 for e in q})
    assert fl["F12"].iloc[120, 0] > 0         # 規則 1、2 之後還在
    assert fl["F"].iloc[120, 0] == 0          # 規則 3 記 0
    assert fl["suppressed"].iloc[120:127, 0].all() and not fl["suppressed"].iloc[127, 0]


def test_eligibility_needs_three_exchanges_and_180_days():
    q, u = ex_data()
    fl = sg.clean_flows(q, {e: q[e] * 2000 for e in q})
    ok = sg.eligible_mask(fl)
    assert not ok.iloc[100, 0] and ok.iloc[200, 0]          # 史 180 天才算
    q2 = {e: q[e] for e in ("e1", "e2")}
    fl2 = sg.clean_flows(q2, {e: q2[e] * 2000 for e in q2})
    assert not sg.eligible_mask(fl2).iloc[250, 0]           # 只有 2 家


# ---------------------------------------------------------------- 時間對齊（沒有偷看未來）

def test_daily_signal_uses_only_data_up_to_previous_day():
    q, u = ex_data()
    fl = sg.clean_flows(q, {e: q[e] * 2000 for e in q})
    nf = sg.net_flow(fl, 7)
    t = days(300)[250] + pd.Timedelta(hours=4)               # 第 250 天 04:00 進場
    base = sg.lookup_daily(nf, [t], "AAA")[0]
    # 把第 250 天以後的資料亂改：訊號不能變
    q2 = {e: q[e].copy() for e in q}
    for e in q2:
        q2[e].iloc[250:, 0] *= 1.07
    nf2 = sg.net_flow(sg.clean_flows(q2, {e: q2[e] * 2000 for e in q2}), 7)
    assert sg.lookup_daily(nf2, [t], "AAA")[0] == base or (np.isnan(base) and np.isnan(sg.lookup_daily(nf2, [t], "AAA")[0]))
    # 改第 249 天（前一天）才會變
    q3 = {e: q[e].copy() for e in q}
    for e in q3:
        q3[e].iloc[249:, 0] *= 1.05
    nf3 = sg.net_flow(sg.clean_flows(q3, {e: q3[e] * 2000 for e in q3}), 7)
    assert sg.lookup_daily(nf3, [t], "AAA")[0] != base


def test_last_usable_day_is_previous_day():
    t = pd.Timestamp("2024-03-05 00:00", tz="UTC")
    assert sg.last_usable_day([t])[0] == pd.Timestamp("2024-03-04", tz="UTC")
    assert sg.last_usable_day([t + pd.Timedelta(hours=23)])[0] == pd.Timestamp("2024-03-04", tz="UTC")


def test_hourly_signals_only_use_closed_hours():
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    s = pd.Series(np.arange(100, dtype=float), index=idx)
    t = idx[50]                                              # 進場在 50:00 整點
    assert sg.at_hour(s, [t])[0] == 49                       # 只能用標籤 49（49:00-50:00 已收盤）
    s2 = s.copy()
    s2.iloc[50:] = 9999                                      # 改 t 及之後
    assert sg.at_hour(s2, [t])[0] == 49


def test_depth_signal_windows():
    idx = pd.date_range("2024-01-01", periods=60, freq="h", tz="UTC")
    imb = pd.Series(0.0, index=idx)
    imb.iloc[-2:] = 0.5                                      # 最近 2 小時 +0.5，之前 0
    di = sg.depth_signal(imb)
    assert di.iloc[-1] == pytest.approx(0.5)
    assert np.isnan(di.iloc[5])


def test_depth_imbalance_sign():
    d = pd.DataFrame({"p-1": [3.0], "p1": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"], tz="UTC"))
    assert sg.depth_imbalance(d, 1).iloc[0] == pytest.approx(0.5)


# ---------------------------------------------------------------- 季度合約換月

def make_curve(n_hours=24 * 200, basis=0.10):
    """兩張季度合約：到期 2024-06-28 與 2024-09-27 08:00；基差年化固定 10%（平坦期限結構）。"""
    idx = pd.date_range("2024-03-01", periods=n_hours, freq="h", tz="UTC")
    spot = pd.Series(100.0, index=idx)
    rows = []
    for c in ("BTCUSDT_240628", "BTCUSDT_240927"):
        exp = sg.contract_expiry(c)
        days_left = (exp - (idx + pd.Timedelta(hours=1))).total_seconds() / 86400
        px = 100.0 * (1 + basis * days_left / 365)
        ok = days_left > 0
        rows.append(pd.DataFrame({"time": idx[ok], "contract": c, "close": np.asarray(px)[ok]}))
    return pd.concat(rows, ignore_index=True), spot


def test_roll_at_14_days_flat_curve_has_no_jump():
    q, spot = make_curve()
    b = sg.quarterly_basis(q, spot)
    assert b.abs().sub(0.10).abs().max() < 1e-9              # 平坦曲線：換月前後都是 10%
    # 換月時間：6/28 08:00 前 14 天
    j = sg.roll_jumps(q, spot)
    assert len(j) == 1 and j.iloc[0] < 1e-9


def test_roll_jump_over_5pp_raises():
    q, spot = make_curve()
    near = q["contract"] == "BTCUSDT_240628"
    q.loc[~near, "close"] *= 1.03                            # 遠月憑空貴 3%（年化 > 5 個百分點）
    with pytest.raises(ValueError):
        sg.quarterly_basis(q, spot)


def test_contract_expiry():
    assert sg.contract_expiry("ETHUSDT_241227") == pd.Timestamp("2024-12-27 08:00", tz="UTC")


# ---------------------------------------------------------------- 其他

def test_symbol_tokens_mapping():
    toks = {"PEPE", "ETH", "SOL", "BTC"}
    assert sg.symbol_tokens("1000PEPEUSDT", toks) == "PEPE"
    assert sg.symbol_tokens("SOLUSDT", toks) == "SOL"
    assert sg.symbol_tokens("BTCUSDT", toks) is None


def test_token_name_merges_weth_drops_btc_wrappers():
    assert sg.token_name("weth") == "ETH"
    assert all(sg.token_name(x) is None for x in ("WBTC", "BTCB", "BBTC", "BTC"))


def test_iv_above_mean_uses_only_past():
    idx = pd.date_range("2024-01-01", periods=24 * 10, freq="h", tz="UTC")
    iv = pd.Series(50.0, index=idx)
    iv.iloc[-1] = 60.0
    out = sg.iv_above_mean(iv, 7)
    assert out.iloc[-1] == 1.0 and out.iloc[-2] == 1.0       # 等於平均也算（≥）
    iv2 = iv.copy()
    iv2.iloc[-1] = 40.0
    assert sg.iv_above_mean(iv2, 7).iloc[-1] == 0.0


def test_stable_growth_matches_total_change():
    q = {e: frame(60, ["USDT", "USDC", "AAA"]) for e in ("e1", "e2", "e3")}
    for e in q:
        q[e].iloc[40:, 0] += 100.0                          # USDT 每所 +100（≈ +10%，< 15% 不觸發規則）
    fl = sg.clean_flows(q, {e: q[e] * 1 for e in q}, big_usd=1e12)   # big_usd 很大 → 規則 1 不判斷
    g = sg.stable_growth(fl, 7)
    sb0 = 3 * 2 * 1000.0
    assert g.iloc[40] == pytest.approx(300.0 / sb0)
