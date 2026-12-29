"""鏈上與衍生品數據的訊號計算（純函式，不連網，方便測試）。2026-12-29，只做研究。

規則全部照 reports/signals/prereg_onchain_derivs_20261229.md；預先登記沒寫死的細節（最少小時數等）在各函式註明。

時間對齊（共同原則）：
  日資料（D1、D5）日期 D 的紀錄最早 D+1 00:00 UTC 才能用 → 進場時間 t 能用的最後一天 = floor_day(t) − 1 天。
  小時資料（D2、D3、D4）只用進場時間 t 以前「已收盤」的小時（標籤 h 的小時在 h+1h 收盤，所以 t 能用標籤 ≤ t−1h）。
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
STABLES = ("USDT", "USDC", "FDUSD", "DAI", "TUSD", "BUSD", "USDE")
NO_TOKENS = {"BTC", "WBTC", "BBTC", "BTCB"}   # 包裝幣混淆：BTC 相關都不用


def _secs(t) -> np.ndarray:
    t = pd.DatetimeIndex(pd.to_datetime(t, utc=True))
    return ((t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy("int64")


def last_usable_day(times) -> pd.DatetimeIndex:
    """進場時間 t → 能用的最後一個日資料日期（D+1 00:00 ≤ t）。"""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    return t.floor("D") - DAY


# ---------------------------------------------------------------- D1：交易所儲備

def token_name(tok: str) -> str | None:
    """D1 代號整理：WETH 併入 ETH；BTC 相關丟掉；全大寫。"""
    t = str(tok).upper()
    if t == "WETH":
        return "ETH"
    if t in NO_TOKENS:
        return None
    return t


def clean_flows(qty: dict[str, pd.DataFrame], usd: dict[str, pd.DataFrame], days: pd.DatetimeIndex | None = None,
                big_usd: float = 1e6, jump: float = 0.15, jump_share: float = 0.20, coin_jump: float = 0.5,
                suppress_days: int = 7) -> dict[str, pd.DataFrame]:
    """各交易所每天每個幣的數量（日期 × 代號）→ 合計流量與儲備。

    壞資料規則（預先登記）：
      1. 某交易所某天，儲備金額 ≥ big_usd 的幣裡有 ≥ jump_share 的幣數量單日變動超過 jump：該交易所當天所有幣流量記 0。
      2. 某幣某交易所前後兩天缺資料：流量記 0，不內插。
      3. 某幣合計儲備單日變動絕對值 > coin_jump：當天流量記 0，該幣 suppress_days 天內不產生訊號。
    回傳：F12（只套 1、2 的流量）、F（再套 3）、Q（合計數量）、U（合計美元）、nex（有資料的交易所數）、
    suppressed（True＝這一天不能用）。
    """
    exs = list(qty)
    if days is None:
        lo = min(q.index.min() for q in qty.values())
        hi = max(q.index.max() for q in qty.values())
        days = pd.date_range(lo, hi, freq="D")
    toks = sorted(set().union(*[set(q.columns) for q in qty.values()]))
    F12 = pd.DataFrame(0.0, index=days, columns=toks)
    Q = F12.copy()
    U = F12.copy()
    nex = F12.copy()
    for ex in exs:
        q = qty[ex].reindex(index=days, columns=toks)
        u = usd[ex].reindex(index=days, columns=toks)
        prev = q.shift(1)
        flow = q - prev                                   # 任一天缺資料 → NaN（規則 2）
        el = (u >= big_usd) & q.notna() & prev.notna() & (prev > 0)
        chg = ((q / prev - 1).abs() > jump) & el
        n_el = el.sum(axis=1)
        bad = (n_el > 0) & (chg.sum(axis=1) >= jump_share * n_el)          # 規則 1
        flow.loc[bad] = 0.0
        F12 += flow.fillna(0.0)
        Q += q.fillna(0.0)
        U += u.fillna(0.0)
        nex += q.notna().astype(float)
    qprev = Q.shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        wild = ((Q / qprev - 1).abs() > coin_jump) & (qprev > 0)          # 規則 3
    F = F12.where(~wild, 0.0)
    sup = wild.astype(float).rolling(suppress_days, min_periods=1).max().astype(bool)
    return {"F12": F12, "F": F, "Q": Q, "U": U, "nex": nex, "suppressed": sup}


def eligible_mask(fl: dict[str, pd.DataFrame], min_ex: int = 3, min_days: int = 180, min_usd: float = 5e6) -> pd.DataFrame:
    """D1 納入條件：≥3 家交易所有資料、已有 ≥180 天歷史、合計儲備 ≥ 500 萬 U、沒被規則 3 壓掉。"""
    hist = (fl["nex"] > 0).cumsum()
    return (fl["nex"] >= min_ex) & (hist > min_days) & (fl["U"] >= min_usd) & ~fl["suppressed"]


def net_flow(fl: dict[str, pd.DataFrame], n: int) -> pd.DataFrame:
    """NF(n)：近 n 天（含當天）F 的總和 ÷ n 天前的儲備數量。日期 D 的值，D+1 00:00 起才能用。"""
    s = fl["F"].rolling(n, min_periods=n).sum()
    q0 = fl["Q"].shift(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / q0.where(q0 > 0)
    return out.where(eligible_mask(fl))


def flow_events(fl: dict[str, pd.DataFrame], z: float = 3.0, share: float = 0.02, lookback: int = 90) -> pd.DataFrame:
    """大額流入事件（日期 D）：F_D ÷ 前 lookback 天 F 的標準差 ≥ z，且 F_D ÷ Q_{D−1} ≥ share。
    回傳 +1（流入）/ −1（流出，F ≤ −z·σ 且 ≤ −share）/ 0。"""
    F, Q = fl["F"], fl["Q"]
    sd = F.shift(1).rolling(lookback, min_periods=lookback).std()
    qp = Q.shift(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        zz = F / sd.where(sd > 0)
        rel = F / qp.where(qp > 0)
    ok = eligible_mask(fl)
    inflow = (zz >= z) & (rel >= share) & ok
    outflow = (zz <= -z) & (rel <= -share) & ok
    return inflow.astype(int) - outflow.astype(int)


def stable_growth(fl: dict[str, pd.DataFrame], n: int, stables=STABLES) -> pd.Series:
    """G(n)＝交易所裡穩定幣合計的 n 天變化率（只套壞資料規則 1、2）。"""
    cols = [c for c in stables if c in fl["F12"].columns]
    f = fl["F12"][cols].sum(axis=1)
    sb = fl["Q"][cols].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return f.rolling(n, min_periods=n).sum() / sb.shift(n).where(sb.shift(n) > 0)


def total_growth(total: pd.Series, n: int) -> pd.Series:
    """GT(n)＝全市場穩定幣總量 n 天變化率（日資料，同樣 D+1 才能用）。"""
    return total / total.shift(n) - 1


def symbol_tokens(symbol: str, tokens) -> str | None:
    """合約代號 → D1 代號。1000X、1000000X、1MX 對應 X；BTC 相關回傳 None。"""
    c = symbol[:-4] if symbol.endswith("USDT") else symbol
    cands = [c]
    for pre in ("1000000", "1000", "1M"):
        if c.startswith(pre) and len(c) > len(pre):
            cands.insert(0, c[len(pre):])
    for x in cands:
        if x in NO_TOKENS:
            return None
        if x in tokens:
            return x
    return None


def lookup_daily(wide: pd.DataFrame | pd.Series, times, key=None) -> np.ndarray:
    """日資料在進場時間 t 能用的值（D = floor_day(t) − 1 天）。wide 是日期 × 欄位，key 是欄位（None＝Series）。"""
    d = last_usable_day(times)
    s = wide if key is None else wide[key]
    return s.reindex(d).to_numpy()


# ---------------------------------------------------------------- D2：掛單深度

def depth_imbalance(depth: pd.DataFrame, k: int) -> pd.Series:
    """每小時（標籤 h）Imb_k ＝ (買方 − 賣方) ÷ 合計。depth 欄位 p-1..p-5（買）、p1..p5（賣），索引為小時標籤。"""
    b, s = depth[f"p-{k}"], depth[f"p{k}"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((b - s) / (b + s)).where((b + s) > 0)


def depth_signal(imb: pd.Series, recent: int = 2, base: int = 24, min_recent: int = 1, min_base: int = 12) -> pd.Series:
    """DI（標籤 h，在 h+1h 收盤時可用）＝ 最近 recent 小時 Imb 平均 − 再往前 base 小時 Imb 平均。
    小時有缺口時：最近至少 min_recent 小時、前面至少 min_base 小時有資料才算（預先登記沒寫，這裡固定）。"""
    full = imb.reindex(pd.date_range(imb.index.min(), imb.index.max(), freq="h", tz="UTC"))
    r = full.rolling(recent, min_periods=min_recent).mean()
    b = full.shift(recent).rolling(base, min_periods=min_base).mean()
    return r - b


def at_hour(series: pd.Series, times) -> np.ndarray:
    """進場時間 t 能用的小時值：標籤 t−1h（那根小時在 t 收盤）。"""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True)) - HOUR
    return series.reindex(t).to_numpy()


# ---------------------------------------------------------------- D3：季度合約基差

def contract_expiry(contract: str) -> pd.Timestamp:
    """BTCUSDT_260327 → 2026-03-27 08:00 UTC（季度合約交割時間）。"""
    m = re.search(r"_(\d{6})$", contract)
    return pd.Timestamp(pd.to_datetime(m.group(1), format="%y%m%d")).tz_localize("UTC") + pd.Timedelta(hours=8)


def quarterly_basis(q: pd.DataFrame, spot: pd.Series, min_days: float = 14.0, roll_jump: float = 0.05) -> pd.Series:
    """年化基差 b(t)＝(F/S − 1) × 365 ÷ 到期天數。

    q：欄位 time（小時 K 開盤時間）、contract、close；spot：永續 1H 收盤（索引同樣是開盤時間）。
    F＝距到期 ≥ min_days 天的最近一張季度合約收盤。索引為小時標籤（那根小時的開盤時間）；在 h+1h 收盤時可用。
    換月當小時 b 變動 > roll_jump（5 個百分點）就報錯（預先登記的驗收）。"""
    q = q.copy()
    q["time"] = pd.to_datetime(q["time"], utc=True)
    q["exp"] = q["contract"].map(contract_expiry)
    q["close_t"] = q["time"] + HOUR
    q["days"] = (q["exp"] - q["close_t"]).dt.total_seconds() / 86400
    q = q[q["days"] >= min_days]
    if q.empty:
        return pd.Series(dtype=float)
    q = q.sort_values(["time", "exp"]).drop_duplicates("time", keep="first")
    s = spot.reindex(q["time"]).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (q["close"].to_numpy(float) / s - 1) * 365 / q["days"].to_numpy()
    out = pd.Series(b, index=pd.DatetimeIndex(q["time"].to_numpy(), tz="UTC")).dropna()
    roll = (q["contract"].to_numpy()[1:] != q["contract"].to_numpy()[:-1])
    idx = q["time"].iloc[1:][roll]
    d = out.diff().abs()
    bad = d.reindex(idx).dropna()
    bad = bad[bad > roll_jump]
    if len(bad):
        raise ValueError(f"換月基差跳空 > {roll_jump:.0%}：{[(str(i), round(float(v), 4)) for i, v in bad.items()][:5]}")
    return out


def roll_jumps(q: pd.DataFrame, spot: pd.Series, min_days: float = 14.0) -> pd.Series:
    """和 quarterly_basis 一樣，但不報錯，回傳換月當小時的 |Δb|（報告用）。"""
    try:
        quarterly_basis(q, spot, min_days, roll_jump=1e9)
    except ValueError:
        pass
    q = q.copy()
    q["time"] = pd.to_datetime(q["time"], utc=True)
    q["exp"] = q["contract"].map(contract_expiry)
    q["days"] = (q["exp"] - (q["time"] + HOUR)).dt.total_seconds() / 86400
    q = q[q["days"] >= min_days].sort_values(["time", "exp"]).drop_duplicates("time", keep="first")
    s = spot.reindex(q["time"]).to_numpy()
    b = pd.Series((q["close"].to_numpy(float) / s - 1) * 365 / q["days"].to_numpy(),
                  index=pd.DatetimeIndex(q["time"].to_numpy(), tz="UTC")).dropna()
    roll = (q["contract"].to_numpy()[1:] != q["contract"].to_numpy()[:-1])
    return b.diff().abs().reindex(q["time"].iloc[1:][roll])


def rolling_quantile_past(x: pd.Series, q: float, window: int, min_periods: int) -> pd.Series:
    """每個時間點「之前」window 個值的 q 百分位（不含當下）。"""
    return x.shift(1).rolling(window, min_periods=min_periods).quantile(q)


def iv_above_mean(iv: pd.Series, days: int) -> pd.Series:
    """IV(h) ≥ 過去 days 天（之前的 24×days 個小時，不含當下）的平均。NaN＝歷史不足。"""
    n = 24 * days
    m = iv.shift(1).rolling(n, min_periods=int(n * 0.8)).mean()
    out = (iv >= m).astype(float)
    return out.where(m.notna() & iv.notna())
