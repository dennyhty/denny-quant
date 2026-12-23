"""回推網路交易圖的策略並回測（2026-12-23，只做研究）。規格：reports/signals/prereg_poster_trades_20261223.md。

python -m research.poster_trades
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from denny_quant.costs import SLIP_DEFAULT_BPS, SLIP_TIERS, fetch_funding, funding_r_many
from denny_quant.pit_universe import coin_of, fetch_symbol, membership

ENTRIES = ("E1", "E2", "E3")
EXITS = {"X1": (0.02, False), "X2": (0.06, False), "X3": (0.02, True), "X4": (0.06, True)}  # 止損、是否留一半
TP, RUN, LADDER, HOLD, LOOK = 0.02, 0.15, 0.02, 168, 48
MAKER, TAKER, THRU = 2e-4, 5e-4, 1e-4
DRAWS, WARMUP = 5, 720
OUT = Path("output/poster_trades")


@njit(cache=True)
def sim(o, h, l, c, slip, lv_l, lv_s, ok, market, ladder, sl, tp, runner, run_tp, hold, optimistic, one, cool=1):
    """lv_l[i]／lv_s[i]：第 i 根收盤後掛、第 i+1 根有效的多／空價（nan = 不掛）。market 時代表下一根開盤市價進。
    one=True 時一次一張；False 時每個訊號各自獨立（隨機對照用，之後再篩）。
    cool：出場後等到這個長度的 K 收完才再掛（1 分 K 複查用 60，和 1 小時版一致）。
    回傳 (進場根, 出場根, 方向, 毛利, 淨利, 計畫虧損, 平均持倉比例, 同根先後不明)；損益以兩批都成交的名目金額為 1。"""
    out = []
    n, i = len(c), 0
    while i < n - 2:
        k = i + 1
        s = 0
        if ok[i]:
            a, b = lv_l[i], lv_s[i]
            if market:
                s = 1 if a == a else (-1 if b == b else 0)
            else:
                fa = a == a and l[k] <= a * (1 - THRU)
                fb = b == b and h[k] >= b * (1 + THRU)
                if fa and fb:
                    s = 1 if o[k] - a <= b - o[k] else -1
                elif fa:
                    s = 1
                elif fb:
                    s = -1
        if s == 0:
            i += 1
            continue
        e1 = o[k] if market else (lv_l[i] if s > 0 else lv_s[i])
        two = ladder > 0
        e2 = e1 * (1 - s * ladder)
        stop = e2 * (1 - s * sl)
        plan = (0.5 * (1 - s * (stop / e1 - 1) - 1) + 0.5 * sl) if two else sl
        q1 = 0.5 if two else 1.0
        q2 = 0.0
        entry_cost = q1 * ((TAKER + slip[i]) if market else MAKER)
        gross, cost, pos, avg = 0.0, entry_cost, q1, e1
        half, amb, held, j = False, False, 0.0, k
        while True:
            blocked = j == k and not market   # 掛單成交那根不認止盈
            if two and q2 == 0 and not half and s * ((l[j] if s > 0 else h[j]) - e2 * (1 - s * THRU)) <= 0:
                q2 = 0.5
                cost += q2 * MAKER
                avg = 1.0 / (0.5 / e1 + 0.5 / e2)
                pos = 1.0
                blocked = True
            t1 = avg * (1 + s * tp)
            t2 = avg * (1 + s * run_tp)
            sp = avg if half else stop
            best = h[j] if s > 0 else l[j]
            worst = l[j] if s > 0 else h[j]
            hit_s = s * (worst - sp) <= 0
            tgt = t2 if half else t1
            hit_t = s * (best - tgt * (1 + s * THRU)) >= 0
            if hit_s and hit_t:
                amb = True
            if blocked and hit_t:
                amb = True
            take = hit_t and (optimistic or (not blocked and not hit_s))
            held += pos
            if take:
                if runner and not half:
                    q = pos * 0.5
                    gross += q * s * (t1 / avg - 1)
                    cost += q * MAKER
                    pos -= q
                    half = True
                    # 平一半後同一根又回到均價，保守算出場
                    if not optimistic and s * (c[j] - avg) <= 0:
                        cost += pos * (TAKER + slip[i])
                        pos = 0.0
                        break
                else:
                    gross += pos * s * (tgt / avg - 1)
                    cost += pos * MAKER
                    break
            elif hit_s:
                px = o[j] if (j > k and s * (o[j] - sp) < 0) else sp
                gross += pos * s * (px / avg - 1)
                cost += pos * (TAKER + slip[i])
                break
            if j - k >= hold:
                gross += pos * s * (c[j] / avg - 1)
                cost += pos * (TAKER + slip[i])
                break
            if j == n - 1:
                j = -1
                break
            j += 1
        if j >= 0:
            out.append((k, j, s, gross, gross - cost, plan, held / (j - k + 1), 1 if amb else 0))
        if j >= 0 and cool > 1:
            j = j // cool * cool + cool - 1
        i = j if (one and j > i) else (n if j < 0 and one else i + 1)
    return out


def levels(d: pd.DataFrame, entry: str) -> tuple[np.ndarray, np.ndarray]:
    c, h, l = d["close"], d["high"], d["low"]
    if entry == "E1":
        return l.rolling(LOOK).min().to_numpy(), h.rolling(LOOK).max().to_numpy()
    if entry == "E2":
        s = d.set_index("time")["close"]
        c4 = s.resample("4h").last().dropna()
        tr = np.sign(c4 - c4.ewm(span=144, adjust=False).mean())
        tr[:144] = 0
        # 4H K 收完才能用：它最後一根 1H 開盤時間 = 4H 開盤 + 3 小時
        tr.index = tr.index + pd.Timedelta(hours=3)
        t = tr.reindex(s.index, method="ffill").to_numpy()
        e = c.ewm(span=50, adjust=False).mean()
        far = (c / e - 1).to_numpy()
        e = e.to_numpy()
        return np.where((t > 0) & (far >= 0.01), e, np.nan), np.where((t < 0) & (far <= -0.01), e, np.nan)
    up, dn = c > h.rolling(LOOK).max().shift(1), c < l.rolling(LOOK).min().shift(1)
    up, dn = up & ~up.shift(1, fill_value=False), dn & ~dn.shift(1, fill_value=False)
    return np.where(up, c, np.nan), np.where(dn, c, np.nan)


def one_symbol(args) -> list[pd.DataFrame]:
    sym, months = args
    d = fetch_symbol(sym, "1h")
    if len(d) < WARMUP + 200:
        return []
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(d)
    adv = (d["volume"] * d["close"]).rolling(WARMUP, min_periods=120).mean().to_numpy() * 24
    slip = np.full(n, SLIP_DEFAULT_BPS)
    for floor, bps in reversed(SLIP_TIERS):
        slip[adv >= floor] = bps
    slip = slip / 1e4
    nxt = d["time"] + pd.Timedelta(hours=1)
    ok = nxt.dt.strftime("%Y-%m").isin(months).to_numpy() & (np.arange(n) >= WARMUP)
    year = nxt.dt.year.to_numpy()
    k = 0.5 if sym in ("BTCUSDT", "ETHUSDT") else 1.0
    fund = fetch_funding(sym)
    rng = np.random.default_rng(abs(int.from_bytes(sym.encode(), "little")) % 2**32)
    out = []

    def frame(rows, **tag):
        r = pd.DataFrame(rows, columns=["i", "j", "side", "gross", "net", "plan", "held", "amb"])
        r["time"] = d["time"].iloc[r["i"]].to_numpy()
        r["exit_t"] = d["time"].iloc[r["j"]].to_numpy()
        r["time"] = pd.to_datetime(r["time"], utc=True)
        r["exit_t"] = pd.to_datetime(r["exit_t"], utc=True) + pd.Timedelta(minutes=30)
        r["fund_r"] = funding_r_many(fund, r["time"], r["exit_t"], r["side"], r["plan"], r["held"])
        r["r"], r["r_net"] = r["gross"] / r["plan"], r["net"] / r["plan"] + r["fund_r"]
        r["ret"] = r["r_net"] * r["plan"]
        return r.assign(symbol=sym, coin=coin_of(sym), adv_usdt=adv[r["i"] - 1], **tag)

    for en in ENTRIES:
        a, b = levels(d, en)
        lad, mk = (0.0, True) if en == "E3" else (LADDER * k, False)
        for ex, (sl, run) in EXITS.items():
            p = (lad, sl * k, TP * k, run, RUN * k, HOLD)
            for opt in (False, True):
                rows = sim(o, h, l, c, slip, a, b, ok, mk, *p, opt, True)
                if not rows:
                    continue
                tr = frame(rows, cfg=f"{en}{ex}", kind="opt" if opt else "base")
                out.append(tr)
                if opt:
                    continue
                for g in range(DRAWS):   # 隨機對照：同年同方向，掛在前一根收盤（E3 為市價）
                    ra, rb = np.full(n, np.nan), np.full(n, np.nan)
                    for (y, s), x in tr.groupby([year[tr["i"] - 1], "side"]):
                        cand = np.flatnonzero(ok & (year == y))
                        pick = rng.choice(cand, min(len(x), len(cand)), replace=False)
                        (ra if s > 0 else rb)[pick] = c[pick]
                    rr = sim(o, h, l, c, slip, ra, rb, ok, mk, *p, False, True)
                    if rr:
                        out.append(frame(rr, cfg=f"{en}{ex}", kind="rnd", draw=g))
    return out


def main() -> None:
    mem = membership(n=100)
    jobs = [(s, set(g["month"].astype(str))) for s, g in mem.groupby("symbol")]
    with ProcessPoolExecutor(4) as pool:
        tr = pd.concat([x for y in pool.map(one_symbol, jobs, chunksize=4) for x in y], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tr.to_pickle(OUT / "trades.pkl")
    print(len(tr), tr["symbol"].nunique(), tr["time"].min(), tr["time"].max())


if __name__ == "__main__":
    main()
