"""第三批：抱幾小時到幾天的 6 族 11 組（2026-12-31，只做研究）。
規格（跑數字前登記，不可看了數字再改）：docs/prereg/prereg_events3_20261231.md

python -m research.events3 clean          # 事件清單（不算任何報酬）
python -m research.events3 run P M U      # 加密事件（沿用 research/event_shorts2.py 的模擬、對照、關卡）
python -m research.events3 run S N        # 美股日線
python -m research.events3 run F          # 協議手續費每週多空（沿用 research/papers_xsec.py）

需要 output/pit_trades.csv.gz（python -m research.pit_backtest）算和維加斯的相關。
原始資料在共用快取 events3/：公告標題（cat93、cat48）與內文、Upbit 第一根 K、DefiLlama 手續費、SEC 表單清單。
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

import research.event_shorts2 as es
import research.events_xsec as ex
from denny_quant.data_cache import data_dir
from research.earnings_drift_checks import SP100_2015

MIN, HOUR, DAY = ex.MIN, ex.HOUR, ex.DAY
OUT, TAG = es.OUT, "20261231"
FAMILY = {"P": 4, "M": 5, "U": 10, "F": 8, "S": 5, "N": 2}   # 預先登記的合計組數
MAJORS = {"BTC", "ETH", "BNB"}
WORDS = MAJORS | {"NFT", "VIP", "UTC", "AMA", "U", "ME", "AI", "S", "A", "G", "T", "ID", "IO", "WIN", "FUN", "PEOPLE", "BTCDOM", "DEFI", "US", "AND", "OTC"}


def raw(name: str):
    return data_dir("events3") / name


# ---------------------------------------------------------------- 加密事件清單

_D = r"(20\d\d[-/]\d\d[-/]\d\d)\s*(?:at\s*)?(\d{1,2}:\d\d)?\s*(AM|PM)?\s*(?:\(UTC\)|UTC)?"
PERIOD = re.compile(r"(?:Promotion|Competition|Activity|Campaign|Tournament|Event|Trading)s? Period[^:：]{0,30}[:：]\s*(?:From\s*)?"
                    + _D + r"\s*(?:to|-|–|until)\s*" + _D, re.IGNORECASE)


def _ms(day: str, hm: str | None, ap: str | None, end: bool) -> int:
    hh, mm = map(int, (hm or ("23:59" if end else "00:00")).split(":"))
    if ap:
        hh = hh % 12 + (12 if ap.upper() == "PM" else 0)
    return es.ms(day.replace("/", "-")) + hh * HOUR + mm * MIN


def promo_period(body: str) -> tuple[int, int] | None:
    """活動起訖（毫秒）。只有日期時，起算 00:00、結束 23:59。"""
    m = PERIOD.search(body or "")
    if not m:
        return None
    g = m.groups()
    return _ms(*g[:3], False), _ms(*g[3:], True)


def promo_coins(title: str, bases: set[str]) -> set[str]:
    """標題點名的幣：括號代號、「數量 代號 Token／Rewards」、「代號 Trading Competition」，以及交易活動標題裡的其他合約代號。"""
    c = set(es.paren_tickers(title))
    c |= set(re.findall(r"[\d,.]+[MK]?\s+(?:in\s+)?([A-Z0-9]{1,12})\s+(?:Token|Rewards?\b)", title))
    c |= set(re.findall(r"^\W*(?:Trade\s+|Join (?:the )?)?([A-Z0-9]{2,12}) (?:USDⓈ-M )?(?:Futures )?Trading (?:Comp|Tour)", title))
    if re.search("Trade|Trading", title):
        c |= {z for z in re.findall(r"\b[A-Z0-9]{2,12}\b", title) if z not in WORDS} & bases
    return c - MAJORS - es.NOT_TRADED


_RUN = r"(\b[A-Z0-9]{1,12}\b(?:(?:\s*,\s*and\s+|\s*[,&]\s*|\s+and\s+)[A-Z0-9]{1,12}\b)*)"   # 分隔號必填，避免回溯爆炸
_KIND = r"(?:[Ll]oanable|[Bb]orrowable)"


def _tickers(txt: str) -> set[str]:
    return set(re.findall(r"\b[A-Z0-9]{1,12}\b", txt)) - WORDS - es.NOT_TRADED


def loan_coins(title: str, body: str) -> set[str]:
    """新增的可借資產（不含抵押資產、不含移除的）。四種寫法：「X, Y as New Loanable」「Borrowable Assets X, Y」、兩欄表格、只列全名的清單。"""
    if re.search(r"\bEarn\b", title):
        return set()
    txt = re.split(r"Please (?:refer|[Nn]ote)|What Is Binance", body or "")[0]
    got: set[str] = set()
    for t in (title, txt):
        for r in re.findall(_RUN + r"\s*(?:and More )?as (?:a )?(?:[Nn]ew )?\s*" + _KIND, t):
            got |= _tickers(r)
        for r in re.findall(_KIND + r" Assets? " + _RUN, t):
            got |= _tickers(r)
        for r in re.findall(r"\b[Aa]dd(?:s|ed)\b((?:(?!\b[Aa]dd(?:s|ed)\b|ollateral).)*?)\bas (?:a )?(?:[Nn]ew )?" + _KIND, t):   # 「全名 (代號)」
            got |= set(es.paren_tickers(r)) - WORDS - es.NOT_TRADED
    m = re.search(r"New Loanable Assets? New Collateral Assets?(.*)", txt)
    if m:  # 每列「產品 可借清單 抵押清單」，兩份清單之間沒有逗號
        for r in re.findall(r"(?:Flexible Loan|VIP Loan|\(Flexible Rate\))\s+([A-Z0-9]+(?:,\s*[A-Z0-9]+)*)", m.group(1)):
            got |= _tickers(r)
    for seg in re.findall(r"New Loanable Assets?(.*)", txt):
        got |= set(es.paren_tickers(seg.split("Collateral")[0])) - WORDS - es.NOT_TRADED
    return got


def margin_coins(title: str, body: str = "") -> set[str]:
    """第一次開放槓桿借幣的幣：標題點名的（去掉交易對），加內文「added X as new borrowable」。"""
    got = _tickers(re.sub(r"[A-Z0-9]+/[A-Z0-9]+", "", title))
    for r in re.findall(_RUN + r"\s*as (?:a )?new\s+borrowable", body or ""):
        got |= _tickers(r)
    return got


MARGIN_TITLE = r"(?i)Margin"
MARGIN_NOT = r"(?i)Delist|Removal|Tier|Futures|Collateral|COIN-M|USDⓈ|-Margined|Competition|Portfolio|Maintenance|Upgrade"


def margin_notices() -> pd.DataFrame:
    """2019 起所有開放槓桿的公告標題（時間順）。"""
    a = pd.concat([pd.read_csv(raw(f"cat{c}.csv")) for c in (48, 49, 93)]).drop_duplicates("code")
    t = a["title"]
    return a[t.str.contains(MARGIN_TITLE) & ~t.str.contains(MARGIN_NOT)].sort_values("release")


def clean() -> dict[str, pd.DataFrame]:
    es.install_live()
    m = ex.meta()
    bases = {re.sub(r"^1000(?:000)?", "", s[:-4]) for s in m.index}
    body = json.loads(raw("bodies.json").read_text())
    w = pd.read_pickle(raw("want.pkl")).sort_values("release")
    out: dict[str, list] = {"P": [], "M1": [], "M2": [], "U": []}
    for r in w[w["kind"] == "promo"].itertuples():
        p = promo_period(body[r.code])
        if p is None or not DAY <= p[1] - p[0] <= 31 * DAY + HOUR:
            continue
        for c in sorted(promo_coins(r.title, bases)):
            out["P"].append((r.release, c, r.code, p[0], p[1], r.title))
    seen: set[str] = set()
    for r in margin_notices().itertuples():
        pairs = {x for x in re.findall(r"\b([A-Z0-9]{1,12})/[A-Z0-9]+", r.title)}
        new = set() if re.search(r"\bEarn\b", r.title) else margin_coins(r.title, body.get(r.code, "")) - seen - pairs   # Earn 那類 = 新幣上市同時開放，不算
        for c in sorted(new):
            out["M1"].append((r.release, c, r.code, 0, 0, r.title))
        seen |= margin_coins(r.title, body.get(r.code, "")) | pairs
    seen = set()
    for r in w[w["kind"] == "loan"].itertuples():
        for x in re.findall(r"(?:Promotion|Promo) (?:[Ff]or|on) (.*)", r.title):   # 已經可借的幣才會有利率優惠
            seen |= _tickers(x)
        if re.search(r"\bEarn\b", r.title):   # 新幣上市同時開放
            seen |= set(es.paren_tickers(r.title))
        for c in sorted(loan_coins(r.title, body[r.code]) - seen):
            seen.add(c)
            out["M2"].append((r.release, c, r.code, 0, 0, r.title))
    first: dict[str, int] = {}
    for k, v in json.loads(raw("upbit_other_first.json").read_text()).items():
        if v:
            b = k.split("-")[1]
            first[b] = min(es.ms(v), first.get(b, 9 * 10**15))
    t0 = ex.upbit_t0()
    krw = {a.split("-")[1]: int(t) for a, t in zip(t0["market"], t0["t0"])}
    kd = pd.read_csv(data_dir("upbit") / "krw_first_day.csv").dropna(subset=["first_day"])   # 含 2020 以前就開的韓元市場
    for a, t in zip(kd["market"], kd["first_day"]):
        krw.setdefault(a.split("-")[1], es.ms(t))
    for k in json.loads(raw("upbit_other_pre2020.json").read_text()):   # 2020 以前就有 BTC／USDT 市場
        first.pop(k.split("-")[1], None)
    for b, t in first.items():
        why = "" if not (b in krw and krw[b] <= t + 7 * DAY) else "韓元先開" if krw[b] <= t else "韓元 7 天內開"
        if b not in MAJORS | es.NOT_TRADED:
            out["U"].append((t, b, str(t // (7 * DAY)), 0, 0, why))
    tabs = {}
    for k, rows in out.items():
        d = pd.DataFrame(rows, columns=["release", "base", "ann", "start", "end", "title"])
        d["perp14"] = [bool(ex.perp_syms(b, int(t), 14 * DAY)) for b, t in zip(d["base"], d["release"])]
        d = d[d["perp14"]].sort_values(["release", "base"], ignore_index=True)
        d.to_csv(OUT / f"events3_events_{k}_{TAG}.csv", index=False)
        tabs[k] = d
        print(k, len(d), "件、", d["ann"].nunique(), "群", pd.to_datetime(d["release"], unit="ms").dt.year.value_counts().sort_index().to_dict())
    return tabs


def events(key: str) -> pd.DataFrame:
    d = pd.read_csv(OUT / f"events3_events_{key}_{TAG}.csv", keep_default_na=False, dtype={"ann": str, "base": str})
    return d[~d["title"].isin(["韓元先開", "韓元 7 天內開"])].reset_index(drop=True) if key == "U" else d


CRYPTO = {
    "P1": es.Cfg("P1", "P", "P", side=1, stop=0.15, until="end"),
    "P2": es.Cfg("P2", "P", "P", at="end", slip_in=0.0025),
    "M1": es.Cfg("M1", "M", "M1"),
    "M2": es.Cfg("M2", "M", "M2"),
    "U1": es.Cfg("U1", "U", "U", delay_min=60, slip_in=0.0025),
}


def neighbours(c: es.Cfg) -> list[tuple[str, es.Cfg]]:
    if c.name == "P1":
        return [("止損10%", replace(c, stop=0.10)), ("止損20%", replace(c, stop=0.20)), ("公告+60分", replace(c, delay_min=60, slip_in=0.0025))]
    return [("抱3天", replace(c, hold_h=72)), ("抱14天", replace(c, hold_h=14 * 24)), ("止損20%", replace(c, stop=0.20))]


def run_crypto(name: str, base: pd.DataFrame) -> dict:
    es.install_live()
    es.FAMILY.update(FAMILY)
    c = CRYPTO[name]
    ev = events(c.src)
    tr = es.run_config(c, ev)
    nbs = [(nm, es.run_config(n, ev, controls=False)) for nm, n in neighbours(c)]
    row, md = es.one_summary(c, tr, nbs, base)
    real = tr[(tr["src"] == "real") & ~tr["nofund"].astype(bool)]
    row.update(years=yearly(real["entry"], real["r"]), funnel=json.dumps(tr.attrs["funnel"], ensure_ascii=False))
    if name == "U1":
        every = pd.read_csv(OUT / f"events3_events_U_{TAG}.csv", keep_default_na=False, dtype={"ann": str})
        x = es.run_config(c, every[every["title"] != "韓元先開"], controls=False)
        row["with_krw_after"] = f"{es.mean_of(x, 'real'):+.3f}（{len(x)}）"
    (OUT / f"events3_gate_{name}_{TAG}.md").write_text(md, encoding="utf-8")
    real.drop(columns=["src"]).to_csv(f"output/events3_{name}.csv", index=False)
    return row


def yearly(t, r) -> str:
    y = pd.to_datetime(pd.Series(np.asarray(t)), unit="ms").dt.year if np.asarray(t).dtype.kind in "iu" else pd.Series(pd.DatetimeIndex(t).year)
    g = pd.Series(np.asarray(r, float)).groupby(y.to_numpy())
    return " ".join(f"{k}:{v:+.2f}({n})" for k, v, n in zip(g.mean().index, g.mean(), g.size()))


# ---------------------------------------------------------------- 美股日線

START = pd.Timestamp("2015-01-01")


class Px:
    """單一股票日線。r(i, x, ...)：第 i 根進場、第 x 根出場。"""

    def __init__(self, d: pd.DataFrame, splits=()):
        """splits：[(unix 秒, 比例)]；Yahoo 價格還原過分割，raw_c 是當時真正看到的收盤價。"""
        self.ix = d.index
        f = np.ones(len(d))
        for t, ratio in splits:
            f[d.index < pd.Timestamp(t, unit="s").normalize()] *= ratio
        self.raw_c = d["close"].to_numpy(float) * f
        self.o, self.h, self.l, self.c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        pc = d["close"].shift()
        self.atr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1).rolling(20).mean().to_numpy()

    def trade(self, i: int, x: int, side: int, at_open: bool, slip_bp: float) -> dict | None:
        """at_open：第 i 日開盤進場（否則第 i 日收盤）；第 x 日收盤出場。ATR 用進場前已知的那根。"""
        a = i - 1 if at_open else i
        if a < 20 or x >= len(self.c) or x < i or (x == i and not at_open) or not self.atr[a] > 0:
            return None
        e = self.o[i] if at_open else self.c[i]
        stop, px, j = e - side * 3 * self.atr[a], self.c[x], x
        for k in range(i if at_open else i + 1, x + 1):
            if (self.l[k] <= stop) if side > 0 else (self.h[k] >= stop):
                gap = self.o[k] if not (at_open and k == i) else e
                px, j = (min(stop, gap) if side > 0 else max(stop, gap)), k
                break
        risk = 3 * self.atr[a] / e
        gross = side * (px / e - 1)
        days = max((self.ix[j] - self.ix[i]).days, 0) + (1 if at_open else 0)
        fund = days * (3 if side > 0 else 2) / 1e4
        net = lambda m: (gross - 2 * (5 + m * slip_bp) / 1e4 - fund) / risk
        return {"time": self.ix[i], "exit_t": self.ix[j] + pd.Timedelta(hours=16), "side": side, "gross_r": gross / risk,
                "r_net": net(1), "r_slip2": net(2), "stopped": j < x or px != self.c[x]}


def stock_px(t: str) -> Px | None:
    from research.earnings_drift import prices
    d = prices(t)
    sp = json.loads(raw("splits.json").read_text()).get(t, [])
    return Px(d, sp) if len(d) > 300 else None


def reaction_days(p: Px, stamps) -> np.ndarray:
    """收件時間（UTC）之後第一個開盤的日索引。"""
    opens = (p.ix + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").tz_convert("UTC")
    i = np.unique(opens.searchsorted(pd.DatetimeIndex(pd.to_datetime(list(stamps), utc=True))))
    return i[(i > 0) & (i < len(p.ix))]


def expected_days(p: Px, react: np.ndarray) -> list[int]:
    """去年同季反應日 + 364 天，落在假日就順延。只用一年前的資料。"""
    day = p.ix[react] + pd.Timedelta(days=364)
    i = p.ix.searchsorted(day)
    return sorted({int(x) for x in i if x < len(p.ix)})


def stock_events(name: str) -> tuple[dict[str, Px], dict[str, list[int]]]:
    if name[0] == "S":
        from research.earnings_drift import filings
        cik = pd.read_csv(data_dir("sec_8k") / "_cik.csv").dropna().drop_duplicates("ticker").set_index("ticker")["cik"]
        ev = {t: filings(t, int(cik[t])) for t in SP100_2015 if t in cik.index and (data_dir("sec_8k") / f"{t}.json").exists()}
    else:
        forms = es.load(raw("sec_forms.json.gz"), {})
        hit = (lambda i, m: m == "8-K" and "3.02" in i) if name == "N1" else (lambda i, m: m == "424B5")
        ev = {t: [a for a, i, m in v["f"] if hit(i, m)] for t, v in forms.items()
              if t in v["tickers"] and not (name == "N2" and t in SP100_2015)}
    with ThreadPoolExecutor(6) as pool:
        px = {t: p for t, p in zip(ev, pool.map(stock_px, ev)) if p is not None}
    days = {t: reaction_days(px[t], ev[t]) for t in px if len(ev[t])}
    if name == "S1":
        days = {t: expected_days(px[t], d) for t, d in days.items()}
    return px, {t: [int(i) for i in d] for t, d in days.items()}


# (方向, 進場位移, 出場位移, 開盤進場)；位移相對反應日／預期日
STOCK = {"S1": (1, -6, -1, False), "S2": (1, -1, 0, False), "N1": (-1, 0, 4, True), "N2": (-1, 0, 4, True)}
STOCK_NB = {"S1": [("前4日", (1, -4, -1, False)), ("前11日", (1, -11, -1, False))],
            "S2": [("後1日出場", (1, -1, 1, False)), ("前2日進場", (1, -2, 0, False))],
            "N1": [("抱3天", (-1, 0, 2, True)), ("抱10天", (-1, 0, 9, True))]}
STOCK_NB["N2"] = STOCK_NB["N1"]


def stock_book(px: dict, days: dict, spec: tuple, slip: float, min_px: float) -> pd.DataFrame:
    side, a, b, at_open = spec
    rows = []
    for t, ds in days.items():
        p, last = px[t], -1
        for d in ds:
            i, x = d + a, d + b
            if i <= last or i < 21 or i >= len(p.ix) or p.ix[i] < START or p.raw_c[i - 1] < min_px:
                continue
            r = p.trade(i, x, side, at_open, slip)
            if r:
                rows.append({"symbol": t, "i": i, "day": d, **r})
                last = x
    return pd.DataFrame(rows)


def stock_controls(px: dict, days: dict, main: pd.DataFrame, spec: tuple, slip: float, min_px: float) -> list[pd.DataFrame]:
    side, a, b, at_open = spec
    span, rng = b - a, np.random.default_rng(20261231)
    same, mkt = [], []
    names = sorted(px)
    for r in main.itertuples():
        p, bad = px[r.symbol], np.asarray(days[r.symbol])
        lo, n = max(21, int(p.ix.searchsorted(START))), 0
        for i in rng.integers(lo, len(p.ix) - span - 1, 40):
            if np.abs(bad - (i - a)).min() > 10 and p.raw_c[i - 1] >= min_px and (q := p.trade(int(i), int(i) + span, side, at_open, slip)):
                same.append({"symbol": r.symbol, **q})
                n += 1
                if n == 5:
                    break
        n = 0
        for t in rng.permutation(names):
            o = px[t]
            j = int(o.ix.searchsorted(r.time))
            if t != r.symbol and 21 <= j < len(o.ix) and o.ix[j] == r.time and o.raw_c[j - 1] >= min_px and (q := o.trade(j, j + span, side, at_open, slip)):
                mkt.append({"symbol": t, **q})
                n += 1
                if n == 5:
                    break
    return [pd.DataFrame(same), pd.DataFrame(mkt)]


def gate_frame(d: pd.DataFrame) -> pd.DataFrame:
    f = d[["symbol", "side", "time", "exit_t", "r_net", "r_slip2"]].copy()
    for k in ("time", "exit_t"):
        f[k] = pd.DatetimeIndex(f[k]).tz_localize("UTC")
    f["event"] = pd.DatetimeIndex(d["time"]).strftime("%Y-%m-%d")
    return f


def run_stock(name: str, base: pd.DataFrame) -> dict:
    from research.validation_gate import GateConfig, evaluate, report_md
    slip, min_px = (10.0, 5.0) if name[0] == "N" else (5.0, 0.0)
    px, days = stock_events(name)
    tr = stock_book(px, days, STOCK[name], slip, min_px)
    ctl = stock_controls(px, days, tr, STOCK[name], slip, min_px)
    nbs = [(nm, stock_book(px, days, s, slip, min_px)) for nm, s in STOCK_NB[name]]
    res = evaluate(gate_frame(tr), baseline=base, random_baseline=[gate_frame(c) for c in ctl],
                   cfg=GateConfig(family_trials=FAMILY[name[0]], risk=0.003), neighbors=[gate_frame(n) for _, n in nbs])
    (OUT / f"events3_gate_{name}_{TAG}.md").write_text(report_md(res, name), encoding="utf-8")
    tr.to_csv(f"output/events3_{name}.csv", index=False)
    ck, fp = res["checks"], res["checks"]["family_p"]
    rec = tr[tr["time"] >= tr["time"].max() - pd.Timedelta(days=365)]
    return {"config": name, "trades": len(tr), "clusters": fp["clusters"], "mean_r": tr["r_net"].mean(), "gross_r": tr["gross_r"].mean(),
            "worst_p": fp["p"], "p_limit": fp["threshold"] / fp["family_trials"], "half1": ck["halves"]["value"][0], "half2": ck["halves"]["value"][1],
            "ctrl_random": ctl[0]["r_net"].mean(), "ctrl_market": ctl[1]["r_net"].mean(), "slip2": tr["r_slip2"].mean(),
            "win": (tr["r_net"] > 0).mean(), "stopped": tr["stopped"].mean(), "worst_trade_r": tr["r_net"].min(),
            "recent12_n": len(rec), "recent12_mean_r": rec["r_net"].mean(), "corr_vegas": ck["baseline_corr"]["value"],
            "neighbours": "；".join(f"{nm} {n['r_net'].mean():+.3f}({len(n)})" for nm, n in nbs), "years": yearly(tr["time"], tr["r_net"]),
            "result": "不過" if res["failed"] else "不完整" if res["incomplete"] else "過關",
            "failed": "；".join(ck[k]["label"] for k in res["failed"]), "skipped": "；".join(ck[k]["label"] for k in res["skipped"])}


# ---------------------------------------------------------------- 協議手續費每週多空

CHAIN = {"ethereum": "ETH", "avalanche": "AVAX", "tron": "TRX", "injective": "INJ", "solana": "SOL", "op-mainnet": "OP", "polygon": "POL",
         "cardano": "ADA", "aptos": "APT", "near": "NEAR", "starknet": "STRK", "hedera": "HBAR", "xrpl": "XRP", "sui": "SUI", "bitcoin": "BTC",
         "doge": "DOGE", "litecoin": "LTC", "zcash": "ZEC", "arbitrum": "ARB", "bsc": "BNB", "ton": "TON", "sei": "SEI", "stellar": "XLM",
         "algorand": "ALGO", "filecoin": "FIL", "celo": "CELO", "zksync-era": "ZK", "scroll": "SCR", "fantom": "FTM", "sonic": "S",
         "berachain": "BERA", "tezos": "XTZ", "polkadot": "DOT", "cosmoshub": "ATOM", "icp": "ICP", "flow": "FLOW", "mantle": "MNT"}
# 代號相同但不是同一個代幣，或同代號有更正確的協議（看名稱判定，算報酬前定好）
FEE_DROP = {"parallel-protocol", "sideshift", "arbitrum-exchange", "lendle", "definitive", "zeno-exchange", "yei-finance", "teleswap", "alt-fun",
            "nullmask", "dappos-intentex", "sport.fun", "metronome", "concrete", "m0", "deepstate", "binance-alpha", "cap", "flow-swap", "alphafi",
            "based", "basedmarkets", "luna", "world-mobile-token", "tree-news", "euler-dao", "reservoir-protocol", "pons", "bedrock", "humidifi",
            "sui-foundation", "arbitrum-foundation", "optimism-foundation", "near-protocol", "berachain-incentive-buys"}


def fee_daily() -> dict[str, pd.Series]:
    """代幣代號 -> 每日手續費（美元，UTC 日）。"""
    out: dict[str, pd.Series] = {}
    for slug, v in es.load(raw("llama_fees.json.gz"), {}).items():
        sym = CHAIN.get(slug) if v["kind"] == "chain" else (v["symbol"] or "").upper()
        if not sym or slug in FEE_DROP or not v["chart"]:
            continue
        s = pd.Series({pd.Timestamp(int(t), unit="s", tz="UTC").floor("D"): float(x or 0) for t, x in v["chart"]}).sort_index()
        if sym not in out or s.iloc[-365:].sum() > out[sym].iloc[-365:].sum():
            out[sym] = s
    return out


def fee_scores(m, fees: dict, supply: pd.DataFrame) -> dict[str, np.ndarray]:
    """週 x 幣分數。換倉 T = 週一 00:00（= 週日那根收盤）；手續費用到週六那天為止（再退一天）。"""
    from research.papers_xsec import supply_tables
    from research.universe_buckets import base_coin
    days, tab = m.p.days, supply_tables(supply)
    keys = ("g30_90", "g14_60", "y30", "y90")
    out = {k: np.full((len(m.reb), len(m.p.syms)), np.nan) for k in keys}
    for j, s in enumerate(m.p.syms):
        coin = next((c for c in base_coin(s) if c in fees), None)
        if coin is None:
            continue
        f = fees[coin].reindex(days).to_numpy(float)
        mult = {"1000000": 1e6, "1M": 1e6, "1000": 1e3}.get(s[: s.index(coin)], 1.0)
        for k, a in enumerate(m.reb):
            e = a                    # f[:e] 不含週日
            if e < 120:
                continue
            last90 = f[e - 90:e]
            if np.isfinite(last90).sum() < 80 or np.nanmean(last90) < 1000:
                continue
            avg = lambda lo, hi: np.nanmean(f[e - lo:e - hi]) if np.isfinite(f[e - lo:e - hi]).sum() >= 0.85 * (lo - hi) else np.nan
            for key, n, b in (("g30_90", 30, 120), ("g14_60", 14, 74)):
                prior = avg(b, n)
                out[key][k, j] = avg(n, 0) / prior if prior and prior > 0 else np.nan
            snap = tab.get(days[a] - pd.Timedelta(days=7), {}).get(coin)
            cap = snap[1] * m.p.close[a, j] / mult if snap and snap[1] else np.nan
            if np.isfinite(cap) and cap > 0:
                out["y30"][k, j], out["y90"][k, j] = avg(30, 0) * 365 / cap, avg(90, 0) * 365 / cap
    return out


F_CFG = {"F1": (("g30_90", 0.3), [("g14_60", 0.3), ("g30_90", 0.2)]), "F2": (("y30", 0.3), [("y90", 0.3), ("y30", 0.2)])}


def run_fees(base: pd.DataFrame) -> list[dict]:
    import research.papers_xsec as px
    from research.papers_xsec_data import load_inputs
    from research.validation_gate import GateConfig, evaluate, report_md
    inp = load_inputs()
    m = px.prepare(inp)
    s = fee_scores(m, fee_daily(), inp.supply)
    n = [(np.isfinite(s["g30_90"]) & m.elig).sum(axis=1), (np.isfinite(s["y30"]) & m.elig).sum(axis=1)]
    print("每週可排名檔數（年底）", {str(m.p.days[a].date()): (int(n[0][k]), int(n[1][k])) for k, a in enumerate(m.reb) if k % 52 == 51}, flush=True)
    rows = []
    for name, ((key, q), neigh) in F_CFG.items():
        sim = lambda sc, qq, rng=None: px.simulate(m.p, m.reb, px.ls_picker(sc, m.elig, qq, rng))
        tr, day = sim(s[key], q)
        rand = [sim(s[key], q, np.random.default_rng(px.SEED + d))[0] for d in range(5)]
        nbs = [(f"{k}|{qq}", sim(s[k], qq)[0]) for k, qq in neigh]
        res = evaluate(tr, baseline=base, random_baseline=rand, neighbors=[x for _, x in nbs], cfg=GateConfig(family_trials=FAMILY["F"]))
        (OUT / f"events3_gate_{name}_{TAG}.md").write_text(report_md(res, name), encoding="utf-8")
        tr.to_csv(f"output/events3_{name}.csv", index=False)
        ck, fp = res["checks"], res["checks"]["family_p"]
        rec = tr[tr["time"] >= tr["time"].max() - pd.Timedelta(days=365)]
        rows.append({"config": name, "trades": len(tr), "clusters": fp["clusters"], "mean_r": tr["r_net"].mean(), "gross_r": tr["r"].mean(),
                     "worst_p": fp["p"], "p_limit": fp["threshold"] / fp["family_trials"], "half1": ck["halves"]["value"][0],
                     "half2": ck["halves"]["value"][1], "ctrl_random": float(np.mean([r["r_net"].mean() for r in rand])),
                     "slip2": tr["r_slip2"].mean(), "win": (tr["r_net"] > 0).mean(), "recent12_n": len(rec), "recent12_mean_r": rec["r_net"].mean(),
                     "corr_vegas": ck["baseline_corr"]["value"], **px.portfolio_stats(day["net"]),
                     "neighbours": "；".join(f"{k} {x['r_net'].mean():+.3f}" for k, x in nbs), "years": yearly(tr["time"], tr["r_net"]),
                     "result": "不過" if res["failed"] else "不完整" if res["incomplete"] else "過關",
                     "failed": "；".join(ck[k]["label"] for k in res["failed"]), "skipped": "；".join(ck[k]["label"] for k in res["skipped"])})
    return rows


def run(groups: list[str]) -> None:
    from research.candidates_common import vegas_book
    base = vegas_book()
    for g in groups:
        names = [n for n in (*CRYPTO, *STOCK) if n[0] == g]
        rows = run_fees(base) if g == "F" else [run_crypto(n, base) if n in CRYPTO else run_stock(n, base) for n in names]
        pd.DataFrame(rows).to_csv(OUT / f"events3_summary_{g}_{TAG}.csv", index=False)
        for r in rows:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["clean"]:
        clean()
    else:
        run(sys.argv[2:] or list(FAMILY))
