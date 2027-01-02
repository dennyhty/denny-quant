"""自動交易（VPS 上的 binance-trader）的日報／週報／月報資料：從網站公開的 trader.json 算出統計（只做分析）。

python -m research.trader_report --window day      # 過去 24 小時
python -m research.trader_report --window week
python -m research.trader_report --window month
python -m research.trader_report --window all --file /path/to/trader.json   # 用本機檔案

固定程式算數字，模型（日報 Haiku、週報 Sonnet、月分析 Opus）只負責讀這份輸出、寫評語，數字不讓模型自己算。
對照基準是誠實版回測（reports/signals/report_honest_backtest_20261020.md）：時點幣池、扣滑價與資金費率後，
2H+4H 合併每筆 +0.094R、勝率約 54%、多單約 +0.01R、空單約 +0.18R。
降級提醒（只通知，不自動減碼；2026-10-20 Denny 決定維加斯不設持倉上限和回撤煞車）：
實盤滿 100 筆、且至少 30 個平倉日後，每筆平均比回測低 2 個標準誤以上。
標準誤按「平倉日」分群（同一天的單是同一個行情，不當成獨立樣本；2026-11-02 Denny 同意）。
維加斯以外的實盤策略也有提醒（只通知），各自跟網站上的回測比，規則見 other_strategy_note。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

FEED = "https://dennyhty.github.io/denny-quant/data/trader.json"
BASELINE_R = 0.094  # 誠實版回測，扣成本後每筆
BASELINE_WIN = 0.54
STALE_MIN = 45  # 紀錄超過這麼久沒更新就提醒（trader 每個 K 線收盤才更新）
DEMOTE_MIN_TRADES = 100
DEMOTE_MIN_DAYS = 30  # 分群太少時群集標準誤不可靠
PERF = Path(__file__).resolve().parents[1] / "web" / "perf"
# 維加斯以外的實盤策略：（回測檔, 檔內的組合名稱, 至少幾筆, 至少幾個平倉日）。
# 日線吞沒單多，門檻和維加斯一樣；事件策略一年只有十幾到一百筆，用 docs/validation.md 的最少 20 次。
OTHERS = {"engulf_1d": ("engulf_backtest.json", "1D", 100, 30),
          "new_listing": ("new_listing_backtest.json", "new_listing", 20, 10),
          "delist_short": ("delist_backtest.json", "delist_short", 20, 10),
          "upbit_listing": ("upbit_backtest.json", "upbit_listing", 20, 10)}
WINDOWS = {"day": 1, "week": 7, "month": 30, "all": None}


def load(path: str | None) -> dict:
    if path:
        with open(path) as f:
            return json.load(f)
    with urllib.request.urlopen(FEED, timeout=30) as r:
        return json.load(r)


def day_cluster_se(rows: list[dict]) -> tuple[float, int]:
    """每筆平均 R 的標準誤，按平倉日（UTC）分群；回傳（標準誤, 平倉日數）。"""
    days: dict[int, list[float]] = {}
    for x in rows:
        days.setdefault(int(x["closed"] // 86_400_000), []).append(x["r"])
    n = sum(len(v) for v in days.values())
    if len(days) < 2:
        return float("nan"), len(days)
    mean = sum(sum(v) for v in days.values()) / n
    ss = sum((sum(v) - mean * len(v)) ** 2 for v in days.values())
    k = len(days)
    return math.sqrt(ss * k / (k - 1)) / n, k


def stats(rows: list[dict]) -> dict:
    """一批已平倉單的統計。r 是以風險為單位的損益。"""
    n = len(rows)
    if not n:
        return {"trades": 0}
    r = [x["r"] for x in rows]
    mean = sum(r) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in r) / (n - 1)) if n > 1 else float("nan")
    out = {"trades": n, "win_rate": sum(v > 0 for v in r) / n, "mean_r": mean, "sum_r": sum(r),
           "se": sd / math.sqrt(n) if n > 1 else float("nan")}
    out["se_day"], out["days"] = day_cluster_se(rows)
    for side in ("LONG", "SHORT"):
        sub = [x["r"] for x in rows if x["side"] == side]
        out[side.lower()] = {"trades": len(sub), "mean_r": sum(sub) / len(sub) if sub else float("nan")}
    return out


def window_rows(ledger: list[dict], days: int | None, now_ms: float) -> list[dict]:
    if days is None:
        return list(ledger)
    return [x for x in ledger if x["closed"] >= now_ms - days * 86_400_000]


def strategy_of(row: dict) -> str:
    """已平倉紀錄的策略；2026-11-23 以前的紀錄沒有 strategy 欄，都是維加斯。"""
    return row.get("strategy") or "vegas_trend"


def other_baseline(strategy: str, perf: Path = PERF) -> dict | None:
    """網站回測的每筆平均 R、它的標準誤（已按日分群）、和換算成每筆的波動。沒登記或檔案壞掉回傳 None。"""
    if strategy not in OTHERS:
        return None
    fname, book, _, _ = OTHERS[strategy]
    try:
        m = json.loads((perf / fname).read_text(encoding="utf-8"))["books"][book]["metrics"]
        se = abs(m["avg_r"] / m["t_cluster"])
        out = {"mean_r": m["avg_r"], "se": se, "sd": se * math.sqrt(m["trades"])}
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return None
    return out if all(math.isfinite(v) for v in out.values()) and out["sd"] > 0 else None


def with_funding(rows: list[dict]) -> tuple[list[dict], int]:
    """回測的 R 含資金費率，帳本的 r 不含（另記在 cost.funding，正 = 收到），比較前要加回去。
    回傳（加好的紀錄, 沒有資金費率紀錄的筆數）；沒紀錄的照原本的 r 算。"""
    fund = [(x.get("cost") or {}).get("funding") for x in rows]
    return [{**x, "r": x["r"] + (f or 0.0)} for x, f in zip(rows, fund)], sum(f is None for f in fund)


def other_strategy_note(strategy: str, rows: list[dict], perf: Path = PERF) -> str | None:
    """維加斯以外的策略：實盤每筆平均比回測低超過 2 個標準誤就提醒（只通知，不停單、不減碼）。
    標準誤取「實盤按日分群」和「回測波動換算到同樣筆數」較大的那個（筆數少時實盤自己算的會偏小），再加上回測本身的誤差。"""
    base = other_baseline(strategy, perf)
    if base is None:
        return f"{strategy} 找不到回測基準，沒辦法檢查有沒有變差"
    _, _, min_trades, min_days = OTHERS[strategy]
    rows, unknown = with_funding(rows)
    st = stats(rows)
    if st["trades"] < min_trades or st["days"] < min_days:
        return None
    se = math.hypot(max(st["se_day"], base["sd"] / math.sqrt(st["trades"])), base["se"])
    if st["mean_r"] >= base["mean_r"] - 2 * se:
        return None
    return (f"{strategy} 累積 {st['trades']} 筆（{st['days']} 個平倉日）每筆 {st['mean_r']:+.3f}R，"
            f"比回測 {base['mean_r']:+.3f}R 低超過 2 個標準誤（變差提醒，只通知，不會停單"
            + (f"；其中 {unknown} 筆沒有資金費率紀錄，沒算進去）" if unknown else "）"))


# 每個止盈平掉的比例、第一個止盈 = 1R。沒列的策略到過止盈後，公開資料推不出剩多少倉位。
TP_SHARE = {"vegas_trend": 0.25, "engulf_1d": 0.5}


def stop_r(p: dict) -> float | None:
    """這張單如果現在直接打到目前止損，整張單最後約賺賠幾 R（以進場價算，含已止盈的部分；不含手續費、滑價、跳空）。
    1R = 標準風險（權益 x 0.3%）。實際部位可能比標準大或小（回撤減半、最小下單量），用浮動損益反推；
    離進場太近推不準時用 risk_mult。推不出來就回傳 None，不猜。"""
    hits, tps = int(p.get("tps_hit") or 0), p.get("tps") or []
    d = 1 if p["side"] == "LONG" else -1
    if p.get("mark") is None or p.get("r_est") is None:
        return None
    share = TP_SHARE.get(strategy_of(p)) if hits else 0.0
    if share is None or (hits and not tps):
        return None
    dist = abs(tps[0] - p["entry"]) if hits else d * (p["entry"] - p["stop"])  # 還沒到過止盈：止損還在原位
    if dist <= 0:
        return None

    def x(price: float) -> float:
        return d * (price - p["entry"]) / dist
    left = max(0.0, 1 - share * hits)
    now = sum(share * x(t) for t in tps[:hits]) + left * x(p["mark"])  # 標準大小時現在該有的 R
    size = p["r_est"] / now if abs(now) >= 0.1 and p["r_est"] / now > 0 else (p.get("risk_mult") or 1.0)
    return p["r_est"] + size * left * (x(p["stop"]) - x(p["mark"]))


def account_risk(positions: list[dict]) -> dict:
    """整個帳戶的風險：多空張數、全部打到目前止損會比現在少幾 R。掛單中（還沒成交）的另外算。"""
    held = [p for p in positions if not p.get("pending")]
    est = [(p, stop_r(p)) for p in held]
    known = [(p["r_est"], v) for p, v in est if v is not None]
    return {"long": sum(p["side"] == "LONG" for p in held), "short": sum(p["side"] == "SHORT" for p in held),
            "pending": len(positions) - len(held), "before_first_tp": sum(not p.get("tps_hit") for p in held),
            "now_r": sum(a for a, _ in known), "all_stops_r": sum(v for _, v in known),
            "unknown": [p["symbol"] for p, v in est if v is None]}


def build(feed: dict, window: str, now_ms: float | None = None) -> dict:
    now_ms = now_ms or time.time() * 1000
    days = WINDOWS[window]
    books = {}
    for name, b in feed["books"].items():
        ledger = b.get("ledger", [])
        rows = window_rows(ledger, days, now_ms)
        allst = stats(ledger)
        # 回測基準（BASELINE_R）是維加斯的：降級提醒只看維加斯的單，日線吞沒另外分開列（by_strategy）
        vegas_st = stats([x for x in ledger if strategy_of(x) == "vegas_trend"])
        by_strategy = {}
        for sname in sorted({strategy_of(x) for x in ledger}):
            by_strategy[sname] = {"window": stats([x for x in rows if strategy_of(x) == sname]),
                                  "all_time": stats([x for x in ledger if strategy_of(x) == sname])}
        notes = []
        age_min = (now_ms - b.get("updated", 0)) / 60_000
        if age_min > STALE_MIN:
            notes.append(f"紀錄已 {age_min:.0f} 分鐘沒更新（trader 可能停了）")
        if b.get("paused"):
            notes.append("開新倉已暫停（pause 檔存在）")
        if (vegas_st["trades"] >= DEMOTE_MIN_TRADES and vegas_st["days"] >= DEMOTE_MIN_DAYS
                and not math.isnan(vegas_st["se_day"]) and vegas_st["mean_r"] < BASELINE_R - 2 * vegas_st["se_day"]):
            notes.append(f"維加斯累積 {vegas_st['trades']} 筆（{vegas_st['days']} 個平倉日）每筆 {vegas_st['mean_r']:+.3f}R，"
                         f"比回測 {BASELINE_R:+.3f}R 低超過 2 個標準誤（按日分群，降級提醒，只通知）")
        for sname in by_strategy:
            if sname != "vegas_trend" and (note := other_strategy_note(sname, [x for x in ledger if strategy_of(x) == sname])):
                notes.append(note)
        books[name] = {"window": stats(rows), "all_time": allst, "by_strategy": by_strategy, "open_positions": len(b.get("positions", [])),
                       "open": [{k: p.get(k) for k in ("symbol", "interval", "side", "entry", "stop", "tps_hit", "unrealized_r") if k in p}
                                for p in b.get("positions", [])],
                       "risk": account_risk(b.get("positions", [])), "notes": notes, "processed": b.get("processed")}
    return {"window": window, "generated": feed.get("generated"), "baseline": {"mean_r": BASELINE_R, "win_rate": BASELINE_WIN}, "books": books}


def to_md(rep: dict) -> str:
    label = {"day": "過去 24 小時", "week": "過去 7 天", "month": "過去 30 天", "all": "全部"}[rep["window"]]
    lines = [f"# 自動交易報告（{label}）", "", f"回測基準：每筆 {rep['baseline']['mean_r']:+.3f}R、勝率約 {rep['baseline']['win_rate']:.0%}（誠實版回測，扣成本）", ""]
    for name, b in rep["books"].items():
        w, a = b["window"], b["all_time"]
        lines.append(f"## {name}")
        if w["trades"]:
            lines.append(f"- 期間：{w['trades']} 筆已平倉，勝率 {w['win_rate']:.0%}，每筆 {w['mean_r']:+.3f}R，合計 {w['sum_r']:+.2f}R；"
                         f"多 {w['long']['trades']} 筆、空 {w['short']['trades']} 筆")
        else:
            lines.append("- 期間：沒有已平倉的單")
        if a["trades"]:
            se = f"，標準誤 {a['se']:.3f}（按日分群 {a['se_day']:.3f}，{a['days']} 個平倉日）" if not math.isnan(a["se_day"]) else ""
            lines.append(f"- 累積：{a['trades']} 筆，勝率 {a['win_rate']:.0%}，每筆 {a['mean_r']:+.3f}R{se}，合計 {a['sum_r']:+.2f}R")
        if len(b.get("by_strategy", {})) > 1 or any(k != "vegas_trend" for k in b.get("by_strategy", {})):
            for sname, sb in b["by_strategy"].items():
                sa = sb["all_time"]
                if sa["trades"]:
                    lines.append(f"  - {sname}：累積 {sa['trades']} 筆，勝率 {sa['win_rate']:.0%}，每筆 {sa['mean_r']:+.3f}R，"
                                 f"合計 {sa['sum_r']:+.2f}R（期間 {sb['window']['trades']} 筆）")
        lines.append(f"- 目前持倉 {b['open_positions']} 張")
        k = b["risk"]
        if k["long"] + k["short"]:
            lines.append(f"- 帳戶總風險：多單 {k['long']} 張、空單 {k['short']} 張，其中 {k['before_first_tp']} 張還沒到過止盈。"
                         f"現在全部打到止損，會比現在少約 {k['now_r'] - k['all_stops_r']:.1f}R"
                         f"（這批單從目前約 {k['now_r']:+.1f}R 變成 {k['all_stops_r']:+.1f}R；估計，不含手續費、滑價和跳空）")
            if k["unknown"]:
                lines.append(f"- ⚠ {len(k['unknown'])} 張算不出打到止損的結果，沒算進去：{'、'.join(k['unknown'])}")
        if k["pending"]:
            lines.append(f"- 另有 {k['pending']} 張掛單還沒成交，沒算在上面（成交後一般每張多約 1R 風險）")
        for n in b["notes"]:
            lines.append(f"- ⚠ {n}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", choices=list(WINDOWS), default="day")
    ap.add_argument("--file", help="本機的 trader.json（不給就抓網站上的）")
    ap.add_argument("--json", action="store_true", help="輸出 JSON 而不是文字")
    a = ap.parse_args(argv)
    rep = build(load(a.file), a.window)
    print(json.dumps(rep, ensure_ascii=False, indent=1) if a.json else to_md(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
