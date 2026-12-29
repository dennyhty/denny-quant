"""產生靜態網站用的資料快照：python signal_snapshot.py --out site

給 GitHub Pages 用。GitHub Actions 每 15 分鐘跑一次：用幣安 USDT 永續合約的 K 線掃描實盤維加斯 4H / 2H 和日線吞沒 1D、
寫出 JSON，網頁（web/）直接讀這些 JSON，不需要一直開著的伺服器。2026-10-20 起只用幣安（和 VPS 上的自動交易同一份合約名單），
派網、觀察組、美股/商品都不再掃描。

輸出：
  <out>/data/state.json                    訊號、通知、回測數字（同 /api/state）
  <out>/data/notifications.json            通知紀錄，下一次執行接著用
  <out>/data/ledger.json                   每個訊號的結果（實盤紀錄），下一次執行接著用
  <out>/data/chart/<symbol>_<interval>.json  圖表資料（同 /api/chart）
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from denny_quant import signals
from denny_quant.binance_history import binance_symbols
from denny_quant.binance_public import from_binance, universe
from denny_quant.universe import monthly_top
from denny_quant.signals import ledger as ledger_mod
from denny_quant.signals.engine import Engine
from denny_quant.static_site import write_static
from signal_server import _sanitize

CHART_INTERVALS = ["15M", "60M", "4H", "1D"]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize(obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def live_groups(groups: dict, strategies: dict) -> dict:
    """只留「實盤策略|crypto|週期」的跟單統計；其他（觀察組、美股、商品）不放上網站。"""
    return {k: v for k, v in groups.items() if k.split("|")[0] in strategies and k.split("|")[1] == "crypto"}


# 以前在網站上跑過、現在不做的觀察組；它們的跟單紀錄已存檔，不再部署
OLD_OBSERVATION = {"smc_sweep", "smc_sweep_2h", "oi_build", "oi_build_2h", "breakout_momentum"}


def live_rows(ledger: list[dict]) -> list[dict]:
    """跟單紀錄拿掉舊的觀察組、美股、商品紀錄（2026-12-29 Denny 同意清掉），其餘原樣保留。
    拿掉的存檔在 docs/archive/site_ledger_observation_groups_20261229.json。
    用固定名單而不是「這次跑的策略」：少帶一個 --strategies 不能把那個策略的紀錄洗掉。"""
    return [e for e in ledger if e.get("strategy") not in OLD_OBSERVATION and e.get("market", "crypto") == "crypto"]


def main() -> int:
    p = argparse.ArgumentParser(description="產生訊號網頁的靜態資料")
    p.add_argument("--out", default="site")
    p.add_argument("--web", default="web", help="網頁原始檔，會複製到 --out")
    p.add_argument("--previous", help="上一次的 notifications.json，用來接續通知紀錄")
    p.add_argument("--ledger", help="上一次的 ledger.json（實盤紀錄），沒有就從頭開始")
    p.add_argument("--strategies", nargs="+", default=["vegas_trend", "engulf_1d"], choices=sorted(signals.REGISTRY))
    p.add_argument("--intervals", nargs="+", default=["4H", "2H", "1D"])
    p.add_argument("--keep-days", type=float, default=7)
    p.add_argument("--previous-state", help="上一次的 state.json；這次 K 線沒抓到的（幣, 週期）沿用裡面的訊號")
    p.add_argument("--max-failed", type=float, default=0.5,
                   help="K 線抓不到的（幣, 週期）超過這個比例（大概是幣安整個連不上）就不輸出，網站保留上一版")
    p.add_argument("--static-only", action="store_true",
                   help="不掃描，只把 web/、reports/ 換成最新的，data/ 沿用 --out 裡現有的（網頁改版的快速部署）")
    args = p.parse_args()

    out = Path(args.out)
    data = out / "data"
    if args.static_only:
        # 只換網頁本身（web/、reports/），不掃描；資料沿用 --out 裡現有的 data/（上一次部署的網站）
        if not data.is_dir():
            print("--static-only 需要 --out 裡已經有上一次的 data/", file=sys.stderr)
            return 1
        write_static(Path(args.web), out)
        print(f"只更新網頁，資料沿用 {data}", file=sys.stderr)
        return 0
    if out.exists():
        shutil.rmtree(out)
    write_static(Path(args.web), out)
    try:
        prev_state = json.loads(Path(args.previous_state).read_text()) if args.previous_state else {}
    except Exception:
        prev_state = {}
    previous = json.loads(Path(args.ledger).read_text()) if args.ledger and Path(args.ledger).exists() else []
    if args.previous and Path(args.previous).exists():
        (data / "notifications.json").write_text(json.dumps(json.loads(Path(args.previous).read_text()), ensure_ascii=False))

    # 市值前 100 名每月更新一次（2026-11-21 起），這個月的名單存在 state.json 的 universe，下一輪沿用
    top = monthly_top(prev_state.get("universe"))
    if top["status"] in ("stale", "fallback"):
        print(f"注意：市值前 100 名抓不到（{top.get('error')}），{top['status']}：用 {top['month'] or '備用'} 的名單",
              file=sys.stderr)
    symbols = universe(coins=top["coins"])
    engine = Engine([signals.get(n) for n in args.strategies], symbols, args.intervals, args.keep_days, state_dir=data)
    previous = live_rows(previous)
    engine.previous = {s["id"]: s for s in prev_state.get("signals", []) if "id" in s}
    engine.blocked = dict(prev_state.get("blocked") or {})
    engine.scanned = dict(prev_state.get("scanned") or {})
    # 派網時代的代號換成幣安合約名稱的（PEPE → 1000PEPE、SHIB → 1000SHIB）：沿用掃到哪根 K 線的紀錄，
    # 舊 K 線上的訊號才不會被當成新訊號
    for key, t in list(engine.scanned.items()):
        sym, iv = key.split("|", 1)
        new = from_binance(binance_symbols(sym.split("_")[0])[-1])
        if new != sym and new in symbols:
            engine.scanned.setdefault(f"{new}|{iv}", t)
    if prev_state.get("updated"):
        # 沒有掃描紀錄的（幣, 週期）：上一次的 state.json 還沒有 scanned，或是這個月新進名單的幣。
        # 當成上一次更新時已經掃過，舊 K 線上的訊號才不會被當成新訊號
        for s in symbols:
            for iv in args.intervals:
                engine.scanned.setdefault(f"{s}|{iv}", prev_state["updated"])
    t0 = time.time()
    engine.scan_once()
    print(f"計時：掃描 {time.time() - t0:.0f} 秒（{len(symbols)} 個幣 × {len(args.intervals)} 個週期）", file=sys.stderr)
    if engine.failed:
        sample = sorted(set(engine.errors.values()))[:3]
        print(f"注意：{len(engine.failed)} 組 K 線重試後仍抓不到，沿用上一次的 {engine.carried} 個訊號。"
              f"例如 {engine.failed[:5]}；錯誤 {sample}", file=sys.stderr)
    if len(engine.failed) > args.max_failed * len(symbols) * len(args.intervals):
        print("抓不到的太多（大概是幣安連不上），這次不更新網站", file=sys.stderr)
        return 1
    state = engine.state()
    state["static"] = True
    state["source"] = "binance"
    state["universe"] = {k: top[k] for k in ("month", "coins", "fetched_at")}

    book = ledger_mod.update(previous, state["signals"], lambda sym, iv: engine.klines(sym, iv, 1000),
                             engine.fee)
    write_json(data / "ledger.json", book)
    state["ledger"] = ledger_mod.summary(book)
    # 網站只放實盤策略在幣安加密貨幣上的東西（Denny 2026-12-27）：舊的 Pionex / 美股 / 商品 / 觀察組統計不部署
    state["ledger"]["groups"] = live_groups(state["ledger"]["groups"], state["strategies"])
    state["stats"] = {}
    write_json(data / "state.json", state)

    pairs = {(s["symbol"], s["interval"], s["strategy"]) for s in state["signals"]}
    charts: dict[tuple[str, str], tuple[str, int]] = {}  # (幣, 週期) → (策略, 根數)；訊號本身的週期多抓一些
    for sym, sig_iv, strat in sorted(pairs):
        for iv in dict.fromkeys([sig_iv, *CHART_INTERVALS]):
            bars = 1000 if iv == sig_iv else 500
            if charts.get((sym, iv), ("", 0))[1] < bars:
                charts[(sym, iv)] = (strat, bars)

    def write_chart(job):
        (sym, iv), (strat, bars) = job
        write_json(data / "chart" / f"{sym}_{iv}.json", engine.chart(sym, iv, strat, bars))

    t0 = time.time()
    with ThreadPoolExecutor(engine.workers) as ex:
        list(ex.map(write_chart, charts.items()))
    print(f"計時：圖表 {time.time() - t0:.0f} 秒", file=sys.stderr)
    print(f"{len(state['signals'])} 個訊號，{len(pairs)} 個幣的圖表，輸出到 {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
