"""events3 的原始資料下載（公開 API，存共用快取 events3/）。已有檔案就跳過；要更新先刪檔。

python -m research.events3_data            # 全部，約 20 分鐘（Upbit 最慢）
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import research.event_shorts2 as es
from denny_quant.data_cache import data_dir
from research.delist_data import fetch_body

CMS = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
PROMO = r"(?i)Trading (?:Competition|Tournament|Challenge|Party)|^\W*Trade .*(?:Share|Win|Won)|CreatorPad|Giveaway Center|Token Voucher|Futures Trading.*Share"
PROMO_NOT = r"(?i)Conclud|Alpha Trading|Copy Trading|P2P|Options"
MARGIN = r"(?i)Margin Adds|Margin Will Add|Adds .*(?:Cross|Isolated) Margin|Enabled on Binance|Enables Isolated"


def raw(name: str):
    return data_dir("events3") / name


def titles(cat: int) -> None:
    rows, page = [], 1
    while True:
        j = es.get_json(CMS, {"type": 1, "pageNo": page, "pageSize": 50, "catalogId": cat})
        c = j["data"]["catalogs"]
        if not c or not c[0]["articles"]:
            break
        rows += [(a["code"], a["title"], a["releaseDate"]) for a in c[0]["articles"]]
        page += 1
    pd.DataFrame(rows, columns=["code", "title", "release"]).to_csv(raw(f"cat{cat}.csv"), index=False)


def kinds(t: pd.Series) -> pd.Series:
    """公告標題 -> promo／margin／loan／空字串。"""
    promo = t.str.contains(PROMO) & ~t.str.contains(PROMO_NOT)
    margin = t.str.contains(MARGIN) & ~t.str.contains("(?i)Delist")
    loan = t.str.contains("(?i)Loan") & t.str.contains("(?i)Add|New Loanable")
    return pd.Series("", index=t.index).mask(loan, "loan").mask(margin, "margin").mask(promo, "promo")


def notices() -> None:
    files = [raw(f"cat{c}.csv") for c in (93, 128, 48, 49)] + [es.raw_dir() / f"cat{c}.csv" for c in (157, 161)]
    a = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("code")
    a = a[a["release"] >= es.Y2020]
    a = a.assign(kind=kinds(a["title"]))
    a = a[a["kind"] != ""]
    with ThreadPoolExecutor(5) as pool:
        body = dict(zip(a["code"], pool.map(fetch_body, a["code"])))
    es.save(raw("bodies.json"), body)
    a.to_pickle(raw("want.pkl"))


def upbit() -> None:
    """BTC、USDT 市場的第一根 10 分 K（月 K → 日 K → 10 分 K）。"""
    url, out, early = "https://api.upbit.com/v1/", {}, {}
    page = lambda unit, m, n, to=None: es.get_json(f"{url}candles/{unit}", {"market": m, "count": n, **({"to": to} if to else {})}, 0.35) or []
    old = lambda c: min(x["candle_date_time_utc"] for x in c)
    after = lambda t, days: (pd.Timestamp(t) + pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for m in [x["market"] for x in es.get_json(url + "market/all")]:
        if m.startswith("KRW-") or not es.has_perp(m.split("-")[1]) or not (c := page("months", m, 200)):
            continue
        if old(c) < "2020":
            early[m] = old(c)
            continue
        day = old(page("days", m, 40, after(old(c), 32)))
        t = [x["candle_date_time_utc"] for x in page("minutes/10", m, 150, after(day, 1)) if x["candle_date_time_utc"] >= day]
        out[m] = min(t) if t else None
    es.save(raw("upbit_other_pre2020.json"), early)
    es.save(raw("upbit_other_first.json"), out)


def fees() -> None:
    """DefiLlama 每日手續費：母協議、公鏈，和有合約的單一協議。"""
    prot = {str(p["id"]): p for p in json.loads((es.raw_dir() / "protocols.json").read_text())}
    api, want, out = "https://api.llama.fi/", {}, {}
    for p in es.get_json(api + "overview/fees", {"excludeTotalDataChart": "true", "excludeTotalDataChartBreakdown": "true"})["protocols"]:
        if (p.get("total1y") or p.get("totalAllTime") or 0) < 1e5:
            continue
        q = prot.get(str(p["defillamaId"])) or {}
        parent = p.get("parentProtocol") or q.get("parentProtocol")
        if parent:
            want[parent.split("#")[1]] = "parent"
        elif p.get("protocolType") == "chain":
            want[p["slug"]] = "chain"
        elif es.has_perp((q.get("symbol") or "-").upper()):
            want[p["slug"]] = "single"
    for slug, kind in want.items():
        r = requests.get(f"{api}summary/fees/{slug}", timeout=60)
        if r.status_code == 200:
            j = r.json()
            out[slug] = {"symbol": j.get("symbol"), "name": j.get("name"), "kind": kind, "chart": j.get("totalDataChart")}
    es.save(raw("llama_fees.json.gz"), out)


def sec() -> None:
    """有幣安合約的美股：8-K 3.02、424B5 等表單的收件時間。"""
    cik = pd.read_csv(data_dir("sec_8k") / "_cik.csv").dropna().drop_duplicates("ticker").set_index("ticker")["cik"]
    inv = pd.read_csv(data_dir("events3").parent.parent / "reports/tradfi_swing_20261230/inventory.csv")
    keep = lambda i, m: (m == "8-K" and "3.02" in i) or m in ("SC 13D", "SCHEDULE 13D", "NT 10-K", "NT 10-Q", "424B5")
    out, url = {}, "https://data.sec.gov/submissions/"
    for t in sorted({s[:-4] for s in inv["symbol"]} & set(cik.index)):
        d = es.get_json(f"{url}CIK{int(cik[t]):010d}.json")
        parts = [d["filings"]["recent"]] + [es.get_json(url + f["name"]) for f in d["filings"]["files"] if f["filingTo"] >= "2014-06"]
        out[t] = {"tickers": d["tickers"], "f": sorted({(a, i, m) for q in parts for a, i, m in zip(q["acceptanceDateTime"], q["items"], q["form"]) if keep(i, m)})}
        time.sleep(0.1)
    es.save(raw("sec_forms.json.gz"), out)


def splits() -> None:
    """股票分割（Yahoo 月線事件），還原當時股價用。"""
    out, q = {}, {"period1": 1388534400, "period2": int(time.time()), "interval": "1mo", "events": "split"}
    for t in es.load(raw("sec_forms.json.gz"), {}):
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}", params=q, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        if r.status_code == 200:
            ev = r.json()["chart"]["result"][0].get("events", {}).get("splits", {})
            out[t] = [[v["date"], v["numerator"] / v["denominator"]] for v in ev.values()]
    es.save(raw("splits.json"), out)


def main() -> None:
    for c in (93, 128, 48, 49):
        if not raw(f"cat{c}.csv").exists():
            titles(c)
    for name, fn in (("want.pkl", notices), ("upbit_other_first.json", upbit), ("llama_fees.json.gz", fees), ("sec_forms.json.gz", sec), ("splits.json", splits)):
        if not raw(name).exists():
            fn()
            print(name, "完成", flush=True)


if __name__ == "__main__":
    main()
