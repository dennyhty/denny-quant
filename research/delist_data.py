"""幣安下架公告（含精確發布時間）與公告前後的 1 分 K。規格：reports/signals/prereg_delist_short_20261223.md。

python -m research.delist_data   # 需要能連 www.binance.com
"""

from __future__ import annotations

import html
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from denny_quant.data_cache import data_dir

API = "https://www.binance.com/bapi/composite/v1/public/cms/article"
VISION = "https://data.binance.vision/data/futures/um/daily/klines"
DELIST_CATALOG = 161
COLS = ["time", "open", "high", "low", "close", "volume"]


def _get(url: str, **params) -> dict:
    for k in range(5):
        r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "Mozilla/5.0", "lang": "en"})
        if r.status_code == 200:
            return r.json()["data"]
        time.sleep(2 * (k + 1))
    r.raise_for_status()
    raise RuntimeError(f"{url}: HTTP {r.status_code}")


def body_text(raw: str) -> str:
    """公告內文：可能是 HTML，也可能是巢狀 JSON（取出所有 text 節點）。"""
    try:
        node, out = json.loads(raw), []
    except ValueError:
        return html.unescape(re.sub(r"<[^>]+>", " ", raw))

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("text"), str):
                out.append(x["text"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(node)
    return html.unescape(" ".join(out))


def fetch_list() -> pd.DataFrame:
    rows, page = [], 1
    while True:
        cat = _get(f"{API}/list/query", type=1, catalogId=DELIST_CATALOG, pageNo=page, pageSize=50)["catalogs"]
        arts = cat[0]["articles"] if cat else []
        rows += [{"code": a["code"], "title": a["title"], "release": a["releaseDate"]} for a in arts]
        if not arts or len(rows) >= cat[0]["total"]:
            break
        page += 1
        time.sleep(0.5)
    return pd.DataFrame(rows).drop_duplicates("code")


def fetch_body(code: str) -> str:
    time.sleep(0.3)
    d = _get(f"{API}/detail/query", articleCode=code)
    return body_text(d.get("body") or "")


def day_1m(sym: str, day: str) -> pd.DataFrame | None:
    """某天的 1 分 K；當天沒有交易（404）回傳 None。"""
    for k in range(4):
        r = requests.get(f"{VISION}/{sym}/1m/{sym}-1m-{day}.zip", timeout=60)
        if r.status_code == 404:
            return None
        if r.status_code == 200:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), names=COLS, dtype=str)
            return d[d["time"].str.isdigit()].astype(float).astype({"time": "int64"})
        time.sleep(2 * (k + 1))
    r.raise_for_status()
    raise RuntimeError(f"{sym} {day}: HTTP {r.status_code}")


def klines_1m(sym: str, start: pd.Timestamp, days: int) -> pd.DataFrame:
    ds = pd.date_range(start.floor("D"), periods=days, freq="D").strftime("%Y-%m-%d")
    got = [x for x in (day_1m(sym, d) for d in ds) if x is not None]
    return pd.concat(got, ignore_index=True).sort_values("time", ignore_index=True) if got else pd.DataFrame(columns=COLS)


def main() -> None:
    out = data_dir("binance_announcements")
    out.mkdir(parents=True, exist_ok=True)
    a = fetch_list()
    want = a["title"].str.contains("delist", case=False)
    with ThreadPoolExecutor(3) as ex:
        a.loc[want, "body"] = list(ex.map(fetch_body, a.loc[want, "code"]))
    a.to_csv(out / "delisting.csv.gz", index=False)
    print(len(a), int(want.sum()), pd.to_datetime(a["release"], unit="ms").agg(["min", "max"]).tolist())


if __name__ == "__main__":
    main()
