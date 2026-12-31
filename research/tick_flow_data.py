"""逐筆成交 → 5 分訂單流資料（2026-12-31，只做研究）。

python -m research.tick_flow_data ticks [程序數]   # aggTrades 串流彙整，存 TICK_LOCAL/ticks/{幣}_{月}.npz
python -m research.tick_flow_data oi               # 5 分未平倉量，存 TICK_LOCAL/oi/{幣}.npz

原始檔一個月約 100MB～1GB，只串流不落地。每個 5 分格留兩份東西：
- hist[根, 0 賣/1 買, 16]：主動單金額分佈。同一毫秒、同方向、連續的成交算同一張單（掃多個價位也算一張），
  第 k 格 = [2^(k+8), 2^(k+9)) 美元，頭尾格收兩端。
- 足跡 fp_bar, fp_bin, fp_sell, fp_buy：每個價格格（對數 5bp 一格，bin = floor(ln 價格 / 0.0005)）的主動賣／買金額。
"""

from __future__ import annotations

import io
import os
import sys
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numba import njit

from denny_quant.data_cache import data_dir

LOCAL = Path(os.environ.get("TICK_LOCAL", "/tmp/tick"))
BASE = "https://data.binance.vision/data/futures/um"
STEP, NB, BIN = 300_000, 16, 5e-4


@njit(cache=True)
def feed(buf, n, st, hist, sell, buy, t0, nbar, rb, rn, rs, ru, m):
    """吃一段完整的行。st = [目前根, 目前單毫秒, 目前單方向, 目前單金額, 低格, 高格, 基準格, 筆數, 單的根]。回傳足跡列數。"""
    W = len(sell)
    i = 0
    while i < n:
        if buf[i] < 48 or buf[i] > 57:  # 標題列
            while i < n and buf[i] != 10:
                i += 1
            i += 1
            continue
        px = qty = 0.0
        ts = 0
        f = 0
        side = 0
        while f < 7:
            if f == 1 or f == 2:
                v, scale, dot = 0.0, 1.0, False
                while buf[i] != 44:
                    ch = buf[i]
                    if ch == 46:
                        dot = True
                    elif ch == 69 or ch == 101:  # 科學記號 1.54E7（數量 >= 一千萬時會出現）
                        i += 1
                        neg, e = buf[i] == 45, 0
                        if buf[i] == 45 or buf[i] == 43:
                            i += 1
                        while 48 <= buf[i] <= 57:
                            e = e * 10 + (buf[i] - 48)
                            i += 1
                        if buf[i] != 44:
                            return -1
                        v *= 10.0 ** (-e if neg else e)
                        break
                    elif 48 <= ch <= 57:
                        v = v * 10 + (ch - 48)
                        if dot:
                            scale *= 10
                    else:
                        return -1
                    i += 1
                if f == 1:
                    px = v / scale
                else:
                    qty = v / scale
                i += 1
            elif f == 5:
                while buf[i] != 44:
                    ts = ts * 10 + (buf[i] - 48)
                    i += 1
                i += 1
            elif f == 6:
                side = 0 if (buf[i] == 116 or buf[i] == 84) else 1  # 買方掛單 = 主動賣
                while i < n and buf[i] != 10:
                    i += 1
                i += 1
            else:
                while buf[i] != 44:
                    i += 1
                i += 1
            f += 1
        if ts > 10 ** 14:
            ts //= 1000
        bar = (ts - t0) // 300_000
        if bar < 0 or bar >= nbar or not px > 0:
            return -2
        v = px * qty
        if ts != st[1] or side != st[2]:
            if st[3] > 0:
                k = min(max(int(np.floor(np.log2(st[3]))) - 8, 0), 15)
                hist[int(st[8]), int(st[2]), k] += st[3]
            st[1], st[2], st[3], st[8] = ts, side, 0.0, bar
        st[3] += v
        b = int(np.floor(np.log(px) / 5e-4))
        if bar != st[0]:
            for z in range(int(st[4]), int(st[5]) + 1):
                if sell[z] > 0 or buy[z] > 0:
                    if m >= len(rb):
                        return -3
                    rb[m], rn[m], rs[m], ru[m] = int(st[0]), z + int(st[6]), sell[z], buy[z]
                    m += 1
                    sell[z] = buy[z] = 0.0
            st[0], st[6], st[4], st[5] = bar, b - W // 2, W // 2, W // 2
        z = b - int(st[6])
        if z < 0 or z >= W:
            return -4
        if side:
            buy[z] += v
        else:
            sell[z] += v
        st[4], st[5] = min(st[4], z), max(st[5], z)
        st[7] += 1
    return m


def parse(chunks, t0: int, nbar: int) -> dict:
    hist = np.zeros((nbar, 2, NB))
    sell, buy = np.zeros(8000), np.zeros(8000)
    cap = 3_000_000
    rb, rn, rs, ru = np.zeros(cap, np.int32), np.zeros(cap, np.int32), np.zeros(cap, np.float32), np.zeros(cap, np.float32)
    st = np.array([-1.0, -1, -1, 0, 0, -1, 0, 0, 0])
    m, tail = 0, b""

    def run(data):
        r = feed(np.frombuffer(data, np.uint8), len(data), st, hist, sell, buy, t0, nbar, rb, rn, rs, ru, m)
        if r < 0:
            raise ValueError(f"解析失敗 {r}")
        return r

    for ch in chunks:
        ch = tail + ch
        cut = ch.rfind(b"\n") + 1
        tail = ch[cut:]
        if cut:
            m = run(ch[:cut])
    if tail:
        m = run(tail + b"\n")
    if st[3] > 0:  # 收尾：最後一張單、最後一根
        hist[int(st[8]), int(st[2]), min(max(int(np.floor(np.log2(st[3]))) - 8, 0), 15)] += st[3]
    for z in range(int(st[4]), int(st[5]) + 1):
        if sell[z] > 0 or buy[z] > 0:
            rb[m], rn[m], rs[m], ru[m] = int(st[0]), z + int(st[6]), sell[z], buy[z]
            m += 1
    return {"hist": hist.astype(np.float32), "fp_bar": rb[:m].copy(), "fp_bin": rn[:m].copy(), "fp_sell": rs[:m].copy(),
            "fp_buy": ru[:m].copy(), "n": int(st[7])}


def unzip_stream(resp):
    """單檔 zip 邊下載邊解壓；檢查 CRC，截斷會報錯。"""
    head, d, crc = b"", None, 0
    for ch in resp.iter_content(1 << 22):
        if d is None:
            head += ch
            if len(head) < 30:
                continue
            if head[:4] != b"PK\x03\x04" or int.from_bytes(head[8:10], "little") != 8:
                raise ValueError("不是預期的 zip")
            k = 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
            if len(head) < k:
                continue
            ch, d = head[k:], zlib.decompressobj(-15)
        while ch and not d.eof:
            out = d.decompress(ch, 1 << 24)
            ch = d.unconsumed_tail
            if out:
                crc = zlib.crc32(out, crc)
                yield out
    if d is None or not d.eof:
        raise OSError("下載不完整")


def one(arg) -> str:
    sym, month = arg
    dst = LOCAL / "ticks" / f"{sym}_{month}.npz"
    if dst.exists():
        return ""
    t0 = int(pd.Timestamp(month + "-01", tz="UTC").timestamp() * 1000)
    nbar = pd.Period(month).days_in_month * 288
    for k in range(5):
        try:
            with requests.get(f"{BASE}/monthly/aggTrades/{sym}/{sym}-aggTrades-{month}.zip", stream=True, timeout=60) as r:
                if r.status_code == 404:
                    return f"{sym} {month} 沒有檔案"
                r.raise_for_status()
                z = parse(unzip_stream(r), t0, nbar)
            tmp = dst.with_name(dst.stem + ".tmp.npz")
            np.savez_compressed(tmp, **z)
            tmp.rename(dst)
            return ""
        except (OSError, requests.RequestException, zlib.error) as e:
            err = e
            time.sleep(2 ** k)
        except ValueError as e:
            return f"{sym} {month} {e}"
    return f"{sym} {month} {err!r}"


def pool_months(back: int = 0) -> list[tuple[str, str]]:
    """幣池的（幣, 月），可多帶前幾個月暖身。"""
    pool = pd.read_csv(os.environ.get("TICK_POOL", data_dir("crypto_st") / "pool.csv"))
    out = {(s, str(pd.Period(m) - k)) for s, m in zip(pool["symbol"], pool["month"]) for k in range(back + 1)}
    return sorted(out, key=lambda x: (x[1], x[0]), reverse=True)


def ticks(workers: int) -> None:
    (LOCAL / "ticks").mkdir(parents=True, exist_ok=True)
    jobs = pool_months()
    jobs += [x for x in pool_months(1) if x not in set(jobs)]  # 前一個月暖身
    t = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, jobs), 1):
            if r or i % 50 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t:.0f}s {r}", flush=True)


def _day(arg):
    ses, sym, day = arg
    for k in range(5):
        try:
            r = ses.get(f"{BASE}/daily/metrics/{sym}/{sym}-metrics-{day}.zip", timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                d = pd.read_csv(z.open(z.namelist()[0]), usecols=["create_time", "sum_open_interest"])
            t = (pd.to_datetime(d["create_time"]) - pd.Timestamp(0)) // pd.Timedelta("1ms")
            return np.c_[t.to_numpy(np.int64), d["sum_open_interest"].to_numpy(float)]
        except (OSError, requests.RequestException, zipfile.BadZipFile):
            time.sleep(2 ** k)
    raise OSError(f"{sym} {day}")


def oi() -> None:
    (LOCAL / "oi").mkdir(parents=True, exist_ok=True)
    by: dict[str, list] = {}
    for s, m in pool_months(1):
        by.setdefault(s, []).append(m)
    ses = requests.Session()
    ses.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64))
    with ThreadPoolExecutor(48) as ex:
        for i, (s, ms) in enumerate(sorted(by.items()), 1):
            dst = LOCAL / "oi" / f"{s}.npz"
            if dst.exists():
                continue
            days = [f"{m}-{d + 1:02d}" for m in ms for d in range(pd.Period(m).days_in_month)]
            got = [x for x in ex.map(_day, [(ses, s, d) for d in days]) if x is not None]
            if got:
                a = np.concatenate(got)
                a = a[np.unique(a[:, 0], return_index=True)[1]]
                np.savez_compressed(dst, t=a[:, 0].astype(np.int64), oi=a[:, 1])
            if i % 20 == 0 or not got:
                print(f"oi {i}/{len(by)} {s} {len(got)}/{len(days)} 天", flush=True)


if __name__ == "__main__":
    ticks(int(sys.argv[2]) if len(sys.argv) > 2 else 4) if sys.argv[1] == "ticks" else oi()
