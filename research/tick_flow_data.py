"""逐筆成交 → 5 分訂單流資料（2026-12-31，只做研究）。

python -m research.tick_flow_data ticks [程序數]   # aggTrades 串流彙整，存 TICK_LOCAL/ticks/{幣}_{月}.npz
python -m research.tick_flow_data oi               # 5 分未平倉量，存 TICK_LOCAL/oi/{幣}.npz
python -m research.tick_flow_data fix              # ticks 跑完後補亂序的月檔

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
    """吃一段完整的行。st = [目前根, 目前單毫秒, 目前單方向, 目前單金額, 低格, 高格, 基準格, 筆數, 單的根, 上一列編號]。回傳足跡列數。"""
    W = len(sell)
    i = 0
    while i < n:
        if buf[i] < 48 or buf[i] > 57:  # 標題列
            while i < n and buf[i] != 10:
                i += 1
            i += 1
            continue
        px = qty = 0.0
        ts = aid = 0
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
                    if f == 0:
                        aid = aid * 10 + (buf[i] - 48)
                    i += 1
                i += 1
            f += 1
        if aid == st[9]:  # 同一筆重複列（2022 年有些日檔每列寫兩次）
            continue
        st[9] = aid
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
    st = np.array([-1.0, -1, -1, 0, 0, -1, 0, 0, 0, -1])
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


def resort(sym: str, month: str) -> str:
    """少數月檔的成交順序是亂的（兩段交錯），整檔讀進來排好再彙整。"""
    r = requests.get(f"{BASE}/monthly/aggTrades/{sym}/{sym}-aggTrades-{month}.zip", timeout=600)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as f:
        d = pd.concat([c.set_axis(list("apqtm"), axis=1) for c in pd.read_csv(f.open(f.namelist()[0]), usecols=[0, 1, 2, 5, 6], header=0, chunksize=5_000_000)])
    d = d.iloc[np.lexsort((d["a"].to_numpy(), d["t"].to_numpy()))]
    t0 = int(pd.Timestamp(month + "-01", tz="UTC").timestamp() * 1000)
    rows = (d.iloc[i:i + 1_000_000] for i in range(0, len(d), 1_000_000))
    text = ("".join(f"{a},{p!r},{q!r},0,0,{t},{'true' if k else 'false'}\n" for a, p, q, t, k in
                    zip(c["a"].tolist(), c["p"].tolist(), c["q"].tolist(), c["t"].tolist(), c["m"].tolist())).encode() for c in rows)
    z = parse(text, t0, pd.Period(month).days_in_month * 288)
    np.savez_compressed(LOCAL / "ticks" / f"{sym}_{month}.npz", **z)
    return f"{sym} {month} 重排 {len(d)} 列"


def check() -> list[tuple[str, str]]:
    """找出根的順序不遞增（原始檔亂序）或沒彙整成功的幣月。"""
    bad = []
    for s, mo in pool_months():
        p = LOCAL / "ticks" / f"{s}_{mo}.npz"
        if not p.exists() or (np.diff(np.load(p)["fp_bar"]) < 0).any():
            bad.append((s, mo))
    return bad


def day_gap(sym: str, month: str, z: dict) -> np.ndarray:
    """每天逐筆總額和 5 分 K 成交額的差（比例）；K 線沒有那天 = nan。"""
    from research.crypto_st import LOCAL as BARS
    b = np.load(BARS / f"{sym}.npz")
    n = len(z["hist"])
    i = (b["t"] - int(pd.Timestamp(month + "-01", tz="UTC").timestamp() * 1000)) // STEP
    k = (i >= 0) & (i < n)
    q, has = np.zeros(n), np.zeros(n)
    q[i[k]], has[i[k]] = b["q"][k], 1
    h = np.where(has > 0, z["hist"].sum(axis=(1, 2), dtype=float), 0)
    day = lambda x: x.reshape(-1, 288).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(day(q) > 0, day(np.abs(h - q)) / day(q), np.nan)


def repair(arg) -> str:
    """月檔有缺天、重複天、亂序：和 K 線差 0.5% 以上的那天改用日檔；日檔也差 2% 以上就整天當缺資料。"""
    sym, month = arg
    p = LOCAL / "ticks" / f"{sym}_{month}.npz"
    if not p.exists():
        return ""
    z = dict(np.load(p))
    bad = np.flatnonzero(day_gap(sym, month, z) > 0.005)
    if not len(bad):
        return ""
    t0 = int(pd.Timestamp(month + "-01", tz="UTC").timestamp() * 1000)
    for d in bad:
        a, e, new = d * 288, d * 288 + 288, None
        for k in range(4):
            try:
                with requests.get(f"{BASE}/daily/aggTrades/{sym}/{sym}-aggTrades-{month}-{d + 1:02d}.zip", stream=True, timeout=60) as r:
                    if r.status_code != 404:
                        r.raise_for_status()
                        new = parse(unzip_stream(r), t0 + a * STEP, 288)
                break
            except (OSError, requests.RequestException, zlib.error):
                time.sleep(2 ** k)
            except ValueError:
                break
        if new is None:
            continue
        keep = (z["fp_bar"] < a) | (z["fp_bar"] >= e)
        z["hist"][a:e] = new["hist"]
        bar = np.concatenate([z["fp_bar"][keep], new["fp_bar"] + a])
        o = np.argsort(bar, kind="stable")
        for c in ("fp_bin", "fp_sell", "fp_buy"):
            z[c] = np.concatenate([z[c][keep], new[c]])[o]
        z["fp_bar"] = bar[o].astype(np.int32)
    left = np.flatnonzero(day_gap(sym, month, z) > 0.02)
    for d in left:
        z["hist"][d * 288:d * 288 + 288] = np.nan
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, **z)
    tmp.rename(p)
    return f"{sym} {month} 換 {len(bad)} 天，仍差 2% 以上 {len(left)} 天 {[int(x) + 1 for x in left]}"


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
    if sys.argv[1] == "ticks":
        ticks(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif sys.argv[1] == "oi":
        oi()
    else:  # fix：補亂序的月檔
        for x in check():
            try:
                print(resort(*x), flush=True)
            except (requests.HTTPError, ValueError) as e:  # 官方沒有檔案、或內容無法解析：當缺資料
                print(*x, "當缺資料", repr(e)[:80], flush=True)
        with ProcessPoolExecutor(6) as ex:
            for r in ex.map(repair, pool_months(1), chunksize=4):
                if r:
                    print(r, flush=True)
