"""K1：遺傳規劃自己演化選幣公式，每年初只用已知結果的週重新演化（規格見 prereg_wild_ideas_20270101.md）。

公式 = 巢狀 tuple；葉子是日線原料（日 x 幣）。時間運算只往回看；add/sub/mul 先轉橫向名次，不受單位影響。
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import bottleneck as bn
import numpy as np

import research.candidates_xsec as cx
import research.papers_xsec as px

SEED, POP, GENS, KEEP, DEPTH = 20270101, 200, 10, 10, 4
NS = (5, 10, 20, 40, 60)
UNARY, BINARY = ("mean", "std", "delta", "tsrank"), ("add", "sub", "mul", "corr")
YEARS, SEEDS = range(2022, 2027), 3


def fields(m: px.Mat) -> dict[str, np.ndarray]:
    c, q = m.p.close, m.flow["quote_volume"]
    lag = lambda x: np.vstack([np.full(x.shape[1], np.nan), x[:-1]])
    b = m.p.syms.index(px.HEDGE)
    ret = c / lag(c) - 1
    rg = m.high - m.low
    with np.errstate(all="ignore"):
        f = {"ret": ret, "hl": rg / c, "dqv": np.log(q / lag(q)), "dn": np.log(m.flow["trades"] / lag(m.flow["trades"])),
             "taker": m.flow["taker_buy_quote"] / q, "fund": np.where(np.isfinite(c), m.p.fund, np.nan),
             "clv": (c - m.low) / rg, "xret": ret - m.p.beta * ret[:, [b]]}
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in f.items()}


def xrank(x, ok=None):
    """橫向名次，[-0.5, 0.5]。"""
    x = np.where(ok, x, np.nan) if ok is not None else x
    n = np.isfinite(x).sum(axis=1, keepdims=True)
    return np.where(n > 1, (bn.nanrankdata(x, axis=1) - 0.5) / np.maximum(n, 1) - 0.5, np.nan)


def evaluate(e, f: dict, cache: dict) -> np.ndarray:
    if isinstance(e, str):
        return f[e]
    if e in cache:
        return cache[e]
    op = e[0]
    if op in UNARY:
        _, n, a = e
        x, mn = evaluate(a, f, cache), max(2, int(0.8 * n))
        if op == "delta":
            y = np.full_like(x, np.nan)
            y[n:] = x[n:] - x[:-n]
        else:
            y = {"mean": bn.move_mean, "std": bn.move_std, "tsrank": bn.move_rank}[op](x, n, mn, axis=0)
    elif op == "corr":
        _, n, a, b = e
        x, z = evaluate(a, f, cache), evaluate(b, f, cache)
        ok = np.isfinite(x) & np.isfinite(z)
        x, z = np.where(ok, x, np.nan), np.where(ok, z, np.nan)
        mv, mn = (lambda v: bn.move_mean(v, n, int(0.8 * n), axis=0)), None
        mx, mz = mv(x), mv(z)
        d = np.sqrt(np.maximum(mv(x * x) - mx ** 2, 0) * np.maximum(mv(z * z) - mz ** 2, 0))
        y = np.where(d > 1e-12, (mv(x * z) - mx * mz) / np.where(d > 1e-12, d, 1), np.nan)
    else:
        a, b = (xrank(evaluate(v, f, cache)) for v in e[1:])
        y = a + b if op == "add" else a - b if op == "sub" else a * b
    y = np.where(np.isfinite(y), y, np.nan)
    if len(cache) < 400:
        cache[e] = y
    return y


def grow(rng, names, depth):
    if depth == 0 or rng.random() < 0.2:
        return names[rng.integers(len(names))]
    op = (*UNARY, *BINARY)[rng.integers(8)]
    kids = tuple(grow(rng, names, depth - 1) for _ in range(1 if op in UNARY else 2))
    return (op, int(rng.choice(NS)), *kids) if op in UNARY or op == "corr" else (op, *kids)


def depth(e) -> int:
    return 0 if isinstance(e, str) else 1 + max(depth(x) for x in e[1:] if not isinstance(x, int))


def nodes(e, path=()):
    yield path, e
    if not isinstance(e, str):
        for i, x in enumerate(e[1:], 1):
            if not isinstance(x, int):
                yield from nodes(x, (*path, i))


def put(e, path, new):
    return new if not path else (*e[:path[0]], put(e[path[0]], path[1:], new), *e[path[0] + 1:])


def child(rng, names, a, b):
    """一半交配、一半突變；太深就放棄，回傳新長的。"""
    na = list(nodes(a))
    path = na[rng.integers(len(na))][0]
    if rng.random() < 0.5:
        nb = list(nodes(b))
        new = nb[rng.integers(len(nb))][1]
    else:
        new = grow(rng, names, 2)
    e = put(a, path, new)
    return e if depth(e) <= DEPTH else grow(rng, names, 3)


def weekly_ic(s, y, ok):
    """每週名次相關。s、y、ok：週 x 幣。"""
    use = ok & np.isfinite(s) & np.isfinite(y)
    a, b = xrank(s, use), xrank(y, use)
    a, b = a - np.nanmean(a, axis=1, keepdims=True), b - np.nanmean(b, axis=1, keepdims=True)
    den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
    return np.where((use.sum(axis=1) >= cx.MIN_ELIG) & (den > 1e-9), np.nansum(a * b, axis=1) / np.where(den > 1e-9, den, 1), np.nan)


def fitness(ic) -> tuple[float, int]:
    """前後兩半（有 IC 的週對半分）中較差那半的 t，和要不要反號。任一半不到 20 週 = 不能用。"""
    ic = ic[np.isfinite(ic)]
    h, ts = len(ic) // 2, []
    for v in (ic[:h], ic[h:]):
        if len(v) < 20 or not v.std() > 0:
            return -9.0, 1
        ts.append(v.mean() / v.std() * np.sqrt(len(v)))
    sign = 1 if sum(ts) >= 0 else -1
    return float(min(t * sign for t in ts)), sign


def evolve(m, f, y, train: np.ndarray, rng, pop=POP, gens=GENS) -> list[tuple]:
    """train：可以用的週索引。回傳 [(公式, 正負號, 適應度)]。"""
    names, cache, done = sorted(f), {}, {}
    rows, yt, ok = m.reb[train], y[train], m.elig[train]

    def score(e):
        if e not in done:
            s = evaluate(e, f, cache)[rows]
            done[e] = (*fitness(weekly_ic(s, yt, ok)), xrank(s, ok))
        return done[e][0]
    people = list(dict.fromkeys(grow(rng, names, 3) for _ in range(pop)))
    for _ in range(gens):
        people = sorted(people, key=score, reverse=True)[:pop // 2]
        for e in list(done):                                    # 省記憶體：只留活著的名次
            if e not in people:
                done[e] = (done[e][0], done[e][1], None)
        pick = lambda: people[min(rng.integers(len(people), size=3))]
        people = list(dict.fromkeys(people + [child(rng, names, pick(), pick()) for _ in range(pop // 2)]))
    out = []
    for e in sorted(people, key=score, reverse=True):
        fit, sign, r = done[e]
        if fit <= 0 or len(out) == KEEP:
            break
        r = np.nan_to_num(xrank(evaluate(e, f, cache)[rows], ok) if r is None else r) * sign
        if all(abs(np.corrcoef(r.ravel(), o[3].ravel())[0, 1]) < 0.7 for o in out):
            out.append((e, sign, fit, r))
    return [o[:3] for o in out]


def train_weeks(m, year: int) -> np.ndarray:
    """持有期在 year 年初以前就結束的週。"""
    t0 = np.datetime64(f"{year}-01-01")
    end = m.p.days.tz_localize(None).values
    return np.array([k for k, a in enumerate(m.reb) if a + 7 < len(end) and end[a + 7] < t0])


_G: dict = {}


def _job(job):
    seed, year = job
    m, f, y = _G["m"], _G["f"], _G["y"]
    best = evolve(m, f, y, train_weeks(m, year), np.random.default_rng([SEED, seed, year]))
    weeks = np.flatnonzero((m.p.days[m.reb] + np.timedelta64(1, "D")).year == year)
    out = np.full((len(weeks), m.elig.shape[1]), np.nan)
    if best:
        cache: dict = {}
        out = np.nanmean([s * xrank(evaluate(e, f, cache)[m.reb[weeks]], m.elig[weeks]) for e, s, _ in best], axis=0)
    return seed, year, weeks, out, best


def evolve_scores(m, log=True) -> dict[str, np.ndarray]:
    from research.multifactor import adjusted_next
    _G.update(m=m, f=fields(m), y=adjusted_next(m))
    out = {f"k1_{s}": np.full(m.elig.shape, np.nan) for s in range(SEEDS)}
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=get_context("fork")) as ex:
        for seed, year, weeks, x, best in ex.map(_job, [(s, y) for s in range(SEEDS) for y in YEARS]):
            out[f"k1_{seed}"][weeks] = x
            if log:
                print(f"K1 種子 {seed} {year}：{len(best)} 條，訓練期 t {[round(b[2], 1) for b in best]}", *map(str, best[:2]), flush=True)
    return out
