"""R2～R5 回測（規格 docs/prereg/prereg_rule_changes_20261229.md）。1 分 K 日檔快取在 /tmp/rc1m。"""
import io, json, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from research.rule_changes_events import *

C1 = '/tmp/rc1m'; os.makedirs(C1, exist_ok=True)
VIS = 'https://data.binance.vision/data/futures/um/daily/klines'
FEE = 0.0010

def day_file(sym, day):
    return f'{C1}/{sym}_{day}.csv.gz'

def fetch_day(job):
    sym, day = job; p = day_file(sym, day)
    if os.path.exists(p): return
    for _ in range(3):
        try:
            r = requests.get(f'{VIS}/{sym}/1m/{sym}-1m-{day}.zip', timeout=60)
            if r.status_code == 404:
                pd.DataFrame(columns=['ot', 'o', 'h', 'l', 'c', 'v']).to_csv(p, index=False); return
            if r.status_code == 200:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                d = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), names=['ot', 'o', 'h', 'l', 'c', 'v'], dtype=str)
                d = d[d.ot.str.isdigit()].astype(float); d.to_csv(p, index=False); return
        except Exception: pass

_k = {}
def kl(sym, t0, t1):
    ds = pd.date_range(pd.to_datetime(t0, unit='ms').floor('D'), pd.to_datetime(t1, unit='ms').floor('D'), freq='D').strftime('%Y-%m-%d')
    out = []
    for d in ds:
        key = (sym, d)
        if key not in _k:
            p = day_file(sym, d); _k[key] = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=['ot', 'o', 'h', 'l', 'c', 'v'])
        out.append(_k[key])
    k = pd.concat(out); return k.drop_duplicates('ot').sort_values('ot').reset_index(drop=True)

def days_needed(tr):
    s = set()
    for r in tr:
        for d in pd.date_range(pd.to_datetime(r['entry'], unit='ms').floor('D'), pd.to_datetime(r['exit'], unit='ms').floor('D'), freq='D'):
            s.add((r['sym'], d.strftime('%Y-%m-%d')))
    return s

def simulate(r, slipmult=1.0):
    k = kl(r['sym'], r['entry'], r['exit'] + 60e3)
    if k.empty: return None
    ie = k.ot.searchsorted(r['entry']); ix = k.ot.searchsorted(r['exit'])
    if ie >= len(k) or ix >= len(k) or k.ot.iloc[ie] - r['entry'] > 30 * 60e3 or k.ot.iloc[ix] - r['exit'] > 30 * 60e3: return None
    sgn = 1 if r['side'] == 'long' else -1; ent = k.o.iloc[ie]; stop = ent * (1 - sgn * r['stop'])
    sl_in = r.get('slip_in', 0.0025) * slipmult; sl = 0.0025 * slipmult; slstop = 0.01
    exit_t = None
    for j in range(ie, ix):
        hit = k.l.iloc[j] <= stop if sgn == 1 else k.h.iloc[j] >= stop
        if hit:
            px = stop if k.o.iloc[j] * sgn > stop * sgn else k.o.iloc[j]; exit_t = k.ot.iloc[j]; cost = FEE + sl_in + slstop; break
    if exit_t is None:
        px = k.o.iloc[ix]; exit_t = k.ot.iloc[ix]; cost = FEE + sl_in + sl
    gross = sgn * (px / ent - 1)
    f = fund(r['sym']); fr = 0.0
    if f is not None:
        fr = f[(f.t > k.ot.iloc[ie]) & (f.t <= exit_t)].rate.sum()
    fund_pnl = -sgn * fr
    return dict(R=(gross - cost + fund_pnl) / r['stop'], price_R=(gross - cost) / r['stop'], fund_R=fund_pnl / r['stop'], stopped=exit_t < r['exit'])

def stats(df, col='R'):
    if len(df) == 0: return dict(n=0)
    g = df.groupby('cluster')[col].agg(['sum', 'count']); n = len(df); m = df[col].mean()
    se = np.sqrt(((g['sum'] - m * g['count']) ** 2).sum()) / n
    d = df.sort_values('entry'); h = len(d) // 2
    return dict(n=n, clusters=len(g), meanR=round(m, 4), t=round(m / se, 2) if se > 0 else None,
                half1=round(d[col].iloc[:h].mean(), 4), half2=round(d[col].iloc[h:].mean(), 4), win=round((df[col] > 0).mean(), 3))

def build():
    T = []; info = {}
    # R2
    ev = r2_events(); info['R2_raw'] = len(ev)
    ev = ev[ev.old_h.isin([2, 4, 8]) & ev.new_h.isin([1, 2, 4])]; info['R2_interval_clean'] = len(ev)
    n0 = len(ev); ev = ev[[eligible(r.sym, r.sig) and not recently_delisted(r.sym, r.sig) for r in ev.itertuples()]]
    info['R2_eligible'] = len(ev)
    for r in ev.itertuples():
        for cfg, h in (('R2a', 24), ('R2b', 72)):
            T.append(dict(cfg=cfg, sym=r.sym, side=r.side, stop=0.15, entry=int(r.sig), exit=int(r.sig + h * H), cluster=int(r.sig // D), year=pd.to_datetime(r.sig, unit='ms').year, note=f'{int(r.old_h)}->{int(r.new_h)}h'))
    # R3
    e3, st = r3_events(); info['R3_parse'] = st
    info['R3_blocks_tight'] = int(e3.tight.sum()); info['R3_blocks_loose'] = int(e3.loose.sum())
    t3 = e3[e3.tight].copy(); info['R3_tight_mixed_signal'] = int((t3.lev_a > t3.lev_b).sum())
    skip = dict(short_notice=0, ineligible=0, no_dir=0, nofund=0)
    for r in t3.itertuples():
        if r.eff - r.ann < 2 * H: skip['short_notice'] += 1; continue
        ent = r.ann + 5 * 60e3
        if not eligible(r.sym, ent) or recently_delisted(r.sym, ent): skip['ineligible'] += 1; continue
        ar = avg_rate(r.sym, r.ann - 3 * D, r.ann)
        if ar is None: skip['nofund'] += 1; continue
        if ar > 0.0001: side = 'short'
        elif ar < 0: side = 'long'
        else: skip['no_dir'] += 1; continue
        for cfg, ex in (('R3a', r.eff), ('R3b', r.eff + 24 * H)):
            T.append(dict(cfg=cfg, sym=r.sym, side=side, stop=0.10, entry=int(ent), exit=int(ex), cluster=r.code, year=pd.to_datetime(ent, unit='ms').year, slip_in=0.005,
                          note='mixed' if r.lev_a > r.lev_b else 'pure'))
    info['R3_skips'] = skip
    # R4
    e4 = r4_events(); info['R4_raw_coin_rows'] = len(e4); info['R4_cuts'] = int(e4.cut.sum())
    c = e4[e4.cut]; skip = dict(no_perp=0, stable=0, ineligible=0)
    for r in c.itertuples():
        base = r.sym[:-4]
        if base in STABLE: skip['stable'] += 1; continue
        if fund(r.sym) is None: skip['no_perp'] += 1; continue
        ent = r.ann + 5 * 60e3
        if not eligible(r.sym, ent) or recently_delisted(r.sym, ent): skip['ineligible'] += 1; continue
        late = r.eff is not None and r.ann > r.eff
        for cfg, d in (('R4a', 3), ('R4b', 7)):
            T.append(dict(cfg=cfg, sym=r.sym, side='short', stop=0.20, entry=int(ent), exit=int(ent + d * D), cluster=r.code, year=pd.to_datetime(ent, unit='ms').year, slip_in=0.005, note='late' if late else 'normal', drop=r.before - r.after))
    info['R4_skips'] = skip
    # R5
    e5 = r5_events(); skip = dict(young=0, ineligible=0, no_perp=0)
    for r in e5.itertuples():
        ent = r.ann + 5 * 60e3; d = hourly(r.sym)
        if d is None: skip['no_perp'] += 1; continue
        if ent - d.time.iloc[0] < 7 * D: skip['young'] += 1; continue
        if not eligible(r.sym, ent, need_age=False): skip['ineligible'] += 1; continue
        T.append(dict(cfg='R5', sym=r.sym, side='short', stop=0.30, entry=int(ent), exit=int(ent + 7 * D), cluster=r.sym, year=pd.to_datetime(ent, unit='ms').year, slip_in=0.005, note=''))
    info['R5_events'] = len(e5); info['R5_skips'] = skip
    return T, info

if __name__ == '__main__':
    T, info = build(); print(json.dumps(info, indent=1, default=str)); print(pd.DataFrame(T).groupby('cfg').size().to_dict(), flush=True)
    days = days_needed(T); print('days to fetch', len(days), flush=True)
    todo = [x for x in days if not os.path.exists(day_file(*x))]
    with ThreadPoolExecutor(32) as ex: list(ex.map(fetch_day, todo))
    res = []
    for r in T:
        a = simulate(r); b = simulate(r, 2.0)
        if a is None or b is None: continue
        res.append({**r, **a, 'R2x': b['R']})
    df = pd.DataFrame(res); df.to_csv('/tmp/rc_trades.csv', index=False)
    out = dict(info=info, missing=len(T) - len(df), stats={}, slip2={}, by_year={}, price_only={})
    for cfg, g in df.groupby('cfg'):
        out['stats'][cfg] = stats(g)
        out['slip2'][cfg] = round(g.R2x.mean(), 4)
        out['price_only'][cfg] = dict(price_R=round(g.price_R.mean(), 4), fund_R=round(g.fund_R.mean(), 4), stopped=round(g.stopped.mean(), 3))
        out['by_year'][cfg] = {str(y): dict(n=len(x), meanR=round(x.R.mean(), 3)) for y, x in g.groupby('year')}
        if g.note.nunique() > 1: out['stats'][cfg + '_by_note'] = {n: stats(x) for n, x in g.groupby('note') if len(x) >= 5}
    json.dump(out, open('/tmp/rc_results.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != 'info'}, ensure_ascii=False, indent=1, default=str))
