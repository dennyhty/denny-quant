"""R1 極端負資金費率結算前後（規格 docs/prereg/prereg_rule_changes_20261229.md，規則不得改）。
對照 (1)(2) 需要事件窗口以外的 1 分 K，本次未跑（見報告）。"""
import glob, os, sys
import numpy as np, pandas as pd
FUND = '/mnt/project-files/data_cache/binance_funding/'
SYM = '/mnt/project-files/data_cache/binance_sym/'
R1 = '/tmp/r1'
FEE, SL = 0.0010, 0.03

from functools import lru_cache

@lru_cache(maxsize=64)
def _sym(s):
    f = f'{SYM}{s}_1h.csv.gz'
    if not os.path.exists(f): return None
    d = pd.read_csv(f)
    d['to'] = d.close * d.volume
    d['cum'] = d.to.cumsum()
    return d

@lru_cache(maxsize=256)
def _load(kind, s, m):
    p = f'{R1}/{kind}_{s}_{m}.csv.gz'
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=['ot','o','h','l','c','v'])

def load(kind, s, m):
    return _load(kind, s, m).copy()

def _old_load(kind, s, m):
    p = f'{R1}/{kind}_{s}_{m}.csv.gz'
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=['ot','o','h','l','c','v'])

def eligible(s, t):
    d = _sym(s)
    if d is None: return None
    if d.empty or t - d.time.iloc[0] < 30*86400e3: return False
    w = d[(d.time < t) & (d.time >= t - 30*86400e3)]
    return len(w) > 0 and w.to.sum() / 30 >= 1e7

def trade(k, side, i_in, i_out, slip_in, slip_out_stop=0.01, slip=0.0025):
    """k: 1m dataframe indexed by ot. 回傳淨 R。"""
    ent = k.o.iloc[i_in]; sgn = 1 if side == 'long' else -1
    stop = ent * (1 - sgn * SL); ex = None
    for j in range(i_in, i_out):
        hit = (k.l.iloc[j] <= stop) if side == 'long' else (k.h.iloc[j] >= stop)
        if hit:
            px = stop if (k.o.iloc[j] * sgn > stop * sgn) else k.o.iloc[j]
            gross = sgn * (px / ent - 1); cost = FEE + slip_in + slip_out_stop; return (gross - cost) / SL
    px = k.o.iloc[i_out]; gross = sgn * (px / ent - 1)
    return (gross - FEE - slip_in - slip) / SL

def run(slipmult=1.0):
    out = []; skipped = {'noelig': 0, 'nodata': 0}
    for f in sorted(glob.glob(FUND + '*.csv.gz')):
        s = os.path.basename(f)[:-7]; d = pd.read_csv(f); d['t'] = (d.time / 6e4).round() * 6e4
        d['prev_t'] = d.t.shift(1); d['prev_rate'] = d.rate.shift(1)
        ev = d[d.rate <= -0.005]
        if ev.empty: continue
        cnt = {}
        for _, r in ev.iterrows():
            day = int(r.t // 86400e3)
            if cnt.get(day, 0) >= 3: continue
            cnt[day] = cnt.get(day, 0) + 1
            e = eligible(s, r.t)
            if not e: skipped['noelig'] += 1; continue
            mo = pd.to_datetime(r.t, unit='ms').strftime('%Y-%m'); T = r.t; ms = 6e4
            k = load('k', s, mo); pm = load('p', s, mo)
            if len(k) == 0: skipped['nodata'] += 1; continue
            k = k.drop_duplicates('ot').set_index('ot', drop=False)
            ivh = (r.t - r.prev_t) / 3600e3 if pd.notna(r.prev_t) else np.nan
            def at(ts):
                return k.index.get_indexer([ts])[0]
            # R1b：結算後做空
            i_in, i_out = at(T + ms), at(T + 55 * ms)
            if i_in >= 0 and i_out >= 0:
                k2 = k.reset_index(drop=True)
                out.append(dict(cfg='R1b', sym=s, t=T, day=int(T // 86400e3), ivh=ivh, vol=k2.v.iloc[i_in] * k2.o.iloc[i_in],
                                R=trade(k2, 'short', i_in, i_out, 0.0025 * slipmult, slip=0.0025 * slipmult, slip_out_stop=0.01)))
    return pd.DataFrame(out), skipped

def r1a(slipmult=1.0):
    out = []; sk = 0
    for f in sorted(glob.glob(FUND + '*.csv.gz')):
        s = os.path.basename(f)[:-7]; d = pd.read_csv(f); d['t'] = (d.time / 6e4).round() * 6e4
        d['prev_t'] = d.t.shift(1); d['prev_rate'] = d.rate.shift(1)
        ev = d[d.prev_rate <= -0.005]; cnt = {}
        for _, r in ev.iterrows():
            T = r.t
            day = int(T // 86400e3)
            if cnt.get(day, 0) >= 3: continue
            e = eligible(s, T)
            if not e: continue
            mo = pd.to_datetime(T, unit='ms').strftime('%Y-%m')
            pm = load('p', s, mo); k = load('k', s, mo)
            if len(pm) == 0 or len(k) == 0:
                sk += 1; continue
            pm = pm.drop_duplicates('ot')
            seg = pm[(pm.ot >= r.prev_t) & (pm.ot <= T - 31 * 6e4)]
            if len(seg) < 0.9 * ((T - 31 * 6e4 - r.prev_t) / 6e4): sk += 1; continue
            if seg.c.mean() > -0.005: continue
            cnt[day] = cnt.get(day, 0) + 1
            k = k.drop_duplicates('ot').set_index('ot', drop=False)
            i_in = k.index.get_indexer([T - 30 * 6e4])[0]; i_out = k.index.get_indexer([T - 6e4])[0]
            if i_in < 0 or i_out < 0: sk += 1; continue
            k2 = k.reset_index(drop=True)
            out.append(dict(cfg='R1a', sym=s, t=T, day=int(T // 86400e3), ivh=(T - r.prev_t) / 3600e3,
                            vol=k2.v.iloc[i_in] * k2.o.iloc[i_in],
                            R=trade(k2, 'long', i_in, i_out, 0.0025 * slipmult, slip=0.0025 * slipmult)))
    return pd.DataFrame(out), sk

def stats(df):
    if len(df) == 0: return dict(n=0)
    g = df.groupby('day').R.agg(['sum', 'count']); n = len(df); m = df.R.mean()
    se = np.sqrt(((g['sum'] - m * g['count']) ** 2).sum()) / n
    d = df.sort_values('t'); h = len(d) // 2
    return dict(n=n, clusters=len(g), meanR=round(m, 4), t=round(m / se, 2) if se > 0 else None,
                half1=round(d.R.iloc[:h].mean(), 4), half2=round(d.R.iloc[h:].mean(), 4), win=round((df.R > 0).mean(), 3))

if __name__ == '__main__':
    import json
    res = {}
    for mult in (1.0, 2.0):
        b, skb = run(mult); a, ska = r1a(mult)
        for name, df in (('R1a', a), ('R1b', b)):
            res[f'{name}_slip{mult}'] = stats(df)
            if mult == 1.0 and len(df):
                df.to_csv(f'/tmp/{name}_trades.csv', index=False)
                res[f'{name}_by_interval'] = {str(k): stats(g) for k, g in df.groupby('ivh') if len(g) >= 10}
                res[f'{name}_by_year'] = {str(k): stats(g) for k, g in df.groupby(pd.to_datetime(df.t, unit='ms').dt.year)}
                res[f'{name}_median_entry_turnover'] = float(df.vol.median())
        res[f'skipped_slip{mult}'] = dict(b=skb, a_missing=ska)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    json.dump(res, open('/tmp/r1_results.json', 'w'), ensure_ascii=False, indent=1)
