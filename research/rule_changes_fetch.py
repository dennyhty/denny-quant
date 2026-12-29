"""R1 資料：只留事件結算時間附近的 1 分 K 與溢價指數（規格 docs/prereg/prereg_rule_changes_20261229.md）。"""
import glob, io, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
FUND = '/mnt/project-files/data_cache/binance_funding/'
OUT = '/tmp/r1'; os.makedirs(OUT, exist_ok=True)
BASE = 'https://data.binance.vision/data/futures/um/monthly/'

def events():
    rows = []
    for f in glob.glob(FUND + '*.csv.gz'):
        d = pd.read_csv(f); d['sym'] = os.path.basename(f)[:-7]; d['prev'] = d.rate.shift(1)
        d['dt'] = d.time.diff().shift(0)
        rows.append(d[d.rate <= -0.005])
    e = pd.concat(rows); e['t'] = pd.to_datetime(e.time, unit='ms').dt.round('min'); e['m'] = e.t.dt.strftime('%Y-%m')
    return e

EV = {}
def mask(sym, m, ot):
    import numpy as np
    ts = EV[(sym, m)]; ok = np.zeros(len(ot), bool); o = ot.values
    for t in ts: ok |= (o >= t - 8.2*3600e3) & (o <= t + 3600e3 * 1.2)
    return ok

def get(job):
    kind, sym, m = job
    p = f'{OUT}/{kind}_{sym}_{m}.csv.gz'
    if os.path.exists(p): return
    sub = 'klines' if kind == 'k' else 'premiumIndexKlines'
    url = f'{BASE}{sub}/{sym}/1m/{sym}-1m-{m}.zip'
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404: break
            z = zipfile.ZipFile(io.BytesIO(r.content)); df = pd.read_csv(z.open(z.namelist()[0]), header=None if not r.content else 'infer')
            df = df.iloc[:, :6]; df.columns = ['ot', 'o', 'h', 'l', 'c', 'v']
            df = df[pd.to_numeric(df.ot, errors='coerce').notna()].astype(float)
            df = df[mask(sym, m, df.ot)]; df.to_csv(p, index=False); return
        except Exception: pass
    pd.DataFrame(columns=['ot','o','h','l','c','v']).to_csv(p, index=False)

if __name__ == '__main__':
    e = events(); jobs = []
    for (s_, m_), g in e.groupby(['sym', 'm']): EV[(s_, m_)] = list(g.time)
    for (s, m) in e.groupby(['sym', 'm']).size().index:
        jobs += [('k', s, m), ('p', s, m)]
    prev = sorted({(s, (pd.Period(m) - 1).strftime('%Y-%m')) for s, m in e.groupby(['sym', 'm']).size().index})
    print(len(jobs), flush=True)
    with ThreadPoolExecutor(32) as ex: list(ex.map(get, jobs))
