"""R2～R5 事件表（規格 docs/prereg/prereg_rule_changes_20261229.md）。規則照規格，不得改。"""
import glob, json, os, re
import numpy as np, pandas as pd
from research.rule_changes_bodies import announcements
FUND = '/mnt/project-files/data_cache/binance_funding/'
SYMD = '/mnt/project-files/data_cache/binance_sym/'
DELIST = '/mnt/project-files/data_cache/binance_announcements/delisting.csv.gz'
H = 3600e3; D = 86400e3
STABLE = {'USDC', 'FDUSD', 'TUSD', 'BUSD', 'USDP', 'DAI', 'USDT', 'USD1', 'USDE', 'XUSD', 'WBTC', 'WETH', 'WBETH', 'BNSOL', 'STETH', 'CBBTC', 'WEETH', 'RETH', 'BFUSD', 'RLUSD', 'PYUSD', 'AEUR', 'EURI'}
_f = {}
def fund(sym):
    if sym not in _f:
        p = f'{FUND}{sym}.csv.gz'
        _f[sym] = None if not os.path.exists(p) else pd.read_csv(p).assign(t=lambda d: (d.time / 6e4).round() * 6e4)
    return _f[sym]
_h = {}
def hourly(sym):
    if sym not in _h:
        p = f'{SYMD}{sym}_1h.csv.gz'
        if os.path.exists(p):
            d = pd.read_csv(p); d['to'] = d.close * d.volume; _h[sym] = d
        else: _h[sym] = None
    return _h[sym]
def eligible(sym, t, need_age=True):
    d = hourly(sym)
    if d is None or d.empty: return False
    if need_age and t - d.time.iloc[0] < 30 * D: return False
    w = d[(d.time < t) & (d.time >= t - 30 * D)]
    return len(w) > 0 and w.to.sum() / 30 >= 1e7
_dl = None
def recently_delisted(sym, t):
    global _dl
    if _dl is None: _dl = pd.read_csv(DELIST)
    base = sym[:-4]; w = _dl[(_dl.release < t) & (_dl.release >= t - 30 * D)]
    return any(re.search(rf'(?<![A-Z0-9]){re.escape(base)}(?![A-Z0-9])', x) for x in w.title)
def avg_rate(sym, t0, t1):
    f = fund(sym)
    if f is None: return None
    w = f[(f.t >= t0) & (f.t < t1)]
    return w.rate.mean() if len(w) else None

# ---------- R2 ----------
def r2_events():
    rows = []
    for p in sorted(glob.glob(FUND + '*.csv.gz')):
        s = os.path.basename(p)[:-7]; f = fund(s)
        if f is None or len(f) < 12: continue
        t = f.t.values; iv = np.diff(t)   # iv[j] = t[j+1]-t[j]
        for j in range(1, len(iv)):
            if iv[j] < iv[j - 1] * 0.9:
                old = iv[j - 1]; T = t[j + 1]
                prior = [k for k in range(j) if t[k + 1] >= t[j] - 7 * D]
                if t[j] - t[0] < 7 * D or not prior: continue
                if not all(abs(iv[k] - old) < 0.1 * old for k in prior): continue
                avg = f.rate.values[max(0, j - 1):j + 2].mean()   # 含此次的前 3 次結算
                if avg == 0: continue
                rows.append(dict(sym=s, T=T, sig=T + 5 * 6e4, old_h=old / H, new_h=iv[j] / H, side='long' if avg < 0 else 'short', rate=avg))
    return pd.DataFrame(rows)

# ---------- R3 / R4 ----------
DT = r'(\d{4}-\d{2}-\d{2})\s+(\d{1,2}:\d{2})'
def _ts(d, h): return pd.Timestamp(f'{d} {h}', tz='UTC').value // 10**6
PART = r'(?:\d+ - )?(\d+)x\s+[\d,.]+ < Position\s*≤\s*[\d,.]+\s+(\d+(?:\.\d+)?)%'
ITEM = re.compile(PART + r'|(N/?A)\b')
def parse_tier_block(body):
    items = [(int(m.group(1)), float(m.group(2))) if m.group(1) else None for m in ITEM.finditer(body)]
    lb, la, mb, ma = [], [], [], []
    for i in range(0, len(items) - 1, 2):
        x, y = items[i], items[i + 1]
        if x: lb.append(x[0]); mb.append(x[1])
        if y: la.append(y[0]); ma.append(y[1])
    if not lb or not la: return None
    return dict(lev_b=max(lb), lev_a=max(la), mmr_b=mb[0], mmr_a=ma[0])
HDR = re.compile(r'((?:[A-Z0-9]{2,}USDT(?:\s*,\s*|\s+and\s+|\s*,?\s*and\s+)?)+)\s*\(USDⓈ-M Perpetual Contracts?\)\s*Previous Leverage', re.S)
def r3_events():
    n = announcements(); b = json.load(open('/tmp/rc_bodies.json'))
    t = n[n.title.str.contains('Leverage (?:and|&) Margin Tiers', regex=True)].sort_values('release')
    rows = []; stat = dict(total=len(t), unparsed=0, no_block=0, eff_short=0, not_affected=0, relaxed=0, tight=0, neutral=0)
    for _, a in t.iterrows():
        x = b.get(a.code) or ''
        hs = list(HDR.finditer(x))
        if not hs: stat['no_block'] += 1; continue
        if re.search(r'not be affected|will not be affected|not affected', x, re.I) and not re.search(r'will be affected|will be\s+affected', x, re.I):
            stat['not_affected'] += 1; continue
        for k, h in enumerate(hs):
            body = x[h.end():hs[k + 1].start() if k + 1 < len(hs) else len(x)]
            pre = x[max(0, h.start() - 80):h.start()]
            m = list(re.finditer(DT, pre)) or list(re.finditer(DT, x[:h.start()]))[-1:]
            if not m: m = list(re.finditer(DT, x))[:1]
            if not m: stat['unparsed'] += 1; continue
            eff = _ts(m[-1].group(1), m[-1].group(2))
            # 區塊後面的下一個日期不屬於本區塊；body 截斷到下一個 DT 前
            cut = re.search(DT + r'\s*\(UTC\)\s*:', body)
            if cut: body = body[:cut.start()]
            p = parse_tier_block(body)
            if p is None: stat['unparsed'] += 1; continue
            tight = p['lev_a'] < p['lev_b'] or p['mmr_a'] > p['mmr_b']
            loose = p['lev_a'] > p['lev_b'] or p['mmr_a'] < p['mmr_b']
            for s in re.findall(r'[A-Z0-9]{2,}USDT', h.group(1)):
                rows.append(dict(code=a.code, title=a.title, ann=int(a.release), eff=eff, sym=s, tight=bool(tight and not loose) or bool(tight), loose=bool(loose and not tight), **p))
    ev = pd.DataFrame(rows)
    stat['coin_blocks'] = len(ev)
    return ev, stat

CR = re.compile(r'(?<![\d,])\b([A-Z][A-Z0-9]{1,11})\s+(\d{1,3})%\s+(\d{1,3})%')
def r4_events():
    n = announcements(); b = json.load(open('/tmp/rc_bodies.json'))
    t = n[n.title.str.contains('Collateral Ratio')].sort_values('release'); rows = []
    for _, a in t.iterrows():
        x = b.get(a.code) or ''
        cut = x.find('Asset (PM Pro)')
        seg = x[:cut] if cut > 0 else x
        m = list(re.finditer(DT, x))
        eff = _ts(*m[0].groups()) if m else None
        for c in CR.finditer(seg):
            sym, bf, af = c.group(1), int(c.group(2)), int(c.group(3))
            rows.append(dict(code=a.code, ann=int(a.release), eff=eff, sym=sym + 'USDT', before=bf, after=af, cut=af < bf))
    return pd.DataFrame(rows)

# ---------- R5 ----------
def r5_events():
    n = announcements(); t = n[n.title.str.contains('Convert .*Pre-Market', regex=True)]
    rows = []
    for _, a in t.iterrows():
        m = re.search(r'([A-Z0-9]+USDT)', a.title)
        if m: rows.append(dict(sym=m.group(1), ann=int(a.release), title=a.title))
    return pd.DataFrame(rows)
