"""R6：實盤 new_listing 回測（D1 持有 7 天）切成 HODLer 空投幣 vs 其他。規格 docs/prereg/prereg_rule_changes_20261229.md。"""
import json, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from denny_quant.data_cache import data_dir
from research.new_listing import one
from research.rule_changes_bodies import announcements

def main():
    n = announcements(); h = n[n.title.str.contains('HODLer Airdrops') & n.title.str.contains(r'\(')]
    airdrop = set()
    for t in h.title:
        for tk in re.findall(r'\(([A-Z0-9]{2,15})\)', t): airdrop.add(tk + 'USDT')
    fs = sorted(data_dir('binance_sym').glob('*_4h.csv.gz'))
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(one, fs))
    tr = pd.DataFrame([r for _, o in res for r in o]); x = tr[(tr.kind == 'real') & (tr.cfg == 'D1 持有7天')].copy()
    x['air'] = x.sym.isin(airdrop)
    def wk(d):
        m = d.r.mean(); g = (d.r - m).groupby(d.time.dt.strftime('%G%V')).sum(); return float(m * len(d) / np.sqrt((g ** 2).sum()))
    a, b = x[x.air], x[~x.air]
    # 差異的 t 值：兩組各自的標準誤（以週分群）合併
    def se(d):
        m = d.r.mean(); g = (d.r - m).groupby(d.time.dt.strftime('%G%V')).sum(); return float(np.sqrt((g ** 2).sum()) / len(d))
    diff = a.r.mean() - b.r.mean(); t = diff / np.sqrt(se(a) ** 2 + se(b) ** 2)
    out = dict(airdrop_symbols_in_titles=len(airdrop), n_air=len(a), n_other=len(b), mean_air=round(a.r.mean(), 4), mean_other=round(b.r.mean(), 4),
               diff=round(diff, 4), t_diff=round(t, 2), t_air=round(wk(a), 2) if len(a) > 3 else None, t_other=round(wk(b), 2),
               post2024_air=round(a[a.time >= '2024-01-01'].r.mean(), 4), post2024_other=round(b[b.time >= '2024-01-01'].r.mean(), 4),
               n_air_post2024=int((a.time >= '2024-01-01').sum()), win_air=round((a.r > 0).mean(), 3), win_other=round((b.r > 0).mean(), 3))
    json.dump(out, open('/tmp/r6_results.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(out, ensure_ascii=False, indent=1))
if __name__ == '__main__': main()
