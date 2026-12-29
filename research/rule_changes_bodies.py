"""R3/R4/R5 公告內文下載（快取在 /tmp/rc_bodies.json）。"""
import json, os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from research.delist_data import fetch_body
A = '/mnt/project-files/data_cache/binance_announcements/'
OUT = '/tmp/rc_bodies.json'

def announcements():
    n = pd.concat([pd.read_csv(A + f) for f in ('news_old.csv', 'listing_titles.csv')]).drop_duplicates('code')
    return n

if __name__ == '__main__':
    n = announcements()
    m = n.title.str.contains('Leverage (?:and|&) Margin Tiers|Collateral Ratio|Convert .*Pre-Market', regex=True)
    codes = n[m].code.tolist(); cache = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [c for c in codes if c not in cache]
    def f(c):
        try: return c, fetch_body(c)
        except Exception as e: return c, None
    with ThreadPoolExecutor(6) as ex:
        for c, b in ex.map(f, todo): cache[c] = b
    json.dump(cache, open(OUT, 'w'))
    print(len(codes), sum(v is None for v in cache.values()))
