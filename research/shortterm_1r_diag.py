"""事後檢查（不算設定）：打亂標籤的分組 AUC、M1 晚一根進場、真實資料的偷看檢查。"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from research import shortterm_1r as m, shortterm_1r_ml as ml
from research.crypto_st_data import STEP

def real_lookahead():
    members = m.read_pool()
    syms = ['BTCUSDT','ETHUSDT','SOLUSDT','DOGEUSDT','1000PEPEUSDT','XRPUSDT']
    coins = {s: ml._load_coin(s) for s in syms}
    full = ml.feature_frame(coins, members)
    rng = np.random.default_rng(5); bad = checked = 0
    times = full['t'].unique()
    for T in rng.choice(times[times > m.ms('2023-03-01')], 12, replace=False):
        T = int(T); alt = {}
        for s, d in coins.items():
            bars = []
            for b in d['bars']:
                f = b.t >= T
                k = rng.lognormal(0, 1, len(b.t))
                arr = [np.where(f, x * k, x)[b.real] for x in (b.o, b.h, b.l, b.c, b.q, b.b)]
                p = np.where(f, rng.normal(0, .01, len(b.t)), b.p)[b.real]
                bars.append(m.Bars(b.t[b.real], *arr, p))
            def mess(x):
                y = x.copy(); idx = y.index >= T
                y.loc[idx] = y.loc[idx].to_numpy() * rng.lognormal(0, 1, (idx.sum(), y.shape[1]))
                return y
            ft, fr = d['fund']
            alt[s] = {'bars': bars, 'metrics': mess(d['metrics']), 'depth': mess(d['depth']), 'spot': mess(d['spot']),
                      'fund': (ft, np.where(ft >= T, rng.normal(0, .01, len(fr)), fr))}
        got = ml.feature_frame(alt, members)
        a, b = (x[x['t'] == T].sort_values('symbol')[['symbol'] + ml.FEATURES].reset_index(drop=True) for x in (full, got))
        checked += len(a); bad += 0 if a.equals(b) else 1
    print(f'真實資料偷看檢查：12 個時刻、{checked} 列，不一致的時刻 {bad}', flush=True)

def main():
    real_lookahead()
    members = m.read_pool()
    syms = sorted(s for s in members if m.npz_path(s, 'crypto_st').exists())
    with ProcessPoolExecutor(4) as ex:
        parts = [x for x in ex.map(ml._job, [(s, members) for s in syms]) if x is not None]
    f = ml.add_cross(pd.concat(parts, ignore_index=True)).sort_values(['t','symbol'], ignore_index=True)
    coins = {s: {'bars': m.load(s), 'fund': m.funding(s)} for s in f['symbol'].unique()}
    y = {s: f[f'y_M1_{s}'].to_numpy(float) for s in (1,-1)}
    labels = {s: (y[s], f[f'x_M1_{s}'].to_numpy(float)) for s in (1,-1)}
    be = m.breakeven(m.stop_dist('M1', f['atr_exact']), np.where(f['symbol'].isin(m.MAJORS), 1e-4, 3e-4))
    pred = ml.walk_forward(f, labels)
    shuf = ml.walk_forward(f, labels, shuffle_seed=20261230)
    q = pd.to_datetime(f['t'], unit='ms').dt.to_period('Q').astype(str).to_numpy()
    for name, p in (('real', pred), ('shuffled', shuf)):
        for s in (1,-1):
            a = [ml.auc(y[s][q == k], p[s][q == k]) for k in ml.QUARTERS if np.isfinite(p[s][q == k]).any()]
            print(f'{name} side={s} 整段AUC {ml.auc(y[s], p[s]):.4f}；分季AUC 平均 {np.mean(a):.4f} 範圍 {min(a):.4f}~{max(a):.4f}；預測標準差 {np.nanstd(p[s]):.4f}', flush=True)
    side = ml.choose(pred[1], pred[-1], be, 3)
    base = ml.trade(f, side, 'M1', coins)
    print('重跑 M1', len(base), base['r_net'].mean(), flush=True)
    for lag in (1, 3):
        g = f.assign(i=f['i'] + lag)
        ok = np.array([g_i < len(coins[s]['bars'][sg].t) for s, sg, g_i in zip(g['symbol'], g['seg'], g['i'])])
        tr = ml.trade(g, np.where(ok, side, 0), 'M1', coins)
        print(f'同樣訊號晚 {lag*5} 分鐘進場：n {len(tr)} 勝率 {(tr.net_bp>0).mean():.4f} 毛 {tr.gross_bp.mean():.2f}bp 淨 {tr.net_bp.mean():.2f}bp 淨R {tr.r_net.mean():.4f} 滑價加倍 {tr.r_slip2.mean():.4f}', flush=True)

if __name__ == '__main__':
    main()
