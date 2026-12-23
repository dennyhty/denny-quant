"""新上架做空的事後覆核：加大滑價、同日期做空老幣對照、每日市值計價後加進實盤組合。先跑 python -m research.new_listing。

python -m research.new_listing_checks
"""

import numpy as np,pandas as pd
from research import new_listing as nl
from research.vegas_combos import engulf_daily,load,compare
from research.vegas_divergence_report import daily,perf
from research.pit_backtest import book
from denny_quant.data_cache import data_dir
t=pd.read_csv('output/new_listing_trades.csv',parse_dates=['time']);x=t[t.kind=='real'].copy()
# slippage stress: 0.5%/side instead of .15
for c,g in x.groupby('cfg'):
    g=g.assign(r=g.r-0.007/.3); b=g[g.time>=nl.SPLIT]; print(c,'slip0.5% r',round(g.r.mean(),3),'t',round(nl.tweek(g),2),'post',round(b.r.mean(),3),round(nl.tweek(b),2),'med',round(g.r.median(),2),'per yr26',(g.time.dt.year==2026).sum())
# same-calendar control: short random older coins at same time
syms=x.sym.unique();rng=np.random.default_rng(1)
root=data_dir('binance_sym');fr=data_dir('binance_funding')
P={};
for s in syms:
    d=pd.read_csv(root/f'{s}_4h.csv.gz').sort_values('time',ignore_index=True); P[s]=(d,pd.read_csv(fr/f'{s}.csv.gz'),d.time.iat[0])
for c,h in (('D1 持有7天',7),('D1 持有30天',30)):
    diffs=[]
    for r in x[x.cfg==c].itertuples():
        ms=r.time.timestamp()*1000; ok=0;v=[]
        for s in rng.permutation(syms)[:60]:
            d,f,a=P[s]
            if ms-a<90*864e5: continue
            i=int(np.searchsorted(d.time.to_numpy(),ms-14400000))
            if i+h*6>=len(d) or d.time.iat[i]!=ms-14400000: continue
            v.append(nl.short(d,f,i,h)['r']); 
            if len(v)==5: break
        if len(v)==5: diffs.append((r.time,r.r,np.mean(v)))
    q=pd.DataFrame(diffs,columns=['time','new','old']);q['r']=q.new-q.old
    b=q[q.time>=nl.SPLIT];print(c,len(q),'new',round(q.new.mean(),3),'same-date old',round(q.old.mean(),3),'diff t',round(nl.tweek(q),2),'post',round(b.new.mean(),3),round(b.old.mean(),3),round(nl.tweek(b),2))
days=pd.date_range("2020-03-02","2026-10-30",tz="UTC")
base=daily(book(load(),"all"),days)+engulf_daily().reindex(days).fillna(0)
for c,h in (('D1 持有7天',7),('D1 持有30天',30)):
    # 每日市值（MTM）：0.3% 風險 = 名目 1% 資金
    m=pd.Series(0.,index=days);cnt=pd.Series(0,index=days)
    for r in x[x.cfg==c].itertuples():
        d,f,a=P[r.sym];ms=r.time.timestamp()*1000;i=int(np.searchsorted(d.time.to_numpy(),ms-14400000))
        e=d.close.iat[i];w=d.iloc[i+1:i+1+h*6];hit=np.flatnonzero(w.high.to_numpy()>=e*1.3)
        w=w.iloc[:hit[0]+1] if len(hit) else w
        pl=pd.Series(1-w.close.to_numpy()/e,index=pd.to_datetime(w.time,unit='ms',utc=True).dt.floor('D')).groupby(level=0).last()
        pl.iloc[-1]=r.r*.3
        z=pl.diff();z.iloc[0]=pl.iloc[0];z=z[z.index.isin(days)];m=m.add(z*.01,fill_value=0);cnt=cnt.add(pd.Series(1,index=z.index),fill_value=0)
    m=m.reindex(days).fillna(0);d=base+m;r=compare(c,base,d*base.std()/d.std())
    print(c,'corr',round(m.corr(base),2),perf(m),{k:(round(float(r[k]),2) if not isinstance(r[k],(str,dict)) else r[k]) for k in('sharpe_base','sharpe','sharpe_oos_base','sharpe_oos','dd_base','dd','z','years_better','cpcv_better')},'max open',cnt.max())
    for y in (2024,2025,2026): print(y,round(m[m.index.year==y].sum()*500,1),'U/yr on 500U')
