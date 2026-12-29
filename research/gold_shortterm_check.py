"""B3 用真實黃金期貨（Yahoo GC=F 1 小時）重跑，檢查 PAXG 代替品有沒有造成假象。python -m research.gold_shortterm_check"""
import numpy as np
import pandas as pd
import requests

from research.gold_shortterm import RECENT, ROOT, SPLICE, Gold, sim
r=requests.get("https://query1.finance.yahoo.com/v8/finance/chart/GC=F",params={"interval":"1h","range":"730d"},headers={"User-Agent":"Mozilla/5.0"},timeout=30).json()["chart"]["result"][0]
q=r["indicators"]["quote"][0]; h=pd.DataFrame({"o":q["open"],"h":q["high"],"l":q["low"],"c":q["close"]},pd.to_datetime(r["timestamp"],unit="s",utc=True)).dropna()
h=h[(h.index.minute==0)&(h.index<pd.Timestamp("2026-12-01",tz="UTC"))]
def b3(h,fundbar=0.0,one=True):
    pc=h.c.shift(1);a=pd.concat([h.h-h.l,(h.h-pc).abs(),(h.l-pc).abs()],axis=1).max(axis=1).ewm(alpha=1/14,adjust=False).mean()
    e=h.c.ewm(span=200,adjust=False).mean()
    up=(h.c>h.h.rolling(24).max().shift(1))&(h.c>e);dn=(h.c<h.l.rolling(24).min().shift(1))&(h.c<e)
    i=np.flatnonzero(up|dn);s=np.where(up.iloc[i],1,-1);sd=2*a.to_numpy()[i]
    hold=np.searchsorted(h.index,h.index[i]+pd.Timedelta("48h"))-i
    t=pd.DataFrame(sim(*[h[k].to_numpy(float) for k in "ohlc"],np.full(len(h),fundbar),i.astype(np.int64),s.astype(np.int64),sd,3*sd,hold.astype(np.int64),False,True,True),columns=["q","k","x","gross","fee","slip","fund","why","ti"])
    t["time"]=h.index[t.k];t["side"]=s[t.q];t["rp"]=sd[t.q]/h.o.to_numpy()[t.k]
    t["net"]=t.gross-t.fee-t.slip-t.fund;t["r"]=t.net/t.rp;t["rg"]=t.gross/t.rp
    return t
def show(n,t):
    t=t[t.time>=RECENT];x=t[t.time>=SPLICE];p=t[t.time<SPLICE]
    print(n,len(t),"net bp %.1f R %.3f grossR %.3f t %.2f | before-splice R %.3f n%d | XAU period R %.3f n%d | long %.3f short %.3f"%(t.net.mean()*1e4,t.r.mean(),t.rg.mean(),t.r.mean()/t.r.std()*len(t)**.5,p.r.mean(),len(p),x.r.mean(),len(x),t[t.side>0].r.mean(),t[t.side<0].r.mean()))
g=Gold();fb=float(g.fund.iloc[1000])*12
show("GC 1h",b3(h,fb))
d=g.d.resample("1h").agg({"o":"first","h":"max","l":"min","c":"last"})
show("ours, 1h bars",b3(d,fb)); show("ours, only GC hours",b3(d.loc[d.index.intersection(h.index)],fb))
t=pd.read_csv(ROOT/"trades_B3.csv.gz",parse_dates=["time"]);t["r"]=t.r_net;t["rg"]=t.r_gross;show("registered B3",t)
t=t[t.time>=RECENT];print("win",(t.r>0).mean(),"avg win",t.r[t.r>0].mean(),"loss",t.r[t.r<=0].mean(),"sd",t.r.std(),"mo",t.groupby(t.time.dt.strftime('%Y-%m')).r.sum().round(1).to_dict())
print("funding annual %",fb*24*365*100)
