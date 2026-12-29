"""Pure M5 signals. Index is UTC open, one continuous intraday grid per Thai date."""
import numpy as np
import pandas as pd
from tradingagents.gold_opening_failure import LONDON, NY, THAI

def clock(index,tz):
    i=index.tz_convert(tz)
    return i.hour*60+i.minute

def signals(x,k,ticks):
    # Rolling operations span day boundaries only in the unused warmup.
    minute=clock(x.index,THAI)
    day=x.day
    count=(minute-420)//5
    c,h,l=x.close.shift(),x.high.shift(),x.low.shift()
    prev=c.shift()
    spread=h-l
    a=spread.rolling(12).mean()
    n=lambda v:round(k*v)
    fast=c.rolling(n(6)).mean()
    slow=c.rolling(n(18)).mean()
    def side(up,down):
        return np.select([up & ~down,down & ~up],[1,-1],0)
    def cross(hi,lo):
        return side((c>hi)&(prev<=hi.shift()),(c<lo)&(prev>=lo.shift()))
    out={"TP":cross(fast,fast)*((c-fast)*(fast-slow)>0)}
    for name,tz,opening,length,end in [
            ("AS",THAI,420,72,1020),("LO",LONDON,480,n(6),660),("NY",NY,570,n(6),690)]:
        m=clock(x.index,tz)
        finish=opening+5*length
        inside=(m>=opening)&(m<finish)
        high=x.high.where(inside).groupby(day).cummax().groupby(day).ffill().shift()
        low=x.low.where(inside).groupby(day).cummin().groupby(day).ffill().shift()
        offset=(high-low)*(.5*(k-1) if name=="AS" else 0.)
        out[name]=cross(high+offset,low-offset)*((m>finish)&(m<end))
    out["VO"]=side(c-prev>2*k*a.shift(),prev-c>2*k*a.shift())
    lo=l.rolling(n(12)).min().shift()
    hi=h.rolling(n(12)).max().shift()
    inside=(c>=lo)&(c<=hi)
    out["LS"]=side((l<lo)&(h<=hi)&inside,(h>hi)&(l>=lo)&inside)
    back=(c>=lo.shift())&(c<=hi.shift())
    out["FB"]=side((prev<lo.shift())&back,(prev>hi.shift())&back)
    out["DC"]=side(c>h.rolling(n(20)).max().shift(),c<l.rolling(n(20)).min().shift())
    if ticks:
        v=x.volume.astype(float)
        vw=(((x.high+x.low+x.close)*v/3).groupby(day).cumsum()/v.groupby(day).cumsum()).shift()
        out["VW"]=side(c<vw-2*k*a,c>vw+2*k*a)
    mean=c.rolling(20).mean()
    band=2*k*c.rolling(20).std(ddof=0)
    out["BB"]=side(c<mean-band,c>mean+band)
    change=c-x.open.groupby(day).transform("first")
    out["PN"]=side(change>k*a,change< -k*a)*((minute==540)&x.post)
    moves=[c.diff(n(j)) for j in (3,12,48)]
    out["MM"]=side(np.minimum.reduce(moves)>0,np.maximum.reduce(moves)<0)*(count>n(48))
    df=pd.DataFrame(out,index=x.index)
    df.loc[~x.ready]=0
    df.loc[count<=n(20),"DC"]=0
    return df

