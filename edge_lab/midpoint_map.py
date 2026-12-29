"""045. Matched support for directional range migration."""
import json
import numpy as np
import pandas as pd
from .activity import SAMPLES, DATA, OUT, read
from .data import sha
from .signals import clock, THAI, LONDON, NY
from .nested import match, smd


def inputs(era):
    pin = json.loads((OUT/"023b"/"lock.json").read_text())
    for name in ("manifest.csv","news.csv"):
        assert sha(DATA/name)==pin[name]
    name = era+"_M15.parquet"
    idx = read(name).index
    cadence = 5 if era=="nativeM5" else 15
    raw = read("nativeM5_M5.parquet").index if cadence==5 else idx
    if cadence==5:
        count = raw.floor("15min").value_counts().sort_index()
        assert count[count==3].index.equals(idx)
    days = pd.bdate_range(*SAMPLES[era],inclusive="left")
    cal = pd.read_csv(DATA/"news.csv",index_col=0).status
    days = days[cal.loc[days.strftime("%Y-%m-%d")].eq("CLEAR").to_numpy()]
    t = days.tz_localize(THAI).repeat(68)+pd.to_timedelta(np.tile(np.arange(28,96)*15,len(days)),unit="min")
    x = pd.read_parquet(DATA/"MT5"/name,columns=["high","low","close"]).reindex(t.tz_convert("UTC"))
    x["day"] = t.strftime("%Y-%m-%d")
    x["hour"] = t.hour
    x["quarter"] = t.tz_localize(None).to_period("Q").astype(str)
    x["ready"] = x.close.notna().groupby(x.day).cummin() & (t.hour>=9) & (t.hour<23)
    x["full"] = x.ready & np.logical_and.reduce([(x.index+pd.Timedelta(minutes=i)).isin(raw)
                                                  for i in range(0,61,cadence)])
    lon,ny = clock(x.index,LONDON),clock(x.index,NY)
    l,n = (lon>=480)&(lon<1020),(ny>=480)&(ny<1020)
    x["session"] = np.select([l&n,n,l],["overlap","NY","London"],"Asia")
    x["regime"] = np.sign(x.close.shift()-x.close.shift(5))
    return x


def signal(x,k):
    h,l = x.high.shift(),x.low.shift()
    width = h-l
    intersection = np.minimum(h,h.shift())-np.maximum(l,l.shift())
    ok = (width>0)&(width.shift()>0)&(2*intersection+1e-9>=np.maximum(width,width.shift()))
    step = np.sign((h+l).diff()).where(ok,0)
    total = step.rolling(k).sum()
    return np.sign(total).where(x.ready & total.abs().eq(k),0).astype(int)


def run(folder="045",rule=signal,settings=(2,3,4),prefix="MP",anchor=None):
    dest = OUT/folder
    stats,events = [],[]
    for era,q in [("nativeM15",9),("nativeM5",4)]:
        x = inputs(era)
        if anchor is not None:
            eligible = anchor(x)
            x["ready"] &= eligible
            x["full"] &= eligible
        rv = np.log(x.close).diff().pow(2).rolling(4).sum().shift()
        z = np.column_stack([x.index.minute,np.log(rv+1e-12)])
        assert np.isfinite(z[x.ready]).all()
        for k in settings:
            m = pd.DataFrame(match(x,rule(x,k),f"{prefix}{k}",era,z))
            if m.empty:
                stats.append(dict(era=era,k=k,n=0,pairs=0,coverage=0,smd=np.nan,
                                  gaps=0,quarters=0,passed=False))
                continue
            events.append(m)
            p = m[m.status=="paired"]
            quarters = x.loc[p.time,"quarter"].nunique()
            diff = smd(p.vol,p["mean"],p.second) if len(p) else np.nan
            coverage = len(p)/len(m)
            gaps = m.status.eq("gap").sum()
            passed = len(p)>=30 and coverage>=.9 and abs(diff)<=.1 and gaps==0 and quarters==q
            stats.append(dict(era=era,k=k,n=len(m),pairs=len(p),coverage=coverage,smd=diff,
                              gaps=gaps,quarters=quarters,passed=passed))
    s = pd.DataFrame(stats)
    s.to_csv(dest/"balance.csv",index=False,mode="x")
    file = dest/"signals.parquet"
    (pd.concat(events,ignore_index=True) if events else pd.DataFrame()).to_parquet(file,index=False)
    file.with_suffix(".sha256").write_text(sha(file))
    print(s.to_string(index=False))
    return s


if __name__=="__main__":
    run()
