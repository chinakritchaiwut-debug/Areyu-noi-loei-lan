"""034. Confirm a protected retest before an entry diagnostic."""
import numpy as np
import pandas as pd
from .nested import inputs,OUT,match,smd,measure,summarize,inference


def retest(x,k):
    lo=x.low.shift(4).rolling(k).min()
    hi=x.high.shift(4).rolling(k).max()
    a,b,c=x.shift(3),x.shift(2),x.shift(1)
    inside=(a.close>=lo)&(a.close<=hi)
    long=((a.low<lo)&(a.high<=hi)&(b.low<=lo)&(b.low>a.low)&(b.close>lo)
          &(c.close>a.high)&(c.close>b.high))
    short=((a.high>hi)&(a.low>=lo)&(b.high>=hi)&(b.high<a.high)&(b.close<hi)
           &(c.close<a.low)&(c.close<b.low))
    return (long.astype(int)-short.astype(int))*inside*x.ready


def screen(folder,rule,settings,prefix,prepare=None):
    dest=OUT/folder
    events,audits,paths=[],[],[]
    for feed in ("MT5","legacy"):
        x=inputs(feed)
        x=x[x.day>="2019-01-01"]
        if prepare is not None:
            x=prepare(x,feed)
        for k in settings:
            name=f"{prefix}{k}"
            m=pd.DataFrame(match(x,rule(x,k),name,feed))
            events.append(m)
            p=m.loc[m.status=="paired"] if len(m) else m
            coverage=len(p)/len(m) if len(m) else 0.
            v=smd(p.vol,p["mean"],p.second) if len(p) else np.nan
            passed=coverage>=.9 and abs(v)<=.10 and len(p)>=30 and (prepare is None or not m.status.eq("gap").any())
            audits.append(dict(feed=feed,family=name,n=len(m),pairs=len(p),coverage=coverage,
                vol_smd=v,gaps=m.status.eq("gap").sum() if len(m) else 0,passed=passed))
            if passed:
                paths.extend(measure(x,p))
    audit=pd.DataFrame(audits)
    audit.to_csv(dest/"balance.csv",index=False,mode="x")
    print(audit.to_string(index=False))
    pd.concat(events,ignore_index=True).to_parquet(dest/"signals.parquet",index=False)
    if not paths:
        return
    data=pd.concat(paths,ignore_index=True)
    data.to_parquet(dest/"paths.parquet",index=False)
    for title,extra in [("annual",["year"]),("conditional",["session","regime","side"]),("summary",[])]:
        keys=["feed","family","minutes"]+extra
        rows=[]
        for key,g in data.groupby(keys):
            r=dict(zip(keys,key),**summarize(g))
            if not extra:
                r.update(**inference(g),positive_years=(g.groupby("year").edge.mean()>0).sum())
            rows.append(r)
        result=pd.DataFrame(rows)
        if not extra:
            result=result.sort_values("p")
            result["holm"]=np.minimum(1,np.maximum.accumulate(result.p.to_numpy()*(8*len(settings)-np.arange(len(rows)))))
            print(result.groupby(["feed","family"]).agg({"holm":"min","stress":"max","edge":"max"}))
        result.to_csv(dest/f"{title}.csv",index=False,mode="x")


if __name__=="__main__":
    screen("034",retest,[9,12,15],"RT")
