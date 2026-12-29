"""030. Nested release, next-open diagnostic only."""
import numpy as np
import pandas as pd
from .matched_screen import measure,inference,summarize,inputs,OUT
from .variance_match import nearest
from .covariates import features,smd


def release(x,k):
    inside=(x.high.diff()<0)&(x.low.diff()>0)
    setup=inside.shift(2).rolling(k).sum().eq(k)
    c=x.close.shift()
    return (c.gt(x.high.shift(k+2)).astype(int)-c.lt(x.low.shift(k+2)).astype(int))*setup*x.ready


def match(x,sig,name,feed,z=None):
    if z is None:
        z=features(x)
    first=sig.ne(0)&sig.ne(0).groupby(x.day).cumsum().eq(1)
    keys=["quarter","hour","regime","session"]
    pools={k:x.index.get_indexer(v) for k,v in x[x.full&sig.eq(0)].groupby(keys).groups.items()}
    days=x.day.to_numpy()
    for i in np.flatnonzero(first):
        row=dict(feed=feed,family=name,day=days[i],time=x.index[i],session=x.session.iat[i],
                 regime=x.regime.iat[i],side=sig.iat[i],vol=z[i,1])
        if not x.full.iat[i]:
            yield dict(**row,status="gap")
            continue
        ids=pools.get(tuple(x[k].iat[i] for k in keys),np.array([],dtype=int))
        ids=ids[days[ids]!=days[i]]
        w=nearest(z[i],z[ids])
        if not w.any():
            yield dict(**row,status="unmatched")
            continue
        yield dict(**row,status="paired",controls=x.index[ids[w>0]].tolist(),mass=w[w>0].tolist(),
                   mean=w@z[ids,1],second=w@(z[ids,1]**2))


def run():
    dest=OUT/"030"
    paths,events,stats=[],[],[]
    for feed in ["MT5","legacy"]:
        x=inputs(feed)
        x=x[x.day>="2019-01-01"]
        for k in [1,2,3]:
            m=pd.DataFrame(match(x,release(x,k),f"N{k}",feed))
            events.append(m)
            p=m[m.status=="paired"]
            for d in measure(x,p):
                paths.append(d)
                stats.append(dict(feed=feed,depth=k,minutes=d.minutes.iloc[0],coverage=len(p)/len(m),
                    gaps=m.status.eq("gap").sum(),vol_smd=smd(p.vol,p["mean"],p.second),
                    positive_years=(d.groupby("year").edge.mean()>0).sum(),**summarize(d),**inference(d)))
    pd.concat(events,ignore_index=True).to_parquet(dest/"signals.parquet",index=False)
    data=pd.concat(paths,ignore_index=True)
    data.to_parquet(dest/"paths.parquet",index=False)
    for extra in (["year"],["session","regime","side"]):
        keys=["feed","family","minutes"]+extra
        pd.DataFrame([dict(zip(keys,k),**summarize(g)) for k,g in data.groupby(keys)]).to_csv(
            dest/(extra[0]+".csv"),index=False)
    s=pd.DataFrame(stats).sort_values("p")
    assert len(s)==24
    s["holm"]=np.minimum(1,np.maximum.accumulate(s.p.to_numpy()*np.arange(24,0,-1)))
    s.to_csv(dest/"summary.csv",index=False,mode="x")
    print(s[s.depth==2][["feed","minutes","n","coverage","gaps","vol_smd","stress","edge","holm"]].round(3))
    print(s.groupby("feed")[["stress","edge"]].max())


if __name__=="__main__":
    run()
