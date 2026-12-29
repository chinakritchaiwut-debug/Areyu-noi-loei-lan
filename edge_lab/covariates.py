"""027. Outcome-blind comparison of event and control covariates."""
import numpy as np
import pandas as pd
from .control_balance import weights
from .study import inputs,signals,DEST,OUT


def features(x):
    rv=np.log(x.close).diff().pow(2).rolling(12).sum().shift(1)
    return np.column_stack([x.index.minute,np.log(rv+1e-12)])


def smd(events,means,seconds):
    delta=events.mean()-means.mean()
    pooled=np.sqrt((events.var(ddof=0)+max(0.,seconds.mean()-means.mean()**2))/2)
    if abs(delta)<1e-10:
        return 0.
    return delta/pooled if pooled else np.sign(delta)*np.inf


def audit(feed,matcher=None):
    x=inputs(feed)
    z=features(x)
    days=pd.factorize(x.day)[0]
    sig=signals(x,1.,feed=="MT5")
    data=pd.read_parquet(DEST/f"{feed}.parquet",columns=["day","time","scale","family","status"])
    events=data[(data.scale==1)&(data.day>="2019-01-01")&(data.status=="paired")]
    keys=["quarter","hour","regime","session"]
    for name,g in events.groupby("family"):
        ok=x.full & sig[name].eq(0)
        if name=="PN":
            ok &= x.index.minute==0
        pools={k:x.index.get_indexer(v) for k,v in x[ok].groupby(keys).groups.items()}
        for t in g.time:
            i=x.index.get_loc(t)
            ids=pools[tuple(x[k].iat[i] for k in keys)]
            ids=ids[days[ids]!=days[i]]
            assert len(ids) and np.isfinite(z[ids]).all() and np.isfinite(z[i]).all()
            w,_=weights(days[ids],days[i])
            exact=(z[ids,0]==z[i,0]).astype(float)
            rules=(("time",np.ones(len(ids))),("date",w),("exact",exact))
            if matcher is not None:
                rules=(("caliper",matcher(z[i],z[ids])),)
            for rule,a in rules:
                row=dict(feed=feed,family=name,time=t,rule=rule,supported=bool(a.sum()))
                if row["supported"]:
                    a=a/a.sum()
                    if matcher is not None:
                        row["dates"]=int((a>0).sum())
                        row["controls"]=x.index[ids[a>0]].tolist()
                        row["mass"]=a[a>0].tolist()
                    for j,k in enumerate(("minute","vol")):
                        row[k]=z[i,j]
                        row[k+"_mean"]=a@z[ids,j]
                        row[k+"_second"]=a@(z[ids,j]**2)
                yield row


def report(data):
    for key,g in data.groupby(["feed","family","rule"]):
        ok=g[g.supported]
        row=dict(zip(["feed","family","rule"],key),n=len(g),coverage=len(ok)/len(g))
        for k in ("minute","vol"):
            row[k]=smd(ok[k],ok[k+"_mean"],ok[k+"_second"]) if len(ok) else np.nan
        row["balanced"]=row["coverage"]>=.9 and abs(row["minute"])<=.10 and abs(row["vol"])<=.10
        yield row


if __name__=="__main__":
    frame=pd.DataFrame(r for feed in ("MT5","legacy") for r in audit(feed))
    summary=pd.DataFrame(report(frame))
    assert len(summary)==69
    summary.to_csv(OUT/"027"/"summary.csv",mode="x",index=False)
    frame.to_parquet(OUT/"027"/"covariates.parquet",index=False)
    print(summary.groupby("rule").agg(passes=("balanced","sum"),support=("coverage","min"),
          minute_fail=("minute",lambda s:(s.abs()>.1).sum()),vol_fail=("vol",lambda s:(s.abs()>.1).sum())))
