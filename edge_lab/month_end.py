"""031. Calendar-only trigger and outcome-blind overlap gate."""
import numpy as np
import pandas as pd
from .nested import match,inputs,smd,OUT,measure,summarize,inference
from .study import THAI


def window(index,width):
    local=index.tz_convert(THAI)
    dates=local.tz_localize(None).normalize()
    return ((dates+pd.offsets.BDay(width)).month!=dates.month)&(
        dates.day_of_week<5)&(local.hour==15)&(local.minute==0)


def run():
    dest=OUT/"031"
    audits,signals,paths=[],[],[]
    for feed in ("MT5","legacy"):
        x=inputs(feed)
        x=x[x.day>="2019-01-01"]
        for width in (2,3,4):
            candidate=window(x.index,width)
            sig=(candidate & x.ready).astype(int)
            m=pd.DataFrame(match(x,sig,f"E{width}",feed))
            signals.append(m)
            p=m[m.status=="paired"]
            v=smd(p.vol,p["mean"],p.second) if len(p) else np.nan
            coverage=len(p)/len(m) if len(m) else 0.
            passed=coverage>=.90 and abs(v)<=.10
            audits.append(dict(feed=feed,width=width,clear=candidate.sum(),ready=len(m),
                          gaps=m.status.eq("gap").sum(),pairs=len(p),coverage=coverage,
                          vol_smd=v,balanced=passed))
            if passed:
                assert not window(pd.DatetimeIndex(pd.to_datetime(p.controls.explode(),utc=True)),width).any()
                paths.extend(measure(x,p))
    audit=pd.DataFrame(audits)
    audit.to_csv(dest/"balance.csv",index=False,mode="x")
    pd.concat(signals,ignore_index=True).to_parquet(dest/"signals.parquet",index=False)
    print(audit.to_string(index=False))
    if not paths:
        return
    d=pd.concat(paths,ignore_index=True)
    d.to_parquet(dest/"paths.parquet",index=False)
    for title,extra in [("year",["year"]),("conditional",["session","regime"]),("summary",[])]:
        keys=["feed","family","minutes"]+extra
        rows=[]
        for key,g in d.groupby(keys):
            r=dict(zip(keys,key),**summarize(g))
            if not extra:
                r.update(**inference(g),positive_years=(g.groupby("year").edge.mean()>0).sum())
            rows.append(r)
        result=pd.DataFrame(rows)
        if not extra:
            result=result.sort_values("p")
            result["holm"]=np.minimum(1,np.maximum.accumulate(result.p.to_numpy()*(24-np.arange(len(rows)))))
            print(result.loc[result.family=="E3",["feed","minutes","stress","edge","holm","positive_years"]])
            print(result.holm.min())
        result.to_csv(dest/f"{title}.csv",index=False,mode="x")


if __name__=="__main__":
    run()
