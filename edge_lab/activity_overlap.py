"""036. Matched design before any forward return calculations."""
import numpy as np
import pandas as pd
from .activity import DATA,OUT,read,study
from .variance_match import nearest
from .covariates import smd


def features(slots,bars,cadence):
    t=pd.DatetimeIndex(slots.entry)
    prev=bars.reindex(t.tz_convert("UTC")-pd.Timedelta(minutes=15))
    body=(prev.close-prev.open).to_numpy()
    width=(prev.high-prev.low).to_numpy()
    d=slots.reset_index(drop=True).copy()
    d["small"]=(np.abs(body)>0)&(3*np.abs(body)<=width+1e-9)
    d["side"]=-np.sign(body)
    d["range_log"]=np.log(np.where(width>0,width,np.nan)/prev.open.to_numpy())
    d["slot"]=t.hour*60+t.minute
    d["quarter"]=t.tz_localize(None).to_period("Q")
    d["full"]=np.logical_and.reduce([(t.tz_convert("UTC")+pd.Timedelta(minutes=m)).isin(cadence)
                                     for m in range(0,61,5 if d.era.iat[0]=="nativeM5" else 15)])
    return d


def match(d,level):
    pool=d[d.small & d.ratio.between(.5,1.25) & d.full]
    groups=pool.groupby(["quarter","slot","side"]).groups
    events=d[d.small & d.ratio.ge(level)].drop_duplicates("day")
    z=d[["slot","range_log"]].to_numpy()
    for i,r in events.iterrows():
        out=dict(era=r.era,level=level,entry=r.entry,side=r.side,log_range=r.range_log)
        if not r.full:
            yield dict(**out,status="gap")
            continue
        ids=np.asarray(groups.get((r.quarter,r.slot,r.side),[]),dtype=int)
        ids=ids[d.day.to_numpy()[ids]!=r.day]
        w=nearest(z[i],z[ids])
        if not w.any():
            yield dict(**out,status="unmatched")
            continue
        v=z[ids,1]
        yield dict(**out,status="paired",controls=d.entry.iloc[ids[w>0]].tolist(),
                   weights=w[w>0].tolist(),mean=w@v,second=w@(v*v))


def run():
    saved=pd.read_parquet(OUT/"035"/"slots.parquet")
    results,records=[],[]
    for era in ("nativeM5","nativeM15"):
        slots=study(era)
        pd.testing.assert_frame_equal(slots.reset_index(drop=True),
            saved.loc[saved.era==era,slots.columns].reset_index(drop=True))
        bars=pd.read_parquet(DATA/"MT5"/f"{era}_M15.parquet",columns=["open","high","low","close"])
        grid=read("nativeM5_M5.parquet").index if era=="nativeM5" else bars.index
        d=features(slots,bars,grid)
        for level in (1.3,1.5,1.7):
            rows=pd.DataFrame(match(d,level))
            records.append(rows)
            p=rows[rows.status=="paired"]
            diff=smd(p.log_range,p["mean"],p.second) if len(p) else np.nan
            coverage=len(p)/len(rows)
            gaps=rows.status.eq("gap").sum()
            results.append(dict(era=era,level=level,n=len(rows),matched=len(p),gaps=gaps,
                coverage=coverage,smd=diff,passed=len(p)>=30 and coverage>=.9 and abs(diff)<=.1 and gaps==0))
    dest=OUT/"036"
    summary=pd.DataFrame(results)
    summary.to_csv(dest/"balance.csv",mode="x",index=False)
    pd.concat(records,ignore_index=True).to_parquet(dest/"events.parquet",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    run()
