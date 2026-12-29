"""016. Raw timestamp diagnostic. Never rewrite source clocks."""
import numpy as np
import pandas as pd
from tradingagents.gold_clock_audit import clocks, labels, NY, OUT
from tradingagents.gold_minutes import root


def longest(present):
    assert len(present)==420
    edges=np.diff(np.r_[0,~present,0].astype(int))
    starts,ends=np.flatnonzero(edges==1),np.flatnonzero(edges==-1)
    if not len(starts):
        return np.nan,0,False
    lengths=ends-starts
    i=lengths.argmax()
    valid=(present.sum()>=300 and 45<=lengths[i]<=90 and starts[i]>0
           and ends[i]<420 and (lengths==lengths[i]).sum()==1)
    return starts[i]-180,lengths[i],valid


def year_audit(year):
    raw=pd.read_csv(root/f"m1_{year}.csv",header=None,sep=";",usecols=[0])[0]
    wall=pd.DatetimeIndex(pd.to_datetime(raw,format="%Y%m%d %H%M%S"))
    assert (wall.floor("min")==wall).all()
    days=pd.bdate_range(f"{year}-01-01",f"{year}-12-31",tz=NY)
    start=days[days.day_of_week<4]+pd.Timedelta(hours=14)
    grid=start.repeat(420)+pd.to_timedelta(np.tile(np.arange(420),len(start)),unit="min")
    out=labels(start).drop(columns="half")
    out["year"]=year
    counts=dict(year=year,rows=len(wall),duplicates=wall.duplicated().sum())
    for name,idx in clocks(wall).items():
        counts[name+"_invalid"]=idx.isna().sum()
        seen=grid.tz_convert("UTC").isin(idx).reshape(-1,420)
        keys=[name+"_"+k for k in ("offset","length","valid")]
        out[keys]=pd.DataFrame([longest(row) for row in seen],index=start)
        out[name+"_observed"]=seen.sum(axis=1)
        out[name+"_error"]=out[name+"_offset"].abs()
    out["paired"]=out.ny_valid & out.legacy_valid
    return out,counts


if __name__=="__main__":
    frames,counts=zip(*(year_audit(y) for y in range(2017,2021)))
    d=pd.concat(frames)
    d.to_csv(OUT/"016_days.csv",index_label="NY")
    pd.DataFrame(counts).to_csv(OUT/"016_sources.csv",index=False)
    keys=["year","divergent"]
    summary=d.groupby(keys).paired.agg(["size","sum"]).join(
        d[d.paired].groupby(keys)[["ny_error","legacy_error","ny_length","legacy_length"]].median())
    summary.to_csv(OUT/"016.csv")
    print(summary.to_string(),pd.DataFrame(counts),sep="\n")
