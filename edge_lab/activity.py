"""035. Quote activity availability, closed bars only."""
import pandas as pd
import numpy as np
from .data import DATA,OUT,THAI,sha

SAMPLES={"nativeM15":("2023-01-01","2025-04-01"),"nativeM5":("2026-01-01","2026-12-01")}


def relative(counts):
    clean=counts.where(counts>0)
    return clean/clean.shift(1).rolling(20,min_periods=15).median()


def read(name):
    p=DATA/"MT5"/name
    manifest=pd.read_csv(DATA/"manifest.csv")
    assert sha(p)==manifest.loc[(manifest.source+"_"+manifest.tf+".parquet")==name,"sha256"].item()
    col="volume" if name=="nativeM5_M15.parquet" else "tick_volume"
    v=pd.read_parquet(p,columns=[col])[col]
    assert v.index.is_unique and v.index.is_monotonic_increasing
    return v


def study(era):
    start,end=SAMPLES[era]
    v=read(era+"_M15.parquet")
    if era=="nativeM5":
        m=read("nativeM5_M5.parquet")
        groups=m.groupby(m.index.floor("15min"))
        expected=groups.sum()[groups.size()==3]
        assert expected.index.equals(v.index) and np.array_equal(expected.values,v.values)
    days=pd.bdate_range(pd.Timestamp(start)-pd.offsets.BDay(20),end,inclusive="left")
    minutes=np.arange(540,1380,15)
    stamp=days.tz_localize(THAI).repeat(len(minutes))+pd.to_timedelta(np.tile(minutes,len(days)),unit="min")
    prev=stamp.tz_convert("UTC")-pd.Timedelta(minutes=15)
    counts=pd.DataFrame(v.reindex(prev).to_numpy().reshape(len(days),-1),index=days)
    cal=pd.read_csv(DATA/"news.csv",index_col=0).status
    d=pd.DataFrame(dict(era=era,entry=stamp,day=stamp.strftime("%Y-%m-%d"),
                        ticks=counts.to_numpy().ravel(),ratio=relative(counts).to_numpy().ravel()))
    d=d.loc[d.day>=start].copy()
    assert d.day.isin(cal.index).all()
    return d[d.day.map(cal).eq("CLEAR")]


if __name__=="__main__":
    d=pd.concat([study(s) for s in SAMPLES],ignore_index=True)
    d["burst"]=d.ratio>=1.5
    d["burst_day"]=d.day.where(d.burst)
    d["valid"]=d.ratio.notna()
    rows=[]
    for era,g in d.groupby("era"):
        rows.append(dict(era=era,slots=len(g),missing=g.ticks.isna().sum(),nonpositive=g.ticks.le(0).sum(),
                         coverage=g.valid.mean(),days=g.day.nunique(),burst_days=g.burst_day.nunique(),
                         bursts=g.burst.sum()))
    dest=OUT/"035"
    summary=pd.DataFrame(rows)
    summary.to_csv(dest/"summary.csv",index=False,mode="x")
    d.to_parquet(dest/"slots.parquet",index=False)
    print(summary.to_string(index=False))
