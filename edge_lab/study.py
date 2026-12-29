"""Run python -m edge_lab.study. No network or MT5 import."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import DATA, OUT, sha
from .signals import clock, signals, NY, LONDON, THAI

H=(1,3,6,12)
DEST=OUT/"023b"
SEED=2301

def inputs(provider):
    if provider=="MT5":
        paths=[DATA/provider/"nativeM5_M5.parquet"]
        start,end="2026-01-01","2026-12-01"
    else:
        paths=[DATA/provider/f"m1_{i}_M5.parquet" for i in range(2017,2025)]
        start,end="2017-01-01","2025-01-01"
    cal=pd.read_csv(DATA/"news.csv",index_col=0).status.to_dict()
    days=pd.bdate_range(start,end,inclusive="left")
    assert all(str(d.date()) in cal for d in days)
    days=days[[cal[str(d.date())]=="CLEAR" for d in days]]
    opens=days.tz_localize(THAI)
    grid=opens.repeat(204)+pd.to_timedelta(np.tile(np.arange(84,288)*5,len(days)),unit="min")
    assert (grid[::204].hour==7).all() and (grid[-1].hour,grid[-1].minute)==(23,55)
    assert (grid.strftime("%Y-%m-%d")==np.repeat(days.strftime("%Y-%m-%d"),204)).all()
    raw=pd.concat([pd.read_parquet(p) for p in paths])
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    x=raw.reindex(grid.tz_convert("UTC"))
    x["day"]=np.repeat(days.strftime("%Y-%m-%d"),204)
    x["post"]=np.repeat([cal.get(str((d-pd.Timedelta(days=1)).date()))=="HIGH" for d in days],204)
    m=clock(x.index,THAI)
    x["ready"]=x.open.notna().groupby(x.day).cummin() & (m>=540)&(m<1380)
    lon,ny=clock(x.index,LONDON),clock(x.index,NY)
    x["session"]=np.select([(lon>=480)&(lon<1020)&(ny>=480),
                             (ny>=480)&(ny<1020),(lon>=480)&(lon<1020)],
                            ["overlap","NY","London"],"Asia")
    x["regime"]=np.sign(x.close.shift()-x.close.shift(13)).fillna(0).astype(int)
    x["hour"]=m//60
    x["quarter"]=grid.tz_localize(None).to_period("Q").astype(str)
    x["full"]=x.open.notna().iloc[::-1].rolling(13).sum().iloc[::-1].eq(13)&x.ready
    return x

def pair(x,sig,rng,pn=False):
    # One random no-trigger time per event, in an identical stratum on another date.
    first=(sig!=0)&(sig.ne(0).groupby(x.day).cumsum()==1)
    keys=["quarter","hour","regime","session"]
    pool=x.full & sig.eq(0)
    if pn:
        pool &= x.index.minute==0
    controls=x.loc[pool].groupby(keys,observed=True).groups
    rows=[]
    for t,row in x.loc[first,keys+["day","full"]].iterrows():
        entry=dict(time=t,day=row.day,side=int(sig[t]),session=row.session,regime=row.regime)
        if not row.full:
            rows.append(dict(**entry,status="gap"))
            continue
        opts=controls.get(tuple(row[k] for k in keys))
        if opts is not None:
            opts=opts[opts.tz_convert(THAI).date!=pd.Timestamp(row.day).date()]
        if opts is None or not len(opts):
            rows.append(dict(**entry,status="unmatched"))
            continue
        rows.append(dict(**entry,status="paired",control=opts[rng.integers(len(opts))]))
    return pd.DataFrame(rows,columns=["time","day","side","session","regime","status","control"])

def outcome(x,idx,side,h):
    pos=x.index.get_indexer(idx)
    assert (pos>=0).all() and (x.index[pos+h]-x.index[pos]==pd.Timedelta(minutes=5*h)).all()
    o=x.open.to_numpy()
    hi=np.lib.stride_tricks.sliding_window_view(x.high.to_numpy(),h)[pos].max(axis=1)
    lo=np.lib.stride_tricks.sliding_window_view(x.low.to_numpy(),h)[pos].min(axis=1)
    p=o[pos]
    gross=side*(o[pos+h]-p)
    s=x.spread.fillna(0).to_numpy()[np.where(side==1,pos,pos+h)]
    # Recorded bar spread is a cost proxy, never a signal.
    base=np.maximum(s,.15)+.16
    stress=2*np.maximum(s,.15)+.26
    return dict(gross=gross,bps=gross/p*1e4,net=gross-base,stress=gross-stress,
                mfe=np.maximum(0,np.maximum(gross,np.where(side==1,hi-p,p-lo))),
                mae=np.maximum(0,np.maximum(-gross,np.where(side==1,p-lo,hi-p))))

def evaluate(x,provider):
    rng=np.random.default_rng(SEED)
    for k in (1.,.8,1.2):
        sig=signals(x,k,provider=="MT5")
        for name in sig:
            rows=pair(x,sig[name],rng,name=="PN")
            rows["family"],rows["scale"],rows["feed"]=name,k,provider
            matched=rows.status.eq("paired")
            if matched.any():
                subset=rows.loc[matched]
                for h in H:
                    for col,prefix in [("time",""),("control","random_")]:
                        out=outcome(x,subset[col],subset.side.to_numpy(),h)
                        for field,value in out.items():
                            rows.loc[matched,f"{prefix}{field}_{h*5}"]=value
            yield rows

def test_stat(d,v):
    blocks=(pd.to_datetime(d)-pd.Timestamp("2017-01-01")).dt.days//20
    sums=v.groupby(blocks).sum().to_numpy()
    if len(sums)<10:
        return 1.
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,2,(10000,len(sums)),dtype=np.int8)*2-1
    return (1+np.count_nonzero((draws*sums).sum(axis=1)>=sums.sum()-1e-10))/10001

def describe(g,h):
    n=g[f"net_{h}"]
    r=g[f"random_net_{h}"]
    return dict(n=len(g),gross=g[f"gross_{h}"].mean(),bps=g[f"bps_{h}"].mean(),
         mfe=g[f"mfe_{h}"].mean(),mae=g[f"mae_{h}"].mean(),net=n.mean(),random=r.mean(),
         excess=(n-r).mean(),stress=g[f"stress_{h}"].mean(),
         stress_excess=(g[f"stress_{h}"]-g[f"random_stress_{h}"]).mean(),
         p_direction=(g[f"gross_{h}"]>0).mean(),p_net=(n>0).mean(),p_random=(r>0).mean(),
         payout=n[n>0].mean()/-n[n<0].mean() if (n>0).any() and (n<0).any() else np.nan)

def summarize(df):
    keys=["feed","family","scale"]
    df.groupby(keys+["status"]).size().unstack(fill_value=0).to_csv(DEST/"coverage.csv")
    valid=df[df.status=="paired"].copy()
    valid["year"]=valid.day.str[:4].astype(int)
    valid["fold"]=np.where(valid.year<2019,"reference",valid.year.astype(str))
    valid["direction"]=np.where(valid.side==1,"long","short")
    for label,cols in [("annual",["fold"]),("conditional",["session","regime","direction"]),("pooled",[])]:
        data=valid if label=="annual" else valid[valid.year>=2019]
        rows=[]
        for key,g in data.groupby(keys+cols):
            for h in (5,15,30,60):
                row=dict(zip(keys+cols,key),minutes=h,**describe(g,h))
                if label=="pooled":
                    row["p"]=test_stat(g.day,g[f"net_{h}"]-g[f"random_net_{h}"])
                rows.append(row)
        result=pd.DataFrame(rows)
        if label=="pooled":
            result=result.sort_values("p")
            result["holm"]=np.minimum(1,np.maximum.accumulate(result.p.to_numpy()*(288-np.arange(len(result)))))
            print(len(result),"tests",result.holm.min(),"minimum adjusted p")
        result.to_csv(DEST/f"{label}.csv",index=False)

def run():
    DEST.mkdir(exist_ok=False)
    pin={str(p.name):sha(p) for p in [DATA/"manifest.csv",DATA/"news.csv",OUT/"STRATEGY_REGISTRY.md",
          *Path(__file__).parent.glob("*.py")]}
    (DEST/"lock.json").write_text(json.dumps(pin,indent=2))
    for provider in ["MT5","legacy"]:
        x=inputs(provider)
        print(provider,int(x.ready.sum()),int(x.full.sum()),flush=True)
        df=pd.concat(evaluate(x,provider),ignore_index=True)
        df.to_parquet(DEST/f"{provider}.parquet",index=False)
    summarize(pd.concat([pd.read_parquet(DEST/f"{p}.parquet") for p in ("MT5","legacy")],ignore_index=True))

if __name__=="__main__":
    run()
