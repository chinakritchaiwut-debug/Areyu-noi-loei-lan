"""025. Integrate the matched control distribution over dates and times."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .study import inputs,signals,outcome,OUT,DEST,H
from .data import sha


def weights(days,omit):
    _,idx,n=np.unique(days,return_inverse=True,return_counts=True)
    w=np.where(days==omit,0.,1/n[idx])
    count=round(w.sum())
    if not count:
        raise ValueError("No other control date")
    return w/count,count


def run_feed(feed, *, moments=False):
    x=inputs(feed)
    sig=signals(x,1.,feed=="MT5")
    events=pd.read_parquet(DEST/f"{feed}.parquet")
    events=events[(events.scale==1)&events.status.eq("paired")&(events.day>="2019-01-01")]
    keys=["quarter","hour","regime","session"]
    positions=np.flatnonzero(x.full)
    net={}
    for side in (1,-1):
        for h in H:
            values=outcome(x,x.index[positions],np.full(len(positions),side),h)
            net[side,h]=np.full(len(x),np.nan)
            net[side,h][positions]=values["net"]
    days=pd.factorize(x.day)[0]
    for name,g in events.groupby("family"):
        ok=x.full & sig[name].eq(0)
        if name=="PN":
            ok &= x.index.minute==0
        groups=x.loc[ok].groupby(keys).groups
        pool={key:x.index.get_indexer(idx) for key,idx in groups.items()}
        for event in g.itertuples():
            i=x.index.get_loc(event.time)
            ids=pool[tuple(x[k].iat[i] for k in keys)]
            w,n=weights(days[ids],days[i])
            j=x.index.get_loc(event.control)
            assert j in ids and days[j]!=days[i]
            for h in H:
                m=h*5
                values=net[event.side,h]
                assert np.isclose(values[j],getattr(event,f"random_net_{m}"))
                assert np.isclose(values[i],getattr(event,f"net_{m}"))
                row=dict(feed=feed,family=name,day=event.day,minutes=m,
                         dates=n,entry=values[i],sample=values[j],balanced=w@values[ids])
                if moments:
                    eligible=values[ids[w>0]]
                    row.update(uniform=eligible.mean(),variance=eligible.var(),times=len(eligible))
                yield row


if __name__=="__main__":
    folder=OUT/"025"
    for filename,digest in json.loads((DEST/"lock.json").read_text()).items():
        if filename in ("signals.py","study.py"):
            assert sha(Path(__file__).with_name(filename))==digest
    data=pd.DataFrame(row for feed in ("MT5","legacy") for row in run_feed(feed))
    data.to_parquet(folder/"controls.parquet",index=False)
    summary=data.groupby(["feed","family","minutes"]).agg(
        n=("day","size"),median_dates=("dates","median"),entry=("entry","mean"),
        sampled=("sample","mean"),balanced=("balanced","mean"))
    summary["old_edge"]=summary.entry-summary.sampled
    summary["edge"]=summary.entry-summary.balanced
    summary["stable"]=np.sign(summary.old_edge)==np.sign(summary.edge)
    old=pd.read_csv(DEST/"pooled.csv").query("scale==1").set_index(["feed","family","minutes"])
    assert len(summary)==len(old)==92
    np.testing.assert_allclose(summary.old_edge,old.loc[summary.index,"excess"],atol=1e-9)
    summary.to_csv(folder/"summary.csv",mode="x")
    print(summary.groupby(level=0).stable.agg(["sum","size","mean"]))
    print(summary.stable.mean(),summary.loc[("MT5","AS",60)])
