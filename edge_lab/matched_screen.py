"""029. Quarter-clustered diagnostic using the frozen 028 map."""
import numpy as np
import pandas as pd
from .study import inputs, outcome, DEST, OUT, H
from .data import sha


def score(feed,mapping):
    x=inputs(feed)
    prior=pd.read_parquet(DEST/f"{feed}.parquet")
    events=mapping[mapping.supported & mapping.feed.eq(feed)].merge(
        prior[prior.scale.eq(1)&prior.status.eq("paired")],
        on=["feed","time","family","session"] if "session" in mapping else ["feed","time","family"],
        validate="one_to_one",how="left")
    assert events.side.notna().all()
    yield from measure(x,events,True)


def measure(x,events,reconcile=False,*,horizons=H,step=5,calculator=outcome):
    events=events.reset_index(drop=True)
    controls=events.explode(["controls","mass"])
    idx=pd.to_datetime(controls.controls,utc=True)
    w=controls.mass.astype(float)
    np.testing.assert_allclose(w.groupby(level=0).sum(),1)
    a,b=x.loc[controls.time],x.loc[idx]
    assert a.full.all() and b.full.all() and (a.day.to_numpy()!=b.day.to_numpy()).all()
    for col in ["quarter","hour","regime","session"]:
        assert np.array_equal(a[col],b[col])
    assert np.array_equal(a.index.minute,b.index.minute)
    for h in horizons:
        d=events[["feed","family","time","day","session","regime","side"]].copy()
        d["quarter"]=x.loc[d.time,"quarter"].to_numpy()
        d["year"]=d.day.str[:4]
        d["minutes"]=step*h
        entry=calculator(x,d.time,d.side.to_numpy(),h)
        control=calculator(x,idx,controls.side.to_numpy(),h)
        for col,values in entry.items():
            if reconcile:
                np.testing.assert_allclose(values,events[f"{col}_{step*h}"])
            d[col]=values
            d["random_"+col]=(w*control[col]).groupby(level=0).sum()
        d["edge"]=d.stress-d.random_stress
        d["win"]=(d.net>0).astype(float)
        d["direction"]=(d.gross>0).astype(float)
        d["random_win"]=(w*(control["net"]>0)).groupby(level=0).sum()
        yield d


def inference(d):
    q=d.groupby("quarter").edge.agg(["sum","size"])
    v=q["sum"].to_numpy()
    rng=np.random.default_rng(2901)
    n=len(q)
    if n<=12:
        signs=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
        p=((signs*v).sum(1)>=v.sum()-1e-10).mean()
    else:
        signs=2*rng.integers(2,size=(10000,n))-1
        p=(1+((signs*v).sum(1)>=v.sum()-1e-10).sum())/10001
    take=rng.integers(n,size=(10000,n))
    lo,hi=np.quantile(v[take].sum(1)/q["size"].to_numpy()[take].sum(1),[.025,.975])
    return dict(quarters=n,p=p,low=lo,high=hi)


def summarize(d):
    r=d.net
    payout=r[r>0].mean()/-r[r<0].mean() if (r>0).any() and (r<0).any() else np.nan
    cols=["net","random_net","stress","random_stress","edge","direction","win","random_win",
          "gross","bps","mfe","mae","random_mfe","random_mae"]
    return dict(n=len(d),payout=payout,**d[cols].mean().to_dict())


def run():
    root=OUT/"029"
    file=OUT/"028"/"matches.parquet"
    assert sha(file)==file.with_suffix(".sha256").read_text().strip()
    mapping=pd.read_parquet(file)
    d=pd.concat([v for f in ("MT5","legacy") for v in score(f,mapping)],ignore_index=True)
    d.to_parquet(root/"events.parquet",index=False)
    for name,extra in [("annual",["year"]),("conditional",["regime","session","side"]),("summary",[])]:
        cols=["feed","family","minutes"]+extra
        rows=[]
        for key,g in d.groupby(cols):
            row=dict(zip(cols,key),**summarize(g))
            if not extra:
                row.update(inference(g))
                row["positive_years"]=int((g.groupby("year").edge.mean()>0).sum())
            rows.append(row)
        s=pd.DataFrame(rows)
        if not extra:
            assert len(s)==92
            s=s.sort_values("p")
            s["holm"]=np.minimum(1,np.maximum.accumulate(s.p.to_numpy()*np.arange(92,0,-1)))
            s["positive"]=(s.stress>0)&(s.edge>0)
            s["candidate"]=s.positive & s.feed.eq("legacy") & (s.positive_years>=5) & (s.holm<=.05) & (
                s.groupby(["family","minutes"]).positive.transform("sum")==2)
            print(s.groupby("feed").agg({"positive":"sum","candidate":"sum","holm":"min","stress":"max"}))
        s.to_csv(root/f"{name}.csv",mode="x",index=False)


if __name__=="__main__":
    run()
