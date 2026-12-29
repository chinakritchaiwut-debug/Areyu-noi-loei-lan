"""046. Read frozen matched events and score at each observed cadence."""
import json
import numpy as np
import pandas as pd
from .midpoint_map import inputs, DATA, OUT, sha
from .matched_screen import measure, summarize, inference
from .study import outcome


def m15_outcome(x, idx, side, h):
    pos = x.index.get_indexer(idx)
    assert (pos>=0).all()
    for i in range(1,h+1):
        assert (x.index[pos+i]-x.index[pos]==pd.Timedelta(minutes=15*i)).all()
    o = x.open.to_numpy()
    hi = np.lib.stride_tricks.sliding_window_view(x.high.to_numpy(),h)[pos].max(axis=1)
    lo = np.lib.stride_tricks.sliding_window_view(x.low.to_numpy(),h)[pos].min(axis=1)
    p = o[pos]
    gross = side*(o[pos+h]-p)
    spread = np.maximum(.15,x.spread.to_numpy()[np.where(side==1,pos,pos+h)])
    return dict(gross=gross,bps=gross/p*1e4,net=gross-spread-.16,stress=gross-2*spread-.26,
                mfe=np.maximum(0,np.maximum(gross,np.where(side==1,hi-p,p-lo))),
                mae=np.maximum(0,np.maximum(-gross,np.where(side==1,p-lo,hi-p))))


def score(era, events, expected=None):
    strata = inputs(era)
    step = 15 if era=="nativeM15" else 5
    path = DATA/"MT5"/f"{era}_M{step}.parquet"
    x = pd.read_parquet(path,columns=["open","high","low","spread"])
    x = x.join(strata[["day","hour","quarter","regime","session","full"]])
    p = events[(events.feed==era)&(events.status=="paired")].copy()
    if expected is None:
        expected = {"MP3":152,"MP4":61} if step==15 else {"MP2":129,"MP3":108,"MP4":44}
    p = p[p.family.isin(expected)]
    assert p.family.value_counts().to_dict()==expected
    assert (x.loc[p.time,"day"].to_numpy()==p.day.to_numpy()).all()
    yield from measure(x,p,step=step,horizons=(1,2,4) if step==15 else (1,3,6,12),
                       calculator=m15_outcome if step==15 else outcome)


def run():
    dest = OUT/"046"
    file = OUT/"045"/"signals.parquet"
    assert sha(file)==file.with_suffix(".sha256").read_text().strip()==json.loads(
        (dest/"lock.json").read_text())["data_version"].split()[2]
    events = pd.read_parquet(file)
    data = pd.concat([g for era in ("nativeM15","nativeM5") for g in score(era,events)],ignore_index=True)
    report(data,dest,18)


def report(data,dest,cells):
    assert not data.isna().any().any()
    for title,extra in [("summary",[]),("quarter",["quarter"]),("conditional",["session","regime","side"])]:
        keys = ["feed","family","minutes"]+extra
        rows = []
        for key,g in data.groupby(keys):
            row = dict(zip(keys,key),**summarize(g))
            if not extra:
                trimmed = g.sort_values(["stress","time"]).iloc[:-2]
                row.update(inference(g),trim_stress=trimmed.stress.mean(),trim_edge=trimmed.edge.mean(),
                           positive_quarters=(g.groupby("quarter").edge.mean()>0).sum())
            rows.append(row)
        s = pd.DataFrame(rows)
        if not extra:
            assert len(s)==cells
            s = s.sort_values("p")
            s["holm"] = np.minimum(1,np.maximum.accumulate(s.p.to_numpy()*(24-np.arange(len(s)))))
            print(s[["feed","family","minutes","stress","edge","positive_quarters","holm"]].to_string(index=False))
        s.to_csv(dest/f"{title}.csv",mode="x",index=False)
    data.to_parquet(dest/"paths.parquet",index=False)


if __name__=="__main__":
    run()
