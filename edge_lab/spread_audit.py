"""048. Clock-conditioned bar spread diagnostics without trade outcomes."""
import json
import numpy as np
import pandas as pd
from .midpoint_map import inputs, OUT, DATA, sha


def cluster(d, draws=10000):
    rng = np.random.default_rng(4801)
    simulated = np.zeros(draws,dtype=int)
    observed = all_zero = 0
    for _,g in d.groupby("quarter"):
        grid = g.pivot(index="day",columns="slot",values="zero").reindex(columns=range(56))
        observed += int((grid.eq(1) & grid.shift(axis=1).eq(1)).sum().sum())
        all_zero += int(grid.eq(1).all(axis=1).sum())
        prev = np.zeros((draws,len(grid)),dtype=bool)
        for _,col in grid.items():
            ids = np.flatnonzero(col.notna())
            k = int(col.sum())
            curr = np.zeros_like(prev)
            if k==len(ids):
                curr[:,ids] = True
            elif k:
                selected = np.argpartition(rng.random((draws,len(ids))),k-1,axis=1)[:,:k]
                curr[np.arange(draws)[:,None],ids[selected]] = True
            simulated += (curr & prev).sum(axis=1)
            prev = curr
    return dict(days=d.day.nunique(),all_zero=all_zero,pairs=observed,null_mean=simulated.mean(),
                p=(1+(simulated>=observed).sum())/(draws+1))


def rates(values,weights=None):
    assert np.isfinite(values).all() and (values>=0).all()
    return dict(zero=np.average(values==0,weights=weights),
                below_floor=np.average(values<.15,weights=weights),
                floored_mean=np.average(np.maximum(.15,values),weights=weights))


def endpoint(spread, events, minutes, control=False):
    time = pd.to_datetime(events.controls if control else events.time,utc=True)
    when = time + pd.to_timedelta(np.where(events.side==1,0,minutes),unit="min")
    return spread.loc[when].to_numpy()


def run():
    dest = OUT/"048"
    file = OUT/"047"/"signals.parquet"
    assert sha(file)==json.loads((dest/"lock.json").read_text())["data_version"].split()[-1]
    m = pd.read_parquet(file)
    tests,rows,comparisons = [],[],[]
    for era,tf in [("nativeM15","M15"),("nativeM5","M5")]:
        x = inputs(era)
        d = x.loc[x.full,["day","quarter","hour"]].copy()
        spread = pd.read_parquet(DATA/"MT5"/f"{era}_{tf}.parquet",columns=["spread"]).spread
        d["slot"] = (d.hour-9)*4+d.index.minute//15
        d["zero"] = spread.loc[d.index].eq(0).astype(int)
        tests.append(dict(era=era,**cluster(d)))
        e = m[(m.feed==era)&(m.family=="EX2")&(m.status=="paired")]
        c = e.explode(["controls","mass"])
        w = c.mass.astype(float)
        np.testing.assert_allclose(w.groupby(level=0).sum(),1)
        for h in ([0,15,30,60] if tf=="M15" else [0,5,15,30,60]):
            v = spread.loc[d.index+pd.Timedelta(minutes=h)].to_numpy()
            rows.append(dict(era=era,minutes=h,n=len(v),**rates(v)))
            if h:
                for label,values,weights in [("event",endpoint(spread,e,h),None),
                                             ("control",endpoint(spread,c,h,True),w)]:
                    comparisons.append(dict(era=era,minutes=h,group=label,n=len(e),**rates(values,weights)))
    s = pd.DataFrame(tests).sort_values("p")
    s["holm"] = np.minimum(1,np.maximum.accumulate(s.p.to_numpy()*[2,1]))
    for name,frame in [("cluster",s),("slots",pd.DataFrame(rows)),("matched",pd.DataFrame(comparisons))]:
        frame.to_csv(dest/f"{name}.csv",mode="x",index=False)
        print(frame.to_string(index=False))


if __name__=="__main__":
    run()
