"""017. Offline session agreement screen on period B."""
import numpy as np
import pandas as pd
from tradingagents.gold_clock_audit import clocks, NY, OUT
from tradingagents.gold_opening_failure import load, THAI
from tradingagents.gold_minutes import root


def source():
    stamps=pd.concat([pd.read_csv(root/f"m1_{y}.csv",sep=";",header=None,usecols=[0])[0]
                      for y in range(2017,2021)])
    wall=pd.DatetimeIndex(pd.to_datetime(stamps,format="%Y%m%d %H%M%S"))
    c=clocks(wall)
    bad=set(wall[wall.duplicated(keep=False)].date)
    counts=pd.Series(1,index=c["ny"].floor("5min")).groupby(level=0).sum()
    return bad,counts


def assess(b):
    if b.open.iloc[:96].isna().any():
        return dict(status="history_gap")
    a=np.sign(b.close.iloc[35]-b.open.iloc[0])
    side=np.sign(b.close.iloc[95]-b.open.iloc[60])
    signal=dict(side=side,agree=bool(side and a==side))
    if b.open.iloc[96:].isna().any():
        return dict(**signal,status="path_gap")
    gross=side*(b.open.iloc[156]-b.open.iloc[96])
    return dict(**signal,status="ok",gross=gross,base=gross-.31,stress=gross-.56)


def study():
    x,cal,start,end=load("B")
    bad,counts=source()
    rows=[]
    for day in pd.bdate_range(start,end,inclusive="left"):
        d=str(day.date())
        grid=pd.date_range(d+" 09:00",periods=157,freq="5min",tz=THAI).tz_convert("UTC")
        local=grid.tz_convert(NY).tz_localize(None)
        c=clocks(local)
        row=dict(day=d,half="early" if day.year<2019 else "late",clear=cal.get(d)=="CLEAR",
                 duplicate=bool(set(local.date)&bad),divergent=not c["legacy"].equals(c["ny"]))
        rows.append(row)
        if not row["clear"] or row["duplicate"] or row["divergent"]:
            row.update(status="excluded")
            continue
        minutes=counts.reindex(grid,fill_value=0)
        b=x.reindex(grid)
        row.update(missing_minutes=int(785-minutes.sum()),
                   conflicts=int((minutes.eq(5)!=b.open.notna()).sum()))
        row.update(assess(b))
    return pd.DataFrame(rows)


def summarize(data):
    for half,d in data.groupby("half"):
        for label,mask in (("afternoon",d.side.abs()==1),("agreement",d.agree==True)):
            sub=d[mask]
            ok=sub[sub.status=="ok"]
            yield dict(half=half,model=label,n=len(ok),gaps=len(sub)-len(ok),
                       base=ok.base.mean(),stress=ok.stress.mean(),
                       stress_ex2=ok.stress.sum()-ok.stress.nlargest(2).clip(lower=0).sum())


if __name__=="__main__":
    data=study()
    data.to_csv(OUT/"017_days.csv",index=False)
    print(data.status.value_counts(),data[["clear","duplicate","divergent","missing_minutes","conflicts"]].sum())
    assert data.conflicts.sum()==0
    result=pd.DataFrame(summarize(data))
    result.to_csv(OUT/"017.csv",index=False)
    print(result.to_string(index=False))
