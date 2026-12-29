"""020. Fixed acceleration screen, no account access."""
import numpy as np
import pandas as pd
from tradingagents.gold_reach import load, distance, OUT, THAI


def direction(hour):
    assert len(hour)==12
    a=hour.close.iloc[5]-hour.open.iloc[0]
    b=hour.close.iloc[11]-hour.open.iloc[6]
    return int(np.sign(b)) if a*b>0 and abs(b)>abs(a)+1e-8 else 0


def payoff(path, side, width, cost, target=9.):
    entry=path.open.iloc[0]
    risk=width+cost
    for bar in path.iloc[:-1].itertuples():
        adverse,favorable=(bar.low,bar.high) if side==1 else (bar.high,bar.low)
        if side*(adverse-entry)<=-width+1e-9:
            return "stop",(min(-width,side*(bar.open-entry))-cost)/risk
        if target is not None and side*(favorable-entry)>=target*risk+cost-1e-9:
            return "target",target
    return "timeout",(side*(path.open.iloc[-1]-entry)-cost)/risk


def study():
    dates=pd.read_csv(OUT/"017_days.csv",usecols=["day","clear","duplicate","divergent","conflicts"])
    x,cal,start,end=load("B")
    assert dates.day.tolist()==list(pd.bdate_range(start,end,inclusive="left").strftime("%Y-%m-%d"))
    for d in dates.itertuples():
        assert d.clear==(cal.get(d.day)=="CLEAR")
        if not d.clear or d.duplicate or d.divergent:
            continue
        assert d.conflicts==0
        bars=x.reindex(pd.date_range(d.day+" 09:00",periods=157,freq="5min",tz=THAI))
        row=dict(day=d.day,half="early" if d.day<"2019-01-01" else "late")
        if bars.open.iloc[:96].isna().any():
            yield dict(**row,status="history_gap")
            continue
        hour=bars.iloc[84:96]
        side=direction(hour)
        if not side:
            yield dict(**row,status="flat")
            continue
        path=bars.iloc[96:]
        row.update(side=side,width=distance(hour))
        if path.open.isna().any():
            yield dict(**row,status="path_gap")
            continue
        for label,cost in (("base",.31),("stress",.56)):
            row[label+"_exit"],row[label]=payoff(path,side,row["width"],cost)
        yield dict(**row,status="ok")


def report(days):
    for half,d in days.groupby("half"):
        valid=d[d.status=="ok"]
        for label in ("base","stress"):
            r=valid[label]
            assert (1+.005*r>0).all()
            yield dict(half=half,cost=label,n=len(r),gaps=d.status.eq("path_gap").sum(),
                       targets=valid[label+"_exit"].eq("target").sum(),
                       timeouts=valid[label+"_exit"].eq("timeout").sum(),
                       mean_r=r.mean(),payout=r[r>0].mean()/(-r[r<0].mean()),
                       ex2=r.sum()-r.nlargest(2).clip(lower=0).sum(),
                       ideal_pct=100*np.expm1(np.log1p(.005*r).sum()/2))


if __name__=="__main__":
    days=pd.DataFrame(study())
    days.to_csv(OUT/"020_days.csv",index=False)
    result=pd.DataFrame(report(days))
    result.to_csv(OUT/"020.csv",index=False)
    print(days.status.value_counts(),result.to_string(index=False),sep="\n")
