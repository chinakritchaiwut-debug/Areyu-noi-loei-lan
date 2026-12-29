"""010. Hindsight feasibility labels, never trading signals."""
import numpy as np
import pandas as pd
from tradingagents.gold_opening_failure import load, THAI, OUT


def distance(history):
    assert len(history)==12
    return max(1, np.ceil(200*(history.high-history.low).mean()-1e-8))/100


def reach(bars, stop, cost, side):
    p = bars.open.iloc[0]
    high, low = bars.high.to_numpy(), bars.low.to_numpy()
    fav, adv = (high-p,p-low) if side==1 else (p-low,high-p)
    hit = np.flatnonzero(fav >= 8*(stop+cost)+cost-1e-9)
    loss = np.flatnonzero(adv >= stop-1e-9)
    if not len(hit) or (len(loss) and loss[0]<hit[0]):
        return 0
    return 1 if len(loss) and hit[0]==loss[0] else 2


def audit(x, cal, start, end):
    rows=[]
    for date in pd.bdate_range(start,end,inclusive="left"):
        day=str(date.date())
        row=dict(day=day,half="early" if date.year<2019 else "late",status="blocked")
        rows.append(row)
        if cal.get(day)!="CLEAR":
            continue
        grid=pd.date_range(day+" 07:00",tz=THAI,periods=192,freq="5min")
        bars=x.reindex(grid)
        gaps=bars.open.isna()
        row.update(history_missing=int(gaps[:12].sum()), path_missing=int(gaps[12:].sum()))
        if row["history_missing"] or row["path_missing"]:
            row.update(status="gap")
            continue
        stop=distance(bars.iloc[:12])
        row.update(status="ok",stop=stop)
        for name, cost in (("base",.31),("stress",.56)):
            for label,side in (("long",1),("short",-1)):
                row[name+"_"+label]=reach(bars.iloc[12:],stop,cost,side)
    return pd.DataFrame(rows)


def report(days):
    for half, group in days[days.status!="blocked"].groupby("half"):
        valid=group[group.status=="ok"]
        gaps=len(group)-len(valid)
        for name in ("base","stress"):
            a,b=valid[name+"_long"],valid[name+"_short"]
            sure=int(((a==2)|(b==2)).sum())
            possible=int(((a>0)|(b>0)).sum())
            yield dict(half=half,cost=name,n=len(valid),gaps=gaps,
                       long=int((a==2).sum()),short=int((b==2).sum()),
                       union=sure,ambiguous=possible-sure,rate=sure/len(valid),
                       lower=sure/len(group),upper=(possible+gaps)/len(group))


if __name__=="__main__":
    days=audit(*load("B"))
    days.to_csv(OUT/"010_days.csv",index=False)
    result=pd.DataFrame(report(days))
    result.to_csv(OUT/"010.csv",index=False)
    print(days.status.value_counts(),result.to_string(index=False),sep="\n")
