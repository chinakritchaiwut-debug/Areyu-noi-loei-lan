"""019. Reference fractions only, not a portfolio or return estimate."""
import numpy as np
import pandas as pd
from tradingagents.gold_opening_failure import SPEC, THAI, OUT, load


def fractions(width, price, capital, stress):
    cost = .56 if stress else .31
    unit = (width+cost)*SPEC["ounces"]
    margin = ((price+(.30 if stress else .15))*SPEC["margin_rate"]+cost)*SPEC["ounces"]
    budget = capital*.005
    ceiling = np.minimum(np.minimum(budget/unit,capital/margin),SPEC["max_lot"])
    lots = np.floor(ceiling/SPEC["step"]+1e-10)*SPEC["step"]
    lots = np.where(lots>=SPEC["min_lot"],lots,0.)
    f = lots*unit/capital
    assert np.all(f<=.005+1e-10) and np.all(lots*margin<=capital+1e-7)
    return f, budget/unit < SPEC["min_lot"]-1e-12


def targets(f,years,rate):
    goal = years*np.log1p(rate)
    if not np.any(f):
        return np.inf,np.inf
    low,high = 0.,1.
    while np.log1p(high*f).sum()<goal:
        high *= 2
    for _ in range(60):
        mid = (low+high)/2
        if np.log1p(mid*f).sum()<goal:
            low=mid
        else:
            high=mid
    loss = np.log1p(-f).sum()
    p = (goal-loss)/(np.log1p(9*f).sum()-loss)
    return high,p


def study():
    dates = pd.read_csv(OUT/"018_paths.csv",usecols=["day","half","width"])
    assert dates.groupby("day").size().eq(4).all()
    dates = dates.drop_duplicates()
    assert dates.day.is_unique
    x,cal,_,_=load("B")
    assert all(cal[d]=="CLEAR" for d in dates.day)
    entry = pd.DatetimeIndex(dates.day+" 17:00").tz_localize(THAI)
    dates["price"] = x.open.reindex(entry).to_numpy()
    for half,group in dates.groupby("half"):
        d = group.dropna()
        for stress in (False,True):
            for capital in (500,750,1000,1500,2000,3000,5000):
                f,minimum=fractions(d.width.to_numpy(),d.price.to_numpy(),capital,stress)
                row=dict(half=half,stress=stress,capital=capital,missing=len(group)-len(d),
                         accepted=int((f>0).sum()),minimum=int(minimum.sum()),
                         utilization=f.sum()/(.005*len(group)))
                for pct in (15,20):
                    row[f"r{pct}"],row[f"p{pct}"]=targets(f,2,pct/100)
                    row[f"ideal{pct}"]=targets(np.full(len(d),.005),2,pct/100)[0]
                yield row


if __name__=="__main__":
    result=pd.DataFrame(study())
    result.to_csv(OUT/"019.csv", index=False)
    print(result[result.stress].round(4).to_string(index=False))
