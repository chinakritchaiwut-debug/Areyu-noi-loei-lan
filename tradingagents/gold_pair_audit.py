"""014. Coverage of consecutive Thai clear dates. Offline only."""
import pandas as pd
from tradingagents.gold_opening_failure import OUT, NY, THAI, SPEC, load


def pairs(cal,start,end):
    for day in pd.date_range(start,end,inclusive="left"):
        tomorrow=day+pd.Timedelta(days=1)
        if day.weekday()<4 and str(tomorrow.date())<end and all(
                cal.get(str(t.date()))=="CLEAR" for t in (day,tomorrow)):
            yield day


def carry(day,side,stress=False):
    amount=SPEC[side]*SPEC["point"]*(3 if day.isoweekday()==SPEC["triple"] else 1)
    return 2*min(0.,amount) if stress else amount


def window(day):
    grid=pd.date_range(day.tz_localize(THAI)+pd.Timedelta(hours=7),periods=480,freq="5min")
    local=grid.tz_convert(NY)
    closed=local.hour==17
    assert closed.sum()==12 and local[closed][0].date()==day.date()
    return grid.tz_convert("UTC"),closed


def audit(x,cal,start,end):
    rows=[]
    details=[]
    for day in pairs(cal,start,end):
        grid,closed=window(day)
        present=grid.isin(x.index)
        missing=~closed & ~present
        extra=closed & present
        for t in grid[missing|extra]:
            ny=t.tz_convert(NY)
            details.append(dict(day=str(day.date()),utc=t,ny=ny,
                                reason="unexpected" if ny.hour==17 else "missing"))
        rows.append(dict(day=str(day.date()),year=day.year,missing=missing.sum(),
                         history=missing[:12].sum(),unexpected=extra.sum(),
                         complete=not (missing|extra).any(),
                         long=carry(day,"long"),short=carry(day,"short"),
                         long_stress=carry(day,"long",True),short_stress=carry(day,"short",True)))
    return pd.DataFrame(rows),pd.DataFrame(details,columns=["day","utc","ny","reason"])


if __name__=="__main__":
    days,gaps=audit(*load("B"))
    days.to_csv(OUT/"014_days.csv",index=False)
    gaps.to_csv(OUT/"014_gaps.csv",index=False)
    result=days.groupby("year").agg(pairs=("day","size"),complete=("complete","sum"),
             missing=("missing","sum"),unexpected=("unexpected","sum"),
             break_conflicts=("unexpected",lambda s:(s>0).sum()))
    result.to_csv(OUT/"014.csv")
    print(result,days[["long","short","long_stress","short_stress"]].drop_duplicates())
