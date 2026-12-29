"""022. Weekend boundary proxy availability, no return calculations."""
import pandas as pd
from tradingagents.gold_alignment import clocks, NY, THAI, OUT, load, source


def window(monday):
    friday=monday-pd.Timedelta(days=3)
    sunday=monday-pd.Timedelta(days=1)
    first=friday+pd.Timedelta(hours=16,minutes=45)
    start=sunday+pd.Timedelta(hours=18,minutes=15)
    end=(monday+pd.Timedelta(hours=10)).tz_localize(THAI).tz_convert(NY).tz_localize(None)
    return pd.DatetimeIndex([first]).append(pd.date_range(start,end,freq="5min"))


def eligible(b):
    assert len(b)==10 and b.open.notna().all()
    opening=b.open.iloc[1]-b.close.iloc[0]
    remaining=b.close.iloc[-1]-b.close.iloc[0]
    return opening*remaining>0 and abs(remaining)>.56+1e-9


def audit():
    x,cal,start,end=load("B")
    bad,counts=source()
    for monday in pd.date_range(start,end,freq="W-MON",inclusive="left"):
        day=str(monday.date())
        wall=window(monday)
        c=clocks(wall)
        grid=c["ny"]
        assert all(t.date()==monday.date() for t in grid[1:].tz_convert(THAI))
        row=dict(day=day,half="early" if monday.year<2019 else "late",
                 clear=cal.get(day)=="CLEAR",duplicate=bool(set(wall.date)&bad),
                 divergent=not grid.equals(c["legacy"]),signal=False)
        if not row["clear"] or row["duplicate"] or row["divergent"]:
            yield dict(**row,status="excluded")
            continue
        b=x.reindex(grid)
        m=counts.reindex(grid,fill_value=0)
        assert (m.eq(5)==b.open.notna()).all()
        row.update(friday_missing=int(5-m.iloc[0]),sunday_missing=int(45-m.iloc[1:10].sum()),
                   path_missing=int((5-m.iloc[10:]).sum()))
        if row["friday_missing"] or row["sunday_missing"]:
            yield dict(**row,status="history_gap")
            continue
        row["signal"]=eligible(b.iloc[:10])
        yield dict(**row,status="path_gap" if row["path_missing"] else "ok")


if __name__=="__main__":
    d=pd.DataFrame(audit())
    d.to_csv(OUT/"022_days.csv",index=False)
    report=d.groupby(["half","status"]).agg(days=("day","size"),signals=("signal","sum"),
        friday=("friday_missing","sum"),sunday=("sunday_missing","sum"),path=("path_missing","sum"))
    report.to_csv(OUT/"022.csv")
    print(report,d[["clear","duplicate","divergent"]].sum())
