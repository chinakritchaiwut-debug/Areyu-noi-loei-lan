"""012. Audit period A against minute source without repairing gaps."""
import numpy as np
import pandas as pd
from tradingagents.gold_flow_audit import compare, raw_minutes, load, OUT
from tradingagents.gold_opening_failure import THAI


def classify(frame):
    t = frame.index.tz_convert(THAI)
    f = frame.assign(day=t.strftime("%Y-%m-%d"), year=t.year, hour=t.hour)
    f["missing"] = f.reason.ne("ok")
    f["absent"] = f.minutes.groupby(f.day).transform("sum").eq(0)
    starts = f.missing.ne(f.missing.shift()) | f.day.ne(f.day.shift())
    f["length"] = f.missing.groupby(starts.cumsum()).transform("sum")
    f["isolated"] = f.reason.eq("partial") & f.length.eq(1)
    return f


def audit():
    x, cal, start, end = load("A")
    dates = pd.bdate_range(start,end,inclusive="left").tz_localize(THAI)
    grid = dates.repeat(192)+pd.to_timedelta(np.tile(np.arange(420,1380,5),len(dates)),unit="min")
    f = classify(compare(grid.tz_convert("UTC"),raw_minutes(range(2012,2017)),x))
    f[f.missing].to_csv(OUT/"012_gaps.csv",index_label="utc")
    assert not f.reason.isin(["mismatch","omitted"]).any()
    daily = f.groupby("day").agg(missing=("missing","sum"),absent=("absent","first"),
                                 longest=("length","max"),isolated=("isolated","sum"))
    daily["status"] = ["blocked" if cal.get(day)!="CLEAR" else "gap" if gap else "ok"
                       for day,gap in daily.missing.items()]
    old = pd.read_csv(OUT/"011_days.csv",index_col="day")
    assert daily.status.equals(old.status)
    daily.to_csv(OUT/"012_days.csv")
    per_hour = f.groupby(["year","hour","day"]).missing.sum()
    stats = per_hour.groupby(level=[0,1]).agg(["size","sum"])
    stats["complete"] = per_hour.eq(0).groupby(level=[0,1]).mean()
    stats["candidate"] = stats.complete.ge(.95)
    stats.to_csv(OUT/"012.csv")
    gaps = f[f.missing & ~f.absent]
    print(gaps.groupby(["year","reason"]).isolated.agg(["size","sum"]))
    print(daily.groupby(daily.index.str[:4]).absent.sum())
    print(stats[stats.candidate].reset_index().groupby("year").hour.agg(list))
    print(stats.groupby(level=0).complete.agg(["min","max"]))


if __name__=="__main__":
    audit()
