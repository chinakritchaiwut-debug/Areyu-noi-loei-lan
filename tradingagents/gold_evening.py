"""013. Development-only volatility forecast and hindsight reach diagnostic."""
import pandas as pd
from tradingagents.gold_reach import load, THAI, OUT, distance, reach
from tradingagents.gold_prior_vol import summarize


def study(x, calendar, start, end):
    rows = []
    prior = []
    for d in pd.bdate_range(pd.Timestamp(start)-pd.offsets.BDay(20), end, inclusive="left"):
        day = str(d.date())
        grid = pd.date_range(day+" 19:00", periods=36, freq="5min", tz=THAI)
        bars = x.reindex(grid)
        history, outcome = bars.iloc[:12], bars.iloc[12:]
        missing = int(history.open.isna().sum())
        width = None if missing else history.high.max()-history.low.min()
        recent = [v for v in prior[-20:] if v is not None]
        reference = pd.Series(recent).median() if len(recent)>=15 else None
        prior.append(width)
        if day < start:
            continue
        group = "unknown" if width is None or reference is None else (
            "high" if width>reference else "other")
        row = dict(day=day, half="early" if day<"2015-01-01" else "late",
                   group=group, width=width, reference=reference, history_missing=missing,
                   path_missing=int(outcome.open.isna().sum()), status="blocked")
        rows.append(row)
        if calendar.get(day)!="CLEAR":
            continue
        if missing or row["path_missing"]:
            row["status"]="gap"
            continue
        stop = distance(history)
        row.update(status="ok", stop=stop, range=outcome.high.max()-outcome.low.min())
        for label, cost in (("base",.31),("stress",.56)):
            for direction, side in (("long",1),("short",-1)):
                row[label+"_"+direction] = reach(outcome,stop,cost,side)
    return pd.DataFrame(rows)


if __name__=="__main__":
    days = study(*load("A"))
    days.to_csv(OUT/"013_days.csv",index=False)
    result = pd.DataFrame(summarize(days))
    result.to_csv(OUT/"013.csv",index=False)
    print(days.status.value_counts(), result.to_string(index=False), sep="\n")
