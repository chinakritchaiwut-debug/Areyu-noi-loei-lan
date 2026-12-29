"""011. Prior weekday volatility and subsequent range, development only."""
import numpy as np
import pandas as pd
from tradingagents.gold_reach import audit, load, THAI, OUT


def features(rv):
    result = pd.DataFrame({"prior": rv.shift(1),
                           "reference": rv.shift(2).rolling(20, min_periods=15).median()})
    result["group"] = np.where(result.prior > result.reference, "high", "other")
    result.loc[result.prior.isna() | result.reference.isna(), "group"] = "unknown"
    return result


def study(x, cal, start, end):
    days = audit(x, cal, start, end).set_index("day")
    rv, ranges = {}, {}
    first = pd.Timestamp(start) - pd.offsets.BDay(21)
    for date in pd.bdate_range(first, end, inclusive="left"):
        d = str(date.date())
        bars = x.reindex(pd.date_range(d+" 07:00", tz=THAI, periods=192, freq="5min"))
        rv[d] = np.nan
        if bars.open.isna().any():
            continue
        prices = np.r_[bars.open.iloc[0], bars.close.to_numpy()]
        rv[d] = np.linalg.norm(np.diff(np.log(prices)))
        if cal.get(d)=="CLEAR" and d in days.index:
            ranges[d] = bars.high.iloc[12:].max()-bars.low.iloc[12:].min()
    days = days.join(features(pd.Series(rv)))
    days["half"] = np.where(days.index<"2015-01-01","early","late")
    days["range"] = pd.Series(ranges)
    assert (days["range"].notna()==days.status.eq("ok")).all()
    return days


def summarize(days):
    eligible = days[days.status.ne("blocked")]
    for (half, group), d in eligible.groupby(["half","group"]):
        ok = d[d.status.eq("ok")]
        for label, cost in (("base",.31),("stress",.56)):
            hits = ok[[label+"_long",label+"_short"]].max(axis=1)
            yield dict(half=half, group=group, cost=label, complete=len(ok),
                       gaps=len(d)-len(ok), median_range=ok["range"].median()-cost,
                       rate=hits.eq(2).mean(), lower=hits.eq(2).sum()/len(d),
                       upper=1-hits.eq(0).sum()/len(d))


if __name__=="__main__":
    data = study(*load("A"))
    data.to_csv(OUT/"011_days.csv")
    table = pd.DataFrame(summarize(data))
    table.to_csv(OUT/"011.csv",index=False)
    print(data.status.value_counts(),table.to_string(index=False),sep="\n")
