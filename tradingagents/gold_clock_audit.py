"""015. Offline timestamp diagnostics only, no trading features."""
import pandas as pd
from tradingagents.gold_opening_failure import OUT, NY, LONDON
from tradingagents.gold_minutes import raw_minutes


def clocks(wall):
    ny = wall.tz_localize(NY, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    legacy = wall.tz_localize(LONDON, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")+pd.Timedelta(hours=5)
    return {"legacy":legacy, "ny":ny}


def events():
    cal = pd.read_csv("../calendar.csv",usecols=["Currency","Impact","DateTime"])
    dates = cal.loc[(cal.Currency=="USD") & (cal.Impact=="High Impact Expected"),"DateTime"]
    ny = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).tz_convert(NY)
    return ny[(ny.year>=2017)&(ny.year<=2020)&(ny.hour==8)&(ny.minute==30)].unique().sort_values()


def labels(idx):
    ans = pd.DataFrame(index=idx)
    ans["half"] = idx.year>=2019
    c = clocks(idx.tz_localize(None))
    ans["divergent"] = c["legacy"]!=c["ny"]
    return ans


def audit():
    m = raw_minutes(range(2017,2021))
    wall = pd.DatetimeIndex(pd.to_datetime(m.t, format="%Y%m%d %H%M%S"))
    days = pd.bdate_range("2017-01-01","2020-12-31",tz=NY)
    breaks = labels(days[days.day_of_week<4]+pd.Timedelta(hours=17))
    news = labels(events())
    for key,idx in clocks(wall).items():
        series = pd.Series((m.high-m.low).to_numpy(),index=idx)
        series = series[~idx.isna() & ~idx.duplicated(keep=False)]
        counts = series.groupby(series.index.floor("h")).size()
        for h in (16,17,19):
            breaks[f"{key}_{h}"] = counts.reindex(
                breaks.index.tz_convert("UTC")+pd.Timedelta(hours=h-17),fill_value=0).to_numpy()
        for lag in (-60,0,60):
            news[f"{key}_{lag}"] = series.reindex(
                news.index.tz_convert("UTC")+pd.Timedelta(minutes=lag)).to_numpy()
    breaks["valid"] = breaks[["legacy_16","legacy_19","ny_16","ny_19"]].min(axis=1)>=45
    news["valid"] = news.notna().all(axis=1)
    for name,table in (("break",breaks),("event",news)):
        table.to_csv(OUT/f"015_{name}.csv",index_label="NY")
        group = table[table.valid].groupby(["half","divergent"])
        total = table.groupby(["half","divergent"]).size()
        stats = group.median().drop(columns="valid").reindex(total.index)
        stats["n"] = group.size().reindex(total.index,fill_value=0)
        stats["total"] = total
        stats.to_csv(OUT/f"015_{name}_summary.csv")
        print(stats.to_string())


if __name__=="__main__":
    audit()
