"""Offline audit of the time grid in 007. No price filling."""
import numpy as np
import pandas as pd
from tradingagents.gold_minutes import raw_minutes
from tradingagents.gold_opening_failure import OUT, load, LONDON


def compare(grid, minutes, bars):
    fields = ["open", "high", "low", "close"]
    assert minutes.index.is_unique and minutes.index.is_monotonic_increasing
    assert (minutes.index == minutes.index.floor("min")).all()
    groups = minutes.groupby(minutes.index.floor("5min"))
    raw = groups.agg(dict(open="first", high="max", low="min", close="last"))
    count = groups.size().reindex(grid, fill_value=0)
    present = grid.isin(bars.index)
    same = np.isclose(raw.reindex(grid)[fields], bars.reindex(grid)[fields],
                      rtol=0, atol=1e-8).all(axis=1)
    reason = np.select([present & ((count!=5) | ~same), present, count==5, count==0],
                       ["mismatch", "ok", "omitted", "empty"], default="partial")
    return pd.DataFrame(dict(minutes=count, reason=reason))


def audit():
    x, cal, start, end = load("C")
    days = pd.read_csv(OUT/"007_days.csv").set_index("day")
    assert list(days.index)==list(pd.bdate_range(start,end,inclusive="left").strftime("%Y-%m-%d"))
    eligible = days[days.status!="blocked"]
    assert all((cal.get(d)=="CLEAR") == (d in eligible.index) for d in days.index)
    opens = pd.to_datetime(eligible.index).tz_localize(LONDON)+pd.Timedelta(hours=8)
    grid = opens.repeat(85)+pd.to_timedelta(np.tile(np.arange(85)*5,len(opens)),unit="min")
    frame = compare(grid.tz_convert("UTC"), raw_minutes(range(2021,2026)), x)
    frame["london"] = grid
    frame["day"] = grid.strftime("%Y-%m-%d")
    frame["phase"] = np.where(grid.hour<10, "history", "outcome")
    frame["status"] = frame.day.map(days.status)
    gaps = frame[frame.reason!="ok"].copy()
    gaps["run"] = (gaps.index.to_series().diff()!=pd.Timedelta(minutes=5)).cumsum()
    gaps["run_minutes"] = 5*gaps.groupby("run").run.transform("size")
    gaps.to_csv(OUT/"008_gaps.csv", index_label="utc")
    report = frame.groupby(["status","phase","reason"]).agg(
        bars=("reason","size"), days=("day","nunique"), minutes=("minutes","sum"))
    report.to_csv(OUT/"008.csv")
    print(report, len(frame), gaps.run.nunique(), gaps.run_minutes.max())
    print(gaps.groupby([gaps.london.dt.year,gaps.reason]).size())
    assert not gaps.reason.isin(["mismatch","omitted"]).any()
    assert set(gaps.day)==set(eligible.index[eligible.status.str.startswith("missing")])


if __name__=="__main__":
    audit()
