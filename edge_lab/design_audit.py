"""043. No price columns or strategy signals."""
import math
import numpy as np
import pandas as pd
from .data import DATA, OUT, THAI
from .efficient_turn import verify


def complete_probabilities(p):
    # Condition on including the newest date in a uniform k-subset.
    result = np.zeros(len(p)+1)
    result[0] = 1.
    for n, value in enumerate(p,1):
        weight = np.arange(1,n+1)/n
        result[1:n+1] = (1-weight)*result[1:n+1] + weight*value*result[:n]
    return result


def coverage(present):
    # 204 slots from 07:00 through 23:55. 168 possible starts.
    ready = np.logical_and.accumulate(present,axis=1)[:,24:192]
    full = np.lib.stride_tricks.sliding_window_view(present[:,24:],13,axis=1).all(axis=2)
    return ready.sum(axis=1), (ready & full).sum(axis=1)


def daily(feed):
    if feed=="MT5":
        dates = pd.bdate_range("2026-01-01","2026-12-01",inclusive="left")
        sources = ["nativeM5"]
    else:
        dates = pd.bdate_range("2019-01-01","2025-01-01",inclusive="left")
        sources = [f"m1_{y}" for y in range(2019,2025)]
    cal = pd.read_csv(DATA/"news.csv",index_col=0).status
    dates = dates[cal.loc[dates.strftime("%Y-%m-%d")].eq("CLEAR").to_numpy()]
    stamps = pd.concat([pd.read_parquet(DATA/feed/f"{s}_M5.parquet",columns=[]) for s in sources])
    verify(stamps,feed)
    grid = dates.tz_localize(THAI).repeat(204)+pd.to_timedelta(np.tile(np.arange(84,288)*5,len(dates)),unit="min")
    ready, full = coverage(grid.tz_convert("UTC").isin(stamps.index).reshape(-1,204))
    return pd.DataFrame(dict(feed=feed,day=dates,ready=ready,full=full))


def simulate(p,n,rng):
    count = 0
    for _ in range(100):
        ids = np.argpartition(rng.random((100,len(p))),n-1,axis=1)[:,:n]
        count += (rng.random(ids.shape)<p[ids]).all(axis=1).sum()
    return count/10000


def run():
    folder = OUT/"043"
    rows = []
    days = pd.concat([daily(f) for f in ("MT5","legacy")],ignore_index=True)
    for feed,g in days.groupby("feed"):
        a = g[g.ready>0]
        p = (a.full/a.ready).to_numpy()
        q = a.day.dt.to_period("Q").nunique()
        exact = complete_probabilities(p)
        rng = np.random.default_rng(4301)
        for fraction in (.25,.5,1.):
            n = math.ceil(len(p)*fraction)
            rows.append(dict(feed=feed,dates=len(p),quarters=q,sign_floor=2.**(-q),
                min_quarters=math.ceil(math.log2(24/.05)),fraction=fraction,n=n,
                expected_gaps=n*(1-p.mean()),zero_gap=exact[n],mc=simulate(p,n,rng),
                feasible=2.**(-q)<=.05/24 and exact[n]>=.5))
    summary = pd.DataFrame(rows)
    summary.to_csv(folder/"summary.csv",mode="x",index=False)
    days.to_parquet(folder/"days.parquet",index=False)
    days.assign(eligible=days.ready.gt(0),year=days.day.dt.year).groupby(["feed","year"]).agg(
        clear=("day","size"),eligible=("eligible","sum"),ready=("ready","sum"),full=("full","sum")
    ).to_csv(folder/"annual.csv")
    print(summary.to_string(index=False))


if __name__=="__main__":
    run()
