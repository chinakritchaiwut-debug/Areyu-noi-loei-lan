"""050. Local-clock overlap reversal on closed bars."""
import numpy as np
import pandas as pd
from .signals import clock, NY, LONDON
from .expansion import run, OUT


def anchor(x):
    return (clock(x.index,NY)==510) & x.session.eq("overlap")


def signal(x,k):
    drift = x.close.shift(3)-x.close.shift(11)
    reversal = x.close.shift()-x.close.shift(3)
    ok = (drift*reversal<0)&(100*reversal.abs()+1e-9>=k*drift.abs())
    return np.sign(reversal).where(ok & x.ready & anchor(x),0).astype(int)


def audit_clock():
    file = OUT/"050"/"signals.parquet"
    m = pd.read_parquet(file)
    if m.empty:
        return
    times = pd.DatetimeIndex(m.time)
    assert (clock(times,NY)==510).all()
    m["offset_hours"] = (clock(times,LONDON)-510)/60
    assert m.offset_hours.isin([4,5]).all()
    paired = m[m.status=="paired"].explode("controls")
    controls = pd.DatetimeIndex(pd.to_datetime(paired.controls,utc=True))
    assert (clock(controls,NY)==510).all()
    assert (controls.hour==pd.DatetimeIndex(paired.time).hour).all()
    m.groupby(["feed","family","offset_hours","status"]).size().rename("n").to_csv(
        OUT/"050"/"clock.csv",mode="x")


if __name__=="__main__":
    run("050",signal,(40,50,60),"OT",anchor)
    audit_clock()
