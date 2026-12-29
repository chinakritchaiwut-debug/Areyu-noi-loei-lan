"""Offline fixed daily breakout experiment and file-only replay."""
import sys
from dataclasses import replace
from datetime import timedelta
import numpy as np
import pandas as pd
from tradingagents.gold_opening_failure import OUT, load, THAI, NY, Step, Engine, SPEC, Rule, stats, news_gate
from tradingagents.gold_v2 import bootstrap, daily_factors


def candidates(x):
    local=x.index.tz_convert(NY)
    session=(local.tz_localize(None)+pd.Timedelta(hours=7)).normalize()
    days=x.groupby(session).agg({"high":"max","low":"min","close":"last","vol":"size"})
    span=days.high-days.low
    days["narrow"]=(span==span.rolling(7).min()) & (days.vol.rolling(7).min()>=240)
    days["trend"]=np.sign(days.close.diff(5))
    features=days.shift().reindex(session).set_axis(x.index)
    close=x.close
    prev=close.shift()
    tr=pd.concat([x.high-x.low,(x.high-prev).abs(),(x.low-prev).abs()],axis=1).max(axis=1)
    crossed=((close>features.high)&(prev<=features.high)).astype(int)-((close<features.low)&(prev>=features.low)).astype(int)
    valid=(local.hour>=8)&(local.hour<14)&(features.vol>=240)
    side=crossed.where(valid,0)
    first=side.abs().groupby(session).cumsum()==1
    side=side.where(first,0)
    swing=x.low.where(side==1,x.high)
    nr=side.where((features.narrow==True)&(features.trend==side),0)
    stop=nr*np.minimum(nr*swing,nr*close-1.5*tr.rolling(12).mean())
    return pd.DataFrame(dict(side=side,swing=swing,nr=nr,stop=stop.round(2))).shift(1).fillna(0)


def build(x,cal,start,end):
    assert x.index.is_monotonic_increasing and x.index.is_unique
    assert np.isfinite(x.to_numpy()).all() and (x.vol>0).all() and (x.low>0).all()
    assert (x.low<=x[["open","close"]].min(axis=1)).all() and (x.high>=x[["open","close"]].max(axis=1)).all()
    c=candidates(x)
    streams={"fixed":[],"nr7":[]}
    active={}
    last=None
    for row,signal in zip(x.itertuples(name=None),c.itertuples(index=False,name=None)):
        at=row[0].to_pydatetime().astimezone(THAI)
        if not start<=str(at.date())<end:
            continue
        now=at.astimezone(NY)
        minute=now.hour*60+now.minute
        first=not last or last.date()!=at.date()
        gap=not last or at-last!=timedelta(minutes=5)
        last=at
        if not first and not active and not signal[0]:
            continue
        blocked=(minute<480 or minute>=(900 if now.weekday()==4 else 945)
                 or news_gate(at,cal) is not None)
        for k,(name,seq) in enumerate(streams.items()):
            side,swing=signal[2*k:2*k+2]
            enter=bool(side and not blocked and not gap)
            if enter:
                active[name]=int(side)
            if first or name in active:
                if seq and gap and news_gate(seq[-1].now,cal,at):
                    seq[-1].blocked=True
                sig=dict(side=active.get(name,0),pullback=enter,swing=swing)
                seq.append(Step(at,(now+timedelta(hours=7)).date(),row[1:],.15,sig,blocked))
            if blocked:
                active.pop(name,None)
    return streams


def run(x,cal,start,end,months,prefix,builder=build):
    summary,logs,quarters,mc=[],[],[],[]
    for name,steps in builder(x,cal,start,end).items():
        for stress in (False,True):
            engine=Engine("daily",Rule(50),SPEC,cal,stress)
            engine.book=replace(engine.book,drawdown_limit=.14)
            r=engine.run(steps)
            key=dict(model=name,stress=stress)
            summary.append(dict(**key,**r,**stats(engine.log),cagr=100*((r["ending_usd"]/500)**(12/months)-1)))
            assert all(t["initial"]<=t["budget"]+1e-6 for t in engine.log)
            logs.extend({**key,**t} for t in engine.log)
            equity=pd.Series(engine.daily)
            equity.index=pd.DatetimeIndex(equity.index)
            previous=500
            for dt,value in equity.resample("QE").last().items():
                quarters.append(dict(**key,quarter=str(dt.to_period("Q")),equity=value,net=value-previous))
                previous=value
            for block in (5,20):
                ret,dd=bootstrap(daily_factors(engine),block)
                mc.append(dict(**key,block=block,paths=len(ret),loss_pct=100*np.mean(ret<0),
                               dd15_pct=100*np.mean(dd>=15),dd95=np.percentile(dd,95)))
    for suffix,rows in [("",summary),("_trades",logs),("_quarter",quarters),("_mc",mc)]:
        pd.DataFrame(rows).to_csv(OUT/(prefix+suffix+".csv"),index=False)
    print(pd.DataFrame(summary)[["model","stress","trades","net_usd","cagr","max_dd_pct","payout","below_minimum","last_exit","net_ex_top2"]].to_string(index=False))


def forward_inputs(folder,as_of=None):
    x=pd.read_csv(folder/"bars.csv",index_col="time",parse_dates=True)
    idx=x.index
    if (x.empty or not isinstance(idx,pd.DatetimeIndex) or str(idx.tz)!="UTC"
            or not idx.is_unique or not idx.is_monotonic_increasing or not idx.equals(idx.floor("5min"))):
        raise ValueError("Expected ordered, unique UTC M5 timestamps")
    now=pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    if idx[-1]+pd.Timedelta(minutes=5)>now:
        raise ValueError("Future or incomplete bar")
    x=x[["open","high","low","close","vol"]].astype(float)
    if (not np.isfinite(x.to_numpy()).all() or (x<=0).any().any()
            or (x.high<x[["open","close"]].max(axis=1)).any()
            or (x.low>x[["open","close"]].min(axis=1)).any()):
        raise ValueError("Invalid price or volume")
    news=pd.read_csv(folder/"news.csv",dtype=str)
    if news.date.duplicated().any() or not news.status.isin(["HIGH","CLEAR"]).all():
        raise ValueError("Ambiguous calendar")
    cal=news.set_index("date").status.to_dict()
    cutoff=x.index[-1].tz_convert(THAI).tz_localize(None).to_period("M")
    start="2027-01-01"
    end=str(cutoff.start_time.date())
    months=cutoff.ordinal-pd.Period("2027-01",freq="M").ordinal
    required=pd.date_range(start,end,inclusive="left")
    if months<1 or x.index[0]>pd.Timestamp("2026-12-10",tz="UTC") or any(cal.get(str(d.date())) not in ("HIGH","CLEAR") for d in required):
        raise ValueError("Incomplete forward inputs")
    boundary=cutoff.start_time.tz_localize(THAI).tz_convert("UTC")
    grid=pd.date_range(max(idx[0],pd.Timestamp("2026-12-01",tz="UTC")),boundary,
                       freq="5min",inclusive="left")
    local=grid.tz_convert(NY)
    active=((local.dayofweek<5)&(local.hour<17)) | (
        (local.dayofweek!=4)&(local.dayofweek!=5)&(local.hour>=18))
    missing=grid[active].difference(idx)
    closures=folder/"closures.csv"
    if closures.exists():
        for row in pd.read_csv(closures,dtype=str).itertuples(index=False):
            a,b=pd.Timestamp(row.start),pd.Timestamp(row.end)
            if (str(a.tz)!="UTC" or str(b.tz)!="UTC" or not a<b or b-a>pd.Timedelta(days=2)
                    or not isinstance(row.source,str) or not row.source.strip()
                    or ((idx>=a)&(idx<b)).any()):
                raise ValueError("Invalid documented closure")
            missing=missing[(missing<a)|(missing>=b)]
    if len(missing):
        raise ValueError(f"{len(missing)} missing M5 bars, first {missing[0]}")
    return x,cal,start,end,months


def forward():
    run(*forward_inputs(OUT/"forward"),"002_forward")


if __name__=="__main__":
    if "--forward" in sys.argv:
        forward()
    else:
        run(*load("C"),51,"002")

