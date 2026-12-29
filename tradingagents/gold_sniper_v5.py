"""Gold Sniper V5. Offline, M5 execution, closed D1/W1 filters."""
from dataclasses import replace,dataclass
from datetime import timedelta
from itertools import product
import json
from pathlib import Path

import pandas as pd
import numpy as np

from tradingagents.gold_sniper_v4 import (
    ROOT, Research, Variant, calendar_days, thai_time, build_replay, stats,
    bootstrap,daily_factors,NY,prices)
from tradingagents.gold_sniper_guard import weekend

OUT=Path("../../outputs/SniperV5")
PERIODS={"A":("2013-01-01","2017-01-01",48,"reserve_m5.csv"),
         "B":("2017-01-01","2021-01-01",48,"holdout_m5.csv"),
         "C":("2021-01-01","2025-04-01",51,None),
         "New":("2026-01-01","2026-12-01",11,"m5.npy"),
         "Older":("2010-01-01","2013-01-01",36,"early_m5.csv")}
FAMILIES={"Selective":{"Strong","Rebound","PrevDay"},
          "Range":{"PrevDay","NY","London","AsiaRange"},
          "Pull":{"Strong","Reset","Rebound","Reclaim"},
          "Mixed":{"Strong","Reset","Rebound","PrevDay","NY"}}


@dataclass(frozen=True)
class Setup:
    family:str
    regime:str
    exit:str
    bp:int
    tight:bool=False

    @property
    def tag(self):
        return f"{self.family}-{self.regime}-{self.exit}-{self.bp}" + ("-1bar" if self.tight else "")


GRID=[Setup(*v) for v in product(FAMILIES,("daily","weekly","agree","expansion"),("trend","atr"),(50,75))]
CONTROL=Setup("Selective","none","trend",75)
ROUND2=[Setup(f,g,"trend",b,t) for f,g,b,t in product(FAMILIES,("drive","turn","expand"),(50,75),(False,True))]


def new_calendar():
    df=pd.read_csv(ROOT/"calendar_extra.csv")
    events=df[(df.currency=="USD")&(df.impact=="High")]
    times=pd.to_datetime(events.date,format="%a %b %d %Y",utc=True)
    if set(times.dt.month)!=set(range(1,13)):
        raise ValueError("Missing month of news")
    blocked=set()
    for d,t in zip(times,events.time):
        if isinstance(t,str) and ":" in t:
            hour,minute=map(int,t.split(":"))
            blocked.add((d+pd.Timedelta(hours=hour+7,minutes=minute)).date())
        else:
            blocked.update([d.date(),d.date()+timedelta(days=1)])
    return {str(d.date()):"HIGH" if d.date() in blocked else "CLEAR"
            for d in pd.date_range("2026-01-01","2026-11-30")}


def load(period):
    start,end,months,f=PERIODS[period]
    if period=="New":
        df=pd.DataFrame(np.load(ROOT/f))
        df.index=pd.DatetimeIndex([thai_time(t) for t in df.time]).tz_convert("UTC")
        x=df[["open","high","low","close","tick_volume"]].rename(columns={"tick_volume":"vol"})
        cal=new_calendar()
    else:
        x=prices() if not f else pd.read_csv(ROOT/f,index_col=0,parse_dates=True)
        x=x.loc[str(int(start[:4])-1)+"-11":]
        cal=calendar_days(Path("../calendar.csv"),start,end)
    assert x.index.is_unique and x.index.is_monotonic_increasing
    assert np.isfinite(x.to_numpy()).all() and (x.low>0).all() and (x.vol>0).all()
    assert (x.low<=x[["open","close"]].min(axis=1)).all() and (x.high>=x[["open","close"]].max(axis=1)).all()
    assert x.index.min()<pd.Timestamp(start,tz="UTC")-pd.Timedelta(days=40)
    assert x.index.max()>pd.Timestamp(end,tz="UTC")-pd.Timedelta(days=5)
    return x,cal,start,end


def features(x):
    # Shift the exchange label to midnight, then publish only on a later day/week.
    y=x.copy()
    y.index=y.index.tz_convert(NY).tz_localize(None)+pd.Timedelta(hours=7)
    days=y.groupby(y.index.normalize()).agg({"high":"max","low":"min","close":"last"})
    c=days.close
    atr=pd.concat([days.high-days.low,(days.high-c.shift()).abs(),
                   (days.low-c.shift()).abs()],axis=1).max(axis=1)
    ema=c.ewm(span=20,adjust=False,min_periods=20).mean()
    direction=np.sign(c-ema).where(np.sign(ema.diff(3))==np.sign(c-ema),0.)
    ratio=atr.rolling(5).mean()/atr.rolling(20).mean()
    week=c.groupby(c.index.to_period("W-SUN")).last()
    wd=np.sign(week-week.rolling(8).mean()).shift(1)
    wk=wd.reindex(c.index.to_period("W-SUN")).to_numpy()
    efficiency=c.diff(10)/c.diff().abs().rolling(10).sum().replace(0,np.nan)
    impulse=c.diff(3)/atr.rolling(20).mean()
    return {date.date():(day,weekval,vol,eff,move) for date,day,weekval,vol,eff,move in
            zip(c.index,direction.shift(1),wk,ratio.shift(1),efficiency.shift(1),impulse.shift(1))}


def regime_ok(regime,side,f):
    day,week,vol,eff,move=f
    if regime=="none":
        return True
    if not side or not np.isfinite(vol) or not .65<=vol<=1.65:
        return False
    return {"drive":side*eff>=.25 and side*move>.4,
            "turn":side==week and side*move<=0 and side*move>=-1.5,
            "expand":side*move>.5 and vol>=.95,
            "daily":side==day,"weekly":side==week,"agree":side==day==week,
            "expansion":vol>=1 and side in (day,week)}[regime]


def data(period):
    dataset=load(period)
    feat=features(dataset[0])
    seq,cal=build_replay(extra=2,dataset=dataset)
    for s in seq:
        if weekend(s.now):
            s.blocked=True
        if s.signal["pullback"]:
            s.signal["regime"]=feat[s.server_day]
            prev=dataset[0].loc[s.now-timedelta(minutes=5)]
            s.signal["tight"]=round(prev.low if s.signal["side"]==1 else prev.high,2)
    print(period,len(seq),sum(v=="HIGH" for v in cal.values()),flush=True)
    return seq,cal


def select(seq,setup):
    live=0
    result=[]
    last=None
    for s in seq:
        g=s.signal
        ok=(g["pullback"] and not s.blocked and not FAMILIES[setup.family].isdisjoint(g["ideas"])
            and regime_ok(setup.regime,g["side"],g["regime"]))
        if ok or live or last!=s.now.date() or s is seq[-1]:
            # Use the existing offline engine with a single filtered stream.
            if g["pullback"]:
                swing=g["tight"] if setup.tight else g["swing"]
                result.append(replace(s,signal=dict(g,swing=swing,pullback=ok,ideas=("Strong",) if ok else ())))
            else:
                result.append(s)
        last=s.now.date()
        if s.blocked or live!=g["side"]:
            live=0
        if ok:
            live=g["side"]
    return result


def replay(steps,cal,v,stress,months):
    e=Research(Variant("Strong","M5",v.exit,v.bp),cal,stress)
    e.book=replace(e.book,drawdown_limit=.14)
    r=e.run(steps)
    r.update(stats(e.log))
    r["cagr"]=100*((r["ending_usd"]/500)**(12/months)-1)
    r["target"]=r["cagr"]>=20 and r["max_dd_pct"]<=15 and (r["payout"] or 0)>8
    return e,r


def screening():
    rows=[]
    for period in ("C","A","B"):
        seq,cal=data(period)
        for family,regime in product(FAMILIES,("daily","weekly","agree","expansion")):
            part=select(seq,Setup(family,regime,"trend",50))
            for ex,bp in product(("trend","atr"),(50,75)):
                v=Setup(family,regime,ex,bp)
                for stress in (False,True):
                    e,r=replay(part,cal,v,stress,PERIODS[period][2])
                    rows.append(dict(label=v.tag,period=period,cost="stress" if stress else "base",**r))
        pd.DataFrame(rows).to_csv(OUT/"screen.csv",index=False,float_format="%.8f")
        print("screened",period,flush=True)


def second():
    rows=[]
    for period in ("C","A","B"):
        seq,cal=data(period)
        for v in ROUND2+[CONTROL]:
            part=select(seq,v)
            for stress in (False,True):
                e,r=replay(part,cal,v,stress,PERIODS[period][2])
                rows.append(dict(label=v.tag,period=period,cost="stress" if stress else "base",**r))
        pd.DataFrame(rows).to_csv(OUT/"round2.csv",index=False,float_format="%.8f")
        print("screened",period,flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    screening()
    second()

