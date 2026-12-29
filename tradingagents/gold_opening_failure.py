"""Pre-registered round 001. Offline only."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import pandas as pd
from tradingagents.gold_sniper_v5 import load, PERIODS
from tradingagents.gold_sniper_v4 import Step, SPEC, Engine, Rule, stats, news_gate, NY, LONDON
from tradingagents.gold_strategy import THAI
from tradingagents.gold_sniper_guard import weekend

OUT=Path("../../outputs/Research")


def failure(high,low,bar):
    _,h,l,c,_=bar
    if low<c<high and (h>high)!=(l<low):
        return (-1,h) if h>high else (1,l)
    return 0,None


def setup(x,zone,cal,start,end):
    seq=[]
    day=last=prior=None
    for ts,*row in x.itertuples(name=None):
        at=ts.to_pydatetime().astimezone(THAI)
        if not start<=str(at.date())<end:
            continue
        local=at.astimezone(zone)
        mins=local.hour*60+local.minute
        if day!=local.date():
            day=local.date()
            initial=[]
            direction=0
            attempted=False
        first=last is None or at.date()!=last.date()
        if 480<=mins<540:
            initial.append(row)
        signal=False
        swing=None
        if (545<=mins<=660 and not attempted and len(initial)==12
                and last and at-last==timedelta(minutes=5)):
            direction,swing=failure(max(b[1] for b in initial),min(b[2] for b in initial),prior)
            signal=attempted=bool(direction)
        if first or direction or 960<=mins<965 or (seq and seq[-1].signal["side"] and not seq[-1].blocked):
            blocked=mins>=960 or mins<480 or weekend(at) or news_gate(at,cal) is not None
            seq.append(Step(at,(at.astimezone(NY)+timedelta(hours=7)).date(),tuple(row),.15,
                            dict(side=direction,pullback=signal and not blocked,swing=swing),blocked))
        if mins>=960:
            direction=0
        prior,last=row,at
    for a,b in zip(seq,seq[1:]):
        if b.now-a.now>timedelta(minutes=5) and news_gate(a.now,cal,b.now):
            a.blocked=True
    return seq


def study():
    x,cal,start,end=load("C")
    rows,logs=[],[]
    for zone in (LONDON,NY):
        steps=setup(x,zone,cal,start,end)
        for stress in (False,True):
            e=Engine("Range",Rule(50),SPEC,cal,stress)
            e.book=replace(e.book,drawdown_limit=.14)
            r=e.run(steps)
            p=dict(zone=str(zone),stress=stress)
            assert all(t["initial"]<=t["budget"]+1e-6 for t in e.log)
            logs.extend({**p,**t} for t in e.log)
            rows.append(dict(**p,**r,**stats(e.log),cagr=100*((r["ending_usd"]/500)**(12/PERIODS["C"][2])-1)))
    pd.DataFrame(rows).to_csv(OUT/"001.csv",index=False)
    pd.DataFrame(logs).to_csv(OUT/"001_trades.csv",index=False)
    print(pd.DataFrame(rows)[["zone","stress","trades","net_usd","cagr","max_dd_pct","payout"]].to_string(index=False))


if __name__=="__main__":
    study()
