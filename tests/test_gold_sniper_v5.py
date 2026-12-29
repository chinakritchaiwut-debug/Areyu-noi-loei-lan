from datetime import timedelta
import pandas as pd
import numpy as np
import pytest
from tradingagents.gold_sniper_v5 import (
    GRID,ROUND2,features,regime_ok,new_calendar,CONTROL,select,NY
)
from tradingagents.gold_backtest import Step


def test_grid_and_guards():
    assert len(set(GRID+ROUND2))==112
    assert not regime_ok("daily",1,(1,1,1.8,.7,1.5))
    assert not regime_ok("weekly",1,(1,np.nan,1,.7,1.5))
    assert regime_ok("agree",-1,(-1,-1,1,-.5,-2))
    assert not regime_ok("agree",-1,(-1,1,1,-.5,-2))
    assert regime_ok("turn",1,(1,1,1,.4,-.7))
    assert regime_ok("drive",-1,(-1,-1,1,-.7,-.5))


def test_daily_weekly_features_do_not_peek():
    idx=pd.date_range("2022-01-03",periods=90,freq="B",tz="UTC")
    c=np.arange(100,190,dtype=float)
    bars=pd.DataFrame(dict(close=c,high=c+1,low=c-1),index=idx)
    before=features(bars)
    bars.loc[idx[-2]:,["close","high"]]=500
    after=features(bars)
    assert before[idx[-2].date()]==after[idx[-2].date()]
    assert before[idx[-1].date()]!=after[idx[-1].date()]


def test_thai_news_rollover():
    cal=new_calendar()
    assert len(cal)==334
    assert cal["2026-01-29"]=="HIGH"
    assert cal["2026-11-03"]==cal["2026-11-04"]=="HIGH"
    assert cal["2026-01-09"]=="HIGH"


def test_selection_keeps_exit_bars():
    t=pd.Timestamp("2024-02-02T00:00:00Z")
    seq=[]
    for i,side in enumerate([1,1,1,0,0]):
        at=t+timedelta(minutes=5*i)
        g=dict(pullback=i==1,side=side,ideas=("Strong",),swing=99,regime=(1,1,1,.5,1))
        seq.append(Step(at,at.date(),(100,101,99,100,5),.15,g,False))
    assert [s.now for s in select(seq,CONTROL)]==[s.now for s in seq]
    assert seq[1].signal["pullback"] and seq[1].signal["swing"]==99


def test_wait_for_affordable_open_and_cancel_on_stop_touch():
    from tradingagents.gold_sniper_wait import Wait
    from tradingagents.gold_sniper_v5 import Setup
    at=pd.Timestamp("2024-02-01T12:00:00+07:00")
    v=Setup("Mixed","expansion","trend",75)
    for low,expected in [(1998,1),(1994,0)]:
        seq=[]
        for i,p in enumerate([2000,1997,1998]):
            now=at+timedelta(minutes=i*5)
            g=dict(pullback=i==0,side=1,ideas=("Strong",) if not i else (),swing=1995 if not i else None)
            seq.append(Step(now,now.date(),(p,p,low if not i else p,p,5),.15,g,False))
        e=Wait(v,{"2024-02-01":"CLEAR"},False,3)
        assert e.run(seq)["trades"]==expected
        if expected:
            assert e.log[0]["delay"]==1 and e.log[0]["initial"]<=3.75
