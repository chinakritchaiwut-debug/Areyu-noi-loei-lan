from datetime import datetime,timedelta
import pytest
from tradingagents.gold_backtest import Step
from tradingagents.gold_sniper_v4 import Variant,Research,GRID,MORE,MIXED,evaluate
from tradingagents.gold_strategy import THAI

AT=datetime(2024,4,2,12,tzinfo=THAI)
CAL={"2024-04-02":"CLEAR"}


def sample(i,price,side=1):
    when=AT+timedelta(minutes=5*i)
    g=dict(pullback=i==0,side=side,swing=2000-side*2,micro=2000-side,
           atr=1,ideas=("Rebound",) if i==0 else ())
    return Step(when,when.date(),(price,price,price,price,5),.15,g,False)


def test_variants():
    assert len(set(GRID+MORE+MIXED))==144


@pytest.mark.parametrize("direction",[-1,1])
def test_micro_stop_and_stress(direction):
    e=Research(Variant("Selective","hybrid","trend",75),CAL)
    s=sample(0,2000,direction)
    assert e.decision_step(s).signal["swing"]==s.signal["micro"]
    s.signal["ideas"]=("Strong",)
    assert e.decision_step(s).signal["swing"]==s.signal["swing"]
    s.signal["ideas"]=("Reset",)
    assert not e.decision_step(s).signal["pullback"]


@pytest.mark.parametrize("direction",[-1,1])
def test_lock_before_add(direction):
    v=Variant("Rebound","M5","add",75)
    seq=[sample(i,2000+direction*k,direction) for i,k in enumerate([0,5,5,5,5])]
    e,r=evaluate(v,seq,CAL,False,1)
    assert r["trades"]==2 and sum(x["added"] for x in e.log)==1
    assert e.log[0]["net"]>0 and e.log[1]["lots"]<=e.log[0]["lots"]
    seq=[sample(i,2000+direction*k,direction) for i,k in enumerate([0,-1,-1,-1])]
    assert evaluate(v,seq,CAL,False,1)[1]["trades"]==1


def test_no_signal_during_pause_or_news():
    e=Research(Variant("Selective","hybrid","trend",75),CAL)
    s=sample(0,2000)
    e.pause=AT+timedelta(hours=48)
    assert not e.decision_step(s).signal["pullback"]
    e.pause=None
    s.blocked=True
    assert not e.decision_step(s).signal["pullback"]


def test_weekend_window_in_ny():
    from tradingagents.gold_sniper_guard import weekend,NY
    fri=datetime(2024,6,7,15,tzinfo=NY)
    assert not weekend(fri-timedelta(minutes=5))
    assert weekend(fri) and weekend(fri+timedelta(days=1))
    assert not weekend(fri+timedelta(days=2,hours=3))
