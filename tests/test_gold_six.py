from datetime import datetime, timedelta

import pytest

from tradingagents.gold_backtest import Step
from tradingagents.gold_strategy import THAI
from tradingagents.gold_six import entries, execute

SPEC = dict(ounces=100, tick=.01, min_lot=.01, step=.01, max_lot=100,
            min_stop=0, margin_rate=.01, point=.01, long=-50, short=30, triple=3)
START = datetime(2024, 1, 3, 12, tzinfo=THAI)
CAL={"2024-01-03":"CLEAR"}


def step(i,price,prev,side=1):
    at=START+timedelta(minutes=15*i)
    sig=dict(side=side,pullback=i==0,swing=2000-2*side,indicators={"M15":{"close":prev}})
    return Step(at,at.date(),(price,price,price,price,1),.08,sig,False)


@pytest.mark.parametrize("d",[1,-1])
def test_add_once_only_after_lock(d):
    last=2000+4.7*d
    seq=[step(0,2000,2000,d),step(1,last,2000,d),step(2,last,last,d),
         step(3,last,last,d),step(4,last,last,d)]
    sim,_=execute(seq,"Pyramid",SPEC,CAL,False)
    assert len(sim.log)==2 and sim.log[1]["added"]
    assert sim.log[0]["net"]>0 and sim.log[1]["lots"]<=sim.log[0]["lots"]


def test_no_average_down_or_reenter_after_gap_stop():
    for p in [1999,1995]:
        seq=[step(0,2000,2000),step(1,p,2000),step(2,p,p)]
        seq[1].signal["pullback"]=True
        sim,_=execute(seq,"Pyramid",SPEC,CAL,False)
        assert len(sim.log)==1 and not sim.log[0]["added"]


def test_sniper_needs_two_closed_bars():
    seq=[step(-1,2000,2000),step(0,2010,2000)]
    data={START-timedelta(minutes=10):(1998,1999,1997,1998),START:(2000,2100,1900,1999)}
    assert not entries(seq,data)["Sniper"][1].signal["pullback"]
    data[START-timedelta(minutes=5)]=(1998,2001,1998,2000)
    assert entries(seq,data)["Sniper"][1].signal["swing"]==1997
    seq[-1].blocked=True
    assert not entries(seq,data)["Sniper"][1].signal["pullback"]


def test_portfolio_one_choice_and_no_position_on_blackout():
    seq=[step(0,2000,2000),step(1,2000,2000)]
    seq[0].blocked=True
    assert not execute(entries(seq,{})["Portfolio"],"Portfolio",SPEC,CAL,False)[0].log
