from dataclasses import replace
from datetime import datetime,timedelta
import pandas as pd
import pytest
from tradingagents.gold_sniper_v3 import RegimeEngine,Policy,annotate,classify,qualified
from tradingagents.gold_strategy import Book,THAI
from tradingagents.gold_backtest import Step


def sample():
    at=datetime(2024,4,2,13,tzinfo=THAI)
    return Step(at,at.date(),(2000,2000,2000,2000,5),.15,
                dict(pullback=True,side=1,sniper=1998,sync=1997,features=(25,1,.25)),False)


def engine():
    return RegimeEngine("V3",Policy(),dict(ounces=100),{})


def test_floor_and_lock():
    b=Book(drawdown_limit=.15)
    assert b.peak_floor==425 and not b.mark(425.01).drawdown_locked
    assert b.mark(425).mark(500,new_day=True).drawdown_locked
    assert b.mark(600).peak_floor==510
    with pytest.raises(ValueError):
        _=Book(drawdown_limit=.3).peak_floor


def test_intrabar_guard():
    from tradingagents.gold_strategy import Position
    from tradingagents.gold_backtest import Trade
    e=engine()
    e.spread=.15
    e.now=sample().now
    e.book=replace(e.book,peak=580)
    p=Position(1,2000,1980,.01,.16)
    t=Trade(e.now,p,.01,2000,None)
    t.risk=t.budget=2
    t.be=False
    t.route="sniper"
    t.bp=50
    e.trades.append(t)
    e.move(2000,1981)
    assert e.book.drawdown_locked and e.cash==pytest.approx(493)
    assert e.log[-1]["reason"]=="risk_limit"


@pytest.mark.parametrize("side",[-1,1])
def test_regime_rules(side):
    assert classify((25,1,.25*side),side,25)=="strong"
    assert classify((22,1,.25*side),side,25)=="normal"
    assert classify((15,1,.25*side),side,25)=="sideways"
    assert classify((25,1,-.25*side),side,25)=="sideways"
    for v in (.5,1.81):
        assert classify((35,v,.25*side),side,25)=="volatility"


def test_no_future_feature_and_route():
    s=sample()
    e=engine()
    ta=pd.DataFrame([(20,1,.5),(31,.9,.4)],index=[s.now,s.now+timedelta(hours=1)])
    annotate([s],ta)
    assert e.decision_step(s).signal["swing"]==1997 and e.method=="kijun"
    assert e.decision_step(sample()).signal["swing"]==1998 and e.method=="trend"
    assert not e.decision_step(replace(s,blocked=True)).signal["pullback"]


def test_pause_and_reduced_risk():
    e=engine()
    s=sample()
    e.book=e.book.mark(460)
    e.resume=s.now+timedelta(hours=48)
    assert not e.decision_step(s).signal["pullback"]
    s.now=e.resume
    s.signal["features"]=(20,1,.2)
    assert not e.decision_step(s).signal["pullback"]
    s.signal["features"]=(28,1,.2)
    assert e.decision_step(s).signal["pullback"] and e.risk==.0025


def test_walk_conditions():
    x=dict(wins=3,payout=8.1,net_usd=10,max_dd_pct=15)
    assert qualified(x,x)
    for k,v in [("wins",2),("payout",8),("net_usd",0),("max_dd_pct",15.1)]:
        assert not qualified(x,dict(x,**{k:v}))
