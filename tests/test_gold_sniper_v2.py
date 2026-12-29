from datetime import datetime, timedelta
import pytest
from tradingagents.gold_backtest import Step
from tradingagents.gold_strategy import THAI
from tradingagents.gold_sniper_v2 import Rule, GRID, confirm, risk, rank, simulate

SPEC=dict(ounces=100,tick=.01,min_lot=.01,step=.01,max_lot=100,
          min_stop=0,margin_rate=.01,point=.01,long=-30,short=20,triple=3)
AT=datetime(2024,3,4,12,tzinfo=THAI)


def row(i,side,price,low,high):
    at=AT+timedelta(minutes=5*i)
    return Step(at,at.date(),(price,high,low,price,5),.15,
                dict(side=side,swing=2000-2*side,pullback=i==0),False)


def run(seq,rule):
    return simulate(seq,"V2",rule,SPEC,{"2024-03-04":"CLEAR"})[0].log


@pytest.mark.parametrize("side",[1,-1])
def test_confirm(side):
    bars=[(20,22,18,21,5)]*3
    assert confirm(bars,side,3) is None
    assert confirm(bars+[(20,22,18,21,5)],side,3) is None
    assert confirm(bars+[(20,24,16,20+3*side,5)],side,3)==20-4*side


@pytest.mark.parametrize("side",[1,-1])
def test_cost_adjusted_breakeven_next_open(side):
    rows=[row(0,side,2000,2000,2000),row(1,side,2000,1992 if side<0 else 2000,2008 if side>0 else 2000),
          row(2,side,2000+4*side,1999 if side>0 else 1995,2001 if side<0 else 2005),
          row(3,side,2000,2000,2000)]
    t=run(rows,Rule(75,2))[0]
    assert t["be"] and t["net"]==pytest.approx(0,abs=1e-6)


@pytest.mark.parametrize("side",[1,-1])
def test_net_target(side):
    rows=[row(0,side,2000,2000 if side==1 else 1960,2040 if side==1 else 2000),
          row(1,side,2000,2000,2000)]
    t=run(rows,Rule(75,0,10))[0]
    assert t["reason"]=="target" and t["net"]==pytest.approx(t["initial"]*10)


def test_risk_and_selection():
    assert len(set(GRID))==128
    assert [risk(Rule(100,0,0,True),dd) for dd in (0,.10,.15)]==[.01,.005,.0025]
    x=dict(net_usd=10,payout=8.01,max_dd_pct=20,wins=3)
    assert rank(x,x)==10
    for k,v in [("max_dd_pct",20.01),("payout",8),("wins",2)]:
        assert rank(x,{**x,k:v})<0
