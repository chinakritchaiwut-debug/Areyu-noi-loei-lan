from datetime import UTC, datetime, timedelta
from dataclasses import replace

import pytest

from tradingagents.gold_payout import Payout, stats, stream
from tradingagents.gold_backtest import Step


def candle(i=0):
    at=datetime(2024,1,2,tzinfo=UTC)+timedelta(minutes=15*i)
    m=dict(direction=1,tenkan=22,kijun=21,rsi=63,previous_rsi=49)
    return Step(at,at.date(),(20,22,19,21,1),.08,
                dict(side=1,indicators={"M15":m},pullback=False),False)


def test_breakout_uses_closed_bars_and_resets():
    seq=[candle(i) for i in range(14)]
    seq[-2].bar=(21,24,20,23,1)
    s=stream("Break12",seq)[-1].signal
    assert s["pullback"] and s["swing"]==20
    seq[-1].bar=(25,29,12,14,1)
    assert stream("Break12",seq)[-1].signal==s
    seq[5].blocked=True
    assert not stream("Break12",seq)[-1].signal["pullback"]


@pytest.mark.parametrize("side",[-1,1])
@pytest.mark.parametrize("method",["4R","8R","12R"])
def test_target_after_costs(method,side):
    sim=Payout(method,.0075,{"ounces":100,"margin_rate":.01},{})
    s=candle()
    s.signal["side"]=side
    sim.now=s.now
    sim.spread=.08
    entry=20.08 if side==1 else 20
    sim.open_trade(s,dict(entry=entry,stop=entry-2*side,lots=.01,risk_usd=2.16))
    t=sim.trades[0]
    sim.hit(t,t.target-(.08 if side<0 else 0),True)
    assert sim.log[0]["realized_r"]==pytest.approx(int(method[:-1]))
    assert sim.cash-500==pytest.approx(sim.log[0]["net"])


def test_payout():
    x=stats([dict(net=v,reason="stop") for v in [10,-1,-3,6]])
    assert x["payout"]==4 and x["losing_streak"]==2 and x["expectancy"]==3
