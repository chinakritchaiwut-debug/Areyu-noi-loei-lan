import pandas as pd
import pytest
from tradingagents.gold_accel import direction, payoff


@pytest.mark.parametrize("s",[1,-1])
def test_barriers(s):
    h=pd.DataFrame(dict(open=[100]*12,close=[100]*12))
    h.loc[5,"close"]=100+s
    h.loc[11,"close"]=100+s
    assert direction(h)==0
    h.loc[11,"close"]=100+2*s
    assert direction(h)==s
    p=pd.DataFrame(dict(open=[100,100,102],high=[113,101,200],low=[100,99,0]))
    if s<0:
        p=200-p
        p[["high","low"]]=p[["low","high"]]
    good,bad=("high","low") if s>0 else ("low","high")
    assert payoff(p,s,1,.31)==("target",9.)
    p.loc[0,bad]=100-s
    assert payoff(p,s,1,.31)==("stop",-1.)
    p.loc[0,bad]=p.loc[0,good]=100
    p.loc[1,bad]=p.loc[1,"open"]=100-2*s
    assert payoff(p,s,1,.31)[1]==pytest.approx(-2.31/1.31)
    assert payoff(p.iloc[[0,2]],s,1,.31)==("timeout",pytest.approx(1.69/1.31))
