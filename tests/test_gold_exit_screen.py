import numpy as np
import pandas as pd
import pytest
from tradingagents.gold_exit_screen import payoff, metrics


def test_goals():
    b=pd.DataFrame(dict(open=[100,101],high=[102,101],low=[100,101]))
    assert payoff(b,1,1,.31,1)==("target",1)
    assert payoff(b,1,1,.31,None)[0]=="timeout"
    b.loc[0,"low"]=99
    assert payoff(b,1,1,.31,.5)==("stop",-1)


def test_fractional():
    m=metrics(np.array([-1.,2.]),1)
    assert m["payout"]==pytest.approx(1.99)
    assert m["closed_dd"]==pytest.approx(.5)
    assert m["cagr"]==pytest.approx(.495)
