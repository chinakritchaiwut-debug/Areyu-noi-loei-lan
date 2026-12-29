import numpy as np
from tradingagents.gold_raw_break import longest


def test_break():
    seen=np.ones(420,dtype=bool)
    assert not longest(seen)[2]
    seen[120:180]=False
    assert longest(seen)==(-60,60,True)
    seen[240:300]=False
    assert not longest(seen)[2]
    seen[:]=True
    seen[-60:]=False
    assert not longest(seen)[2]
