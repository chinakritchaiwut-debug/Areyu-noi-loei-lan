import pandas as pd
from .round_approach import signal


def test_grid_boundary_and_touch():
    x = pd.DataFrame(dict(high=[109]*4+[109.8,120],low=[107]*4+[108,90],
                          close=[108]*4+[109.4,100],ready=True))
    assert signal(x,30).iat[-1]==1
    assert signal(x,20).iat[-1]==0
    y = x.assign(high=220-x.low,low=220-x.high,close=220-x.close)
    assert signal(y,30).iat[-1]==-1
    x.loc[5,"close"]=119
    assert signal(x,30).iat[-1]==1
    x.loc[0,"high"]=110
    assert signal(x,30).iat[-1]==0


def test_previous_already_in_band():
    x = pd.DataFrame(dict(high=[109.9]*6,low=[107.9]*6,close=[109.4]*5+[110],ready=True))
    assert not signal(x,30).any()
