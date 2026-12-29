import pandas as pd
from .separated import signal


def test_rejection_boundary_and_symmetry():
    x = pd.DataFrame(dict(high=[12,12,14,14,12,18],low=[9.,8,12,10,9,8],
                          close=[10,11,13,12,11,15],ready=True))
    assert signal(x,25).iat[-1]==1
    assert signal(x,15).iat[-1]==0
    y=x.assign(high=30-x.low,low=30-x.high,close=30-x.close)
    assert signal(y,25).iat[-1]==-1
    x.loc[5,"close"]=8
    assert signal(x,25).iat[-1]==1
    x.loc[2,"close"]=12
    assert signal(x,25).iat[-1]==0
    x.loc[2,"close"]=13
    x.loc[4,"low"]=7.9
    assert signal(x,25).iat[-1]==0
