import pandas as pd
from .asymmetric import signal


def test_compression_boundary_and_symmetry():
    x = pd.DataFrame(dict(high=[10,11,10,13,30],low=[4,5,6,7,1],
                          close=[8,8,9,12,15],ready=True))
    assert signal(x,50).iat[-1]==1
    assert signal(x,40).iat[-1]==0
    y = x.assign(high=40-x.low,low=40-x.high,close=40-x.close)
    assert signal(y,50).iat[-1]==-1
    x.loc[4,"close"]=1
    assert signal(x,50).iat[-1]==1
    x.loc[3,"close"]=11
    assert signal(x,50).iat[-1]==0
    x.loc[3,"close"]=12
    x["high"]=[11,10.5,10,13,30]
    assert signal(x,50).iat[-1]==0
