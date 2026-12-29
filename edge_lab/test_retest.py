import pandas as pd
from .retest import retest


def test_protected_level():
    x=pd.DataFrame(dict(low=[10,10,8,9,10,1],high=[15,15,13,14,16,100],
                        close=[12,12,11,13,15,1],ready=True))
    assert retest(x,2).tolist()==[0,0,0,0,0,1]
    y=x.assign(high=-x.low,low=-x.high,close=-x.close)
    assert retest(y,2).iloc[-1]==-1
    x.loc[5,"close"]=99
    assert retest(x,2).iloc[-1]==1
    for v in [8,11]:
        x.loc[3,"low"]=v
        assert retest(x,2).iloc[-1]==0
