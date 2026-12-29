import pandas as pd
from .overnight_hold import signal


def test_retention_uses_last_closed_bar():
    x=pd.DataFrame(dict(ref=1000.,open=1002.,close=1001.,eligible=False),index=range(25))
    x.loc[24,["eligible","open","close"]]=[True,800.,800.]
    assert signal(x,20).sum()==1 and signal(x,25).sum()==0
    x.loc[23,"close"]=1000.99
    assert signal(x,20).sum()==0
    x.loc[0,"open"]=998.
    x.loc[23,"close"]=999.
    assert signal(x,20).sum()==-1
    x.loc[24,"eligible"]=False
    assert signal(x,20).sum()==0
