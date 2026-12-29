import pandas as pd
from .expansion import signal


def test_expansion_and_confirmation():
    x = pd.DataFrame(dict(high=[8,6,7,9,11,20],low=[3,4,4,2,1,0],
                          close=[5,5,5,6,10,15],ready=True))
    assert signal(x,3).iat[-1]==1
    x.loc[5,"close"]=0
    assert signal(x,3).iat[-1]==1
    x.loc[4,"close"]=9
    assert signal(x,2).iat[-1]==0
    x.loc[4,"close"]=1
    assert signal(x,3).iat[-1]==-1
    x.loc[3,"low"]=3
    assert signal(x,3).iat[-1]==0 and signal(x,2).iat[-1]==-1
    x.loc[5,"ready"]=False
    assert signal(x,2).iat[-1]==0
