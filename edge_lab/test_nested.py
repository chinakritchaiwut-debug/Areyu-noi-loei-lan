import pandas as pd
from .nested import release


def test_nested_break():
    x=pd.DataFrame(dict(high=[8,7,6,9,11],low=[2,3,4,5,7],close=[5,6,5,9,10],ready=True))
    assert release(x,2).tolist()==[0,0,0,0,1]
    assert release(x.assign(high=-x.low,low=-x.high,close=-x.close),2).iloc[-1]==-1
    x.loc[4,"close"]=7
    assert release(x,2).iloc[-1]==1
    x.loc[2,"high"]=7
    assert release(x,2).iloc[-1]==0
