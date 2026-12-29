import pandas as pd
from .midpoint_map import signal


def test_half_overlap_and_closed_only():
    x = pd.DataFrame(dict(low=[0,1,2,3,100],high=[2,3,4,5,101],ready=True))
    assert signal(x,3).tolist()==[0,0,0,0,1]
    assert signal(x.iloc[::-1].reset_index(drop=True),2).iat[-1]==-1
    x.loc[2,"high"]=5
    assert signal(x,3).iat[-1]==0
    x.loc[2,["low","high"]]=[1,3]
    assert signal(x,3).iat[-1]==0
