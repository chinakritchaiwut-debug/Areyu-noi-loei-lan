import pandas as pd
from .activity_break import setup


def test_closed_anchor_and_first_break_only():
    t = pd.date_range("2026-01-05 08:45", periods=8, freq="5min", tz="Asia/Bangkok")
    x = pd.DataFrame(dict(high=[2,2,2,5,6,7,8,9],low=0,
                          close=[1,1,1,2,3,4,8,9],ready=True),index=t)
    a = pd.Series([1.6],index=t[[3]])
    valid, side, ratio = setup(x,a)
    assert valid.tolist()==[False]*4+[True]*3+[False]
    assert side.tolist()==[0]*5+[1,0,0]
    assert ratio[5]==1.6
    x.loc[t[5]:,"close"]=-1
    assert setup(x,a)[1].iloc[5]==1
