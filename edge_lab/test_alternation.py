import pandas as pd
from .alternation import signal


def test_alternation_and_closed_bars():
    x = pd.DataFrame(dict(close=[100,99,101,100,101,102,103,99],ready=True))
    assert signal(x,4).tolist()==[0,0,0,0,0,0,1,0]
    assert not signal(x,5).any()
    x.close = 200-x.close
    assert signal(x,4).iat[6]==-1
    x.loc[6,"close"]=150
    assert signal(x,4).iat[6]==-1
    x.loc[2,"close"]=x.close.iat[1]
    assert signal(x,4).iat[6]==0
