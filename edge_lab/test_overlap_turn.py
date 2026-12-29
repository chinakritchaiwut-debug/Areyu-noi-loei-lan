import pandas as pd
from .overlap_turn import NY, LONDON, signal, clock


def test_ny_anchor_and_retracement():
    for day,lon in [("2024-01-10",810),("2024-03-15",750),("2024-07-10",810)]:
        t = pd.date_range(end=day+" 08:45",periods=13,freq="15min",tz=NY).tz_convert("UTC")
        assert clock(t,LONDON)[11]==lon
        x = pd.DataFrame(dict(close=[100]*8+[104,103,102,98,90],ready=True,session="overlap"),index=t)
        assert signal(x,50).sum()==-1
        assert signal(x,60).sum()==0
        x.close = 200-x.close
        assert signal(x,50).iat[11]==1
        x.loc[t[11],"close"]=200
        assert signal(x,50).iat[11]==1
