import pandas as pd
from tradingagents.gold_nr7 import candidates


def test_closed_signal_only():
    index=pd.date_range("2024-01-02",periods=12*288,freq="5min",tz="UTC")
    x=pd.DataFrame(dict(open=2000.,high=2001.,low=1999.,close=2000.,vol=1),index=index)
    t=pd.Timestamp("2024-01-11 13:00",tz="UTC")
    x.loc[t,["high","close"]]=2003
    first=candidates(x)
    assert first.loc[t,"side"]==0
    entry=t+pd.Timedelta(minutes=5)
    assert first.loc[entry,"side"]==1
    x.loc[entry:,["high","close"]]=2100
    pd.testing.assert_frame_equal(first.loc[:entry],candidates(x).loc[:entry])
