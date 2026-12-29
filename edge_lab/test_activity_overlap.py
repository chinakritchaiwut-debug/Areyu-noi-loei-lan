import pandas as pd
from .activity_overlap import features,match


def test_previous_bar_and_gap():
    t=pd.date_range("2026-01-05 09:00",periods=3,freq="D",tz="Asia/Bangkok")
    d=pd.DataFrame(dict(entry=t,era="nativeM5",day=t.date,ratio=[1.6,1.,1.6]))
    bars=pd.DataFrame(dict(open=100.,close=101.,high=102.,low=98.),index=t.tz_convert("UTC")-pd.Timedelta(minutes=15))
    grid=pd.date_range(t[0],t[1]+pd.Timedelta(hours=1),freq="5min").tz_convert("UTC")
    rows=list(match(features(d,bars,grid),1.5))
    assert rows[0]["controls"]==[t[1]] and rows[0]["side"]==-1
    assert rows[1]["status"]=="gap"
