import pandas as pd
from .history_blocks import observed,longest


def test_calendar_run_breaks():
    assert longest([True,False,True,True,False,True])==2
    assert longest([])==0


def test_thai_window_end():
    days = pd.date_range("2023-01-03",periods=2)
    idx = pd.date_range("2023-01-03",periods=96+67,freq="15min",tz="UTC")
    assert observed(days,idx).tolist()==[68,67]
