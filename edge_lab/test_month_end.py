import pandas as pd
from .month_end import window,THAI


def test_weekend_and_leap():
    d=pd.DatetimeIndex(["2024-02-26 15:00","2024-02-27 15:00","2024-02-29 15:05",
                        "2024-03-29 15:00","2024-03-31 15:00","2024-12-31 15:00"],tz=THAI)
    assert window(d.tz_convert("UTC"),3).tolist()==[False,True,False,True,False,True]
