import pandas as pd
from tradingagents.gold_clock_audit import clocks, labels, NY


def test_offsets():
    wall = pd.DatetimeIndex(["2017-03-20 08:30","2018-07-02 08:30",
                             "2019-10-30 08:30","2020-12-08 08:30"])
    c = clocks(wall)
    assert list((c["legacy"]-c["ny"]).total_seconds())==[3600,0,3600,0]
    assert labels(wall.tz_localize(NY)).divergent.tolist()==[True,False,True,False]
