import pandas as pd
from tradingagents.gold_evening import study, THAI


def test_evening_history_and_gaps():
    day = "2015-03-02"
    dates = pd.bdate_range(end=day, periods=21)
    idx = pd.DatetimeIndex([t for d in dates for t in pd.date_range(
        str(d.date())+" 19:00", periods=36, freq="5min", tz=THAI)])
    x = pd.DataFrame(dict(open=100,high=101,low=99,close=100),index=idx.tz_convert("UTC"))
    def run(status="CLEAR"):
        return study(x,{day:status},day,"2015-03-03").iloc[0]
    x.loc[idx[-25],"high"]=102
    assert run().reference==2 and run().group=="high"
    assert run("HIGH").status=="blocked"
    x.loc[idx[-24],"high"]=200
    assert run().width==3 and run().stress_long==2
    x=x.drop(idx[-1])
    assert run().status=="gap" and run().group=="high"
    x=x.drop(idx[-36])
    assert run().group=="unknown"
