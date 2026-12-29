import pandas as pd
from tradingagents.gold_coverage_a import classify


def test_runs_and_absence():
    t = pd.date_range("2020-01-02 23:40", periods=6, freq="5min",tz="Asia/Bangkok")
    x = pd.DataFrame(dict(minutes=[3,5,0,4,0,0],
                          reason=["partial","ok","empty","partial","empty","empty"]),
                     index=t.tz_convert("UTC"))
    result = classify(x)
    assert result.length.tolist()==[1,0,2,2,2,2]
    assert result.isolated.tolist()==[True,False,False,False,False,False]
    assert result.absent.tolist()==[False]*4+[True]*2
