import pandas as pd
import pytest
from tradingagents.gold_asia_wick import THAI, study


@pytest.mark.parametrize("low,high,side", [(90,101,1),(99,110,-1),(99,101,0)])
def test_asian_wick(low,high,side):
    day="2024-01-09"
    idx=pd.date_range(day+" 07:00", periods=49, freq="5min", tz=THAI).tz_convert("UTC")
    x=pd.DataFrame(dict(open=100,high=high,low=low,close=100), index=idx)
    def check(status="CLEAR"):
        return study(x,{day:status},day,"2024-01-10").iloc[0]
    assert check("HIGH").status=="blocked"
    assert check().side==side
    if side:
        x.loc[idx[12]:,"high"]=300
        x.loc[idx[-1],"open"]=102
        assert check().stress==pytest.approx(2*side-.56)
        x=x.drop(idx[20])
        assert check().selected and check().status=="outcome_gap"
        x=x.drop(idx[1])
        assert check().status=="history_gap"
