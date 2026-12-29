import pandas as pd
import pytest
from tradingagents.gold_flow import screen, LONDON


@pytest.mark.parametrize("day", ["2024-01-08","2024-07-08"])
def test_flow(day):
    idx = pd.date_range(day+" 08:00", periods=85, freq="5min", tz=LONDON).tz_convert("UTC")
    x = pd.DataFrame(dict(open=range(100,185), close=range(101,186)), index=idx)
    def read(status="CLEAR"):
        return screen(x, {day:status}, day, str(pd.Timestamp(day)+pd.Timedelta(days=1))).iloc[0]
    assert read().stress == pytest.approx(59.44)
    assert read("HIGH").status == "blocked"
    x.loc[idx[24]:, "close"] = 1
    assert read().efficiency == 1
    x = x.drop(idx[-2])
    assert read().status == "missing_outcome"
    x = x.drop(idx[1])
    assert read().status == "missing_history"
