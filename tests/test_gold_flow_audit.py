import pandas as pd
from tradingagents.gold_flow_audit import compare


def test_classification():
    grid = pd.date_range("2024-02-01", periods=5, freq="5min", tz="UTC")
    minutes = pd.DataFrame(5., columns=["open","high","low","close"],
                           index=pd.date_range(grid[0], periods=19, freq="min"))
    bars = minutes.loc[grid[:2]].copy()
    bars.loc[grid[1], "high"] += 1
    result = compare(grid, minutes, bars)
    assert list(result.reason)==["ok","mismatch","omitted","partial","empty"]
    assert list(result.minutes)==[5,5,5,4,0]
