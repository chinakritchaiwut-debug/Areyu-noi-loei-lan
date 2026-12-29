import pandas as pd
from tradingagents.gold_session_drift import sessions


def test_news_blocks_entire_day_session_and_entry_uses_prior_range():
    dates=pd.date_range("2024-01-08 12:00",periods=97,freq="5min",tz="UTC")
    x=pd.DataFrame(dict(open=2000.,high=2001.,low=2000.,close=2001.,vol=2),index=dates)
    x.loc[dates[12]:,"high"]=2050
    cal={"2024-01-08":"CLEAR","2024-01-09":"CLEAR"}
    def entries():
        return [s for s in sessions(x,cal,"2024-01-08","2024-01-10")["day"] if s.signal["pullback"]]
    assert entries()[0].signal["swing"]==1998.
    cal["2024-01-09"]="HIGH"
    assert not entries()
