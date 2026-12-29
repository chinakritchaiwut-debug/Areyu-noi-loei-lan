import pandas as pd
import pytest
from tradingagents.gold_pair_audit import window, carry, audit


@pytest.mark.parametrize("start",["2018-01-03","2018-06-06"])
def test_clear_pair(start):
    day=pd.Timestamp(start)
    idx,closed=window(day)
    assert len(idx[~closed])==468
    assert carry(day,"long")==pytest.approx(-1.5354)
    assert carry(day,"short",True)==0
    end=str((day+pd.Timedelta(days=2)).date())
    tomorrow=str((day+pd.Timedelta(days=1)).date())
    cal={start:"CLEAR",tomorrow:"CLEAR"}
    days,gaps=audit(pd.DataFrame(index=idx[~closed]),cal,start,end)
    assert days.complete.all() and gaps.empty
    days,gaps=audit(pd.DataFrame(index=idx[1:]),cal,start,end)
    assert days.history.iloc[0]==1 and days.unexpected.iloc[0]==12
    cal[tomorrow]="HIGH"
    assert audit(pd.DataFrame(index=idx),cal,start,end)[0].empty
