import pandas as pd
from .fed_dates import compare,overlaps


def test_next_day():
    raw=pd.DataFrame(dict(event="FOMC Statement",date=["Wed Jan 28 2026","Wed Mar 18 2026"],
                          time=["19:00","18:00"],currency="USD",impact="High"))
    mask={"2026-01-29":"HIGH","2026-03-19":"HIGH"}
    assert compare(raw,mask)["pass"].sum()==2
    assert compare(raw,{"2026-01-28":"HIGH"})["pass"].sum()==0
    assert compare(pd.concat([raw,raw]),mask)["pass"].sum()==0
    assert overlaps(["2026-03-18T16:59Z","2026-03-18T17:00Z"],list(mask))==1
