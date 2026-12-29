import pandas as pd
from tradingagents.gold_weekend_audit import window,eligible,NY,THAI


def test_boundary():
    for d in ("2018-01-08","2018-07-09"):
        t=window(pd.Timestamp(d))
        assert t[0].weekday()==4 and t[1].weekday()==6
        assert t[10].strftime("%H:%M")=="19:00"
        assert t[-1].tz_localize(NY).tz_convert(THAI)==pd.Timestamp(d+" 10:00",tz=THAI)


def test_gap():
    b=pd.DataFrame(dict(open=[101.]*10,close=[100.]+[101.]*9))
    assert eligible(b)
    b.loc[9,"close"]=100.56
    assert not eligible(b)
    b.loc[9,"close"]=99
    assert not eligible(b)
