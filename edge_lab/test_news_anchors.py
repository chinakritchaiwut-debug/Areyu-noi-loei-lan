from .news_anchors import compare
import pandas as pd


def test_dst_and_duplicates():
    raw=pd.DataFrame(dict(date=["Fri Mar 6 2026","Wed Mar 11 2026"],time=["13:30","12:30"],
        currency="USD",impact="High",event=["Non-Farm Employment Change","CPI m/m"]))
    cal={"2026-03-06":"HIGH","2026-03-11":"HIGH"}
    assert compare(raw,cal)["pass"].sum()==2
    assert compare(pd.concat([raw,raw]),cal)["pass"].sum()==0
    assert compare(raw,dict.fromkeys(cal,"CLEAR"))["pass"].sum()==0
    assert compare(raw.assign(time="13:30"),cal)["pass"].sum()==1
