import pandas as pd
import pytest
from tradingagents.gold_alignment import assess


@pytest.mark.parametrize("side",[1,-1])
def test_agreement(side):
    b=pd.DataFrame({"open":[100.]*157,"close":[100.]*157})
    b.loc[[35,95],"close"]=100+side
    b.loc[156,"open"]=100+side
    b.loc[96:,"close"]=100-20*side
    assert assess(b)["agree"] and assess(b)["stress"]==pytest.approx(.44)
    b.loc[135,"open"]=float("nan")
    assert assess(b)["agree"] and assess(b)["status"]=="path_gap"
    b.loc[35,"close"]=100-side
    assert not assess(b)["agree"]
    b.loc[4,"open"]=float("nan")
    assert assess(b)=={"status":"history_gap"}
