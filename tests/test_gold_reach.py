import pandas as pd
import pytest
from tradingagents.gold_reach import distance, reach


@pytest.mark.parametrize("side",[1,-1])
def test_barrier_order(side):
    def label(adverse,cost=.31):
        fav=[0,10.79]
        h,l=(fav,adverse) if side==1 else (adverse,fav)
        bars=pd.DataFrame(dict(open=100, high=[100+i for i in h], low=[100-i for i in l]))
        return reach(bars,1,cost,side)
    assert label([0,0])==2
    assert label([0,1])==1
    assert label([1,0])==0
    assert label([0,0],.56)==0


def test_round_up():
    assert distance(pd.DataFrame(dict(high=[100.501]*12,low=100)))==1.01
