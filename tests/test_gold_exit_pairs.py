import pandas as pd
import pytest
from tradingagents.gold_exit_pairs import result


@pytest.mark.parametrize("side",[1,-1])
def test_lag_open_gap_and_exit(side):
    b=pd.DataFrame([[100,104,99,104],[104,105,101,105],[106,200,1,100]],
                   columns=["open","high","low","close"])
    if side==-1:
        b=200-b
        b[["high","low"]]=b[["low","high"]]
    assert result(b,side,2,True)==(2,1)
    assert result(b,side,2,False)==(6,2)
    b.loc[1,"open"]=100+side
    assert result(b,side,2,True)==(1,1)
