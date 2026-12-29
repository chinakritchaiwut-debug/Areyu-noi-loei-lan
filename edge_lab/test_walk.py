import pandas as pd
import pytest
from .walk import eligible

def test_past_only():
    d=pd.DataFrame(dict(year=[2017]*30+[2018]*30,net=1.,edge=.2,status="paired"))
    assert eligible(d,2019)==(True,True)
    assert eligible(pd.concat([d,d.iloc[:1].assign(status="gap")]),2019)==(True,False)
    with pytest.raises(AssertionError):
        eligible(d,2018)
    d.loc[d.year==2018,"edge"]=-.01
    assert eligible(d,2019)==(False,False)
