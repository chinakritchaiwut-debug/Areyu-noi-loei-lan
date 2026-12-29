import numpy as np
import pandas as pd
from .semivariance import signal


def test_opposing_shock_and_no_future():
    for side in (-1,1):
        logp = np.cumsum([0,-4.7]+[1]*11+[40]) * side * .001
        x = pd.DataFrame(dict(close=np.exp(logp),ready=True))
        assert signal(x,65).iat[-1] == side
        assert signal(x,70).iat[-1] == 0
        x.loc[13,"close"] = 0.5
        assert signal(x,65).iat[-1] == side
        x.loc[12,"close"] = x.close.iat[0]
        assert signal(x,60).iat[-1] == 0


def test_missing_and_flat():
    x = pd.DataFrame(dict(close=np.ones(20),ready=True))
    assert not signal(x,60).any()
    x.loc[10,"close"] = np.nan
    assert not signal(x,60).any()
