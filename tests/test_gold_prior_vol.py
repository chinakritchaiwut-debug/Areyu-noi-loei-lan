import numpy as np
import pandas as pd
from tradingagents.gold_prior_vol import features


def test_lag_and_missing():
    rv = pd.Series([1.]*20+[2.,3.,4.])
    f = features(rv)
    assert f.loc[21,"group"]=="high" and f.loc[21,"reference"]==1
    rv.iloc[21:] = np.nan
    pd.testing.assert_series_equal(features(rv).loc[21], f.loc[21])
    assert features(rv).loc[22,"group"]=="unknown"
    rv.iloc[:6] = np.nan
    assert features(rv).loc[21,"group"]=="unknown"
    rv.iloc[5] = 1.
    assert features(rv).loc[21,"group"]=="high"
