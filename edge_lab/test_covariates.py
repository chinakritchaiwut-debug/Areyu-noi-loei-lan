import pandas as pd
import numpy as np
import pytest
from .covariates import smd,features


def test_prior_only():
    x=pd.DataFrame(dict(close=np.arange(100.,120.)),index=pd.date_range("2020",periods=20,freq="5min"))
    z=features(x)
    x.iloc[13:]=900
    np.testing.assert_allclose(features(x)[:14],z[:14])
    assert np.isfinite(z[13]).all()


def test_pooled_variance():
    a=np.ones(3)
    assert smd(a,a,a)==0
    assert smd(a,0*a,2*a)==pytest.approx(1)
