import numpy as np
import pytest
from tradingagents.gold_capacity import targets, fractions


def test_capacity():
    f,m=fractions(np.array([1.94,1.95]),np.array([1500.,1500.]),500,True)
    assert list(m)==[False,True]
    np.testing.assert_allclose(f,[.005,0.])
    assert targets(np.zeros(5),2,.15)==(np.inf,np.inf)


def test_targets():
    f=np.array([.005,.004,0.]*100)
    r,p=targets(f,2,.15)
    assert np.prod(1+f*r)==pytest.approx(1.15**2)
    assert np.prod((1+9*f)**p*(1-f)**(1-p))==pytest.approx(1.15**2)
