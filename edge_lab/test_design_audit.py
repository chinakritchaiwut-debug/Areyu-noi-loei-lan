import numpy as np
from .design_audit import complete_probabilities, coverage


def test_subset_means():
    np.testing.assert_allclose(complete_probabilities([1,.5,0]),[1,.5,1/6,0])
    np.testing.assert_allclose(complete_probabilities([1]*100),1)


def test_ready_does_not_require_future():
    x = np.ones((4,204),dtype=bool)
    x[1,-1] = x[2,25] = x[3,0] = False
    r,f = coverage(x)
    assert r.tolist()==[168,168,1,0]
    assert f.tolist()==[168,167,0,0]
