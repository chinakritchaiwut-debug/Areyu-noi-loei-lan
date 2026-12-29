import numpy as np
import pytest
from .control_balance import weights


def test_equal_days():
    w,n=weights(np.array([2,2,3,4,4,4]),3)
    np.testing.assert_allclose(w,[.25,.25,0,1/6,1/6,1/6])
    assert n==2
    with pytest.raises(ValueError):
        weights(np.array([1,1]),1)
