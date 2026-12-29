import numpy as np
from .variance_match import nearest


def test_ties_and_exclusions():
    pool=np.array([[0,.1],[0,.2],[0,.2],[0,.2],[5,0.],[0,.7]])
    np.testing.assert_allclose(nearest([0,0],pool),[1/3,2/9,2/9,2/9,0,0])
    assert not nearest([15,0],pool).any()
    assert nearest([5,0],pool)[4]==1
