import numpy as np
from .m15_design import all_groups, counts


def test_joint_subset_weights():
    p = np.array([.5,1.,.25])
    np.testing.assert_allclose(all_groups(p,np.array([0,0,1])),[0,0,.125,.125])


def test_m15_last_slot():
    x = np.ones((3,68),dtype=bool)
    x[1,-1] = x[2,9] = False
    r,f = counts(x)
    assert r.tolist()==[56,56,1]
    assert f.tolist()==[56,55,0]
