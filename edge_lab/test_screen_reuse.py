import pandas as pd
import numpy as np
from .screen_reuse import holm, compare


def test_padded_holm():
    np.testing.assert_allclose(holm([.011,.01,.9],5),[.05,.05,1])


def test_weighted_shared_controls():
    t = pd.date_range("2026-03-02",periods=3,freq="D",tz="UTC")
    a = pd.DataFrame(dict(day=["a"],time=[t[0]],controls=[[t[1],t[2]]],mass=[[.25,.75]]))
    b = a.copy()
    b["time"] += pd.Timedelta(hours=1)
    b["mass"] = [[.75,.25]]
    r = compare(a,b)
    assert r["shared_mass"]==.5 and r["date_j"]==1 and r["near"]==0
