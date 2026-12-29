import numpy as np
import pandas as pd
from .midpoint_score import m15_outcome, outcome


def test_native_horizon_and_spread_side():
    x = pd.DataFrame(dict(open=[10.,11.,12.],high=[11.,13.,100.],low=[9.,10.,1.],
                          spread=[0.,.1,.4]),index=pd.date_range("2024-01-02",periods=3,freq="15min",tz="UTC"))
    side = np.array([1,-1])
    d = m15_outcome(x,x.index[[0,0]],side,2)
    np.testing.assert_allclose(d["mfe"],[3,1])
    np.testing.assert_allclose(d["mae"],[1,3])
    np.testing.assert_allclose(d["net"],[1.69,-2.56])
    x.index = pd.date_range("2024-01-02",periods=3,freq="5min",tz="UTC")
    for key,v in outcome(x,x.index[[0,0]],side,2).items():
        np.testing.assert_allclose(v,d[key])
