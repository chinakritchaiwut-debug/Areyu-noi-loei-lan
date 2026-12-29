import pandas as pd
from .activity import relative


def test_lag_and_sample_size():
    x=pd.DataFrame({"early":[1.]*15+[3.,100.],"late":[0.]+[2.]*16})
    r=relative(x)
    assert r.early.iloc[15]==3 and pd.isna(r.late.iloc[15])
    assert r.late.iloc[16]==1
    x.iloc[16]=999
    pd.testing.assert_frame_equal(relative(x).iloc[:16],r.iloc[:16])
