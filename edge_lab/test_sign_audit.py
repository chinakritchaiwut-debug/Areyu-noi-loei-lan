import numpy as np
import pandas as pd
from .sign_audit import history, pattern


def test_input_timestamps_and_flat_changes():
    t = pd.date_range("2024-01-01 10:00",periods=2,freq="D",tz="UTC")
    assert history(t).equals(pd.date_range(t[0]-pd.Timedelta(minutes=90),periods=6,freq="15min").append(
        pd.date_range(t[1]-pd.Timedelta(minutes=90),periods=6,freq="15min")))
    a = np.array([10,9,11,10,11,12])
    side,flat = pattern(np.array([a,20-a,[10,9,11,11,12,13],[10,9,11,10,11,10]]))
    assert side.tolist()==[1,-1,0,0] and flat.tolist()==[False,False,True,False]
