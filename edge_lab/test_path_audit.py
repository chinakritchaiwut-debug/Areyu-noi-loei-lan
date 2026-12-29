import pandas as pd
from .path_audit import count


def test_duplicate_cannot_fill_missing_minute():
    t = pd.date_range("2024-01-01",periods=10,freq="min",tz="UTC")
    assert count(t[::5],t.delete(3).append(t[:1])).tolist()==[4,5]
