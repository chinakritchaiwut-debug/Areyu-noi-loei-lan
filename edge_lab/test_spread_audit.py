import pandas as pd
from .spread_audit import cluster, endpoint, rates


def test_holes_do_not_bridge():
    x = pd.DataFrame(dict(day=["a","a","a","b"],quarter="q",slot=[0,1,3,0],zero=1))
    r = cluster(x,50)
    assert r["pairs"]==r["null_mean"]==1 and r["p"]==1


def test_cost_endpoint():
    t = pd.date_range("2026-01-01",periods=2,freq="15min",tz="UTC")
    e = pd.DataFrame(dict(time=[t[0],t[0]],side=[1,-1]))
    v = endpoint(pd.Series([0.,.15],index=t),e,15)
    assert v.tolist()==[0.,.15]
    assert rates(v,[3,1])["below_floor"]==.75
