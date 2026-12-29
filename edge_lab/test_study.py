import pandas as pd
import numpy as np
import pytest
from .study import inputs, signals, THAI, outcome, pair, SEED, DATA
from .data import aggregate,validate

@pytest.fixture(scope="module")
def x():
    return inputs("MT5")

def test_dates(x):
    local=x.index.tz_convert(THAI)
    assert set(local.strftime("%H:%M")[::204])=={"07:00"}
    assert (local.strftime("%Y-%m-%d")==x.day).all()
    cal=pd.read_csv(DATA/"news.csv",index_col=0).status
    assert (x.day.map(cal)=="CLEAR").all()
    assert (local[x.ready].hour>=9).all() and (local[x.ready].hour<23).all()
    assert x.loc[x.full].day.eq(x.day.shift(-12)[x.full]).all()

def test_future(x):
    s=signals(x,1.,True)
    assert (s.abs().sum()>0).all()
    t=x.index[x.ready][256]
    y=x.copy()
    y.loc[t:,["open","high","low","close","volume"]]*=3
    pd.testing.assert_frame_equal(signals(y,1.,True).loc[:t],s.loc[:t])
    assert (s.loc[~x.ready]==0).all().all()

def test_matches(x):
    s=signals(x,1.,True).DC
    df=pair(x,s,np.random.default_rng(SEED)).query("status=='paired'")
    a,b=x.loc[df.time],x.loc[df.control]
    assert len(a)>20 and (a.day.to_numpy()!=b.day.to_numpy()).all()
    assert s.loc[b.index].eq(0).all()
    for k in ("hour","regime","session","quarter"):
        assert (a[k].to_numpy()==b[k].to_numpy()).all()

def test_paths():
    z=pd.DataFrame(dict(open=[10,11,12],high=[13,14,90],low=[9,8,2],
                        close=[11,12,20],volume=1,spread=.1),
                   index=pd.date_range("2020",periods=3,freq="5min",tz="UTC"))
    for side,good,bad in [(1,4,2),(-1,2,4)]:
        r=outcome(z,z.index[:1],np.array([side]),2)
        assert r["net"][0]==pytest.approx(side*2-.31)
        assert r["mfe"][0]==good and r["mae"][0]==bad
    assert aggregate(z.iloc[:2],15,5).empty
    with pytest.raises(ValueError):
        validate(z.assign(spread=-.1))
