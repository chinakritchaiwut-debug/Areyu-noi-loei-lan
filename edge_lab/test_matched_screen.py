import pandas as pd
from .matched_screen import inference


def test_quarter_clusters():
    d=pd.DataFrame(dict(quarter=[1,1,2,2],edge=[1.,1.,1.,1.]))
    r=inference(d)
    assert r["p"]==.25 and r["low"]==r["high"]==1.
    assert inference(d.assign(edge=-1.))["p"]==1.
