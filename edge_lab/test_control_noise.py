import pandas as pd
import pytest
from .control_noise import summarize


def test_noise():
    d=pd.DataFrame(dict(feed="X",family="A",minutes=5,day=[1,2],entry=1.,
                        sample=2.,uniform=.1,balanced=.3,variance=[3.,1.]))
    r=summarize(d).iloc[0]
    assert r.draw_se==pytest.approx(1)
    assert r.dominant and r.draw_flip and not r.weight_flip
    assert r.draw_shift+r.weight_shift==pytest.approx(1.7)
