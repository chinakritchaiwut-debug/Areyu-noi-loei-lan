import pandas as pd
from .efficient_turn import signal


def test_turn_symmetry_and_boundaries():
    for sign in (-1,1):
        x = pd.DataFrame(dict(close=[100+sign*i for i in [*range(13),8,0]], ready=True))
        assert signal(x,50).iat[-1] == sign
        x.loc[14,"close"] = 500
        assert signal(x,50).iat[-1] == sign
        for end in (7,12,13):
            x.loc[13,"close"] = 100+sign*end
            assert signal(x,50).iat[-1] == 0


def test_efficiency_cutoff():
    x = pd.DataFrame(dict(close=[100,97,98,99,100,101,102,103,104,105,106,107,106,105,104],ready=True))
    assert signal(x,40).iat[-1] == 0
    x.loc[10:11,"close"] = 105
    assert signal(x,50).iat[-1] == 1
    assert signal(x,60).iat[-1] == 0
