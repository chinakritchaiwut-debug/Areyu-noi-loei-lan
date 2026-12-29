"""051. Non-nested compression against a near-flat boundary."""
from .expansion import run


def clears(high, low, close, k):
    h, l = high.shift(2), low.shift(2)
    rising = (l > l.shift()) & (l.shift() > l.shift(2))
    nested = (h < h.shift()) & (h.shift() < h.shift(2))
    top = h.rolling(3).max()
    dispersion = top - h.rolling(3).min()
    flat = 100*dispersion <= k*(l-l.shift(2)) + 1e-9
    return rising & ~nested & flat & (close.shift() > top)


def signal(x, k):
    long = clears(x.high, x.low, x.close, k)
    short = clears(-x.low, -x.high, -x.close, k)
    assert not (long & short).any()
    return (long.astype(int)-short.astype(int))*x.ready


if __name__=="__main__":
    run("051",signal,(40,50,60),"AC")
