"""049. Approach to a fixed ten-dollar grid before a touch."""
import numpy as np
from .expansion import run


def signal(x,k):
    h,l,c = x.high.shift(),x.low.shift(),x.close.shift()
    p = c.shift()
    band = (h-l).shift().rolling(4).mean()*k/100
    up = 10*np.ceil(c/10)
    down = 10*np.floor(c/10)
    eps = 1e-9
    long = (p<up-band-eps)&(c>=up-band-eps)&(h.rolling(5).max()<up)
    short = (p>down+band+eps)&(c<=down+band+eps)&(l.rolling(5).min()>down)
    assert not (long&short).any()
    return (long.astype(int)-short.astype(int))*x.ready


if __name__=="__main__":
    run("049",signal,(20,30,40),"RA")
