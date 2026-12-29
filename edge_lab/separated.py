"""055. Two separated rejections with no second penetration."""
import pandas as pd
from .expansion import run, OUT
from .screen_reuse import holm


def rejects(h,l,c,k):
    high,low,close = h.shift(),l.shift(),c.shift()
    upper = 2*close > high+low+1e-9
    found = pd.Series(False,index=c.index)
    for gap in range(3,7):
        a = low.shift(gap)
        cap = high.shift(gap)
        initial = (a<low.shift(gap+1)) & upper.shift(gap,fill_value=False)
        approach = (low>=a) & (100*(low-a)<=k*(cap-a)+1e-9)
        away = close.shift().rolling(gap-1).max()>cap
        clear = low.shift().rolling(gap-1).min()>low
        found |= initial & approach & away & clear
    return found & upper


def signal(x,k):
    long = rejects(x.high,x.low,x.close,k)
    short = rejects(-x.low,-x.high,-x.close,k)
    return (long.astype(int)-short.astype(int))*x.ready


def cumulative():
    prior = pd.read_csv(OUT/"052"/"multiplicity.csv",dtype={"screen":str})
    assert len(prior)==78
    path = OUT/"055"/"summary.csv"
    if path.exists():
        new = pd.read_csv(path,usecols=["feed","family","minutes","p"]).assign(screen="055")
        prior = pd.concat([prior,new],ignore_index=True)
    d = prior[["screen","feed","family","minutes","p"]].copy()
    d["holm144"] = holm(d.p,144)
    d.to_csv(OUT/"055"/"cumulative.csv",mode="x",index=False)
    print("Scored cells and minimum cumulative Holm",len(d),d.holm144.min())


if __name__=="__main__":
    run("055",signal,(15,25,35),"SR")
    cumulative()
