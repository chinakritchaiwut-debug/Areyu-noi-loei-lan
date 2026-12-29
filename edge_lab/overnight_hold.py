"""039. Historical reference endpoints only. No position during rollover."""
import json
import numpy as np
import pandas as pd
from .data import DATA, OUT, THAI, sha
from .retest import screen


def prepare(x,feed):
    lock=json.loads((OUT/"023b"/"lock.json").read_text())
    for name in ("manifest.csv","news.csv"):
        assert sha(DATA/name)==lock[name]
    manifest=pd.read_csv(DATA/"manifest.csv")
    sources=["nativeM5"] if feed=="MT5" else [f"m1_{i}" for i in range(2017,2025)]
    frames=[]
    for src in sources:
        path=DATA/feed/f"{src}_M5.parquet"
        assert sha(path)==manifest.loc[(manifest.source==src)&(manifest.tf=="M5"),"sha256"].item()
        frames.append(pd.read_parquet(path,columns=["close"]))
    prices=pd.concat(frames).close
    assert prices.index.is_unique and prices.index.is_monotonic_increasing
    t=x.index.tz_convert(THAI)
    eligible=(t.hour==9)&(t.minute==0)&(t.day_of_week>=1)&(t.day_of_week<=4)
    x=x.copy()
    x["ref"]=prices.reindex(t.normalize()-pd.Timedelta(minutes=5)).to_numpy()
    x["eligible"]=eligible & x.ref.gt(0) & x.ready
    x["full"] &= x.eligible
    x.loc[eligible,["day","ready","eligible","full"]].to_csv(OUT/"039"/f"{feed}_availability.csv",mode="x")
    return x


def signal(x,k):
    move=x.open.shift(24)-x.ref
    side=np.sign(move)
    held=side*(x.close.shift()-x.ref)>=.5*move.abs()
    large=move.abs()*10000>=k*x.ref
    return side.where(x.eligible & held & large,0).astype(int)


if __name__=="__main__":
    screen("039",signal,[15,20,25],"OH",prepare)
