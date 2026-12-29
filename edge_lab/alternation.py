"""056. Follow the first repetition after alternating close changes."""
import numpy as np
import pandas as pd
from .expansion import run, OUT
from .screen_reuse import holm


def signal(x,k):
    sign = np.sign(x.close.diff().shift())
    transition = sign*sign.shift()
    alternating = transition.shift().rolling(k-1).sum().eq(1-k)
    return sign.where(alternating & transition.eq(1) & x.ready,0).astype(int)


def extend(previous,folder,total):
    prior = pd.read_csv(OUT/previous/"cumulative.csv",dtype={"screen":str})
    np.testing.assert_allclose(prior[f"holm{total-24}"],holm(prior.p,total-24))
    columns = ["screen","feed","family","minutes","p"]
    data = prior[columns].copy()
    path = OUT/folder/"summary.csv"
    if path.exists():
        new = pd.read_csv(path,usecols=columns[1:]).assign(screen=folder)
        np.testing.assert_allclose(pd.read_csv(path).holm,holm(new.p,24))
        data = pd.concat([data,new],ignore_index=True)
    assert not data.duplicated(columns[:-1]).any()
    data[f"holm{total}"] = holm(data.p,total)
    data.to_csv(OUT/folder/"cumulative.csv",mode="x",index=False)
    print(len(data),data[f"holm{total}"].min())


if __name__=="__main__":
    run("056",signal,(3,4,5),"AR")
    extend("055","056",168)
