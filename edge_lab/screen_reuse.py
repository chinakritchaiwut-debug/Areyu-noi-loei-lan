"""052. Frozen M15 screens, no return re-estimation."""
from itertools import combinations
import math
import numpy as np
import pandas as pd
from .data import OUT, sha, THAI

SCREENS = {"046":"MP3","047":"EX2","049":"RA30","051":"AC50"}


def holm(p, total):
    p = np.asarray(p, float)
    assert len(p)<=total and np.all((p>=0)&(p<=1))
    order = np.argsort(p)
    ranked = np.maximum.accumulate(p[order]*(total-np.arange(len(p))))
    return np.minimum(1,ranked[np.argsort(order)])


def controls(m):
    c = m.explode(["controls","mass"])
    w = c.mass.astype(float)
    assert (w>0).all()
    np.testing.assert_allclose(w.groupby(level=0).sum(),1)
    return w.groupby(pd.to_datetime(c.controls,utc=True)).sum()/len(m)


def compare(a,b):
    x,y = a.set_index("day").time,b.set_index("day").time
    common = x.index.intersection(y.index)
    delta = (x.loc[common]-y.loc[common]).abs()
    u,v = controls(a),controls(b)
    shared = u.index.intersection(v.index)
    same = (delta==pd.Timedelta(0)).sum()
    return dict(shared_days=len(common),date_j=len(common)/len(x.index.union(y.index)),
                near=(delta<pd.Timedelta(minutes=60)).sum(),same=same,
                start_j=same/(len(x)+len(y)-same),shared_controls=len(shared),
                shared_mass=np.minimum(u.loc[shared],v.loc[shared]).sum())


def run():
    dest = OUT/"052"
    hashes = {}
    def pin(path):
        hashes[path.relative_to(OUT).as_posix()] = sha(path)
        return path
    assert not pd.read_csv(pin(OUT/"050"/"balance.csv")).passed.any()
    frames,signals = [],[]
    for screen,primary in SCREENS.items():
        folder = OUT/("045" if screen=="046" else screen)
        file = pin(folder/"signals.parquet")
        assert sha(file)==file.with_suffix(".sha256").read_text().strip()
        m = pd.read_parquet(file)
        m = m[m.status=="paired"]
        s = pd.read_csv(pin(OUT/screen/"summary.csv"))
        np.testing.assert_allclose(holm(s.p,24),s.holm)
        counts = m.groupby(["feed","family"]).size()
        assert all(r.n==counts[r.feed,r.family] for r in s.itertuples())
        frames.append(s.assign(screen=screen))
        signals.append(m[m.family==primary])
    d = pd.concat(frames,ignore_index=True)
    assert len(d)==78 and not d.duplicated(["feed","family","minutes"]).any()
    for total in (96,120):
        d[f"holm{total}"] = holm(d.p,total)
        print(total,math.ceil(math.log2(total/.05)),d[f"holm{total}"].min())
    m = pd.concat(signals,ignore_index=True)
    assert not m.duplicated(["feed","family","day"]).any()
    assert (m.time.dt.tz_convert(THAI).dt.strftime("%Y-%m-%d")==m.day).all()
    pairs = []
    for feed,g in m.groupby("feed"):
        assert g.family.nunique()==4
        for (i,a),(j,b) in combinations(g.groupby("family"),2):
            pairs.append(dict(feed=feed,left=i,right=j,**compare(a,b)))
    stats = pd.DataFrame(pairs)
    print(stats.to_string(index=False))
    print(stats.groupby("feed")[["date_j","shared_mass"]].median())
    stats.to_csv(dest/"overlap.csv",mode="x",index=False)
    d[["screen","feed","family","minutes","p","holm","holm96","holm120"]].to_csv(
        dest/"multiplicity.csv",mode="x",index=False)
    pd.Series(hashes,name="sha256").to_csv(dest/"inputs.csv",index_label="source",mode="x")


if __name__=="__main__":
    run()
