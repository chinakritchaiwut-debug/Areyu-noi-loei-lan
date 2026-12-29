"""044. Exact subset weights for all quarters and complete paths."""
import json
import math
import numpy as np
import pandas as pd
from .activity import SAMPLES
from .data import DATA, OUT, THAI, sha
from .design_audit import complete_probabilities


def all_groups(p, labels):
    poly = np.ones(1)
    for label in np.unique(labels):
        group = p[labels == label]
        coeff = complete_probabilities(group)
        coeff *= np.array([math.comb(len(group),i) for i in range(len(coeff))],float)
        coeff[0] = 0.  # require at least one sampled date in this quarter
        poly = np.convolve(poly,coeff)
    return poly / np.array([math.comb(len(p),i) for i in range(len(p)+1)],float)


def simulate(p, labels, n, rng):
    hits = 0
    for _ in range(100):
        ids = np.argpartition(rng.random((100,len(p))),n-1,axis=1)[:,:n]
        covered = np.logical_and.reduce([(labels[ids]==q).any(axis=1) for q in np.unique(labels)])
        hits += (covered & (rng.random(ids.shape)<p[ids]).all(axis=1)).sum()
    return hits/10000


def counts(present):
    ready = np.logical_and.accumulate(present,axis=1)[:,8:64]
    full = np.lib.stride_tricks.sliding_window_view(present[:,8:],5,axis=1).all(axis=2)
    return ready.sum(axis=1), (ready & full).sum(axis=1)


def daily():
    lock = json.loads((OUT/"023b"/"lock.json").read_text())
    for name in ("manifest.csv","news.csv"):
        assert sha(DATA/name)==lock[name]
    manifest = pd.read_csv(DATA/"manifest.csv")
    path = DATA/"MT5"/"nativeM15_M15.parquet"
    assert sha(path)==manifest.query("source=='nativeM15' and tf=='M15'").sha256.item()
    idx = pd.read_parquet(path,columns=[]).index
    assert idx.is_unique and idx.is_monotonic_increasing and str(idx.tz)=="UTC"
    assert idx.equals(idx.floor("15min"))
    days = pd.bdate_range(*SAMPLES["nativeM15"],inclusive="left")
    cal = pd.read_csv(DATA/"news.csv",index_col=0).status
    days = days[cal.loc[days.strftime("%Y-%m-%d")].eq("CLEAR").to_numpy()]
    slots = days.tz_localize(THAI).repeat(68)+pd.to_timedelta(np.tile(np.arange(28,96)*15,len(days)),unit="min")
    ready,full = counts(slots.tz_convert("UTC").isin(idx).reshape(-1,68))
    return pd.DataFrame(dict(day=days,quarter=days.to_period("Q").astype(str),ready=ready,full=full))


def run():
    d = daily()
    a = d[d.ready>0]
    p = (a.full/a.ready).to_numpy()
    labels = pd.factorize(a.quarter)[0]
    assert d.quarter.nunique()==9
    has_all = len(np.unique(labels))==9
    joint = all_groups(p,labels)*has_all
    covered = all_groups(np.ones_like(p),labels)*has_all
    complete = complete_probabilities(p)
    rng = np.random.default_rng(4401)
    rows = []
    for fraction in (.25,.5,1.):
        n = math.ceil(len(p)*fraction)
        mc = simulate(p,labels,n,rng) if has_all else 0.
        rows.append(dict(fraction=fraction,n=n,complete=complete[n],all_quarters=covered[n],
                         joint=joint[n],mc=mc,feasible=joint[n]>=.5))
    dest = OUT/"044"
    s = pd.DataFrame(rows)
    s.to_csv(dest/"summary.csv",mode="x",index=False)
    d.to_parquet(dest/"days.parquet",index=False)
    d.assign(eligible=d.ready.gt(0)).groupby("quarter").agg(
        clear=("day","size"),eligible=("eligible","sum"),ready=("ready","sum"),full=("full","sum")
    ).to_csv(dest/"quarters.csv")
    print(s.to_string(index=False))


if __name__=="__main__":
    run()
