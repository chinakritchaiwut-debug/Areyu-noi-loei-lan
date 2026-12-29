"""047. Two-sided expansion then a close outside its entire range."""
import pandas as pd
from .midpoint_map import run as freeze, OUT, sha
from .midpoint_score import score, report


def signal(x,k):
    high,low = x.high.shift(2),x.low.shift(2)
    outside = (high>x.high.shift(3).rolling(k).max()) & (low<x.low.shift(3).rolling(k).min())
    close = x.close.shift()
    return ((close>high).astype(int)-(close<low).astype(int))*outside*x.ready


def run(folder="047",rule=signal,settings=(1,2,3),prefix="EX",anchor=None):
    audit = freeze(folder,rule,settings,prefix,anchor)
    dest = OUT/folder
    file = dest/"signals.parquet"
    assert sha(file)==file.with_suffix(".sha256").read_text()
    events = pd.read_parquet(file)
    paths = []
    cells = 0
    for era,group in audit[audit.passed].groupby("era"):
        expected = {f"{prefix}{r.k}":r.pairs for r in group.itertuples()}
        paths.extend(score(era,events,expected))
        cells += len(expected)*(3 if era=="nativeM15" else 4)
    if paths:
        report(pd.concat(paths,ignore_index=True),dest,cells)


if __name__=="__main__":
    run()
