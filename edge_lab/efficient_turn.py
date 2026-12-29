"""040. Rolling efficiency and bounded first counter-move."""
import json
import numpy as np
import pandas as pd
from .data import DATA, OUT, sha
from .retest import screen


def verify(x, feed):
    lock = json.loads((OUT/"023b"/"lock.json").read_text())
    for name in ("manifest.csv", "news.csv"):
        assert sha(DATA/name) == lock[name]
    manifest = pd.read_csv(DATA/"manifest.csv")
    sources = ["nativeM5"] if feed == "MT5" else [f"m1_{i}" for i in range(2017,2025)]
    for src in sources:
        mask = (manifest.source == src) & (manifest.tf == "M5")
        assert sha(DATA/feed/f"{src}_M5.parquet") == manifest.loc[mask,"sha256"].item()
    assert x.index.is_unique and x.index.is_monotonic_increasing
    return x


def signal(x, k):
    change = x.close.diff()
    d = x.close.diff(12).shift(2)
    path = change.abs().rolling(12).sum().shift(2)
    pull = change.shift()
    eligible = x.ready & (path > 0) & (100*d.abs() >= k*path)
    turn = (change.shift(2)*d > 0) & (pull*d < 0) & (3*pull.abs() <= d.abs())
    return np.sign(d).where(eligible & turn, 0).astype(int)


if __name__ == "__main__":
    screen("040", signal, [40,50,60], "ET", verify)
