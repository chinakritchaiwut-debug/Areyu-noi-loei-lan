"""037. Attribute missing support without selecting or scoring returns."""
import numpy as np
import pandas as pd
from .activity import study, read, DATA, OUT, SAMPLES
from .activity_overlap import features
from .data import sha


def classify(shape, delta):
    near = np.abs(delta) <= np.log(2)
    joint = shape & near
    if joint.any():
        return "paired", -delta[joint].max()
    if not len(shape):
        return "empty", np.nan
    return {(True, False): "shape_only", (False, True): "range_only",
            (True, True): "disjoint", (False, False): "neither"}[
                bool(shape.any()), bool(near.any())], np.nan


def audit(era, events, saved):
    slots = study(era).reset_index(drop=True)
    pd.testing.assert_frame_equal(slots, saved.loc[saved.era == era, slots.columns].reset_index(drop=True))
    bars = pd.read_parquet(DATA/"MT5"/f"{era}_M15.parquet", columns=["open","high","low","close"])
    grid = read("nativeM5_M5.parquet").index if era == "nativeM5" else bars.index
    d = features(slots, bars, grid).set_index("entry")
    assert d.index.is_unique
    pool = d[d.full & d.ratio.between(.5, 1.25)]
    for e in events.itertuples():
        r = d.loc[e.entry]
        assert r.full and r.small and r.side == e.side and r.range_log == e.log_range
        p = pool[(pool.day != r.day) & (pool.slot == r.slot) & (pool.quarter == r.quarter)]
        label, gap = classify((p.small & (p.side == r.side)).to_numpy(),
                              p.range_log.to_numpy() - r.range_log)
        assert (label == "paired") == (e.status == "paired")
        yield dict(era=era, level=e.level, entry=e.entry, support=label, min_gap=gap)


def main():
    dest = OUT/"037"
    paths = [OUT/"035"/"slots.parquet", OUT/"036"/"events.parquet"]
    slots, events = map(pd.read_parquet, paths)
    assert not events.duplicated(["era","level","entry"]).any()
    rows = pd.DataFrame(x for era in SAMPLES for x in audit(era, events[events.era == era], slots))
    assert len(rows) == len(events)
    g = rows.groupby(["era","level"])
    s = g.support.value_counts().unstack(fill_value=0).reindex(
        columns=["empty","neither","shape_only","range_only","disjoint","paired"], fill_value=0)
    s["range_alone_share"] = s.shape_only / (g.size() - s.paired)
    s["mean_min_gap"] = g.min_gap.mean()
    s["supported"] = (s.range_alone_share > .5) & (s.mean_min_gap > 0)
    s.to_csv(dest/"support.csv", mode="x")
    rows.to_parquet(dest/"events.parquet", index=False)
    (dest/"inputs.txt").write_text("\n".join(f"{p.name} {sha(p)}" for p in paths))
    print(s.to_string())


if __name__ == "__main__":
    main()
