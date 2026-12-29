"""041. Reconcile timestamps without loading outcome prices."""
import json
import numpy as np
import pandas as pd
from .data import DATA, OUT, ROOT, THAI, clocks, sha


def count(grid, index):
    return sum((grid + pd.Timedelta(minutes=i)).isin(index).astype(int) for i in range(5))


def inspect_year(grid, year, manifest):
    stem = f"m1_{year}"
    raw = ROOT/f"{stem}.csv"
    meta = manifest.loc[manifest.source == stem].set_index("tf")
    assert meta.raw_hash.eq(sha(raw)).all()
    stamps = pd.read_csv(raw, sep=";", header=None, usecols=[0])[0]
    wall = pd.DatetimeIndex(pd.to_datetime(stamps, format="%Y%m%d %H%M%S"))
    c = clocks(wall)
    bad = (c["ny"] != c["legacy"]) | wall.duplicated(keep=False) | c["ny"].isna()
    quarantine = wall.normalize().isin(wall[bad].normalize())
    out = pd.DataFrame(index=grid)
    for name, index in c.items():
        out[name] = count(grid, index)
    for tf in ("M1","M5"):
        path = DATA/"legacy"/f"{stem}_{tf}.parquet"
        assert sha(path) == meta.loc[tf,"sha256"]
        index = pd.read_parquet(path, columns=[]).index
        assert index.is_unique and index.is_monotonic_increasing
        if tf == "M1":
            assert index.equals(c["ny"][~quarantine])
            out["retained"] = count(grid,index)
            out["first"] = grid.isin(index)
        else:
            out["present"] = grid.isin(index)
    out["quarantined"] = count(grid,c["ny"][quarantine]) > 0
    return out


def run():
    lock = json.loads((OUT/"023b"/"lock.json").read_text())
    for name in ("manifest.csv","news.csv"):
        assert sha(DATA/name) == lock[name]
    manifest = pd.read_csv(DATA/"manifest.csv")
    src = OUT/"040"/"signals.parquet"
    d = pd.read_parquet(src,columns=["feed","family","time","day","status"])
    d = d[d.feed=="legacy"].reset_index(drop=True)
    cal = pd.read_csv(DATA/"news.csv",index_col=0).status
    assert d.day.map(cal).eq("CLEAR").all() and not d.duplicated(["family","day"]).any()
    t = pd.DatetimeIndex(d.time).repeat(13) + pd.to_timedelta(np.tile(np.arange(13)*5,len(d)),unit="min")
    assert (t.tz_convert(THAI).strftime("%Y-%m-%d")==np.repeat(d.day.to_numpy(),13)).all()
    grid = t.unique().sort_values()
    b = pd.concat([inspect_year(grid[grid.year==y],y,manifest) for y in grid.year.unique()])
    b["mismatch"] = b.present != b.retained.eq(5)
    b["cause"] = np.select([b.present, (b.ny<5)&(b.legacy<5), b.quarantined],
                           ["complete","raw_incomplete","quarantine"],default="unexplained")
    missing = ~b.present.reindex(t).to_numpy().reshape(-1,13)
    d["missing"] = missing.sum(axis=1)
    d["terminal_only_with_open"] = (d.missing==1)&missing[:,-1]&b["first"].reindex(t[12::13]).to_numpy()
    gaps = b[~b.present]
    summary = dict(events=len(d),gap_events=int(d.missing.gt(0).sum()),distinct_slots=len(b),
        missing_slots=len(gaps),causes=gaps.cause.value_counts().to_dict(),
        raw_share=float(gaps.cause.eq("raw_incomplete").mean()),aggregation_errors=int(b.mismatch.sum()),
        flag_errors=int((d.status.eq("gap")!=d.missing.gt(0)).sum()),
        terminal_only_with_open=int(d.terminal_only_with_open.sum()),source_sha256=sha(src))
    dest = OUT/"041"
    with (dest/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2)
    b.to_parquet(dest/"grid.parquet")
    d.to_parquet(dest/"events.parquet",index=False)
    print(summary)


if __name__=="__main__":
    run()
