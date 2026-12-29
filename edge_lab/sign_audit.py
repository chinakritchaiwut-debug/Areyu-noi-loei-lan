"""057. Cross-feed agreement at frozen pre-entry timestamps."""
import json
import numpy as np
import pandas as pd
from .data import DATA, OUT, THAI, sha


def history(t):
    return t.repeat(6)-pd.to_timedelta(np.tile([90,75,60,45,30,15],len(t)),unit="min")


def pattern(values):
    assert values.shape[1]==6 and np.isfinite(values).all()
    signs = np.sign(np.diff(values,axis=1))
    final = signs[:,-1]
    ok = (signs==final[:,None]*np.array([-1,1,-1,1,1])).all(axis=1)
    return np.where(ok,final,0), (signs==0).any(axis=1)


def inspect(paths,manifest):
    indexes = []
    for path in paths:
        p = manifest[(manifest.provider==path.parent.name)&
                     (manifest.source+"_"+manifest.tf+".parquet"==path.name)]
        assert sha(path)==p.sha256.item()
        indexes.append(pd.read_parquet(path,columns=[]).index)
    idx = indexes[0].append(indexes[1:])
    assert idx.is_unique and idx.is_monotonic_increasing and str(idx.tz)=="UTC"
    return idx


def closes(paths,stamps):
    assert len(stamps)>0
    s = pd.concat([pd.read_parquet(p,columns=["close"]) for p in paths]).close
    return s.loc[stamps].to_numpy().reshape(-1,6)


def run():
    dest = OUT/"057"
    pin = json.loads((OUT/"023b"/"lock.json").read_text())
    for name in ("manifest.csv","news.csv"):
        assert sha(DATA/name)==pin[name]
    manifest = pd.read_csv(DATA/"manifest.csv")
    cal = pd.read_csv(DATA/"news.csv",index_col=0).status
    file = OUT/"056"/"signals.parquet"
    assert sha(file)==json.loads((dest/"lock.json").read_text())["data_version"].split()[-1]
    events = pd.read_parquet(file,columns=["family","feed","time","side","day"])
    events = events[events.family=="AR4"].copy()
    assert events.day.map(cal).eq("CLEAR").all() and not events.day.duplicated().any()
    events["quarter"] = events.time.dt.tz_convert(THAI).dt.tz_localize(None).dt.to_period("Q").astype(str)
    legacy = [DATA/"legacy"/f"m1_{y}_M15.parquet" for y in (2023,2024,2025)]
    idx = inspect(legacy,manifest)
    jobs = []
    for era,g in events.groupby("feed"):
        d = g.copy()
        times = history(pd.DatetimeIndex(d.time))
        assert (times.tz_convert(THAI).strftime("%Y-%m-%d")==np.repeat(d.day.to_numpy(),6)).all()
        src = [DATA/"MT5"/f"{era}_M15.parquet"]
        assert times.isin(inspect(src,manifest)).all()
        d["available"] = times.isin(idx).reshape(-1,6).all(axis=1)
        jobs.append((era,d,times,src))
    m5 = [DATA/"MT5"/"nativeM5_M5.parquet"]
    grid = inspect(m5,manifest)
    for era,d,times,src in jobs:
        ref = closes(src,times)
        np.testing.assert_array_equal(pattern(ref)[0],d.side)
        if era=="nativeM5":
            for i in (0,5,10):
                assert (times+pd.Timedelta(minutes=i)).isin(grid).all()
            np.testing.assert_array_equal(ref,closes(m5,times+pd.Timedelta(minutes=10)))
        valid = d.available
        d["legacy_side"] = pd.Series(pd.NA,index=d.index,dtype="Int8")
        d["flat"] = pd.Series(pd.NA,index=d.index,dtype="boolean")
        if valid.any():
            side,flat = pattern(closes(legacy,times[np.repeat(valid.to_numpy(),6)]))
            d.loc[valid,"legacy_side"] = side.astype("int8")
            d.loc[valid,"flat"] = flat
        d["same"] = d.legacy_side.eq(d.side)
        d["opposite"] = d.legacy_side.eq(-d.side)
    result = pd.concat([job[1] for job in jobs],ignore_index=True)
    for title,keys in [("summary",["feed"]),("quarter",["feed","quarter"])]:
        s = result.groupby(keys).agg(n=("day","size"),covered=("available","sum"),
            coverage=("available","mean"),agreement=("same","mean"),same=("same","sum"),
            opposite=("opposite","sum"),flat=("flat","sum"))
        s["passed"] = (s.coverage>=.9)&s.agreement.ge(.9).fillna(False)
        s.to_csv(dest/f"{title}.csv",mode="x")
        print(s.to_string())
    result.to_parquet(dest/"events.parquet",index=False)


if __name__=="__main__":
    run()
