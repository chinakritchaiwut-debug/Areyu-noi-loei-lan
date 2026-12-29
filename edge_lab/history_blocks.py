"""053. Predeclared disjoint M15 blocks, timestamps and labels only."""
import json
import numpy as np
import pandas as pd
from .data import DATA, ROOT, OUT, THAI, sha, calendar_days, new_calendar


def longest(flags):
    best = current = 0
    for flag in flags:
        current = current+1 if flag else 0
        best = max(best,current)
    return best


def observed(days,index):
    slots = days.tz_localize(THAI).repeat(68)+pd.to_timedelta(np.tile(np.arange(28,96)*15,len(days)),unit="min")
    return slots.tz_convert("UTC").isin(index).reshape(-1,68).sum(axis=1)


def run():
    pin = json.loads((OUT/"023b"/"lock.json").read_text())
    for name in ("manifest.csv","news.csv"):
        assert sha(DATA/name)==pin[name]
    assert sha(ROOT.parent/"calendar.csv")=="f4e92bca4168cfe6e4598d3d2a69ac933dfd6c7c94550e056498a418e3efaf5e"
    documented = "da0025f08aff16cf6870144c809bd462ad3da5e118a6336b9eb3c232129aadee"
    observed_hash = sha(ROOT/"calendar_extra.csv")
    # Retain discrepancies and fail the affected source even if day labels agree.
    source_ok = observed_hash==documented
    rebuilt = calendar_days(ROOT.parent/"calendar.csv","2010-01-01","2025-04-01")
    rebuilt.update(new_calendar())
    cal = pd.read_csv(DATA/"news.csv",index_col=0).status
    assert cal.index.is_unique
    manifest = pd.read_csv(DATA/"manifest.csv")
    frames,months,summary = [],[],[]
    blocks = [("nativeM15","2023-01-01","2025-04-01"),("nativeM5","2026-01-01","2026-12-01"),
              ("legacyA","2013-01-01","2018-01-01"),("legacyB","2018-01-01","2023-01-01")]
    for block,start,end in blocks:
        days = pd.bdate_range(start,end,inclusive="left")
        legacy = block.startswith("legacy")
        src = [f"m1_{y}" for y in days.year.unique()] if legacy else [block]
        indexes = []
        for name in src:
            path = DATA/("legacy" if legacy else "MT5")/f"{name}_M15.parquet"
            assert sha(path)==manifest.loc[(manifest.source==name)&(manifest.tf=="M15"),"sha256"].item()
            indexes.append(pd.read_parquet(path,columns=[]).index)
        idx = indexes[0].append(indexes[1:])
        assert idx.is_unique and idx.is_monotonic_increasing and str(idx.tz)=="UTC"
        assert idx.equals(idx.floor("15min"))
        dates = days.strftime("%Y-%m-%d")
        labels = cal.reindex(dates)
        known = labels.isin(["CLEAR","HIGH"]) & labels.eq(pd.Series(rebuilt).reindex(dates))
        d = pd.DataFrame(dict(block=block,day=days,month=days.strftime("%Y-%m"),
            known=known.to_numpy(),clear=(known & labels.eq("CLEAR")).to_numpy(),slots=observed(days,idx)))
        d["complete"] = d.clear & d.slots.eq(68)
        frames.append(d)
        m = d.groupby(["block","month"],as_index=False).agg(weekdays=("day","size"),known=("known","sum"),
            clear=("clear","sum"),complete=("complete","sum"))
        months.append(m)
        span = longest(m.complete.gt(0))
        quarters = days[d.complete.to_numpy()].to_period("Q").nunique()
        share = d.complete.sum()/d.clear.sum() if d.clear.any() else 0.
        verified = source_ok or block!="nativeM5"
        passed = verified and known.all() and span>=51 and quarters>=12 and share>=.9 and m.complete.gt(0).all()
        summary.append(dict(block=block,weekdays=len(days),unknown=(~known).sum(),clear=d.clear.sum(),
            complete=d.complete.sum(),share=share,months=len(m),longest=span,quarters=quarters,source_ok=verified,passed=passed))
    dest = OUT/"053"
    with (dest/"calendar_check.json").open("x") as f:
        json.dump(dict(documented=documented,observed=observed_hash,all_labels_equal=cal.to_dict()==rebuilt),f)
    s = pd.DataFrame(summary)
    print(s.to_string(index=False))
    s.to_csv(dest/"summary.csv",index=False,mode="x")
    pd.concat(months).to_csv(dest/"months.csv",index=False,mode="x")
    pd.concat(frames).to_parquet(dest/"days.parquet",index=False)


if __name__=="__main__":
    run()
