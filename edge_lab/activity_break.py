"""038. Frozen lagged M15 activity, then a distinct M5 close."""
import numpy as np
import pandas as pd
from .activity import study, OUT
from .nested import inputs, match, smd, measure, summarize, inference


def setup(x, ratios):
    anchor = (x.index - pd.Timedelta(minutes=5)).floor("15min")
    ratio = ratios.reindex(anchor).to_numpy()
    high = x.high.rolling(3).max().shift().reindex(anchor).to_numpy()
    low = x.low.rolling(3).min().shift().reindex(anchor).to_numpy()
    valid = x.ready & np.isfinite(ratio + high + low)
    close = x.close.shift()
    side = (close > high).astype(int) - (close < low).astype(int)
    first = side.ne(0).groupby(anchor).cumsum().eq(1)
    return valid, side * valid * first, ratio


def run():
    dest = OUT/"038"
    slots = study("nativeM5")
    frozen = pd.read_parquet(OUT/"035"/"slots.parquet")
    pd.testing.assert_frame_equal(slots.reset_index(drop=True),
        frozen.loc[frozen.era=="nativeM5", slots.columns].reset_index(drop=True))
    x = inputs("MT5")
    valid, side, ratio = setup(x, slots.set_index("entry").ratio)
    x["full"] &= valid
    audits, events, paths = [], [], []
    for k in (1.3,1.5,1.7):
        m = pd.DataFrame(match(x, side * (ratio >= k), f"AB{k}", "MT5"))
        events.append(m)
        p = m[m.status=="paired"]
        v = smd(p.vol,p["mean"],p.second) if len(p) else np.nan
        gaps = m.status.eq("gap").sum()
        coverage = len(p)/len(m)
        passed = len(p)>=30 and coverage>=.90 and abs(v)<=.10 and gaps==0
        audits.append(dict(k=k,n=len(m),pairs=len(p),coverage=coverage,smd=v,gaps=gaps,passed=passed))
        if passed:
            paths.extend(measure(x,p))
    audit = pd.DataFrame(audits)
    print(audit.to_string(index=False))
    audit.to_csv(dest/"balance.csv",index=False,mode="x")
    pd.concat(events,ignore_index=True).to_parquet(dest/"signals.parquet",index=False)
    if not paths:
        return
    data = pd.concat(paths,ignore_index=True)
    data.to_parquet(dest/"paths.parquet",index=False)
    for title,extra in [("quarter",["quarter"]),("conditional",["session","regime","side"]),("summary",[])]:
        keys = ["family","minutes"]+extra
        rows = []
        for key,g in data.groupby(keys):
            r = dict(zip(keys,key),**summarize(g))
            if not extra:
                r.update(inference(g))
            rows.append(r)
        result = pd.DataFrame(rows)
        if not extra:
            result = result.sort_values("p")
            result["holm"] = np.minimum(1,np.maximum.accumulate(result.p.to_numpy()*(12-np.arange(len(rows)))))
            print(result[["family","minutes","net","stress","edge","holm"]].to_string(index=False))
        result.to_csv(dest/f"{title}.csv",index=False)


if __name__=="__main__":
    run()
