"""028. Freeze the control map before any use of outcome columns."""
import pandas as pd
import numpy as np
from .covariates import audit,report,OUT
from .data import sha


def nearest(event,pool):
    diff=np.abs(pool[:,1]-event[1])
    ok=(pool[:,0]==event[0]) & (diff<=np.log(2))
    k=min(3,int(ok.sum()))
    if not k:
        return np.zeros(len(diff))
    cutoff=np.sort(diff[ok])[k-1]
    chosen=ok & (diff<cutoff)
    ties=ok & (diff==cutoff)
    return (chosen.astype(float)+ties*(k-chosen.sum())/ties.sum())/k


def run():
    dest=OUT/"028"
    frame=pd.DataFrame(r for f in ("MT5","legacy") for r in audit(f,nearest))
    base=pd.read_parquet(OUT/"027"/"covariates.parquet")
    key=["feed","family","time"]
    assert set(map(tuple,frame[key].values))==set(map(tuple,base[base.rule=="exact"][key].values))
    assert not frame.duplicated(key).any()
    summary=pd.DataFrame(report(frame))
    assert len(summary)==23
    cols=["feed","family"]
    used=frame[frame.supported].explode(["controls","mass"])
    used["mass"]=used.mass.astype(float)
    assert np.allclose(used.groupby(key).mass.sum(),1)
    reuse=used.groupby(cols+["controls"]).mass.sum().groupby(level=[0,1]).max()
    summary=summary.join(reuse.rename("max_reuse_mass"),on=cols).join(
        frame[frame.dates==1].groupby(cols).size().rename("singletons"),on=cols)
    summary["singletons"]=summary.singletons.fillna(0).astype(int)
    summary.to_csv(dest/"summary.csv",index=False,mode="x")
    frame.to_parquet(dest/"matches.parquet",index=False)
    (dest/"matches.sha256").write_text(sha(dest/"matches.parquet"))
    print(summary.groupby("feed").agg(passes=("balanced","sum"),low=("coverage","min"),
          reuse=("max_reuse_mass","max"),singletons=("singletons","sum")))
    print(summary.loc[~summary.balanced,["feed","family","coverage","vol"]])


if __name__=="__main__":
    run()
