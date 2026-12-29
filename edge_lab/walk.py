"""024. Fixed eligibility rule and descriptive block intervals."""
import numpy as np
import pandas as pd
from .study import H, DEST, OUT
from .data import sha

def eligible(train,year):
    assert train.year.lt(year).all()
    use=train[train.status=="paired"]
    def positive(s):
        return s.net.mean()>0 and s.edge.mean()>0
    positive_train=len(use)>=60 and positive(use) and all(
        positive(use[use.year==i]) for i in (year-2,year-1))
    return positive_train,positive_train and not train.status.eq("gap").any()

def interval(x):
    totals=x.groupby("quarter").edge.agg(["sum","size"])
    rng=np.random.default_rng(2401)
    take=rng.integers(len(totals),size=(10000,len(totals)))
    samples=totals["sum"].to_numpy()[take].sum(1)/totals["size"].to_numpy()[take].sum(1)
    return np.quantile(samples,[.025,.975])

def run():
    folder=OUT/"024"
    file=DEST/"legacy.parquet"
    rows,ci=[],[]
    data=pd.read_parquet(file)
    data=data[data.scale==1].copy()
    data["year"]=data.day.str[:4].astype(int)
    data["quarter"]=pd.to_datetime(data.day).dt.to_period("Q")
    for family,d in data.groupby("family"):
        for h in H:
            minutes=h*5
            g=d.assign(net=d[f"stress_{minutes}"],edge=d[f"stress_{minutes}"]-d[f"random_stress_{minutes}"])
            for year in range(2019,2025):
                train=g[g.year<year]
                test=g[(g.year==year)&g.status.eq("paired")]
                passed,allowed=eligible(train,year)
                rows.append(dict(family=family,minutes=minutes,year=year,
                    training_pairs=train.net.count(),training_gaps=train.status.eq("gap").sum(),
                    positive_train=passed,eligible=allowed,test_pairs=len(test),
                    next_net=test.net.mean(),next_excess=test.edge.mean()))
            evals=g[(g.year>=2019)&g.status.eq("paired")]
            low,high=interval(evals)
            ci.append(dict(family=family,minutes=minutes,n=len(evals),
                       stress=evals.net.mean(),excess=evals.edge.mean(),low=low,high=high))
    results=pd.DataFrame(rows)
    results.to_csv(folder/"folds.csv",index=False,mode="x")
    pd.DataFrame(ci).to_csv(folder/"intervals.csv",index=False,mode="x")
    (folder/"source.sha256").write_text(sha(file))
    print(len(rows),results.positive_train.sum(),results.eligible.sum(),len(ci))
    print(results[results.eligible].to_string(index=False))

if __name__=="__main__":
    run()
