"""Preselect V5 from development windows only, then run new data and quarterly audits."""
import json
import pandas as pd
import numpy as np
from tradingagents.gold_sniper_v5 import (
    OUT, PERIODS, CONTROL, GRID, ROUND2, data, select, replay, bootstrap, daily_factors
)


def choose():
    s=pd.concat([pd.read_csv(OUT/n) for n in ("screen.csv","round2.csv")])
    s=s[s.label!=CONTROL.tag]
    assert len(s)==112*6 and not s.duplicated(["label","period","cost"]).any()
    def rank(table):
        a=table.groupby("label").agg(worst=("cagr","min"),average=("cagr","mean"),
            payout_floor=("payout",lambda p:p.fillna(0).min()),max_dd=("max_dd_pct","max"),
            wins_floor=("wins","min"),passes=("target","sum"))
        a["score"]=(a.worst+a.average)/2
        a["safe"]=(a.payout_floor>8)&(a.max_dd<=15)&(a.wins_floor>=3)&(a.worst>0)
        return a.sort_values(["safe","score"],ascending=False)
    early=rank(s[s.period!="C"])
    all_cases=rank(s)
    all_cases.to_csv(OUT/"ranking.csv")
    recent=s[(s.period=="C")&(s.cost=="base")&(s.payout>8)&(s.max_dd_pct<=15)]
    tags={"prior":early.index[0],"balanced":all_cases.index[0],
          "recent":recent.nlargest(1,"cagr").iloc[0].label,
          "tail":recent.nlargest(1,"net_ex_top2").iloc[0].label,"control":CONTROL.tag}
    tags.update({f"pool{i}":label for i,label in enumerate(early.index[:4])})
    lock=OUT/"selection.json"
    if lock.exists() and json.loads(lock.read_text())!=tags:
        raise ValueError("Frozen selection changed")
    lock.write_text(json.dumps(tags,indent=2))
    print(tags,flush=True)
    return tags


def validate():
    tags=choose()
    variants={v.tag:v for v in GRID+ROUND2+[CONTROL]}
    keep=set(tags.values())
    pool={v for k,v in tags.items() if k.startswith("pool")}
    summary,ledger,daily,mc,wf=[],[],[],[],[]
    for period in ("C","Older","New"):
        seq,cal=data(period)
        for label in sorted(keep):
            v=variants[label]
            steps=select(seq,v)
            for stress in (False,True):
                e,r=replay(steps,cal,v,stress,PERIODS[period][2])
                p=dict(label=label,period=period,cost="stress" if stress else "base")
                summary.append(dict(**p,**r))
                ledger.extend({**p,**t} for t in e.log)
                daily.extend(dict(**p,date=k,equity=y) for k,y in e.daily.items())
                for block in (5,20):
                    ret,dd=bootstrap(daily_factors(e),block)
                    goal=(1.2**(PERIODS[period][2]/12)-1)*100
                    mc.append(dict(**p,paths=len(ret),block=block,loss=100*np.mean(ret<0),
                                   dd15=100*np.mean(dd>=15),dd95=np.percentile(dd,95),
                                   reaches=100*np.mean(ret>=goal),median=np.median(ret)))
            if period!="C":
                continue
            dates=np.array([s.now.date().isoformat() for s in steps])
            for q in pd.date_range("2022-01-01",periods=13,freq="QS"):
                a,b,c=[str(z.date()) for z in (q-pd.DateOffset(years=1),q,q+pd.DateOffset(months=3))]
                i,j,k=dates.searchsorted([a,b,c])
                t,h=[replay(steps[i:j],cal,v,stress,12)[1] for stress in (False,True)]
                f=replay(steps[j:k],cal,v,False,3)[1]
                eligible=label in pool and all((r["payout"] or 0)>8 and r["net_usd"]>0 and
                        r["wins"]>=3 and r["max_dd_pct"]<=15 for r in (t,h))
                wf.append(dict(label=label,train=a,start=b,end=c,eligible=eligible,
                               score=min(t["net_usd"],h["net_usd"]),trades=f["trades"],
                               net=f["net_usd"],dd=f["max_dd_pct"]))
        for name,rows in [("validation",summary),("trades",ledger),("daily",daily),
                           ("monte_carlo",mc),("walk_forward",wf)]:
            pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False,float_format="%.8f")
        print("Validated",period,flush=True)


if __name__=="__main__":
    validate()

