"""Lock selection using 2021-25 first, then evaluate the untouched earlier interval."""
import pandas as pd
import numpy as np
from tradingagents.gold_sniper_v4 import (
    OUT,GRID,MORE,MIXED,build_replay,evaluate,bootstrap,daily_factors,FIRST,END,HOLD,SPLIT
)


def choose():
    table=pd.concat([pd.read_csv(OUT/p).assign(stage=i+1)
                     for i,p in enumerate(("screen.csv","round2.csv","round3.csv"))])
    assert table.shape[0]==576
    chosen=[]
    for period in ("train","full"):
        a=table[table.period==period]
        z=a[a.cost=="base"].copy().set_index("label")
        stress=a[a.cost=="stress"].set_index("label")
        for col in ("cagr","net_usd","max_dd_pct","payout","net_ex_top2","last_exit","wins"):
            z["stress_"+col]=stress[col]
        z["min_cagr"]=z[["stress_cagr","cagr"]].min(axis=1)
        z["viable"]=(z.payout>8)&(z.stress_payout>8)&(z.min_cagr>0)&(z.max_dd_pct<=15)&(z.stress_max_dd_pct<=15)&(z.wins>=3)&(z.stress_wins>=3)
        z=z.sort_values(["viable","min_cagr"],ascending=False)
        z.to_csv(OUT/(period+"_ranking.csv"))
        for stage in (1,2,3):
            row=z[z.stage==stage].iloc[0]
            chosen.append(dict(sample=period,stage=stage,label=row.name,viable=row.viable))
        if period=="full":
            for reason,field in [("highest","cagr"),("tail","net_ex_top2")]:
                best=z[z.payout>8][field].idxmax()
                chosen.append(dict(sample=reason,stage=z.loc[best,"stage"],label=best,viable=z.loc[best,"viable"]))
    picks=pd.DataFrame(chosen)
    picks.to_csv(OUT/"selection.csv",index=False)
    print(picks.to_string(index=False),flush=True)
    return [v for v in GRID+MORE+MIXED if v.label in set(picks.label)]


def validate():
    selected=choose()
    results,mc,logs,wf,curve=[],[],[],[],[]
    for hold in (False,True):
        steps,cal=build_replay(hold,2)
        dates=np.array([s.now.date().isoformat() for s in steps])
        def interval(left,right):
            a,b=dates.searchsorted([left,right])
            return steps[a:b]
        for v in selected:
            print(hold,v.label,flush=True)
            samples=[("holdout",HOLD,FIRST,48)] if hold else [("full",FIRST,END,51),("late",SPLIT,END,21)]
            for sample,left,right,months in samples:
                for stress in (False,True):
                    e,r=evaluate(v,interval(left,right),cal,stress,months)
                    params=dict(label=v.label,sample=sample,cost="stress" if stress else "base")
                    results.append({**params,**r})
                    logs.extend({**params,**item} for item in e.log)
                    curve.extend(dict(**params,date=d,equity=value) for d,value in e.daily.items())
                    if sample=="late":
                        continue
                    for block in (5,20):
                        ret,dd=bootstrap(daily_factors(e),block)
                        mc.append(dict(**params,block=block,paths=len(ret),loss=100*np.mean(ret<0),
                                       dd15=100*np.mean(dd>=15),dd95=np.percentile(dd,95),
                                       target=100*np.mean(ret>=100*(1.2**(months/12)-1)),
                                       median=np.median(ret)))
            if hold:
                continue
            for q in pd.date_range("2022-01-01",periods=13,freq="QS"):
                a,b,c=[str(k.date()) for k in (q-pd.DateOffset(years=1),q,q+pd.DateOffset(months=3))]
                x,y=[evaluate(v,interval(a,b),cal,cost,12)[1] for cost in (False,True)]
                score=min(x["net_usd"],y["net_usd"])
                eligible=all((r["payout"] or 0)>8 and r["wins"]>=3 and r["max_dd_pct"]<=15 and r["net_usd"]>0 for r in (x,y))
                z=evaluate(v,interval(b,c),cal,False,3)[1]
                wf.append(dict(label=v.label,train=a,test=b,end=c,train_score=score,eligible=eligible,
                               net=z["net_usd"],dd=z["max_dd_pct"],trades=z["trades"]))
        for name,items in [("validation",results),("trades",logs),("daily",curve),("monte_carlo",mc),("walk_forward",wf)]:
            pd.DataFrame(items).to_csv(OUT/(name+".csv"),index=False,float_format="%.8f")


if __name__=="__main__":
    validate()

