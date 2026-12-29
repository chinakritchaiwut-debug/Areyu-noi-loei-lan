"""Locked risk-control diagnostic, uses no order API."""
from dataclasses import replace
import pandas as pd
import numpy as np
from tradingagents.gold_sniper_v4 import (
    Research,OUT,Variant,NY,stats,build_replay,bootstrap,daily_factors
)

RULE=Variant("Selective","hybrid","trend",75)


def weekend(at):
    t=at.astimezone(NY)
    return (t.weekday()==4 and t.hour>=15) or t.weekday()==5 or (t.weekday()==6 and t.hour<17)


def study():
    rows,mc,ledger,curve=[],[],[],[]
    for sample,hold in [("full",False),("holdout",True),("reserve","reserve")]:
        steps,cal=build_replay(hold,2)
        guarded=[replace(s,blocked=True) if weekend(s.now) else s for s in steps]
        months=48 if hold else 51
        for guard in (False,True):
            for stress in (False,True):
                e=Research(RULE,cal,stress)
                if guard:
                    e.book=replace(e.book,drawdown_limit=.14)
                r=e.run(guarded if guard else steps)
                key=dict(sample=sample,mode="Guard" if guard else "Original",cost="stress" if stress else "base")
                rows.append(dict(**key,**r,**stats(e.log),cagr=100*((r["ending_usd"]/500)**(12/months)-1)))
                ledger.extend({**key,**x} for x in e.log)
                curve.extend(dict(**key,date=d,equity=y) for d,y in e.daily.items())
                for block in (5,20):
                    ret,dd=bootstrap(daily_factors(e),block)
                    mc.append(dict(**key,block=block,paths=len(dd),loss=(ret<0).mean()*100,
                                   dd15=(dd>=15).mean()*100,dd95=np.percentile(dd,95),
                                   target=100*(ret>=100*(1.2**(months/12)-1)).mean()))
        print(sample,flush=True)
    for name,items in [("safety",rows),("safety_mc",mc),("safety_trades",ledger),("safety_daily",curve)]:
        pd.DataFrame(items).to_csv(OUT/(name+".csv"),index=False,float_format="%.8f")


if __name__=="__main__":
    study()
