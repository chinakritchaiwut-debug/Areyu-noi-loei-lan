"""Matched-risk controls. Do not use these results to reselect the V2 rule."""
import json
from pathlib import Path
import pandas as pd

from tradingagents.gold_sniper_v2 import (
    ROOT, OUT, FIRST, END, Rule, build, calendar_days, prices, simulate, daily_factors, bootstrap
)


def controls():
    cal=calendar_days(Path("../calendar.csv"),FIRST,END)
    spec=json.loads((ROOT/"spec.json").read_text())
    seq=build(prices(),cal,spec)
    rows=[]
    for name,steps in seq.items():
        for bp in (50,75):
            for period,a,b in (("full","2023-01-01",END),("prior",FIRST,"2023-01-01"),("all",FIRST,END)):
                sel=[s for s in steps if a<=s.now.date().isoformat()<b]
                for stress in (False,True):
                    engine,r=simulate(sel,name,Rule(bp),spec,cal,stress)
                    row=dict(name=name,bp=bp,period=period,cost="stress" if stress else "base",**r)
                    for block in (5,20):
                        ret,dd=bootstrap(daily_factors(engine),block)
                        row["loss"+str(block)]=100*(ret<0).mean()
                        row["dd20_"+str(block)]=100*(dd>=20).mean()
                    rows.append(row)
        print(name,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"controls.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    controls()
