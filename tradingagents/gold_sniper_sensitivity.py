from pathlib import Path
import json
import pandas as pd
import numpy as np
from tradingagents.gold_six import ROOT, OUT, Research, entries, stats, calendar_days, prepare, stream, confirmation_steps, daily_factors, bootstrap
with np.load(ROOT/"bars.npz") as src:
    frames={k:pd.DataFrame(v).set_index("time") for k,v in src.items()}
spec=json.loads((ROOT/"spec.json").read_text())
cal=calendar_days(Path("../calendar.csv"))
base=stream("Sync",confirmation_steps(prepare(frames,cal,spec),2))
small=pd.read_csv(ROOT/"m5_external.csv",index_col=0,parse_dates=True)
bars={x[0].to_pydatetime():tuple(x[1:5]) for x in small.itertuples(name=None)}
seq=entries(base,bars)["Sniper"]
rows=[]
for period,steps in [("full",seq),("walk",[s for s in seq if s.now.year>=2024])]:
    for stress in (False,True):
        engine=Research("trend",.005,spec,cal,stress)
        engine.name="Sniper"
        metrics=engine.run(steps)
        assert all(t["initial_risk"]>0 for t in engine.log)
        for block in (5,20):
            ret,dd=bootstrap(daily_factors(engine),block)
            rows.append(dict(period=period,cost="stress" if stress else "base",block=block,**metrics,**stats(engine.log),loss=(ret<0).mean()*100,dd20=(dd>=20).mean()*100,dd95=np.percentile(dd,95)))
pd.DataFrame(rows).to_csv(OUT/"sniper_050.csv",index=False,float_format="%.8f")
print(pd.DataFrame(rows)[["period","cost","block","trades","net_usd","max_dd_pct","payout","loss","dd20","net_ex_top2"]])
