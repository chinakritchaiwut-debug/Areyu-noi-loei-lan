from datetime import datetime, UTC
from pathlib import Path
import numpy as np
import MetaTrader5 as mt
from tradingagents.xauusd import _demo_identity
import json
import pandas as pd
from tradingagents.gold_backtest import calendar_days,prepare
from tradingagents.gold_v2 import confirmation_steps
from tradingagents.gold_payout import stream

root=Path("../gold-data")
with np.load(root/"bars.npz") as src:
    frames={k:pd.DataFrame(v).set_index("time") for k,v in src.items()}
steps=stream("Sync",confirmation_steps(prepare(frames,calendar_days(Path("../calendar.csv")),json.loads((root/"spec.json").read_text())),2))
from tradingagents.gold_backtest import thai_time
times={thai_time(t):int(t) for t in frames["M15"].index}
needed=[times[s.now]-900 for s in steps if s.signal["pullback"] and not s.blocked]
print("needed",len(needed),flush=True)
if not mt.initialize(r"C:\Program Files\Tickmill MT5 Terminal\terminal64.exe",timeout=20000):
    raise SystemExit("MT5 unavailable")
try:
    identity=_demo_identity(mt)
    path=root/"sniper.json"
    cache=json.loads(path.read_text()) if path.exists() else {}
    fails=0
    for i,t in enumerate(needed):
        if str(t) in cache: continue
        if _demo_identity(mt)!=identity: raise SystemExit("session changed")
        ticks=mt.copy_ticks_range("XAUUSD",datetime.fromtimestamp(t,UTC),datetime.fromtimestamp(t+900,UTC),mt.COPY_TICKS_ALL)
        bars=[]
        if ticks is not None:
            for j in range(3):
                x=ticks["bid"][(ticks["time"]>=t+j*300)&(ticks["time"]<t+(j+1)*300)]
                if len(x): bars.append([x[0],x.max(),x.min(),x[-1]])
        if len(bars)==3:
            cache[str(t)]=bars
            path.write_text(json.dumps(cache))
        else:
            fails+=1
            print("empty",i,mt.last_error()[0],flush=True)
            if fails>=4: break
        if i%10==0: print(i,len(cache),flush=True)
    print("received",len(cache))
finally:
    mt.shutdown()

