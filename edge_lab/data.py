"""Offline conversion. Run python -m edge_lab.data from work/TradingAgents."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from tradingagents.gold_clock_audit import clocks
from tradingagents.gold_backtest import NY, THAI, calendar_days
from tradingagents.gold_sniper_v5 import new_calendar

ROOT=Path(__file__).resolve().parents[2]/"gold-data"
OUT=ROOT.parents[1]/"outputs"/"Research"
DATA=ROOT/"parquet"
TF={1:"M1",5:"M5",15:"M15",60:"H1",240:"H4"}
OHLC=["open","high","low","close"]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate(x):
    if not x.index.is_unique or not x.index.is_monotonic_increasing or str(x.index.tz)!="UTC":
        raise ValueError("UTC order")
    if (x.index!=x.index.floor("min")).any() or not np.isfinite(x[OHLC]).all().all() or (x[OHLC]<=0).any().any():
        raise ValueError("grid/price")
    if (x.low>x[OHLC].min(axis=1)).any() or (x.high<x[OHLC].max(axis=1)).any():
        raise ValueError("OHLC")
    if (x.spread<0).any():
        raise ValueError("spread")

def aggregate(x,n,base):
    if n==base:
        return x.copy()
    g=x.groupby(x.index.floor(f"{n}min"))
    rules=dict(open="first",high="max",low="min",close="last",volume="sum",spread="max")
    if "ask_open" in x:
        rules.update(ask_open="first",ask_close="last",ask_high="max",ask_low="min")
    y=g.agg(rules)
    return y.loc[g.size()==n//base]

def write(x,provider,base,stem,raw,stats,meta,native=False):
    validate(x)
    if (x.index!=x.index.floor(f"{base}min")).any() and not native:
        raise ValueError("base grid")
    missing=x.index.to_series().diff()>pd.Timedelta(minutes=base)
    gaps=pd.DataFrame({"after":x.index.to_series().shift()[missing],"before":x.index[missing]})
    path=DATA/provider
    path.mkdir(exist_ok=True,parents=True)
    gaps.to_csv(path/f"gaps_{stem}.csv",index=False)
    for n,label in TF.items():
        if n<base or (native and n!=base):
            continue
        y=aggregate(x,n,base)
        validate(y)
        if y.empty:
            continue
        y.index.name="time"
        y["provider"]=provider
        y["timeframe"]=label
        dest=path/f"{stem}_{label}.parquet"
        y.to_parquet(dest,compression="zstd")
        stats.append(dict(provider=provider,source=stem,tf=label,rows=len(y),
            first=str(y.index[0]),last=str(y.index[-1]),gaps=int((y.index.to_series().diff()>pd.Timedelta(minutes=n)).sum()),
            zero_spread=int(y.spread.eq(0).sum()),missing_spread=int(y.spread.isna().sum()),
            raw_hash=raw,sha256=sha(dest),**meta))

def build():
    stats=[]
    with np.load(ROOT/"bars.npz") as b:
        for name,a,p,n in [(k,b[k],"bars.npz",i) for i,k in TF.items() if k in b.files]+[("M5",np.load(ROOT/"m5.npy"),"m5.npy",5)]:
            x=pd.DataFrame(a)
            labels=pd.to_datetime(x.time,unit="s")
            x.index=pd.DatetimeIndex(labels-pd.Timedelta(hours=7)).tz_localize(NY,ambiguous="NaT",nonexistent="NaT").tz_convert("UTC")
            x["server_label"]=labels.to_numpy()
            x["volume"]=x.tick_volume
            x["spread"]=x.spread*.01
            # Do not rely on a partial last bar from the capture.
            write(x.iloc[:-1],"MT5",n,"native"+name,sha(ROOT/p),stats,dict(tail_removed=1),n!=5)
    pd.DataFrame(stats).to_csv(DATA/"mt5.csv",index=False)
    print("MT5 built",flush=True)
    for f in sorted(ROOT.glob("m1_????.csv")):
        x=pd.read_csv(f,sep=";",names=["stamp",*OHLC,"volume"])
        wall=pd.DatetimeIndex(pd.to_datetime(x.stamp,format="%Y%m%d %H%M%S"))
        c=clocks(wall)
        duplicate=wall.duplicated(keep=False)
        invalid=(c["ny"]!=c["legacy"]) | duplicate | c["ny"].isna()
        # Quarantine whole source dates with clock ambiguity.
        quarantine=wall.normalize().isin(wall[invalid].normalize())
        x.index=c["ny"]
        x=x.loc[~quarantine].copy()
        x["spread"]=np.nan
        write(x,"legacy",1,f.stem,sha(f),stats,dict(duplicates=int(duplicate.sum()),
              quarantined=int(quarantine.sum()),clock_disagree=int((c["ny"]!=c["legacy"]).sum())))
        print(f.name,len(x),flush=True)
    cal=calendar_days(ROOT.parent/"calendar.csv","2010-01-01","2025-04-01")
    cal.update(new_calendar())
    pd.Series(cal,name="status").rename_axis("thai_day").to_csv(DATA/"news.csv")
    pd.DataFrame(stats).to_csv(DATA/"manifest.csv",index=False)
    print("source hashes",sha(ROOT.parent/"calendar.csv"),sha(ROOT/"calendar_extra.csv"))

if __name__=="__main__":
    build()
