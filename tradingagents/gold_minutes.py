from pathlib import Path
import numpy as np
import pandas as pd
from tradingagents.gold_backtest import thai_time
root=Path("../gold-data")
def raw_minutes(years):
    m=pd.concat([pd.read_csv(root/f"m1_{year}.csv",sep=";",names=["t","open","high","low","close","vol"]) for year in years])
    m.index=pd.to_datetime(m.t,format="%Y%m%d %H%M%S",utc=False).dt.tz_localize("Europe/London",ambiguous="NaT",nonexistent="NaT").dt.tz_convert("UTC")+pd.Timedelta(hours=5)
    print("duplicates",m.index.duplicated().sum())
    m=m.loc[~m.index.duplicated(keep=False) & ~m.index.isna()].sort_index()
    return m


def load_minutes(years=(2023,2024,2025), filename="m5_external.csv"):
    m=raw_minutes(years)
    x=m.resample("5min").agg({"open":"first","high":"max","low":"min","close":"last","vol":"size"})
    x=x[x.vol==5]
    x.to_csv(root/filename)
    return x
if __name__=="__main__":
    x=load_minutes()
    src=np.load(root/"bars.npz")["M15"]
    idx=pd.DatetimeIndex([thai_time(t) for t in src["time"]]).tz_convert("UTC")+pd.Timedelta(minutes=10)
    tick=pd.Series(src["close"],index=idx)
    for lag in [-60,-15,0,15,60]:
        z=pd.concat([tick,x.close.shift(freq=pd.Timedelta(minutes=lag))],axis=1,sort=True).dropna()
        print(lag,len(z),z.diff().clip(-10,10).corr().iloc[0,1],(z.iloc[:,0]-z.close).abs().median())




