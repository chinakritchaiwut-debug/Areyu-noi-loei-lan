import numpy as np,pandas as pd
from tradingagents.gold_backtest import thai_time
src=np.load("../gold-data/bars.npz")["M15"]
idx=pd.DatetimeIndex([thai_time(t) for t in src["time"]]).tz_convert("UTC")+pd.Timedelta(minutes=10)
tick=pd.Series(src["close"],index=idx)
x=pd.read_csv("../gold-data/m5_external.csv",index_col=0,parse_dates=True)
print(pd.DataFrame({l:(tick-x.close.shift(freq=pd.Timedelta(minutes=l))).abs().reindex(idx) for l in (-120,-60,0,60)}).resample("MS").median().round(2).to_string())
