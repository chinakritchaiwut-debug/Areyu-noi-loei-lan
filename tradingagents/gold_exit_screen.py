"""021. Paired exploration on existing 020 signals, ideal fractional sizing."""
import numpy as np
import pandas as pd
from tradingagents.gold_accel import payoff, load, OUT, THAI, direction, distance


def paths():
    x,cal,_,_=load("B")
    dates=pd.read_csv(OUT/"020_days.csv")
    assert dates.day.is_unique and dates.day.is_monotonic_increasing
    for d in dates[dates.status.isin(["ok","path_gap"])].itertuples():
        assert cal[d.day]=="CLEAR"
        b=x.reindex(pd.date_range(d.day+" 16:00",periods=73,freq="5min",tz=THAI))
        hist=b.iloc[:12]
        assert direction(hist)==d.side and np.isclose(distance(hist),d.width)
        path=b.iloc[12:]
        assert path.open.isna().any()==(d.status=="path_gap")
        for target in (.5,1,1.5,2,3,5,9,None):
            for name,cost in (("base",.31),("stress",.56)):
                row=dict(day=d.day,half=d.half,goal=f"{target}R" if target else "time",cost=name)
                if d.status=="path_gap":
                    yield dict(**row,reason="gap",r=np.nan)
                    continue
                reason,r=payoff(path,d.side,d.width,cost,target)
                if target==9:
                    assert reason==getattr(d,name+"_exit") and np.isclose(r,getattr(d,name))
                yield dict(**row,reason=reason,r=r)


def metrics(r,years):
    equity=np.r_[1.,np.cumprod(1+.005*r)]
    pnl=np.diff(equity)
    assert (equity>0).all()
    return dict(n=len(r),win_pct=100*(r>0).mean(),mean_r=r.mean(),
                payout=pnl[pnl>0].mean()/-pnl[pnl<0].mean() if min(pnl)<0<max(pnl) else np.nan,
                ex2_r=r.sum()-np.maximum(np.sort(r)[-2:],0).sum(),
                cagr=100*(equity[-1]**(1/years)-1),
                closed_dd=100*(1-equity/np.maximum.accumulate(equity)).max())


def report(df):
    for (goal,cost),g in df.groupby(["goal","cost"],sort=False):
        for phase in ("early","late","both"):
            v=g if phase=="both" else g[g.half==phase]
            yield dict(goal=goal,cost=cost,phase=phase,gaps=v.r.isna().sum(),
                       **metrics(v.r.dropna().to_numpy(),4 if phase=="both" else 2))


if __name__=="__main__":
    data=pd.DataFrame(paths())
    data.to_csv(OUT/"021_paths.csv",index=False)
    summary=pd.DataFrame(report(data))
    summary.to_csv(OUT/"021.csv",index=False)
    print(summary[summary.phase=="both"].round(3).to_string(index=False))
