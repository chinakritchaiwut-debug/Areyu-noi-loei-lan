"""018. Matched counterfactual paths, not concurrent positions."""
import pandas as pd
from tradingagents.gold_reach import OUT, THAI, load, distance


def result(path, side, width, trail):
    entry = path.open.iloc[0]
    barrier = -width
    for i, bar in enumerate(path.iloc[:-1].itertuples()):
        adverse = bar.low if side==1 else bar.high
        if side*(adverse-entry)<=barrier+1e-9:
            return min(barrier,side*(bar.open-entry)), i
        if trail:
            barrier=max(barrier,side*(bar.close-entry)-width)
    return side*(path.open.iloc[-1]-entry),len(path)-1


def study():
    x,calendar,start,end=load("B")
    dates=pd.read_csv(OUT/"017_days.csv")
    assert dates.day.tolist()==list(pd.bdate_range(start,end,inclusive="left").strftime("%Y-%m-%d"))
    rows=[]
    for day in dates.itertuples():
        assert day.clear==(calendar.get(day.day)=="CLEAR")
        if not day.clear or day.duplicate or day.divergent:
            continue
        assert day.conflicts==0
        grid=pd.date_range(day.day+" 09:00",periods=157,freq="5min",tz=THAI)
        b=x.reindex(grid)
        if b.open.iloc[:96].isna().any():
            assert day.status=="history_gap"
            continue
        width=distance(b.iloc[84:96])
        path=b.iloc[96:]
        gap=path.open.isna().any()
        assert day.status==("path_gap" if gap else "ok")
        for trail in (False,True):
            for side in (1,-1):
                row=dict(day=day.day,half=day.half,trail=trail,side=side,width=width,gap=gap)
                if not gap:
                    gross,offset=result(path,side,width,trail)
                    row.update(gross=gross,offset=offset,base=gross-.31,stress=gross-.56)
                rows.append(row)
    return pd.DataFrame(rows)


def report(data):
    for (half,trail),group in data.groupby(["half","trail"]):
        ok=group[~group.gap]
        pairs=ok.groupby("day").stress.mean()
        assert len(pairs)*2==len(ok)
        v=ok.stress
        yield dict(half=half,trail=trail,days=len(pairs),gaps=group.gap.sum()//2,
                   base=ok.base.mean(),stress=pairs.mean(),
                   stress_ex2=pairs.sum()-pairs.nlargest(2).clip(lower=0).sum(),
                   stress_payout=v[v>0].mean()/(-v[v<0].mean()))


if __name__=="__main__":
    data=study()
    data.to_csv(OUT/"018_paths.csv",index=False)
    summary=pd.DataFrame(report(data))
    summary.to_csv(OUT/"018.csv",index=False)
    print(summary.to_string(index=False))
