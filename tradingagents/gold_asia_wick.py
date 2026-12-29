"""009. Thai morning shadow rejection, offline signal diagnostic."""
import pandas as pd
from tradingagents.gold_opening_failure import OUT, THAI, load


def signal(history):
    o, c = history.open.iloc[0], history.close.iloc[-1]
    h, l = history.high.max(), history.low.min()
    upper, lower = h-max(o,c), min(o,c)-l
    if h<=l or abs(upper-lower)<1e-8:
        return 0, False
    return (1 if lower>upper else -1), bool(2*max(upper,lower)>=h-l-1e-8)


def study(x, cal, start, end):
    records = []
    for date in pd.bdate_range(start,end,inclusive="left"):
        day = str(date.date())
        row = dict(day=day, half="early" if day<"2023-02-01" else "late",
                   status="blocked", selected=False, side=0)
        records.append(row)
        if cal.get(day)!="CLEAR":
            continue
        idx = pd.date_range(day+" 07:00", periods=49, freq="5min", tz=THAI)
        bars = x.reindex(idx)
        gaps = bars.open.isna()
        row.update(history_gaps=int(gaps.iloc[:12].sum()), outcome_gaps=int(gaps.iloc[12:].sum()))
        if row["history_gaps"]:
            row.update(status="history_gap")
            continue
        side, selected = signal(bars.iloc[:12])
        row.update(side=side,selected=selected)
        if side==0:
            row.update(status="tie")
        elif row["outcome_gaps"]:
            row.update(status="outcome_gap")
        else:
            gross = side*(bars.open.iloc[-1]-bars.open.iloc[12])
            row.update(status="ok",gross=gross,base=gross-.31,stress=gross-.56)
    return pd.DataFrame(records)


def report(data):
    for name, subset in [("all",data[data.side!=0]), ("rejection",data[data.selected])]:
        for phase in ("early","late","both"):
            d = subset if phase=="both" else subset[subset.half==phase]
            good = d[d.status=="ok"]
            net = good.stress
            yield dict(group=name, phase=phase, events=len(d), gaps=len(d)-len(good),
                       n=len(good), base=good.base.mean(), stress=net.mean(),
                       stress_ex2=net.sum()-net.nlargest(2).clip(lower=0).sum())


if __name__=="__main__":
    days = study(*load("C"))
    days.to_csv(OUT/"009_days.csv",index=False)
    print(days.status.value_counts())
    summary = pd.DataFrame(report(days))
    summary.to_csv(OUT/"009.csv", index=False)
    print(summary.to_string(index=False))
