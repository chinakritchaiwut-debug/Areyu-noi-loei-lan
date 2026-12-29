"""007. Fixed-horizon signal screen only, USD per ounce."""
import numpy as np
import pandas as pd
from tradingagents.gold_opening_failure import load, OUT, LONDON, THAI


def morning(bars):
    moves = np.diff(np.r_[bars.open.iloc[0], bars.close.iloc[:24]])
    net = moves.sum()
    return np.sign(net), abs(net)/abs(moves).sum() if net else 0.


def screen(x, cal, start, end):
    rows = []
    for d in pd.bdate_range(start, end, inclusive="left"):
        grid = pd.date_range(d.tz_localize(LONDON)+pd.Timedelta(hours=8),
                             periods=85, freq="5min")
        thai = grid.tz_convert(THAI)
        assert thai[0].date() == thai[-1].date()
        day = str(thai[0].date())
        record = dict(day=day, half="early" if day<"2023-02-01" else "late")
        rows.append(record)
        if cal.get(day) != "CLEAR":
            record.update(status="blocked")
            continue
        bars = x.reindex(grid)
        if bars.open.iloc[:24].isna().any():
            record.update(status="missing_history")
            continue
        side, efficiency = morning(bars)
        record.update(side=side, efficiency=efficiency)
        if not side:
            record.update(status="flat")
        elif bars.open.iloc[24:].isna().any():
            record.update(status="missing_outcome")
        else:
            gross = side*(bars.open.iloc[-1]-bars.open.iloc[24])
            record.update(status="ok", gross=gross, base=gross-.31, stress=gross-.56)
    return pd.DataFrame(rows)


def study():
    data = screen(*load("C"))
    data.to_csv(OUT/"007_days.csv", index=False)
    print(data.status.value_counts())
    rows = []
    for label, sub in [("all", data), ("efficient", data[data.efficiency>=.5])]:
        for half in ("early", "late", "both"):
            part = sub if half=="both" else sub[sub.half==half]
            valid = part[part.status=="ok"]
            rows.append(dict(group=label, half=half, n=len(valid),
                             gaps=(part.status=="missing_outcome").sum(),
                             gross_mean=valid.gross.mean(), base_mean=valid.base.mean(),
                             stress_mean=valid.stress.mean(),
                             stress_ex2=valid.stress.sum()-valid.stress.nlargest(2).clip(lower=0).sum()))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"007.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    study()
