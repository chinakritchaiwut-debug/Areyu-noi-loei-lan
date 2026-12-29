"""054. Verify earlier local manifests and reconstruct exclusions from metadata."""
import json
import pandas as pd
from .data import ROOT, DATA, OUT, sha


def evidence():
    files = [ROOT/"calendar_extra.csv", DATA/"news.csv"]
    current = {p.name:sha(p) for p in files}
    rows = []
    for run in ("032","033"):
        lines = (OUT/run/"sources.sha256").read_text().splitlines()
        for name,value in current.items():
            hashes = [h for h,f in map(str.split,lines) if f==name]
            rows.append(dict(source=run,file=name,observed=value,match=hashes==[value]))
    pin = json.loads((OUT/"023b"/"lock.json").read_text())
    rows.append(dict(source="023b",file="news.csv",observed=current["news.csv"],
                     match=current["news.csv"]==pin["news.csv"]))
    return pd.DataFrame(rows)


def exclusions(raw):
    high = raw.loc[(raw.currency=="USD") & (raw.impact=="High")]
    blocked = set()
    for r in high.itertuples():
        date = pd.to_datetime(r.date,format="%a %b %d %Y")
        if isinstance(r.time,str) and ":" in r.time:
            stamp = pd.to_datetime(f"{date.date()} {r.time}",format="%Y-%m-%d %H:%M",utc=True)
            blocked.add(str(stamp.tz_convert("Asia/Bangkok").date()))
        else:
            blocked.update(str((date+pd.Timedelta(days=i)).date()) for i in (0,1))
    return blocked


def check_paths(stamps,labels):
    t = pd.DatetimeIndex(pd.to_datetime(stamps,utc=True)).tz_convert("Asia/Bangkok")
    assert not t.hasnans
    start = t.strftime("%Y-%m-%d")
    end = (t+pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
    bad = ~start.isin(labels.index[labels=="CLEAR"]) | ~end.isin(labels.index[labels=="CLEAR"])
    return dict(n=len(t),unique=t.nunique(),violations=int(bad.sum()))


def run():
    dest = OUT/"054"
    hashes = evidence()
    assert hashes.match.all()
    raw = pd.read_csv(ROOT/"calendar_extra.csv",usecols=["date","time","currency","impact"])
    blocked = exclusions(raw)
    days = pd.date_range("2026-01-01","2026-11-30").strftime("%Y-%m-%d")
    d = pd.DataFrame(index=days)
    d["rebuilt"] = ["HIGH" if day in blocked else "CLEAR" for day in days]
    d["saved"] = pd.read_csv(DATA/"news.csv",index_col=0).status.reindex(days)
    assert d.saved.eq(d.rebuilt).all() and days[d.rebuilt=="HIGH"].str[:7].nunique()==11
    rows = []
    for run_id in ("045","047","049","050","051"):
        file = OUT/run_id/"signals.parquet"
        assert sha(file)==file.with_suffix(".sha256").read_text().strip()
        m = pd.read_parquet(file,columns=["feed","time","status","controls"])
        g = m[m.feed=="nativeM5"]
        for role,t in [("event",g.time),("control",g.loc[g.status=="paired","controls"].explode())]:
            rows.append(dict(screen=run_id,role=role,**check_paths(t,d.rebuilt)))
    checks = pd.DataFrame(rows)
    for name,frame in [("sources",hashes),("paths",checks)]:
        frame.to_csv(dest/f"{name}.csv",mode="x",index=False)
    d.to_csv(dest/"dates.csv",index_label="thai_day",mode="x")
    print(d.rebuilt.value_counts(),checks.groupby("role")[["n","violations"]].sum(),sep="\n")


if __name__=="__main__":
    run()
