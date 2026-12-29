"""033. Policy announcement clocks and saved date masks, no prices."""
import pandas as pd
from .data import ROOT,DATA,OUT,THAI,NY,sha


DATES=["2026-"+s for s in ("01-28","03-18","04-29","06-17","07-29","09-16","10-28")]
TAGS=("FOMC Statement","Federal Funds Rate")


def compare(raw,cal):
    ref=pd.DataFrame([(name,pd.Timestamp(day+" 14:00",tz=NY))
                      for day in DATES for name in TAGS],columns=["event","eastern"])
    ref["utc"]=ref.eastern.dt.tz_convert("UTC")
    ref["thai"]=ref.utc.dt.tz_convert(THAI)
    ref["day"]=ref.thai.dt.strftime("%Y-%m-%d")
    ref["rollover"]=ref.day.eq((ref.eastern+pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    ref["blocked"]=ref.day.map(cal).eq("HIGH")
    r=raw.loc[raw.currency.eq("USD")&raw.event.isin(TAGS)].copy()
    r["utc"]=pd.to_datetime(r.date+" "+r.time,format="%a %b %d %Y %H:%M",utc=True)
    r=r[r.utc.dt.year.eq(2026)&r.utc.dt.month.le(11)]
    r["dup"]=r.duplicated(["utc","event"],keep=False)
    result=ref.merge(r[["utc","event","impact","dup"]],how="outer",on=["event","utc"],indicator=True)
    result["pass"]=result._merge.eq("both")&result.impact.eq("High")&result.dup.eq(False)&result.blocked.eq(True)&result.rollover.eq(True)
    return result


def overlaps(stamps,days):
    t=pd.DatetimeIndex(pd.to_datetime(stamps,utc=True)).tz_convert(THAI)
    if t.hasnans:
        raise ValueError("Missing benchmark timestamp")
    return t.strftime("%Y-%m-%d").isin(days).sum()


if __name__=="__main__":
    dest=OUT/"033"
    src=ROOT/"calendar_extra.csv"
    news=DATA/"news.csv"
    pairs=OUT/"023b"/"MT5.parquet"
    matched=OUT/"028"/"matches.parquet"
    assert sha(matched)==matched.with_suffix(".sha256").read_text().strip()
    d=compare(pd.read_csv(src,usecols=["date","time","currency","impact","event"]),
              pd.read_csv(news,index_col=0).status)
    days=d.day.dropna().unique()
    assert len(days)==7
    a=pd.read_parquet(pairs,columns=["time","control","status"])
    b=pd.read_parquet(matched,columns=["feed","supported","controls"])
    rows=[]
    for label,t in [("events",a.time),("random",a.loc[a.status=="paired","control"]),
                    ("balanced",b.loc[b.feed.eq("MT5")&b.supported,"controls"].explode())]:
        rows.append(dict(role=label,n=len(t),overlaps=overlaps(t,days)))
    d.to_csv(dest/"anchors.csv",index=False,mode="x")
    pd.DataFrame(rows).to_csv(dest/"checks.csv",index=False)
    (dest/"sources.sha256").write_text("".join(f"{sha(f)}  {f.name}\n" for f in (src,news,pairs,matched)))
    print(len(d),d["pass"].sum(),rows)
