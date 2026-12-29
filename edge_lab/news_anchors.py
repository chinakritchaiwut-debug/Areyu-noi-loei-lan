"""032. BLS schedule only. No realized data or terminal connection."""
import pandas as pd
from .data import ROOT, DATA, OUT, THAI, NY, sha

# https://www.bls.gov/schedule/2026/home.htm (ET release dates January–November)
DATES={"Non-Farm Employment Change":[9,11,6,3,8,5,2,7,4,2,6],
       "CPI m/m":[13,13,11,10,12,10,14,12,11,14,10]}


def compare(raw,cal):
    ref=pd.DataFrame([(event,pd.Timestamp(year=2026,month=i,day=d,hour=8,minute=30,tz=NY))
                      for event,days in DATES.items() for i,d in enumerate(days,1)],
                     columns=["event","eastern"])
    ref["utc"]=ref.eastern.dt.tz_convert("UTC")
    ref["thai"]=ref.eastern.dt.tz_convert(THAI)
    ref["blocked"]=ref.thai.dt.strftime("%Y-%m-%d").map(cal).eq("HIGH")
    r=raw.loc[raw.currency.eq("USD") & raw.event.isin(DATES)].copy()
    r["utc"]=pd.to_datetime(r.date+" "+r.time,format="%a %b %d %Y %H:%M",utc=True)
    r=r[r.utc.dt.year.eq(2026)&r.utc.dt.month.le(11)]
    r["duplicate"]=r.duplicated(["event","utc"],keep=False)
    result=ref.merge(r[["event","utc","duplicate","impact"]],how="outer",on=["event","utc"],indicator=True)
    result["pass"]=result._merge.eq("both") & result.duplicate.eq(False) & result.blocked.eq(True) & result.impact.eq("High")
    return result


if __name__=="__main__":
    src=ROOT/"calendar_extra.csv"
    news=DATA/"news.csv"
    d=compare(pd.read_csv(src,usecols=["date","time","event","currency","impact"]),
              pd.read_csv(news,index_col=0).status)
    d.to_csv(OUT/"032"/"anchors.csv",index=False,mode="x")
    (OUT/"032"/"sources.sha256").write_text("".join(f"{sha(p)}  {p.name}\n" for p in [src,news]))
    print(len(d),d["pass"].sum(),d.utc.dt.hour.value_counts())
