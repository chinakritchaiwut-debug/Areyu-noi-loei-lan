"""Read strictly paired daily Dukascopy minute files from fetch.py."""
import lzma
import numpy as np
import pandas as pd
from .data import ROOT,DATA,validate,write,sha,OHLC

def parse(blob,day):
    dtype=np.dtype([("seconds",">u4"),("open",">u4"),("close",">u4"),
                    ("low",">u4"),("high",">u4"),("volume",">f4")])
    a=np.frombuffer(lzma.decompress(blob),dtype=dtype)
    if not len(a) or (a["seconds"]>=86400).any() or (a["seconds"]%60).any():
        raise ValueError("Bad UTC offset")
    idx=pd.Timestamp(day,tz="UTC")+pd.to_timedelta(a["seconds"].astype(int),unit="s")
    x=pd.DataFrame({k:a[k].astype(float)/1000 for k in OHLC},index=idx)
    x["volume"]=a["volume"].astype(float)
    if not np.isfinite(x.volume).all() or (x.volume<0).any():
        raise ValueError("volume")
    x["spread"]=np.nan
    x=x[x.volume>0]
    validate(x)
    if len(x) and not 100<x.close.median()<20000:
        raise ValueError("check scale")
    return x

def pair_quotes(bid,ask):
    joined=bid.join(ask[OHLC].add_prefix("ask_"),how="inner")
    crossed=(joined.ask_open<joined.open)|(joined.ask_close<joined.close)
    x=joined[~crossed].copy()
    x["spread"]=x.ask_open-x.open
    return x,dict(unpaired=len(bid)+len(ask)-2*len(joined),crossed=int(crossed.sum()))

def build():
    folder=ROOT/"duka"
    frames=[]
    report=[]
    for stamp in sorted({p.name[:10] for p in folder.glob("*.bi5")}):
        paths=[folder/f"{stamp}_{k}.bi5" for k in ("BID","ASK")]
        if not all(p.exists() for p in paths):
            report.append(dict(day=stamp,status="missing side"))
            continue
        x,meta=pair_quotes(*(parse(p.read_bytes(),stamp) for p in paths))
        if len(x):
            frames.append(x)
        report.append(dict(day=stamp,status="paired",rows=len(x),**meta,
                           bid_hash=sha(paths[0]),ask_hash=sha(paths[1])))
    if not frames:
        raise SystemExit("No paired quotes. No supplement published.")
    audit=DATA/"duka_sources.csv"
    pd.DataFrame(report).to_csv(audit,index=False)
    stats=[]
    write(pd.concat(frames),"Dukascopy",1,"paired",sha(audit),stats,{})
    pd.DataFrame(stats).to_csv(DATA/"duka_manifest.csv",index=False)
    print(len(frames),"paired UTC days")

if __name__=="__main__":
    build()
