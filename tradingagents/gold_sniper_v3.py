"""Offline market-regime replay, no terminal or model calls. Run from work/TradingAgents."""
import json
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagents.gold_backtest import thai_time
from tradingagents.gold_sniper_v2 import (
    ROOT, FIRST, END, Engine, Rule, build, frames, prices, calendar_days, stats,
    daily_factors, bootstrap,
)

OUT=Path("../../outputs/SniperV3")


@dataclass(frozen=True)
class Policy:
    bp: int=50
    strong: int=25

    @property
    def label(self):
        return f"{self.bp}bp-ADX{self.strong}"


OPTIONS=[Policy(b,a) for b in (50,60,75) for a in (25,30)]
FIXED={"V3":Policy(),"V3-75":Policy(75),"V2":Policy(),"Sync-Kijun":Policy(75)}


def technical(h):
    """H1 observations stamped at their close. Wilder-style exponential smoothing."""
    def smooth(s):
        return s.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    prev=h.close.shift()
    tr=pd.concat([h.high-h.low,(h.high-prev).abs(),(h.low-prev).abs()],axis=1).max(axis=1)
    atr=smooth(tr)
    up=h.high.diff()
    down=-h.low.diff()
    plus=smooth(up.where((up>0)&(up>down),0))
    minus=smooth(down.where((down>0)&(down>up),0))
    adx=smooth(100*(plus-minus).abs()/(plus+minus).replace(0,np.nan))
    slope=h.close.ewm(span=20,adjust=False).mean().diff(3)/atr
    data=pd.DataFrame(dict(adx=adx,vol=atr/atr.rolling(100).median(),slope=slope))
    data.index=pd.DatetimeIndex([thai_time(t+3600) for t in h.index])
    assert data.index.is_monotonic_increasing and data.index.is_unique
    return data


def classify(values,side,strong):
    if not side or not all(np.isfinite(values)):
        return "unverified"
    adx,vol,slope=values
    if vol<.60 or vol>1.80:
        return "volatility"
    if adx<18 or side*slope<.10:
        return "sideways"
    return "strong" if adx>=strong else "normal"


def annotate(steps,ta):
    for s in steps:
        if s.signal["pullback"]:
            i=ta.index.searchsorted(s.now,side="right")-1
            s.signal["features"]=tuple(ta.iloc[i]) if i>=0 and s.now-ta.index[i]<timedelta(hours=1) else (np.nan,)*3


class RegimeEngine(Engine):
    def __init__(self,name,policy,spec,cal,stress=False,cap=.15):
        super().__init__(name,Rule(policy.bp),spec,cal,stress)
        self.book=replace(self.book,drawdown_limit=cap)
        self.policy=policy
        self.streak=0
        self.resume=None
        self.pause_count=0
        self.route=name
        self.audit=[]

    def track(self,s,status):
        self.audit.append(dict(time=s.now.isoformat(),decision=status,equity=self.book.equity,
                               dd_pct=100*(1-self.book.equity/self.book.peak)))

    def decision_step(self,s):
        if self.name!="V3":
            return super().decision_step(s)
        if not s.signal["pullback"]:
            return s
        g=s.signal
        rejected=replace(s,signal=dict(g,pullback=False))
        if self.trades or s.blocked or not self.policy.bp:
            self.track(s,"occupied_or_blocked")
            return rejected
        regime=classify(g["features"],g["side"],self.policy.strong)
        if regime not in ("strong","normal"):
            self.counts[regime]+=1
            self.track(s,regime)
            return rejected
        if self.resume is not None:
            if s.now<self.resume or regime!="strong":
                self.counts["paused"]+=1
                self.track(s,"paused")
                return rejected
        source="sniper" if regime=="strong" else "sync"
        if g[source] is None:
            self.track(s,"unconfirmed")
            return rejected
        self.route=source
        self.method="trend" if source=="sniper" else "kijun"
        dd=1-self.book.equity/self.book.peak
        self.risk=self.policy.bp/10000*(.5 if dd>=.075 else 1)
        self.track(s,source)
        return replace(s,signal=dict(g,swing=g[source]))

    def open_trade(self,s,plan):
        n=len(self.trades)
        super().open_trade(s,plan)
        if len(self.trades)>n:
            if self.name=="V3":
                self.audit[-1]["decision"]="opened_"+self.route
            if self.resume is not None:
                self.resume=None
                self.streak=0
            self.trades[-1].route=self.route
            self.trades[-1].bp=round(10000*self.risk,3)

    def close(self,t,bid,lots,reason):
        super().close(t,bid,lots,reason)
        x=self.log[-1]
        x.update(route=t.route,bp=t.bp)
        if self.name=="V3":
            self.streak=self.streak+1 if x["net"]<0 else 0
            if self.streak>=4:
                self.resume=self.now+timedelta(hours=48)
                self.pause_count+=1


def qualified(a,b):
    return all((r["payout"] or 0)>8 and r["max_dd_pct"]<=15 and r["net_usd"]>0
               and r["wins"]>=3 for r in (a,b))


def study():
    OUT.mkdir(exist_ok=True)
    spec=json.loads((ROOT/"spec.json").read_text())
    cal=calendar_days(Path("../calendar.csv"),FIRST,END)
    data=prices()
    ta=technical(frames(data)["H1"])
    streams=build(data,cal,spec,joint=True)
    annotate(streams["V3"],ta)
    for name in streams:
        print(name,len(streams[name]),flush=True)
    results,logs,daily,mc,folds,train,controls,audit=[],[],[],[],[],[],[],[]
    dates={n:np.array([s.now.date().isoformat() for s in steps]) for n,steps in streams.items()}

    def run(name,policy,a,b,stress,cap=.15):
        if name=="V3-75":
            name="V3"
        i,j=dates[name].searchsorted([a,b])
        e=RegimeEngine(name,policy,spec,cal,stress,cap)
        r=e.run(streams[name][i:j])
        return e,dict(**r,**stats(e.log),pauses=e.pause_count,skipped_pause=e.counts["paused"],
                      active_months=len({t["start"][:7] for t in e.log}),
                      qualified=(stats(e.log)["payout"] or 0)>8 and r["max_dd_pct"]<=15 and r["net_usd"]>0)

    for name,policy in FIXED.items():
        for period,a,b in [("all",FIRST,END),("early",FIRST,"2023-01-01"),("late","2023-01-01",END),
                           ("walk","2022-01-01",END)]:
            for stress in (False,True):
                k=dict(name=name,policy=policy.label,period=period,cost="stress" if stress else "base")
                e,r=run(name,policy,a,b,stress)
                results.append(dict(**k,**r))
                if period=="all":
                    audit.extend({**k,**row} for row in e.audit)
                logs.extend({**k,**row} for row in e.log)
                daily.extend(dict(**k,date=d,equity=v) for d,v in e.daily.items())
                if period not in ("all","walk"):
                    continue
                print(k,r["trades"],r["net_usd"],r["payout"],r["max_dd_pct"],flush=True)
                for block in (5,20):
                    ret,dd=bootstrap(daily_factors(e),block)
                    mc.append(dict(**k,block=block,paths=len(ret),loss=100*np.mean(ret<0),
                                   dd15=100*np.mean(dd>=15),dd95=np.percentile(dd,95),
                                   p05=np.percentile(ret,5),median=np.median(ret),p95=np.percentile(ret,95)))
        if name=="V3-75":
            continue
        for bp in (50,75):
            for cap in ([.15] if name=="V3" else [.15,.20]):
                for stress in (False,True):
                    e,r=run(name,Policy(bp),FIRST,END,stress,cap)
                    controls.append(dict(name=name,bp=bp,cap=cap,cost="stress" if stress else "base",**r))
    for file,rows in [("summary",results),("trades",logs),("daily",daily),("monte_carlo",mc),("controls",controls),("audit",audit)]:
        pd.DataFrame(rows).to_csv(OUT/(file+".csv"),index=False,float_format="%.8f")

    for q in pd.date_range("2022-01-01",periods=13,freq="QS"):
        a,b,c=[str(p.date()) for p in (q-pd.DateOffset(years=1),q,q+pd.DateOffset(months=3))]
        best=-np.inf
        pick=None
        for policy in OPTIONS:
            x,y=[run("V3",policy,a,b,stress)[1] for stress in (False,True)]
            score=min(x["net_usd"],y["net_usd"]) if qualified(x,y) else -np.inf
            train.append(dict(start=a,end=b,policy=policy.label,eligible=np.isfinite(score),
                              **x,stress_net=y["net_usd"],stress_payout=y["payout"],stress_dd=y["max_dd_pct"],
                              stress_wins=y["wins"]))
            if score>best:
                best,pick=score,policy
        for name,policy in {**FIXED,"Adaptive":pick}.items():
            for stress in (False,True):
                r=run("V3" if name=="Adaptive" else name,policy,b,c,stress)[1] if policy else dict(
                    trades=0,net_usd=0,max_dd_pct=0,return_pct=0)
                folds.append(dict(name=name,start=b,end=c,train_start=a,policy=policy.label if policy else "cash",
                                  cost="stress" if stress else "base",**r))
    pd.DataFrame(folds).to_csv(OUT/"walk_forward.csv",index=False,float_format="%.8f")
    pd.DataFrame(train).to_csv(OUT/"training.csv",index=False,float_format="%.8f")


if __name__=="__main__":
    study()


