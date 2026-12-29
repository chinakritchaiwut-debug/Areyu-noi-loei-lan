"""Eight offline XAUUSD replays using the Phase 4 cost and risk model."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd

from tradingagents.gold_backtest import prepare, calendar_days, SPLIT
from tradingagents.gold_payout import stream, Payout, stats
from tradingagents.gold_v2 import confirmation_steps, bootstrap, daily_factors

NAMES = ("Sync-trend","Sync-kijun","Sniper","Turtle","Expansion","Sweep","Pyramid","Portfolio")
ROOT=Path("../gold-data")
OUT=Path("../../outputs/Six")


def entries(base, small):
    """Only completed bars used. Each stream stores an entry and optional trailing channel."""
    seq={n:[] for n in NAMES[2:6]}
    hist=[]
    covered=0
    for i,s in enumerate(base):
        g=s.signal
        d=g["side"]
        plans={}
        channel=None
        if d and not s.blocked and i and s.now-base[i-1].now==timedelta(minutes=15):
            hi,lo=(1,2) if d==1 else (2,1)
            a=hist[-1]
            c=d*a[3]
            if g["pullback"]:
                prior=small.get(s.now-timedelta(minutes=10))
                last=small.get(s.now-timedelta(minutes=5))
                if last and prior and abs(last[3]-a[3])<=1:
                    covered+=1
                    if d*(last[3]-prior[hi])>0 and d*(last[3]-last[0])>0:
                        dist=d*last[3]-min(d*last[lo],d*prior[lo])
                        plans["Sniper"]=round(a[3]-d*dist,2)
            if len(hist)>=41:
                highs=[d*x[hi] for x in hist]
                lows=[d*x[lo] for x in hist]
                ranges=[max(b[1],p[3])-min(b[2],p[3]) for p,b in zip(hist,hist[1:])]
                atr=sum(ranges[-20:])/20
                channel=d*min(lows[-10:])
                if c>max(highs[-21:-1]) and d*hist[-2][3]<=max(highs[-22:-2]):
                    plans["Turtle"]=round(a[3]-d*2*atr,2)
                if (sum(ranges[-7:-1])/6<.75*sum(ranges[-37:-7])/30
                        and ranges[-1]>1.5*atr and c>max(highs[-7:-1]) and c>d*a[0]):
                    plans["Expansion"]=a[lo]
                edge=min(lows[-22:-2])
                if lows[-2]<edge<d*hist[-2][3] and c>highs[-2] and c>d*a[0]:
                    plans["Sweep"]=min(lows[-2:])*d
        for name,steps in seq.items():
            if name in plans or g["pullback"] or (name=="Turtle" and channel is not None):
                sig=dict(g,pullback=name in plans,swing=plans.get(name),source=name)
                if name=="Turtle":
                    sig["channel"]=channel
                steps.append(replace(s,signal=sig))
            else:
                steps.append(s)
        hist=hist[-40:]+[s.bar]
    print("M5 validated",covered,"of",sum(s.signal["pullback"] for s in base),flush=True)
    portfolio=[]
    for i,s in enumerate(base):
        choices=[seq[n][i] for n in ("Sniper","Sweep","Expansion","Turtle")]
        if s.signal["pullback"]:
            choices.insert(1,replace(s,signal=dict(s.signal,source="Sync")))
        portfolio.append(next((x for x in choices if x.signal["pullback"]),s))
    seq.update({"Sync-trend":base,"Sync-kijun":base,"Pyramid":base,"Portfolio":portfolio})
    return seq


class Research(Payout):
    def decision_step(self,s):
        if self.name!="Pyramid" or not self.trades:
            return s
        parent=self.trades[0]
        p=parent.position
        side=p.side
        g=s.signal
        line=g["indicators"]["M15"]["close"]
        ok=(len(self.trades)==1 and not parent.used and not parent.added and not s.blocked
            and g["side"]==side and self.previous.now+timedelta(minutes=15)==s.now
            and (line-p.entry)*side>=2*parent.unit)
        if not ok:
            return replace(s,signal=dict(g,pullback=False)) if g["pullback"] else s
        lock=round(p.entry+side*parent.unit,2)
        return replace(s,signal=dict(g,pullback=True,swing=lock+side*self.spec["tick"],
                                     lock=lock,source="Add"))

    def update_positions(self,s):
        super().update_positions(s)
        if not self.trades:
            return
        level=s.signal.get("lock") if self.name=="Pyramid" else (
            s.signal.get("channel") if self.name=="Turtle" else None)
        if level is None:
            return
        for t in self.trades.copy():
            p=t.position
            mark=s.bar[0]+(self.spread if p.side<0 else 0)
            if (mark-level)*p.side<=0:
                self.close(t,s.bar[0],p.lots,"trail")
            elif (level-p.stop)*p.side>0:
                t.position=replace(p,stop=level)

    def open_trade(self,s,plan):
        added="lock" in s.signal
        if added:
            if len(self.trades)!=1:
                return
            first=self.trades[0]
            p=first.position
            if p.side*(p.stop-p.entry)*self.oz*p.lots <= p.costs or plan["lots"]>p.lots:
                return
        elif self.name in NAMES[2:] and self.trades:
            return
        count=len(self.trades)
        super().open_trade(s,plan)
        if len(self.trades)>count:
            t=self.trades[-1]
            t.added=added
            t.used=False
            t.unit=t.risk/(self.oz*t.initial)
            t.source=s.signal.get("source",self.name)
            if added:
                first.used=True

    def close(self,t,bid,lots,reason):
        super().close(t,bid,lots,reason)
        self.log[-1].update(source=t.source,added=t.added)


def execute(seq,name,spec,cal,stress):
    engine=Research("kijun" if name=="Sync-kijun" else "trend",.0075,spec,cal,stress)
    engine.name=name
    metrics=engine.run(seq)
    return engine,dict(**metrics,**stats(engine.log))


def study():
    with np.load(ROOT/"bars.npz") as src:
        frames={k:pd.DataFrame(v).set_index("time") for k,v in src.items()}
    spec=json.loads((ROOT/"spec.json").read_text())
    cal=calendar_days(Path("../calendar.csv"))
    base=stream("Sync",confirmation_steps(prepare(frames,cal,spec),2))
    small=pd.read_csv(ROOT/"m5_external.csv",index_col=0,parse_dates=True)
    bars={x[0].to_pydatetime():tuple(x[1:5]) for x in small.itertuples(name=None)}
    seq=entries(base,bars)
    dates=np.array([s.now.date().isoformat() for s in base])
    cut=dates.searchsorted(SPLIT)
    wf=dates.searchsorted("2024-01-01")
    metrics,ledger,curve,mc,folds=[],[],[],[],[]
    for n in NAMES:
        steps=seq[n]
        for stress in (False,True):
            def sim(a,b):
                return execute(steps[a:b],n,spec,cal,stress)
            cost="stress" if stress else "base"
            for period,start,end in [("train",0,cut),("test",cut,None),("full",0,None),("walk",wf,None)]:
                eng,r=sim(start,end)
                params=dict(name=n,cost=cost,period=period)
                metrics.append(dict(**params,**r))
                ledger.extend({**params,**t} for t in eng.log)
                if period not in ("full","walk"):
                    continue
                curve.extend(dict(**params,date=d,equity=v) for d,v in eng.daily.items())
                for block in (5,20):
                    ret,dd=bootstrap(daily_factors(eng),block)
                    mc.append(dict(**params,block=block,paths=len(dd),loss=(ret<0).mean()*100,
                                   dd20=(dd>=20).mean()*100,dd95=np.percentile(dd,95),
                                   p05=np.percentile(ret,5),median=np.median(ret),p95=np.percentile(ret,95)))
            prev=500
            for q in pd.date_range("2024-01-01",periods=5,freq="QS"):
                left=q-pd.DateOffset(years=1)
                right=q+pd.DateOffset(months=3)
                a,b,c=dates.searchsorted([str(v.date()) for v in (left,q,right)])
                train=sim(a,b)[1]
                values=[v for d,v in eng.daily.items() if q.date()<=d<right.date()]
                fresh=sim(b,c)[1]
                folds.append(dict(name=n,cost=cost,start=q.date(),training_start=left.date(),
                                  train_trades=train["trades"],train_net=train["net_usd"],
                                  train_dd=train["max_dd_pct"],quarter=100*(values[-1]/prev-1),
                                  fresh_net=fresh["net_usd"],fresh_dd=fresh["max_dd_pct"]))
                prev=values[-1]
        print(n,metrics[-6]["trades"],metrics[-6]["net_usd"],flush=True)
    f=pd.DataFrame(folds)
    pairs=f.groupby(["start","name"]).agg(low=("train_net","min"),dd=("train_dd","max"),
                                           count=("train_trades","min")).reset_index()
    pairs["score"]=(pairs.low/5-pairs.dd).where((pairs["count"]>=10)&(pairs.dd<20),-np.inf)
    pairs["selected"]=pairs.score.eq(pairs.groupby("start").score.transform("max")) & np.isfinite(pairs.score)
    f=f.merge(pairs[["start","name","score","selected"]],on=["start","name"])
    OUT.mkdir(exist_ok=True)
    for file,rows in [("summary",metrics),("trades",ledger),("daily",curve),("monte_carlo",mc),
                      ("walk_forward",f)]:
        pd.DataFrame(rows).to_csv(OUT/(file+".csv"),index=False,float_format="%.8f")


if __name__=="__main__":
    study()

