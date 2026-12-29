"""Offline trend experiments. Run from work/TradingAgents. No account access."""
from collections import Counter
from dataclasses import replace,dataclass
from datetime import timedelta
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd

from tradingagents.gold_backtest import Step,prepare,calendar_days,thai_time
from tradingagents.gold_minutes import raw_minutes
from tradingagents.gold_sniper_v2 import (
    ROOT,FIRST,END,DT,prices,frames,confirm,Engine,Rule,bootstrap,daily_factors,stats,
    confirmation_steps,stream,news_gate)
from tradingagents.gold_sniper_v3 import technical,classify
from tradingagents.gold_v3 import session, NY, LONDON

OUT=Path("../../outputs/SniperV4")
SPEC=json.loads((ROOT/"spec.json").read_text())
SPLIT="2023-07-01"
HOLD="2017-01-01"


@dataclass(frozen=True)
class Variant:
    family:str
    stop:str
    exit:str
    bp:int

    @property
    def label(self):
        return f"{self.family}-{self.stop}-{self.exit}-{self.bp}"


FAMILIES=("Strong","Reclaim","Reset","Active")
GRID=[Variant(*v) for v in product(FAMILIES,("M5","M1"),("trend","atr","add"),(50,75))]
MORE=[Variant(*v) for v in product(("London","NY","AsiaRange","PrevDay","Compression","Rebound"),
                                  ("M5","M1"),("trend","atr"),(50,75))]
MIXES={"Momentum":{"Strong","PrevDay","NY"},
       "Dip":{"Strong","Reset","Rebound"},
       "Blend":{"Strong","PrevDay","NY","Reset","Rebound"},
       "Selective":{"Strong","Rebound","PrevDay"}}
MIXED=[Variant(*v) for v in product(MIXES,("M5","M1","hybrid"),("trend","atr"),(50,75))]


def breakout_ideas(base):
    """The previous completed M15 candle can confirm a level only once per session."""
    out={}
    bounds={}
    days={}
    asia={}
    seen=set()
    last_day=None
    yday=None
    hist=[]
    for a,s in zip(base,base[1:]):
        t=a.now
        bar=a.bar
        day=a.server_day
        if day!=last_day:
            yday=days.get(last_day)
            last_day=day
        def extend(store,k):
            h,l=store.get(k,(bar[1],bar[2]))
            store[k]=(max(h,bar[1]),min(l,bar[2]))
        extend(days,day)
        if 7<=t.hour<14:
            extend(asia,t.date())
        targets=[]
        for name,zone in (("London",LONDON),("NY",NY)):
            local=t.astimezone(zone)
            key=(name,local.date())
            mins=(local.hour-8)*60+local.minute
            if 0<=mins<30:
                extend(bounds,key)
            elif 30<=mins<180:
                targets.append((name,key,bounds.get(key)))
        if 14<=t.hour<21:
            targets.append(("AsiaRange",("AsiaRange",t.date()),asia.get(t.date())))
        targets.append(("PrevDay",("PrevDay",day),yday))
        side=s.signal["side"]
        if side and not s.blocked and s.now-t==3*DT and side*(bar[3]-bar[0])>0:
            ideas=set()
            for name,key,levels in targets:
                if key in seen or levels is None:
                    continue
                edge=levels[0 if side==1 else 1]
                if side*(bar[3]-edge)>0 and side*(bar[0]-edge)<=0:
                    ideas.add(name)
                    seen.add(key)
            if len(hist)==16 and session(t)!="Other":
                hi,lo=(1,2) if side==1 else (2,1)
                if (max(x[1] for x in hist[-4:])-min(x[2] for x in hist[-4:]) <
                        .4*(max(x[1] for x in hist)-min(x[2] for x in hist))
                        and side*bar[3]>max(side*x[hi] for x in hist[-4:])):
                    ideas.add("Compression")
                if (side*bar[lo]<min(side*x[lo] for x in hist[-8:])
                        and side*bar[3]>side*hist[-1][hi]):
                    ideas.add("Rebound")
            if ideas:
                out[s.now]=ideas
        hist=hist[-15:]+[bar]
    return out


def triggers(s,prior):
    g=s.signal
    d=g["side"]
    m=g["indicators"]["M15"]
    if not d or m["direction"]!=d or s.blocked:
        return set()
    out=set()
    if g["pullback"]:
        out.add("Strong")
    if d*(m["close"]-m["kijun"])>0 and d*(m["rsi"]-50)>0:
        if d*(m["previous_close"]-m["previous_kijun"])<=0:
            out.add("Reclaim")
        if d*(m["previous_rsi"]-50)<=0:
            out.add("Reset")
        if (session(s.now)!="Other" and d*(m["close"]-prior[0])>0
                and prior[2]<=m["tenkan"]<=prior[1] and d*(m["close"]-m["tenkan"])>0):
            out.add("Active")
    return out


def build_replay(hold=False,extra=False,*,dataset=None):
    start,end=(HOLD,FIRST) if hold else (FIRST,END)
    if hold=="reserve":
        start,end="2013-01-01",HOLD
    if dataset is not None:
        x,cal,start,end=dataset
    else:
        cal=calendar_days(Path("../calendar.csv"),start,end)
    if dataset is not None:
        assert x.index.is_unique and x.index.is_monotonic_increasing
    elif hold:
        filename="reserve_m5.csv" if hold=="reserve" else "holdout_m5.csv"
        x=pd.read_csv(ROOT/filename,index_col=0,parse_dates=True).loc[str(int(start[:4])-1)+"-11":]
        # Only warmup for the former development interval lies in this file.
        assert x.index.is_unique and x.index.is_monotonic_increasing and (x.vol==5).all()
    else:
        x=prices()
    f=frames(x)
    ta=technical(f["H1"])
    h=f["H1"]
    ta["atr"]=pd.concat([h.high-h.low,(h.high-h.close.shift()).abs(),
                         (h.low-h.close.shift()).abs()],axis=1).max(axis=1).ewm(alpha=1/14,adjust=False).mean().to_numpy()
    base=stream("Sync",confirmation_steps(prepare(f,cal,SPEC,start,end),2))
    events=breakout_ideas(base) if extra else {}
    features=ta.reindex(pd.DatetimeIndex([s.now for s in base]),method="ffill",tolerance=timedelta(minutes=59))
    del f,ta
    if dataset is None:
        one=raw_minutes(range(int(start[:4])-1,int(end[:4])+(0 if hold else 1)))
        micro=one.loc[one.index.minute%5>=2].resample("5min").agg({"high":"max","low":"min","close":"size"})
        micro=micro[micro.close==3].reindex(x.index)
        del one
        x=x.assign(minute_high=micro.high,minute_low=micro.low)
    else:
        x=x.assign(minute_high=np.nan,minute_low=np.nan)
    price={t[0].to_pydatetime():tuple(t[1:]) for t in x.itertuples(name=None)}
    steps=[]
    day=None
    active=0
    for i,(s,row) in enumerate(zip(base,features.itertuples(index=False,name=None))):
        side=s.signal["side"]
        ideas=set()
        if i and s.now-base[i-1].now==3*DT:
            regime=classify(row[:3],side,25)
            if extra and regime in ("normal","strong"):
                ideas=set(events.get(s.now,()))
            if (not extra or extra==2) and regime=="strong":
                ideas.update(triggers(s,base[i-1].bar))
        for j in range(3):
            at=s.now+DT*j
            if at not in price:
                continue
            first=at.date()!=day
            day=at.date()
            blocked=s.blocked or news_gate(at,cal) is not None
            swing=None
            if ideas and not blocked:
                hist=[price.get(at-k*DT) for k in range(4,0,-1)]
                if all(hist):
                    swing=confirm(hist,side,3)
            if first or active or swing or i==len(base)-1:
                sig=dict(s.signal,pullback=bool(swing),swing=swing,atr=row[3],ideas=())
                if swing:
                    sig.update(ideas=tuple(sorted(ideas)),micro=hist[-1][6 if side==1 else 5])
                steps.append(Step(at,s.server_day,price[at][:5],.15,sig,blocked))
            if active!=side or blocked:
                active=0
            if swing:
                active=side
                ideas=set()
    for a,b in zip(steps,steps[1:]):
        if b.now-a.now>DT and news_gate(a.now,cal,b.now):
            a.blocked=True
    print("events",len(steps),Counter(n for s in steps for n in s.signal["ideas"]),flush=True)
    return steps,cal


class Research(Engine):
    def __init__(self,v,cal,stress=False):
        super().__init__("V4",Rule(v.bp),SPEC,cal,stress)
        self.v=v
        self.book=replace(self.book,drawdown_limit=.15)
        self.streak=0
        self.pause=None

    def decision_step(self,s):
        g=s.signal
        off=replace(s,signal=dict(g,pullback=False)) if g["pullback"] else s
        if s.blocked:
            return off
        dd=1-self.book.equity/self.book.peak
        self.risk=self.v.bp/10000*(.5 if dd>=.075 else 1.)
        if self.trades:
            first=self.trades[0]
            if (self.v.exit!="add" or len(self.trades)!=1 or first.used or first.added
                    or g["side"]!=first.position.side or s.now-self.previous.now!=DT):
                return off
            p=first.position
            if p.side*(self.previous.bar[3]-p.entry)<2*first.unit:
                return off
            lock=round(p.entry+p.side*first.unit,2)
            return replace(s,signal=dict(g,pullback=True,lock=lock,swing=lock+p.side*SPEC["tick"]))
        families=MIXES.get(self.v.family,{self.v.family})
        if (not g["pullback"] or families.isdisjoint(g["ideas"])
                or (self.pause and s.now<self.pause)):
            return off
        if self.v.stop=="M1" or (self.v.stop=="hybrid" and "Rebound" in g["ideas"]):
            if not np.isfinite(g["micro"]):
                return off
            return replace(s,signal=dict(g,swing=round(g["micro"],2)))
        return s

    def update_positions(self,s):
        super().update_positions(s)
        for t in self.trades.copy():
            p=t.position
            level=s.signal.get("lock")
            if self.v.exit=="atr" and np.isfinite(s.signal["atr"]):
                prev=self.previous.bar
                t.best=max(t.best,p.side*prev[1 if p.side==1 else 2])
                if t.best-p.side*p.entry>=3*t.unit:
                    level=round(p.side*(t.best-2*s.signal["atr"]),2)
            if level is None or p.side*(level-p.stop)<=0:
                continue
            bid=s.bar[0]
            if p.side*(bid+(self.spread if p.side<0 else 0)-level)<=0:
                self.close(t,bid,p.lots,"trail")
            else:
                t.position=replace(p,stop=level)

    def open_trade(self,s,plan):
        add="lock" in s.signal
        n=len(self.trades)
        if add:
            if n!=1:
                return
            first=self.trades[0]
            p=first.position
            if p.lots<plan["lots"] or p.side*(p.stop-p.entry)*self.oz*p.lots<=p.costs:
                return
        elif n:
            return
        super().open_trade(s,plan)
        if len(self.trades)>n:
            t=self.trades[-1]
            t.best=t.position.side*t.position.entry
            t.added=add
            t.used=False
            if add:
                first.used=True

    def close(self,t,bid,lots,reason):
        super().close(t,bid,lots,reason)
        self.log[-1]["added"]=t.added
        self.streak=self.streak+1 if self.log[-1]["net"]<0 else 0
        if self.streak>=4:
            self.pause=self.now+timedelta(hours=48)
            self.streak=0


def evaluate(v,steps,cal,stress,months):
    e=Research(v,cal,stress)
    r=e.run(steps)
    r.update(stats(e.log))
    r["cagr"]=100*((r["ending_usd"]/500)**(12/months)-1)
    r["pass_all"]=r["cagr"]>=20 and r["max_dd_pct"]<=15 and (r["payout"] or 0)>8
    return e,r


def screen(extra=False):
    steps,cal=build_replay(extra=extra)
    rows=[]
    train=[s for s in steps if s.now.date().isoformat()<SPLIT]
    for i,v in enumerate((GRID,MORE,MIXED)[extra]):
        for stress in (False,True):
            for name,seq,months in (("train",train,30),("full",steps,51)):
                e,r=evaluate(v,seq,cal,stress,months)
                rows.append(dict(label=v.label,period=name,cost="stress" if stress else "base",**r))
        if i%4==3:
            print(i+1,flush=True)
            pd.DataFrame(rows).to_csv(OUT/("screen.csv","round2.csv","round3.csv")[extra],index=False,float_format="%.8f")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    screen()
    screen(True)
    screen(2)

