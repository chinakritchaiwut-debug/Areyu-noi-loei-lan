"""Offline only. Run from work/TradingAgents with python -m tradingagents.gold_sniper_v2."""
import json
from dataclasses import dataclass,replace
from datetime import timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagents.gold_backtest import NY,Step,Simulation,calendar_days,prepare
from tradingagents.gold_payout import stats,stream
from tradingagents.gold_v2 import confirmation_steps,bootstrap,daily_factors
from tradingagents.gold_strategy import news_gate

ROOT=Path("../gold-data")
OUT=Path("../../outputs/SniperV2")
DT=timedelta(minutes=5)
FIRST="2021-01-01"
END="2025-04-01"


@dataclass(frozen=True)
class Rule:
    bp:int=75
    be:int=0
    tp:int=0
    reduce:bool=False

    def label(self):
        return f"{self.bp}bp-BE{self.be}-TP{self.tp}-D{int(self.reduce)}"


GRID=[Rule(*v) for v in product((50,60,75,100),(0,2,3,5),(0,10,15,20),(False,True))]


def risk(rule,dd):
    scale=1
    if rule.reduce:
        scale=.25 if dd>=.15 else .5 if dd>=.10 else 1
    return rule.bp/10000*scale


class Engine(Simulation):
    def __init__(self,name,rule,spec,cal,stress,*,capital=500.):
        super().__init__("kijun" if name=="Sync-Kijun" else "trend",rule.bp/10000,spec,cal,stress,capital=capital)
        self.name=name
        self.rule=rule
        self.floor=.30 if stress else .15

    def decision_step(self,s):
        self.risk=risk(self.rule,1-self.book.equity/self.book.peak)
        if self.name!="Sync-Kijun" and self.trades and s.signal["pullback"]:
            return replace(s,signal=dict(s.signal,pullback=False))
        return s

    def open_trade(self,s,plan):
        size=len(self.trades)
        super().open_trade(s,plan)
        if len(self.trades)==size:
            return
        t=self.trades[-1]
        t.risk=plan["risk_usd"]
        t.budget=self.risk*self.book.equity
        assert t.risk<=t.budget+1e-6
        t.be=False
        p=t.position
        t.unit=abs(p.entry-p.stop)+2*self.fee/self.oz
        if self.rule.tp:
            t.target=p.entry+p.side*(self.rule.tp*t.unit+2*self.fee/self.oz)

    def update_positions(self,s):
        # Trigger at the next M5 open after the previous candle touched the BE threshold.
        for t in self.trades:
            if self.rule.be and not t.be:
                p=t.position
                best=self.previous.bar[1] if p.side==1 else self.previous.bar[2]+self.spread
                if (best-p.entry)*p.side>=self.rule.be*t.unit+2*self.fee/self.oz:
                    t.be=True
        super().update_positions(s)
        for t in self.trades.copy():
            if t.be:
                p=t.position
                stop=p.entry+p.side*p.costs/(self.oz*p.lots)
                if p.side*(stop-p.stop)>0:
                    t.position=replace(p,stop=stop)
                bid=s.bar[0]
                if p.side*(bid+(self.spread if p.side<0 else 0)-t.position.stop)<=0:
                    self.close(t,bid,p.lots,"be_open")

    def close(self,t,bid,lots,reason):
        super().close(t,bid,lots,reason)
        row=self.log[-1]
        row.update(net=round(row["net"],8),initial=t.risk,budget=t.budget,be=t.be)


def confirm(bars,side,depth):
    """Break a completed structure using a directional close. Stop behind last two bars."""
    if not side or len(bars)<depth+1:
        return None
    h,l=(1,2) if side==1 else (2,1)
    last=bars[-1]
    if side*last[3]<=max([side*last[0]]+[side*b[h] for b in bars[-depth-1:-1]]):
        return None
    return round(side*min(side*b[l] for b in bars[-2:]),2)


def prices():
    early=pd.read_csv(ROOT/"prior.csv",index_col=0,parse_dates=True)
    late=pd.read_csv(ROOT/"m5_external.csv",index_col=0,parse_dates=True)
    x=pd.concat([early,late]).sort_index().loc["2020-11":"2025-04-02"].copy()
    assert x.index.is_unique and (x.vol==5).all()
    assert np.isfinite(x.to_numpy()).all() and (x.low>0).all()
    assert (x.high>=x[["open","close"]].max(axis=1)).all() and (x.low<=x[["open","close"]].min(axis=1)).all()
    return x


def frames(x):
    # Clock labels compatible with the original Tickmill bar preparation.
    day=x.index.tz_convert(NY).tz_localize(None)+pd.Timedelta(hours=7)
    data=x.rename(columns={"vol":"tick_volume"}).copy()
    data.index=day.astype("datetime64[ns]").asi8//10**9
    assert data.index.is_monotonic_increasing and data.index.is_unique
    data["spread"]=15
    return {k:data.groupby(data.index//sec*sec).agg(dict(open="first",high="max",low="min",
            close="last",tick_volume="sum",spread="first")) for k,sec in (("M15",900),("H1",3600),("H4",14400))}


def build(x,cal,spec,*,joint=False):
    base=stream("Sync",confirmation_steps(prepare(frames(x),cal,spec,FIRST,END),2))
    prices5={v[0].to_pydatetime():tuple(v[1:]) for v in x.itertuples(name=None)}
    seq={n:[] for n in ("Sync-Kijun","Sniper","V2")}
    if joint:
        seq["V3"]=[]
    live={n:None for n in seq}
    date=None
    for i,s in enumerate(base):
        g=s.signal
        side=g["side"]
        used=False
        for j in range(3):
            now=s.now+j*DT
            if now not in prices5:
                continue
            first=date!=now.date()
            date=now.date()
            blocked=s.blocked or news_gate(now,cal)!=None
            setups={}
            if g["pullback"] and not blocked and side:
                hist=[prices5.get(now-k*DT) for k in range(4,0,-1)]
                if j==0:
                    setups["Sync-Kijun"]=g["swing"]
                    if all(hist[-2:]):
                        setups["Sniper"]=confirm(hist,side,1)
                if not used and all(hist):
                    setups["V2"]=confirm(hist,side,3)
                    used=setups["V2"] is not None
            if joint:
                setups["V3"]=setups.get("V2") or setups.get("Sync-Kijun")
            for n in seq:
                signal=setups.get(n) is not None
                if first or live[n] or signal or i==len(base)-1:
                    sig=dict(g,pullback=signal,swing=setups.get(n))
                    if n=="V3" and signal:
                        sig.update(sniper=setups.get("V2"),sync=setups.get("Sync-Kijun"))
                    seq[n].append(Step(now,s.server_day,prices5[now],.15,sig,blocked))
                if blocked or live[n]!=side:
                    live[n]=None
                if signal:
                    live[n]=side
    # Historical gaps spanning a blocked day: use last available bar as the final decision.
    for steps in seq.values():
        for a,b in zip(steps,steps[1:]):
            if b.now-a.now>DT and news_gate(a.now,cal,b.now):
                a.blocked=True
        print(len(steps),sum(t.signal["pullback"] and not t.blocked for t in steps),flush=True)
    return seq


def simulate(seq,name,rule,spec,cal,stress=False):
    e=Engine(name,rule,spec,cal,stress)
    result=e.run(seq)
    return e,dict(**result,**stats(e.log))


def rank(x,y):
    # Hard criteria on training only. A tie goes to the simpler rule in GRID.
    if any((z["payout"] or 0)<=8 or z["max_dd_pct"]>20 or z["net_usd"]<=0
           or z["wins"]<3 for z in (x,y)):
        return -np.inf
    return min(x["net_usd"],y["net_usd"])


def study():
    OUT.mkdir(exist_ok=True)
    cal=calendar_days(Path("../calendar.csv"),FIRST,END)
    spec=json.loads((ROOT/"spec.json").read_text())
    seq=build(prices(),cal,spec)
    summary,ledger,daily,mc,grid,folds=[],[],[],[],[],[]
    def interval(n,a,b):
        return [s for s in seq[n] if a<=s.now.date().isoformat()<b]

    def select(start,end,candidates):
        subset=interval("V2",start,end)
        best=None
        top=-np.inf
        for rule in candidates:
            normal,high=(simulate(subset,"V2",rule,spec,cal,cost)[1] for cost in (False,True))
            value=rank(normal,high)
            grid.append(dict(start=start,end=end,rule=rule.label(),score=value,passed=np.isfinite(value),
                             **normal,stress_net=high["net_usd"],stress_dd=high["max_dd_pct"],stress_payout=high["payout"]))
            if value>top:
                top,best=value,rule
        print(start,end,best,flush=True)
        return best

    primary=select("2023-01-01","2024-07-01",GRID)
    chosen=primary or Rule(50,0,0,True)
    pd.DataFrame(grid).to_csv(OUT/"grid.csv",index=False)
    names={"Sniper":Rule(),"Sync-Kijun":Rule(),"V2":chosen}
    for q in pd.date_range("2024-01-01",periods=5,freq="QS"):
        a,b,c=[str(v.date()) for v in (q-pd.DateOffset(years=1),q,q+pd.DateOffset(months=3))]
        # Rolling predeclared compact grid to limit parameter search on 12 months.
        pick=select(a,b,[Rule(bp,be,0,True) for bp in (50,60,75,100) for be in (0,3)])
        for n,rule in {**names,"Adaptive":pick}.items():
            for stress in (False,True):
                src="V2" if n=="Adaptive" else n
                r=simulate(interval(src,b,c),src,rule,spec,cal,stress)[1] if rule else dict(net_usd=0,trades=0,max_dd_pct=0)
                folds.append(dict(name=n,start=b,train_start=a,end=c,rule=rule.label() if rule else "cash",
                                  cost="stress" if stress else "base",**r))

    for n,rule in names.items():
        for period,a,b in [("full","2023-01-01",END),("train","2023-01-01","2024-07-01"),
                           ("test","2024-07-01",END),("walk","2024-01-01",END),
                           ("prior",FIRST,"2023-01-01")]:
            subset=interval(n,a,b)
            for stress in (False,True):
                e,r=simulate(subset,n,rule,spec,cal,stress)
                p=dict(name=n,period=period,cost="stress" if stress else "base",rule=rule.label())
                summary.append(dict(**p,**r,passed=(r["payout"] or 0)>8 and r["max_dd_pct"]<=20))
                ledger.extend({**p,**t} for t in e.log)
                daily.extend(dict(**p,date=d,equity=v) for d,v in e.daily.items())
                if period not in ("prior","full","walk"):
                    continue
                for block in (5,20):
                    ret,dd=bootstrap(daily_factors(e),block)
                    mc.append(dict(**p,block=block,paths=len(dd),loss=(ret<0).mean()*100,
                                   dd20=(dd>=20).mean()*100,dd95=np.percentile(dd,95),
                                   p05=np.percentile(ret,5),median=np.median(ret),p95=np.percentile(ret,95)))
    for file,rows in [("summary",summary),("grid",grid),("trades",ledger),("daily",daily),
                      ("walk_forward",folds),("monte_carlo",mc)]:
        pd.DataFrame(rows).to_csv(OUT/(file+".csv"),index=False,float_format="%.8f")


if __name__=="__main__":
    study()

