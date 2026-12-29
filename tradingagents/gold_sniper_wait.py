"""Exploratory after the frozen screen. Recheck the original stop at later M5 opens."""
from dataclasses import replace
from datetime import timedelta
import numpy as np
import pandas as pd

from tradingagents.gold_sniper_v5 import (
    OUT,ROOT,PERIODS,Setup,Research,Variant,CONTROL,data,select,stats,bootstrap,daily_factors
)

TESTS=[Setup("Mixed","expansion","trend",75),Setup("Selective","expansion","atr",75),CONTROL]


class Wait(Research):
    def __init__(self,v,cal,stress,max_bars):
        super().__init__(Variant("Strong","M5",v.exit,v.bp),cal,stress)
        self.book=replace(self.book,drawdown_limit=.14)
        self.max_bars=max_bars
        self.pending=None
        self.delay=0

    def decision_step(self,s):
        g=s.signal
        self.delay=0
        if not self.max_bars:
            return super().decision_step(s)
        if self.trades or s.blocked or not g["side"] or (self.pause and s.now<self.pause):
            self.pending=None
            return super().decision_step(s)
        if g["pullback"]:
            self.pending=(s.now,g["side"],g["swing"])
        if not self.pending:
            return super().decision_step(s)
        start,side,swing=self.pending
        self.pending=None
        delay=int((s.now-start).total_seconds()/300)
        spread=max(self.floor,s.spread)
        stop=round(swing-side*self.spec["tick"],8)
        if delay:
            if (s.now-self.previous.now!=timedelta(minutes=5) or delay>self.max_bars
                    or side!=g["side"] or start.date()!=s.now.date()):
                return super().decision_step(s)
            extreme=self.previous.bar[2] if side>0 else self.previous.bar[1]+self.spread
            if (extreme-stop)*side<=0:
                return super().decision_step(s)
        bid=s.bar[0]
        mark=bid if side>0 else bid+spread
        entry=bid+spread if side>0 else bid
        check=replace(s,signal=dict(g,pullback=True,swing=swing,ideas=("Strong",)))
        choice=super().decision_step(check)
        cost=(abs(entry-stop)*self.oz+2*self.fee)*self.spec["min_lot"]
        if ((mark-stop)*side>self.spec["min_stop"] and cost>self.risk*self.book.equity
                and delay<self.max_bars):
            self.pending=(start,side,swing)
        self.delay=delay
        return choice

    def open_trade(self,s,plan):
        before=len(self.trades)
        super().open_trade(s,plan)
        if len(self.trades)>before:
            self.trades[-1].delay=self.delay
            self.pending=None

    def close(self,t,bid,lots,reason):
        super().close(t,bid,lots,reason)
        self.log[-1]["delay"]=t.delay


def study():
    rows,ledger,mc=[],[],[]
    for period in ("New","Older","C","B","A"):
        seq,cal=data(period)
        for v in TESTS:
            steps=select(seq,v)
            for delay in (0,3,6):
                for stress in (False,True):
                    key=dict(label=v.tag,period=period,wait=delay,cost="stress" if stress else "base")
                    e=Wait(v,cal,stress,delay)
                    r=e.run(steps)
                    months=PERIODS[period][2]
                    rows.append(dict(**key,**r,**stats(e.log),delayed=sum(t["delay"]>0 for t in e.log),
                                     cagr=100*((r["ending_usd"]/500)**(12/months)-1)))
                    ledger.extend({**key,**t} for t in e.log)
                    if period=="C" and not stress:
                        for block in (5,20):
                            ret,dd=bootstrap(daily_factors(e),block)
                            mc.append(dict(**key,block=block,paths=len(ret),loss=(ret<0).mean()*100,
                                           dd15=(dd>=15).mean()*100,dd95=np.percentile(dd,95),
                                           reaches=100*(ret>=100*(1.2**(months/12)-1)).mean()))
        for file,items in [("waiting",rows),("wait_trades",ledger),("wait_mc",mc)]:
            pd.DataFrame(items).to_csv(OUT/(file+".csv"),index=False,float_format="%.8f")
        print(period,flush=True)


if __name__=="__main__":
    study()

