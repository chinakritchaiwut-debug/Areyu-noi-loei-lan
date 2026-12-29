"""Offline high-payout comparison, fixed $500 and 0.75% planned risk."""
import argparse
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagents.gold_backtest import Simulation, calendar_days, prepare, SPLIT
from tradingagents.gold_v2 import confirmation_steps, daily_factors, bootstrap, score

from tradingagents.gold_v3 import session

FILTERS = ("London", "Active", "Aligned", "Sync")
ENTRIES = ("V2", "Cloud", "RSI", "Break12", "Inside", "Sweep") + FILTERS
EXITS = ("kijun", "4R", "8R", "12R", "trend")
REF = "V2-kijun"


class Payout(Simulation):
    def open_trade(self, step, plan):
        count = len(self.trades)
        super().open_trade(step, plan)
        if len(self.trades) == count:
            return
        t = self.trades[-1]
        t.risk = plan["risk_usd"]
        assert 0 < t.risk <= .0075*self.book.equity + 1e-6
        if self.method.endswith("R"):
            # Include both commissions and slippage in net target, before swap.
            p = t.position
            unit = abs(p.entry-p.stop) + 2*self.fee/self.oz
            t.target = p.entry + p.side*(int(self.method[:-1])*unit+2*self.fee/self.oz)

    def close(self, trade, bid, lots, reason):
        super().close(trade, bid, lots, reason)
        row = self.log[-1]
        row['net'] = round(row['net'], 8)
        row.update(initial_risk=trade.risk, realized_r=row["net"]/trade.risk)


def trigger(name, sig, bars, prior):
    side = sig["side"]
    if not side or len(bars)<13:
        return False
    m = sig["indicators"]["M15"]
    a, b = bars[-1], bars[-2]
    hi, lo = (1, 2) if side == 1 else (2, 1)
    close = side*a[3]
    r = side*(m["rsi"]-50)
    if not (close > side*a[0] and 0 < r <= 25):
        return False
    if name == "Cloud":
        return m["direction"] == side and prior["direction"] != side
    if name == "RSI":
        return m["direction"] == side and side*(m["previous_rsi"]-50) <= 0
    if name == "Sweep":
        edge = min(side*x[lo] for x in bars[-9:-1])
        return side*a[lo] < edge and close > edge and close > side*b[3]
    if m["direction"] != side or side*(m["tenkan"]-m["kijun"]) < 0:
        return False
    if name == "Break12":
        return close > max(side*x[hi] for x in bars[-13:-1])
    mother = bars[-3]
    return b[1] < mother[1] and b[2] > mother[2] and close > side*mother[hi]


def allowed(name, step):
    if name in ("London","Active"):
        slot=session(step.now)
        return slot in ("London","Overlap") if name=="London" else slot!="Other"
    m=step.signal["indicators"]
    side=step.signal["side"]
    if name=="Aligned":
        return all(side*(m[k]["tenkan"]-m[k]["kijun"])>0 for k in ("H1","H4"))
    return m["M15"]["direction"]==side


def stream(name, base):
    if name == "V2":
        return base
    if name in FILTERS:
        return [replace(s,signal=dict(s.signal,pullback=False))
                if s.signal["pullback"] and not allowed(name,s) else s for s in base]
    out, hist = [], []
    prev = None
    for s in base:
        if prev is None or s.now-prev.now != timedelta(minutes=15) or s.blocked:
            hist = []
        if hist and not s.blocked and trigger(name, s.signal, hist, prev.signal["indicators"]["M15"]):
            side = s.signal["side"]
            swing = hist[-1][2 if side==1 else 1]
            out.append(replace(s, signal=dict(s.signal, pullback=True, swing=swing)))
        elif s.signal["pullback"]:
            out.append(replace(s, signal=dict(s.signal, pullback=False)))
        else:
            out.append(s)
        if not s.blocked:
            hist = hist[-12:]+[s.bar]
        prev = s
    return out


def stats(log):
    pnl = np.array([t["net"] for t in log])
    win, loss = pnl[pnl>0], -pnl[pnl<0]
    streak = worst = 0
    for p in pnl:
        streak = streak+1 if p<0 else 0
        worst = max(worst,streak)
    return dict(payout=win.mean()/loss.mean() if len(win) and len(loss) else None,
                avg_win=win.mean() if len(win) else None, avg_loss=loss.mean() if len(loss) else None,
                expectancy=pnl.mean() if len(pnl) else None, losing_streak=worst,
                target_hits=sum(t["reason"]=="target" for t in log))


def study(data, calendar_file, output):
    spec=json.loads((data/"spec.json").read_text(encoding="utf8"))
    cal=calendar_days(calendar_file)
    with np.load(data/"bars.npz") as src:
        frames={k:pd.DataFrame(v).set_index("time") for k,v in src.items()}
    base=confirmation_steps(prepare(frames, cal, spec),2)
    dates=np.array([s.now.date().isoformat() for s in base])
    cut=dates.searchsorted(SPLIT)
    folds=[]
    for start in pd.date_range("2024-01-01", periods=5, freq="QS"):
        bounds=[start-pd.DateOffset(years=1),start,start+pd.DateOffset(months=3)]
        folds.append(dates.searchsorted([str(x.date()) for x in bounds]))
    logs, rows, trials, factors, curves = [], [], [], {}, []

    def run(seq, strategy, stress, period=None):
        sim=Payout(strategy.split("-")[1], .0075, spec, cal, stress)
        result=sim.run(seq)
        if period:
            key=dict(strategy=strategy,period=period,cost="stress" if stress else "base")
            rows.append(dict(**key,**result,**stats(sim.log)))
            logs.extend({**key,**r} for r in sim.log)
            if period in ("full","walk"):
                factors[strategy,period,key["cost"]]=daily_factors(sim)
                curves.extend(dict(**key,date=d,equity=v) for d,v in sim.daily.items())
        return result

    for entry in ENTRIES:
        seq=stream(entry,base)
        for method in EXITS:
            name=entry+"-"+method
            for stress in (False,True):
                for period,steps in [("train",seq[:cut]),("test",seq[cut:]),("full",seq),
                                     ("walk",seq[folds[0][1]:])]:
                    run(steps,name,stress,period)
            for a,b,c in folds:
                train=seq[a:b]
                x,y=[run(train,name,stress) for stress in (False,True)]
                trials.append(dict(start=dates[b],strategy=name,train_trades=x["trades"],
                                   train_net=x["net_usd"],stress_net=y["net_usd"],
                                   score=score(x,y) if min(x["trades"],y["trades"])>=15 else -np.inf))
        print(entry,flush=True)

    wf=pd.DataFrame(trials)
    wf["selected"]=False
    # Switch only on a flat book at quarter boundaries. Use separate
    # quarterly accounts ($500 each) to avoid attributing prior positions.
    for (_,b,c),(_,part) in zip(folds,wf.groupby("start",sort=True)):
        idx=part.score.idxmax()
        wf.loc[idx,"selected"]=True
        for i in set([idx,part[part.strategy==REF].index[0]]):
            name=wf.loc[i,"strategy"]
            seq=stream(name.split("-")[0],base)[b:c]
            for stress in (False,True):
                result=run(seq,name,stress)
                wf.loc[i,"next_stress_usd" if stress else "next_usd"]=result["net_usd"]

    table=pd.DataFrame(rows)
    train=table[table.period=="train"]
    ranks=train.groupby("strategy").agg(net=("net_usd","min"),dd=("max_dd_pct","max"),n=("trades","min"))
    pick=(ranks.net/5-ranks.dd).where(ranks.n>=15).idxmax()
    print("Development pick",pick,flush=True)
    table["train_pick"]=table.strategy==pick
    mc=[]
    selected={REF,pick}
    full=table[(table.period=="full")&(table.cost=="base")]
    selected.update(full.nlargest(3,"net_usd").strategy)
    selected.update(full[(full.net_usd>0)&(full.trades>=30)].nlargest(2,"payout").strategy)
    for (name,period,cost),f in factors.items():
        if name not in selected:
            continue
        for block in (5,20):
            ret,dd=bootstrap(f,block)
            mc.append(dict(strategy=name,period=period,cost=cost,block=block,paths=len(dd),
                           loss_pct=(ret<0).mean()*100,dd20_pct=(dd>=20).mean()*100,
                           dd95=np.percentile(dd,95),p05=np.percentile(ret,5),
                           median=np.median(ret),p95=np.percentile(ret,95)))
    output.mkdir(parents=True,exist_ok=True)
    for file,items in [("summary",table),("trades",logs),("walk_forward",wf),
                       ("monte_carlo",mc),("daily",curves)]:
        pd.DataFrame(items).to_csv(output/(file+".csv"),index=False,float_format="%.8f")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--calendar",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    study(args.data,args.calendar,args.output)



