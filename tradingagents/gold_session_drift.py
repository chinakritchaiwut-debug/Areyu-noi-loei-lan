"""Fixed NY sessions. Offline feasibility study 003."""
from datetime import timedelta
from tradingagents.gold_nr7 import run, load, news_gate, Step, NY, THAI


def sessions(x,cal,start,end):
    streams={"night":[],"day":[]}
    closing={}
    last=None
    windows=(x.high-x.low).rolling(12).mean().shift()
    for row,typical in zip(x.itertuples(name=None),windows):
        at=row[0].to_pydatetime().astimezone(THAI)
        if not start<=str(at.date())<end:
            continue
        t=at.astimezone(NY)
        mins=t.hour*60+t.minute
        first=last is None or last.date()!=at.date()
        last=at
        for name,opening,duration in (("day",480,420),("night",1085,835)):
            enter=False
            if mins==opening and name not in closing and typical>0:
                stop=at+timedelta(minutes=duration)
                if stop.astimezone(NY).weekday()<5 and news_gate(at,cal,stop) is None:
                    closing[name]=stop
                    enter=True
            if not first and name not in closing:
                continue
            blocked=name not in closing or at>=closing[name] or news_gate(at,cal) is not None
            swing=round(row[1]-max(1.,2*typical),2) if enter else None
            sig=dict(side=1,pullback=enter and not blocked,swing=swing)
            streams[name].append(Step(at,(t+timedelta(hours=7)).date(),row[1:],.15,sig,blocked))
            if blocked:
                closing.pop(name,None)
    return streams


if __name__=="__main__":
    run(*load("C"),51,"003",builder=sessions)
