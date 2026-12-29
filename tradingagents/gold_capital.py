"""Offline paired capital sensitivity, run from work/TradingAgents."""
from dataclasses import replace
import numpy as np
import pandas as pd
from tradingagents.gold_opening_failure import (
    setup, LONDON, NY, OUT, Engine, Rule, SPEC, load, stats, PERIODS)
from tradingagents.gold_session_drift import sessions
from tradingagents.gold_nr7 import build
from tradingagents.gold_v2 import bootstrap, daily_factors


def streams(data):
    x, cal, start, end = data
    for zone in (LONDON, NY):
        yield "001", str(zone), setup(x, zone, cal, start, end)
    for study, builder in (("002", build), ("003", sessions)):
        for name, steps in builder(*data).items():
            yield study, name, steps


def study(grid=False):
    data = load("C")
    rows, trades, mc = [], [], []
    for source, name, steps in streams(data):
        old = pd.read_csv(OUT / f"{source}.csv").rename(columns={"zone": "model"})
        for stress in (False, True):
            for capital in ((750, 1500, 2000, 3000, 5000) if grid else (500, 1000)):
                key = dict(model=name, stress=stress, capital=capital)
                e = Engine("Range" if source=="001" else "daily", Rule(50),
                           SPEC, data[1], stress, capital=capital)
                e.book = replace(e.book, drawdown_limit=.14)
                r = e.run(steps)
                r.update(stats(e.log))
                r["cagr"] = 100*((e.cash/capital)**(12/PERIODS["C"][2])-1)
                assert all(t["initial"] <= t["budget"]+1e-6 for t in e.log)
                if not grid and capital == 500:
                    base = old[(old.model==name) & (old.stress==stress)].iloc[0]
                    for k in ("trades","net_usd","cagr","max_dd_pct","below_minimum","payout"):
                        np.testing.assert_allclose(r[k], base[k], atol=1e-7)
                rows.append({**key, **r})
                trades.extend({**key, **t} for t in e.log)
                factors = daily_factors(e)
                np.testing.assert_allclose(factors[:,0].prod(), e.cash/capital)
                ret, dd = bootstrap(factors, 5)
                mc.append(dict(**key, block=5, paths=len(ret), loss_pct=100*np.mean(ret<0),
                               dd15_pct=100*np.mean(dd>=15), dd95=np.percentile(dd,95)))
        print(name, flush=True)
    for suffix, records in [("", rows), ("_trades", trades), ("_mc", mc)]:
        frame = pd.DataFrame(records)
        if grid:
            frame = pd.concat([pd.read_csv(OUT / f"005{suffix}.csv"), frame])
            frame = frame.sort_values(["model","stress","capital"], kind="stable")
        prefix = "006" if grid else "005"
        frame.to_csv(OUT / f"{prefix}{suffix}.csv", index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true", help="Extend existing 005 results")
    study(parser.parse_args().grid)
