"""Offline XAUUSD study. Run with python -m tradingagents.gold_v3 --help."""
import argparse
import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tradingagents.gold_backtest import NY, START, END, SPLIT, Simulation, calendar_days, prepare
from tradingagents.gold_v2 import bootstrap, confirmation_steps, daily_factors, score

LONDON = ZoneInfo("Europe/London")
RISK = .0075
BASE = "V2-2"


def session(at):
    london = 8 <= at.astimezone(LONDON).hour < 17
    ny = 8 <= at.astimezone(NY).hour < 17
    return "Overlap" if london and ny else "London" if london else "New York" if ny else "Other"


def setup(history, signal):
    """history ends on the closed signal candle. No execution bar values."""
    side = signal["side"]
    if not side or len(history) < 3:
        return None
    m = signal["indicators"]["M15"]
    op, high, low, close, _ = history[-1]
    k, t = m["kijun"], m["tenkan"]
    if not (0 < side * (m["rsi"] - 50) <= 20 and side * (m["rsi"] - m["previous_rsi"]) > 0
            and side * (close - op) > 0 and side * (close - k) > 0
            and side * close > min(side * m["span_a"], side * m["span_b"])):
        return None
    if low <= k <= high:
        return "kijun"
    if side * (t - k) < 0 or side * (close - t) <= 0:
        return None
    if low <= t <= high:
        return "tenkan"
    edge = 1 if side == 1 else 2
    if all(side * (close - b[edge]) > 0 for b in history[-3:-1]):
        if side * (history[-2][3] - history[-3][3]) <= 0:
            return "resume"
        return "breakout"
    return None


def extend(steps, full=True, guarded=False):
    result, history = [], []
    prev = None
    epoch = None
    for s in steps:
        side = s.signal["side"]
        if (prev is None or s.now - prev.now != timedelta(minutes=15)
                or prev.signal["side"] != side or s.blocked or not side):
            history = []
            epoch = s.now
        tag = "cross" if s.signal["pullback"] else setup(history, s.signal) if history else None
        if not full and tag in ("breakout", "resume"):
            tag = None
        if s.blocked or not side:
            tag = None
        result.append(replace(s, signal=dict(s.signal, tag=tag, epoch=epoch, guarded=guarded,
                                              pullback=tag not in (None, "breakout"))))
        if not s.blocked and side:
            history = history[-2:] + [s.bar]
        prev = s
    return result


class Replay(Simulation):
    extra_day = None

    def decision_step(self, step):
        tag = step.signal.get("tag")
        if tag in (None, "cross") or step.blocked:
            return step
        if step.signal.get("guarded"):
            reject = replace(step, signal=dict(step.signal, pullback=False))
            if (self.trades or self.extra_day == step.now.date()
                    or self.book.equity <= .95 * self.book.peak or session(step.now) == "Other"):
                return reject
            if self.after_win(step):
                return replace(step, signal=dict(step.signal, pullback=True, tag="reentry"))
            m = step.signal["indicators"]["M15"]
            if step.signal["side"] * (m["previous_rsi"] - 50) > 0:
                return reject
        if tag == "breakout" and self.after_win(step):
            return replace(step, signal=dict(step.signal, pullback=True, tag="reentry"))
        return step

    def after_win(self, step):
        if self.trades or not self.log:
            return False
        last = self.log[-1]
        end = datetime.fromisoformat(last["end"])
        return (last["net"] > 0 and last["side"] == step.signal["side"]
                and datetime.fromisoformat(last["start"]) >= step.signal["epoch"]
                and timedelta(minutes=15) <= step.now - end <= timedelta(hours=2))

    def open_trade(self, step, plan):
        assert plan["risk_usd"] <= self.book.equity * RISK + 1e-6
        assert len(self.trades) < 2 and self.book.entries_today < 5
        before = len(self.trades)
        super().open_trade(step, plan)
        if len(self.trades) > before:
            if step.signal.get("tag") not in (None, "cross"):
                self.extra_day = step.now.date()
            self.trades[-1].details = dict(setup=step.signal.get("tag", "cross"),
                                           session=session(step.now), risk_usd=plan["risk_usd"])

    def close(self, trade, bid, lots, reason):
        super().close(trade, bid, lots, reason)
        self.log[-1].update(trade.details)


def study(data_dir, news_file, out):
    with np.load(data_dir / "bars.npz") as source:
        data = {k: pd.DataFrame(v).set_index("time") for k, v in source.items()}
    spec = json.loads((data_dir / "spec.json").read_text(encoding="utf8"))
    calendar = calendar_days(news_file)
    base = confirmation_steps(prepare(data, calendar, spec), 2)
    streams = {BASE: base, "Touch": extend(base, False), "V3": extend(base),
               "V3-Guard": extend(base, guarded=True)}
    dates = np.array([s.now.date().isoformat() for s in base])
    summary, mc, folds, trades, daily = [], [], [], [], []

    def run(steps, stress):
        sim = Replay("kijun", RISK, spec, calendar, stress)
        return sim, sim.run(steps)

    adaptive = []
    for start in pd.date_range("2024-01-01", periods=5, freq="QS"):
        bounds = [start - pd.DateOffset(years=1), start, start + pd.DateOffset(months=3)]
        a, b, c = dates.searchsorted([str(x.date()) for x in bounds])
        choices = {}
        for name, seq in streams.items():
            train = seq[a:b]
            normal, high = (run(train, stress)[1] for stress in (False, True))
            choices[name] = dict(version=name, train_start=bounds[0].date(), test_start=start.date(),
                                 end_exclusive=bounds[2].date(), train_return=normal["return_pct"],
                                 train_stress=high["return_pct"], score=score(normal, high))
        pick = max(("Touch", "V3"), key=lambda x: choices[x]["score"])
        adaptive.extend(streams[pick][b:c])
        folds.append(dict(version="Adaptive", selected=pick, train_start=bounds[0].date(),
                          test_start=start.date(), end_exclusive=bounds[2].date()))
        folds.extend(choices.values())

    for period, first, last in (("development", START, SPLIT), ("test", SPLIT, END),
                                ("continuous", START, END), ("walk", "2024-01-01", END)):
        left, right = dates.searchsorted([first, last])
        subset = {v: seq[left:right] for v, seq in streams.items()}
        if period == "walk":
            subset["Adaptive"] = adaptive
        for stress in (False, True):
            scenario = "stress" if stress else "base"
            reference = {}
            for name, seq in subset.items():
                sim, metrics = run(seq, stress)
                params = dict(period=period, scenario=scenario, version=name, risk_pct=RISK*100)
                summary.append(dict(**params, **metrics, active_days=len({t["start"][:10] for t in sim.log})))
                trades.extend({**params, **t} for t in sim.log)
                daily.extend(dict(**params, date=d, equity=x) for d, x in sim.daily.items())
                if period == "walk":
                    balance = 500.
                    for row in folds:
                        if row["version"] == name:
                            values = [x for d, x in sim.daily.items() if row["test_start"] <= d < row["end_exclusive"]]
                            row[scenario+"_oos_pct"] = 100*(values[-1]/balance-1)
                            balance = values[-1]
                if period in ("continuous", "walk"):
                    for block in (5, 20):
                        ret, dd = bootstrap(daily_factors(sim), block)
                        if name == BASE:
                            reference[block] = ret
                        mc.append(dict(**params, block=block, paths=len(dd), days=len(sim.daily),
                                       loss_pct=100*np.mean(ret < 0), dd20_pct=100*np.mean(dd >= 20),
                                       beat_v2_pct=100*np.mean(ret > reference[block]) if name != BASE else None,
                                       dd95=np.percentile(dd, 95), return05=np.percentile(ret, 5),
                                       return50=np.median(ret), return95=np.percentile(ret, 95)))
    out.mkdir(parents=True, exist_ok=True)
    ledger = pd.DataFrame(trades)
    for name, rows in (("summary", summary), ("walk_forward", folds), ("monte_carlo", mc),
                       ("trades", trades), ("daily", daily)):
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.8f")
    for key in ("session", "setup"):
        group = ledger.groupby(["period", "scenario", "version", key]).net
        group.agg(["size", "sum", "mean"]).to_csv(out / (key+".csv"), float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.data, args.calendar, args.output)

