"""Offline delayed confirmation, rolling validation and paired equity bootstrap."""
import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagents.gold_backtest import END, SPLIT, START, Simulation, Step, calendar_days, prepare
from tradingagents.gold_strategy import news_gate, signals
from tradingagents.gold_verify import INTERVALS

RISKS = (0.0075, 0.01)
WINDOWS = (1, 2, 3)
SEED = 20261223


def confirmation_steps(steps, window):
    """Consume two crosses once. Both must still hold when the second arrives."""
    if window == 1:
        return steps
    if window not in (2, 3):
        raise ValueError("Expected one to three bars")
    output = []
    price_at = rsi_at = None
    last = None
    for i, step in enumerate(steps):
        side = step.signal["side"]
        gap = last is not None and step.now - last.now != timedelta(minutes=15)
        if gap or not side or step.blocked or (last and last.signal["side"] != side):
            price_at = rsi_at = None
        last = step
        ready = False
        if side and not gap and not step.blocked:
            bar = step.signal["indicators"]["M15"]
            if side * (bar["close"] - bar["kijun"]) <= 0:
                price_at = None
            elif side * (bar["previous_close"] - bar["previous_kijun"]) <= 0:
                price_at = i
            if side * (bar["rsi"] - 50) <= 0:
                rsi_at = None
            elif 0 <= side * (50 - bar["previous_rsi"]) <= 10:
                rsi_at = i
            if step.signal["pullback"]:
                price_at = rsi_at = i
            if price_at is not None and rsi_at is not None and max(price_at, rsi_at) == i:
                edge = min(side * bar["span_a"], side * bar["span_b"])
                ready = i - min(price_at, rsi_at) < window and side * bar["close"] > edge
                price_at = rsi_at = None
        output.append(replace(step, signal={**step.signal, "pullback": ready}))
    return output


def latest_signal(frames, window, offset_hours, calendar, now):
    """Reconstruct the last few closed-bar decisions for a read-only preview."""
    history = []
    for opened in sorted(frames["M15"])[-window-1:]:
        end = opened + 900
        at = datetime.fromtimestamp(end - offset_hours * 3600, UTC)
        prices = {name: [rows[t] for t in sorted(rows) if t + INTERVALS[name] <= end]
                  for name, rows in frames.items()}
        blocked = news_gate(at, calendar) is not None
        history.append(Step(at, at.date(), prices["M15"][-1], 0, signals(prices), blocked))
    if not history or not timedelta(0) <= now - history[-1].now < timedelta(minutes=15):
        raise ValueError("Stale M15 confirmation window")
    return confirmation_steps(history, window)[-1].signal


def daily_factors(sim):
    """Preserve the intraday high, low and ordered peak-to-trough loss in each day."""
    previous = getattr(sim, "capital", 500.)
    factors = []
    for day, close in sim.daily.items():
        high, low, drawdown = sim.daily_ranges[day]
        factors.append((close / previous, high / previous, low / previous, drawdown))
        previous = close
    return np.asarray(factors)


def bootstrap(factors, block=5, paths=10000, seed=SEED):
    """Circular moving blocks. Common random numbers across equal-length histories."""
    rng = np.random.default_rng(seed)
    n = len(factors)
    wealth = np.ones(paths)
    peak = wealth.copy()
    dd = np.zeros(paths)
    for i in range(n):
        if i % block == 0:
            index = rng.integers(0, n, size=paths)
        close, high, low, intraday = factors[index].T
        dd = np.maximum(dd, np.maximum(intraday, 1 - wealth * low / peak))
        peak = np.maximum(peak, wealth * high)
        wealth *= close
        index = (index + 1) % n
    return (wealth - 1) * 100, dd * 100


def monte_carlo(sims, block):
    baseline = {}
    rows = []
    for label, sim in sims.items():
        variant, risk = label
        returns, dd = bootstrap(daily_factors(sim), block)
        if variant == "V1":
            baseline[risk] = returns
        rows.append(dict(version=variant, risk_pct=risk, block=block, days=len(sim.daily),
                         paths=len(dd), loss_pct=100 * np.mean(returns < 0),
                         beat_v1_pct=100 * np.mean(returns > baseline[risk]),
                         dd20_pct=100 * np.mean(dd >= 20), dd95=np.percentile(dd, 95),
                         return05=np.percentile(returns, 5), return50=np.median(returns),
                         return95=np.percentile(returns, 95)))
    return rows


def score(base, stress):
    return min(base["return_pct"], stress["return_pct"]) - max(
        base["max_dd_pct"], stress["max_dd_pct"]
    )


def label(window):
    return "V1" if window == 1 else f"V2-{window}"


def study(data_dir, news_file, out):
    with np.load(data_dir / "bars.npz") as source:
        data = {k: pd.DataFrame(v).set_index("time") for k, v in source.items()}
    spec = json.loads((data_dir / "spec.json").read_text(encoding="utf8"))
    calendar = calendar_days(news_file)
    original = prepare(data, calendar, spec)
    streams = {w: confirmation_steps(original, w) for w in WINDOWS}
    dates = np.array([s.now.date().isoformat() for s in original])
    summary, mc, folds, trades, daily = [], [], [], [], []

    def simulate(steps, risk, stress, schedule=None):
        engine = Simulation("kijun", risk, spec, calendar, stress)
        metrics = engine.run(steps, risk_by_day=schedule)
        return engine, metrics

    def record(period, scenario, variant, risk, steps, sim, metrics):
        params = dict(period=period, scenario=scenario, version=variant, risk_pct=risk)
        signals = sum(s.signal["pullback"] and not s.blocked for s in steps)
        summary.append({**params, "eligible": signals, **metrics})
        trades.extend({**params, **trade} for trade in sim.log)
        daily.extend({**params, "date": day, "equity": value} for day, value in sim.daily.items())

    for period, first, end in (("continuous", START, END), ("development", START, SPLIT),
                               ("test", SPLIT, END)):
        left, right = dates.searchsorted([first, end])
        for stress in (False, True):
            scenario = "stress" if stress else "base"
            sims = {}
            for w, stream in streams.items():
                steps = stream[left:right]
                for risk in RISKS:
                    sim, metrics = simulate(steps, risk, stress)
                    record(period, scenario, label(w), risk * 100, steps, sim, metrics)
                    sims[label(w), risk * 100] = sim
            if period == "continuous":
                for block in (5, 20):
                    mc.extend(dict(period=period, scenario=scenario, **r) for r in monte_carlo(sims, block))

    # Select parameters on the prior 12 months only. Stitch the next quarters
    # before replay so that open positions, risk locks and equity carry forward.
    schedules = {"V1": {}, "V2": {}}
    stitched = {"V1": [], "V2": []}
    for start in pd.date_range("2024-01-01", periods=5, freq="QS"):
        bounds = [start - pd.DateOffset(years=1), start, start + pd.DateOffset(months=3)]
        a, b, c = dates.searchsorted([str(x.date()) for x in bounds])
        candidates = []
        for w in WINDOWS:
            for risk in RISKS:
                train = streams[w][a:b]
                _, base = simulate(train, risk, False)
                _, stressed = simulate(train, risk, True)
                candidates.append(dict(train_start=bounds[0].date(), test_start=start.date(),
                                       test_end_exclusive=bounds[2].date(), window=w, risk_pct=risk*100,
                                       train_return=base["return_pct"], train_stress=stressed["return_pct"],
                                       train_dd=base["max_dd_pct"], train_stress_dd=stressed["max_dd_pct"],
                                       score=score(base, stressed), selected=False))
        for family in schedules:
            choices = [r for r in candidates if (r["window"] == 1) == (family == "V1")]
            pick = max(choices, key=lambda r: (r["score"], -r["risk_pct"], -r["window"]))
            pick["selected"] = True
            test = streams[pick["window"]][b:c]
            stitched[family].extend(test)
            schedules[family].update({s.now.date(): pick["risk_pct"]/100 for s in test})
        folds.extend(candidates)
    for stress in (False, True):
        scenario = "stress" if stress else "base"
        sims = {}
        for family, steps in stitched.items():
            sim, metrics = simulate(steps, .01, stress, schedules[family])
            record("walk", scenario, family, "adaptive", steps, sim, metrics)
            sims[family, "adaptive"] = sim
            balance = 500
            for row in folds:
                if row["selected"] and (row["window"] == 1) == (family == "V1"):
                    values = [v for d, v in sim.daily.items()
                              if row["test_start"] <= d < row["test_end_exclusive"]]
                    row[scenario + "_oos_pct"] = 100 * (values[-1] / balance - 1)
                    balance = values[-1]
        for block in (5, 20):
            mc.extend(dict(period="walk", scenario=scenario, **r) for r in monte_carlo(sims, block))

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("summary", summary), ("walk_forward", folds), ("monte_carlo", mc),
                       ("trades", trades), ("daily", daily)):
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.data, args.calendar, args.output)
