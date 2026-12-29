"""Offline XAUUSD study. Prices use Tickmill server clock labels, calendar days are Thai."""
import argparse
import json
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tradingagents.gold_strategy import EXIT_STUDIES, THAI, Book, Position, decide, news_gate, signals

NY = ZoneInfo("America/New_York")
START, SPLIT, END = "2023-01-01", "2024-07-01", "2025-04-01"


def thai_time(stamp):
    # Trading day rolls at 17:00 New York, including US daylight saving.
    label = datetime.fromtimestamp(int(stamp), UTC).replace(tzinfo=None)
    return (label - timedelta(hours=7)).replace(tzinfo=NY).astimezone(THAI)


def calendar_days(path, start=START, end=END):
    raw = pd.read_csv(path, usecols=["DateTime", "Currency", "Impact", "Event"])
    events = raw[(raw.Currency == "USD") & raw.Impact.eq("High Impact Expected")].copy()
    local = pd.to_datetime(events.DateTime, utc=True).dt.tz_convert(THAI)
    events["thai_day"] = local.dt.strftime("%Y-%m-%d")
    events = events[(events.thai_day >= start) & (events.thai_day < end)]
    months = set(events.thai_day.str[:7])
    if months != set(pd.date_range(start, end, inclusive="left").strftime("%Y-%m")):
        raise ValueError("Incomplete news coverage")
    blocked = set(events.thai_day)
    # A source time of 00:00 may be a grouped time. Cover late Fed releases conservatively.
    uncertain = events.DateTime.str.contains("T00:00:00") & events.Event.str.contains("FOMC|Fed Chair")
    for day in events.loc[uncertain, "thai_day"]:
        blocked.add((datetime.fromisoformat(day) + timedelta(days=1)).date().isoformat())
    days = pd.date_range(start, end, inclusive="left").strftime("%Y-%m-%d")
    return {day: "HIGH" if day in blocked else "CLEAR" for day in days}


def rsi_series(closes):
    changes = np.diff(closes)
    up, down = np.maximum(changes, 0), np.maximum(-changes, 0)
    gain, loss = up[:14].mean(), down[:14].mean()
    values = [np.nan] * 14
    for i in range(14, len(closes)):
        if i > 14:
            gain = (gain * 13 + up[i - 1]) / 14
            loss = (loss * 13 + down[i - 1]) / 14
        values.append(float(100 * gain / (gain + loss)) if gain + loss else 50.)
    return values


def validate(data):
    for frame in data.values():
        prices = frame[["open", "high", "low", "close"]]
        if (not frame.index.is_monotonic_increasing or frame.index.has_duplicates
                or not np.isfinite(prices).all().all() or (prices <= 0).any().any()
                or (frame.low > prices.min(axis=1)).any() or (frame.high < prices.max(axis=1)).any()
                or (frame.spread < 0).any() or (frame.tick_volume <= 0).any()):
            raise ValueError("Invalid bars")
    for key, seconds in (("H1", 3600), ("H4", 14400)):
        small = data["M15"]
        merged = small.groupby(small.index // seconds * seconds).agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"})
        large = data[key].loc[merged.index.min():merged.index.max(), merged.columns]
        if not merged.equals(large):
            raise ValueError(f"Inconsistent aggregation for {key}: {len(merged)} vs {len(large)}")


@dataclass
class Step:
    now: datetime
    server_day: datetime
    bar: tuple
    spread: float
    signal: dict
    blocked: bool


def prepare(data, calendar, spec, start=START, end=END):
    validate(data)
    rows = {k: list(v[["open", "high", "low", "close", "tick_volume"]].itertuples(
        index=False, name=None)) for k, v in data.items()}
    ends = {k: (data[k].index + seconds).tolist() for k, seconds in (("H1", 3600), ("H4", 14400))}
    m15 = data["M15"]
    times = [thai_time(t) for t in m15.index]
    rsi = rsi_series(m15.close.to_numpy())
    steps = []
    for i, t in enumerate(m15.index):
        now = times[i]
        if not start <= now.date().isoformat() < end:
            continue
        prices = {}
        for k, timestamps in ends.items():
            n = bisect_right(timestamps, t)
            prices[k] = rows[k][max(0, n - 78):n]
        left = max(0, i - 120)
        prices["M15"] = rows["M15"][left:i]
        signal = signals(prices, rsi_pair=(rsi[i-2], rsi[i-1]))
        if signal["side"] and signal["swing"] is None:
            prices["M15"] = rows["M15"][:i]
            signal = signals(prices, rsi_pair=(rsi[i-2], rsi[i-1]))
        if t - m15.index[i-1] != 900:
            signal["pullback"] = False
        blocked = i+1 == len(times) or news_gate(now, calendar, times[i+1]) is not None
        spread = float(m15.spread.iat[i - 1]) * spec["point"]
        steps.append(Step(now, datetime.fromtimestamp(t, UTC).date(), rows["M15"][i],
                          spread, signal, blocked))
    return steps


@dataclass
class Trade:
    start: datetime
    position: Position
    initial: float
    bid: float
    target: float | None
    gross: float = 0.
    spread_cost: float = 0.
    swap: float = 0.
    partial: bool = False


class Simulation:
    def __init__(self, method, risk, spec, calendar, stress=False, *, capital=500.):
        self.method, self.risk, self.spec, self.calendar = method, risk, spec, calendar
        self.floor, self.slip = (0.16, 0.10) if stress else (0.08, 0.05)
        self.commission = 3.0
        self.oz = spec["ounces"]
        self.fee = self.commission + self.oz * self.slip
        if not math.isfinite(capital) or capital <= 0:
            raise ValueError("Invalid starting capital")
        self.capital = self.cash = float(capital)
        self.book = Book(equity=self.cash, start_day=self.cash, peak=self.cash)
        self.trades, self.log = [], []
        self.daily = {}
        self.daily_ranges = {}
        self.dd = 0.
        self.counts = Counter()
        self.previous = None

    def equity(self, bid):
        value = self.cash
        for trade in self.trades:
            p = trade.position
            mark = bid if p.side == 1 else bid + self.spread
            value += (p.side * (mark - p.entry) * self.oz - self.fee) * p.lots
        return value

    def mark(self, bid, rollover=False):
        value = self.equity(bid)
        day = self.now.date()
        high, low, worst = self.daily_ranges.get(day, (value, value, 0.))
        self.daily_ranges[day] = (max(high, value), min(low, value), max(worst, 1 - value / high))
        self.book = self.book.mark(value, new_day=rollover)
        self.dd = max(self.dd, 1 - value / self.book.peak)
        if self.trades and (self.book.daily_locked or self.book.drawdown_locked):
            self.close_all(bid, "risk_limit")

    def close(self, trade, bid, lots, reason):
        p = trade.position
        mark = bid if p.side == 1 else bid + self.spread
        self.cash += (p.side * (mark - p.entry) * self.oz - self.fee) * lots
        trade.gross += p.side * (bid - trade.bid) * self.oz * lots
        if p.side == -1:
            trade.spread_cost += self.spread * self.oz * lots
        remain = round(p.lots - lots, 8)
        if remain:
            trade.position = replace(p, lots=remain, costs=p.costs * remain / p.lots)
            trade.target = None
            trade.partial = True
            return
        self.trades.remove(trade)
        fee = self.commission * trade.initial * 2
        slip = self.slip * self.oz * trade.initial * 2
        net = trade.gross - trade.spread_cost - fee - slip + trade.swap
        self.log.append(dict(start=trade.start.isoformat(), end=self.now.isoformat(),
                             side=p.side, lots=trade.initial, reason=reason, partial=trade.partial,
                             gross=trade.gross, spread=trade.spread_cost, commission=fee,
                             slippage=slip, swap=trade.swap, net=net))

    def close_all(self, bid, reason):
        for trade in self.trades.copy():
            self.close(trade, bid, trade.position.lots, reason)

    def hit(self, trade, bid, target=False):
        p = trade.position
        if not target:
            self.close(trade, bid, p.lots, "stop")
        elif self.method == "half_1R_then_kijun":
            half = round(p.lots / 2, 8)
            if half < self.spec["min_lot"] or not math.isclose(
                half / self.spec["step"], round(half / self.spec["step"])
            ):
                self.counts["unsplittable"] += 1
                trade.target = None
            else:
                self.close(trade, bid, half, "half")
        else:
            self.close(trade, bid, p.lots, "target")

    def move(self, start, end):
        """Visit stop/target levels in price order; enforce equity stops along the path."""
        if not self.trades or start == end:
            return
        side = self.trades[0].position.side
        favorable = (end - start) * side > 0
        events = []
        for trade in self.trades:
            level = trade.target if favorable else trade.position.stop
            if level is None:
                continue
            bid = level - (self.spread if side == -1 else 0)
            if min(start, end) <= bid <= max(start, end):
                events.append((bid, trade))
        events.sort(key=lambda pair: pair[0], reverse=end < start)
        for bid, trade in events + [(end, None)]:
            if not self.trades:
                break
            floor = max(self.book.peak_floor, self.book.start_day * .95)
            if not favorable and self.equity(bid) <= floor:
                exposure = self.oz * sum(t.position.lots for t in self.trades)
                trigger = start + side * (floor - self.equity(start)) / exposure
                self.close_all(trigger, "risk_limit")
                self.book = replace(self.book, daily_locked=True,
                                    drawdown_locked=floor == self.book.peak_floor)
                self.mark(trigger)
                break
            if trade:
                self.hit(trade, bid, favorable)
            self.mark(bid)
            start = bid

    def open_trade(self, step, plan):
        side = step.signal["side"]
        lots, entry, stop = plan["lots"], plan["entry"], plan["stop"]
        margin = sum(t.position.lots * t.position.entry for t in self.trades) + lots * entry
        if margin * self.oz * self.spec["margin_rate"] + lots * self.fee * 2 > self.book.equity:
            self.counts["margin"] += 1
            return
        multiple = {"1.5R": 1.5, "2R": 2, "3R": 3, "half_1R_then_kijun": 1}.get(self.method)
        target = entry + multiple * (entry - stop) if multiple else None
        self.cash -= lots * self.fee
        position = Position(side, entry, stop, lots, self.fee * 2 * lots)
        cost = self.spread * self.oz * lots if side == 1 else 0.
        self.trades.append(Trade(step.now, position, lots, step.bar[0], target, spread_cost=cost))
        self.book = replace(self.book, entries_today=self.book.entries_today + 1)

    def update_positions(self, step):
        for trade in self.trades.copy():
            p = trade.position
            if step.server_day != self.previous.server_day:
                rate = self.spec["long" if p.side == 1 else "short"]
                multiplier = 3 if self.previous.server_day.isoweekday() == self.spec["triple"] else 1
                amount = rate * self.spec["point"] * self.oz * p.lots * multiplier
                trade.swap += amount
                self.cash += amount
                p = replace(p, costs=max(0., p.costs - amount))
                trade.position = p
            bid = step.bar[0]
            mark = bid if p.side == 1 else bid + self.spread
            if (mark - p.stop) * p.side <= 0:
                self.hit(trade, bid)
            elif trade.target is not None and (mark - trade.target) * p.side >= 0:
                self.hit(trade, trade.target - (mark - bid), True)
            trailing = self.method == "kijun" or (
                self.method == "half_1R_then_kijun" and trade.target is None
            )
            if trade in self.trades and trailing:
                line = step.signal["indicators"]["M15"]["kijun"]
                if p.side * (mark - line) <= 0:
                    self.close(trade, bid, trade.position.lots, "kijun")
                elif p.side * (line - p.stop) > 0:
                    trade.position = replace(trade.position, stop=line)

    def decision_step(self, step):
        return step

    def run(self, steps, *, risk_by_day=None):
        for i, step in enumerate(steps):
            step = self.decision_step(step)
            self.now = step.now
            day = step.now.date()
            if risk_by_day is not None:
                self.risk = risk_by_day[day]
            if not self.trades and not step.signal["pullback"] and day in self.daily:
                self.previous = step
                continue
            bid, high, low, close, _ = step.bar
            self.spread = max(step.spread, self.floor)
            if self.trades:
                self.update_positions(step)
            self.mark(bid, day not in self.daily)
            if step.blocked or i == len(steps) - 1:
                self.close_all(bid, "period_end" if i == len(steps) - 1 else "news")
            elif self.trades or step.signal["pullback"]:
                self.book = replace(self.book, positions=tuple(t.position for t in self.trades))
                plan = decide(step.signal, self.book, dict(bid=bid, ask=bid + self.spread),
                              self.spec, step.now, self.calendar, risk=self.risk,
                              cost_per_lot=2 * self.fee)
                if plan["action"] == "SIM_CLOSE_ALL":
                    self.close_all(bid, plan["reason"])
                elif plan["action"] in ("SIM_LONG", "SIM_SHORT"):
                    self.open_trade(step, plan)
                elif step.signal["pullback"]:
                    self.counts[plan["reason"]] += 1
            if self.trades:
                self.mark(bid)
                if self.trades:
                    adverse, favorable = (low, high) if self.trades[0].position.side == 1 else (high, low)
                    self.move(bid, adverse)
                    self.move(adverse, favorable)
                    self.move(favorable, close)
            self.mark(close)
            self.daily[day] = self.book.equity
            self.previous = step
        if self.trades or not math.isclose(self.cash - self.capital, sum(t["net"] for t in self.log), abs_tol=1e-7):
            raise ValueError("Ledger reconciliation failed")
        for row in self.log:
            start = datetime.fromisoformat(row["start"]).date()
            end = datetime.fromisoformat(row["end"]).date()
            while start <= end:
                if self.calendar.get(start.isoformat()) != "CLEAR":
                    raise ValueError("Trade overlapped a blocked day")
                start += timedelta(days=1)
        return self.metrics()

    def metrics(self):
        pnl = np.array([t["net"] for t in self.log])
        gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
        daily = np.array([self.capital, *self.daily.values()])
        returns = np.diff(daily) / daily[:-1]
        std = returns.std(ddof=1) if len(returns) > 1 else 0
        annual_days = len(returns) * 365.25 / ((max(self.daily) - min(self.daily)).days + 1)
        costs = {k: sum(t[k] for t in self.log) for k in ("gross", "spread", "commission", "slippage", "swap")}
        return dict(trades=len(pnl), wins=int((pnl > 0).sum()),
                    win_pct=100 * (pnl > 0).mean() if len(pnl) else None,
                    profit_factor=gains / losses if losses else None,
                    sharpe=returns.mean() / std * np.sqrt(annual_days) if std else None,
                    max_dd_pct=self.dd * 100, net_usd=self.cash - self.capital,
                    return_pct=(self.cash - self.capital) * 100 / self.capital, ending_usd=self.cash,
                    below_minimum=self.counts["below_minimum_lot"],
                    unsplittable=self.counts["unsplittable"], partial_count=sum(t["partial"] for t in self.log),
                    last_exit=self.log[-1]["end"] if self.log else None,
                    net_ex_top2=pnl.sum() - sum(sorted(pnl[pnl > 0])[-2:]),
                    **costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--calendar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads((args.data / "spec.json").read_text(encoding="utf8"))
    calendar = calendar_days(args.calendar)
    with np.load(args.data / "bars.npz") as source:
        data = {k: pd.DataFrame(v).set_index("time") for k, v in source.items()}
    steps = prepare(data, calendar, spec)
    summaries, ledger, windows = [], [], {}
    for period, first, last in (("development", START, SPLIT), ("test", SPLIT, END),
                                ("continuous", START, END)):
        subset = [s for s in steps if first <= s.now.date().isoformat() < last]
        dates = {s.now.date().isoformat() for s in subset}
        windows[period] = dict(first=first, end_exclusive=last, bars=len(subset), dates=len(dates),
                               blocked_days=sum(calendar[d] == "HIGH" for d in dates),
                               triggers=sum(s.signal["pullback"] for s in subset),
                               eligible=sum(s.signal["pullback"] and not s.blocked for s in subset))
        for stress in (False, True):
            for risk in (.005, .01, .02):
                for method in EXIT_STUDIES:
                    params = dict(period=period, scenario="stress" if stress else "base",
                                  risk_pct=100 * risk, method=method)
                    sim = Simulation(method, risk, spec, calendar, stress)
                    summaries.append({**params, **sim.run(subset)})
                    ledger.extend({**params, **t} for t in sim.log)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("results", summaries), ("trades", ledger)):
        pd.DataFrame(rows).to_csv(args.output / (name + ".csv"), index=False, float_format="%.6f")
    (args.output / "windows.json").write_text(json.dumps(windows, indent=2), encoding="utf8")
    pd.Series(calendar, name="status").rename_axis("thai_date").to_csv(args.output / "calendar.csv")
    print(windows)


if __name__ == "__main__":
    main()
