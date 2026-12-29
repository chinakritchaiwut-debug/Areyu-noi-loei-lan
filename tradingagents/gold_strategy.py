"""Pure simulation decisions for the XAUUSD pullback study. No trade API."""

import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from tradingagents.gold_verify import verified_snapshot

THAI = timezone(timedelta(hours=7))
EXIT_STUDIES = ("trend", "1.5R", "2R", "3R", "kijun", "half_1R_then_kijun")


def midpoint(bars, length):
    window = bars[-length:]
    return (max(b[1] for b in window) + min(b[2] for b in window)) / 2


def ichimoku(bars):
    if len(bars) < 78:
        raise ValueError("Ichimoku requires at least 78 closed bars.")
    # The cloud visible at t was computed at t-26.
    base = bars[:-26]
    a = (midpoint(base, 9) + midpoint(base, 26)) / 2
    b = midpoint(base, 52)
    close = bars[-1][3]
    direction = int(close > max(a, b)) - int(close < min(a, b))
    return dict(close=close, tenkan=midpoint(bars, 9), kijun=midpoint(bars, 26),
                span_a=a, span_b=b, direction=direction)


def rsi14(bars):
    changes = [b[3] - a[3] for a, b in zip(bars, bars[1:])]
    if len(changes) < 14:
        raise ValueError("RSI requires at least 15 closes.")
    gain = sum(max(c, 0) for c in changes[:14]) / 14
    loss = sum(max(-c, 0) for c in changes[:14]) / 14
    for change in changes[14:]:
        gain = (13 * gain + max(change, 0)) / 14
        loss = (13 * loss + max(-change, 0)) / 14
    return 100 * gain / (gain + loss) if gain + loss else 50.0


def swing(bars, side):
    # A pivot is usable only once the two bars on its right have closed.
    index = 2 if side == 1 else 1
    for i in range(len(bars) - 3, 1, -1):
        level = bars[i][index]
        if all(side * (bars[i + j][index] - level) > 0 for j in (-2, -1, 1, 2)):
            return level
    return None


def signals(prices, *, rsi_pair=None):
    indicators = {name: ichimoku(prices[name]) for name in ("M15", "H1", "H4")}
    side = indicators["H4"]["direction"]
    if side != indicators["H1"]["direction"]:
        side = 0
    bars = prices["M15"]
    current = indicators["M15"]
    previous = bars[:-1]
    prior_rsi, rsi = rsi_pair if rsi_pair is not None else (rsi14(previous), rsi14(bars))
    prior_kijun = midpoint(previous, 26)
    current.update(rsi=rsi, previous_rsi=prior_rsi, previous_kijun=prior_kijun,
                   previous_close=previous[-1][3])
    near_edge = min(current["span_a"], current["span_b"]) if side == 1 else max(
        current["span_a"], current["span_b"]
    )
    pullback = (
        side != 0 and 0 <= side * (50 - prior_rsi) <= 10
        and side * (rsi - 50) > 0
        and side * (previous[-1][3] - prior_kijun) <= 0
        and side * (current["close"] - current["kijun"]) > 0
        and side * (current["close"] - near_edge) > 0
    )
    return dict(indicators=indicators, side=side, pullback=pullback,
                swing=swing(bars, side) if side else None)


@dataclass(frozen=True)
class Position:
    side: int
    entry: float
    stop: float
    lots: float
    costs: float = 0.0


@dataclass(frozen=True)
class Book:
    """Equity includes floating P/L. The caller carries daily counters and locks."""

    equity: float = 500
    start_day: float = 500
    peak: float = 500
    entries_today: int = 0
    positions: tuple[Position, ...] = ()
    daily_locked: bool = False
    drawdown_locked: bool = False
    drawdown_limit: float = .20

    @property
    def peak_floor(self):
        if not 0 < self.drawdown_limit <= .20:
            raise ValueError("Invalid drawdown limit")
        return self.peak * (1-self.drawdown_limit)

    def mark(self, equity, *, new_day=False):
        """Record each simulated equity mark, including the Thai midnight rollover."""
        peak = max(self.peak, equity)
        daily_base = equity if new_day else self.start_day
        return replace(
            self, equity=equity, peak=peak, start_day=daily_base,
            entries_today=0 if new_day else self.entries_today,
            daily_locked=(self.daily_locked and not new_day) or equity <= daily_base * 0.95,
            drawdown_locked=self.drawdown_locked or equity <= self.peak_floor,
        )


def news_gate(now, calendar, next_check=None):
    if now.tzinfo is None:
        raise ValueError("Use timezone-aware timestamps.")
    # Include every day crossed before the next executable simulation step.
    end = next_check or now + timedelta(minutes=15)
    if end <= now:
        raise ValueError("Next check must be later.")
    day = now.astimezone(THAI).date()
    while day <= end.astimezone(THAI).date():
        status = calendar.get(day.isoformat())
        if status != "CLEAR":
            return "high_impact_day" if status == "HIGH" else "calendar_unverified"
        day += timedelta(days=1)
    return None


def decide(signal, book, quote, contract, now, calendar, *, next_check=None, cost_per_lot=0,
           risk=0.02):
    """Return a simulation plan only. Caller supplies the marked book on every step."""
    side = signal["side"]
    positions = book.positions
    bid, ask = quote["bid"], quote["ask"]
    if not (0 < bid <= ask < math.inf and 0 <= cost_per_lot < math.inf):
        raise ValueError("Invalid quote or costs.")
    if not all(0 < contract[k] < math.inf for k in ("tick", "step", "min_lot", "max_lot", "ounces")):
        raise ValueError("Invalid contract.")
    if not 0 <= contract["min_stop"] < math.inf or any(
        p.side not in (-1, 1) or not 0 < p.lots < math.inf or not 0 <= p.costs < math.inf
        or not 0 < p.entry < math.inf or not 0 < p.stop < math.inf for p in positions
    ):
        raise ValueError("Invalid simulated position or stop constraint.")
    if not (0 < book.start_day <= book.peak < math.inf and math.isfinite(book.equity)
            and book.equity <= book.peak and book.entries_today >= 0):
        raise ValueError("Invalid simulated equity history.")
    daily_floor, peak_floor = book.start_day * 0.95, book.peak_floor
    reason = news_gate(now, calendar, next_check)
    if book.drawdown_locked or book.equity <= peak_floor:
        reason = "drawdown_limit"
    elif book.daily_locked or book.equity <= daily_floor:
        reason = "daily_limit"
    elif not reason and any(p.side != side for p in positions):
        reason = "trend_no_longer_aligned"
    if reason:
        return dict(action="SIM_CLOSE_ALL" if positions else "WAIT", reason=reason)
    stopped = [i for i, p in enumerate(positions)
               if (bid <= p.stop if p.side == 1 else ask >= p.stop)]
    if stopped:
        return dict(action="SIM_STOP", reason="stop_reached", indices=stopped)
    if not side or not signal["pullback"]:
        return dict(action="WAIT", reason="no_confirmed_pullback")
    if book.entries_today >= 5 or len(positions) >= 2:
        return dict(action="WAIT", reason="entry_limit")
    ounces = contract["ounces"]
    mark, entry = (bid, ask) if side == 1 else (ask, bid)
    if any(side * (mark - p.entry) * p.lots * ounces <= p.costs for p in positions):
        return dict(action="WAIT", reason="existing_position_not_profitable")
    if signal["swing"] is None:
        return dict(action="WAIT", reason="no_confirmed_swing")
    tick = contract["tick"]
    stop = round(signal["swing"] - side * tick, 8)
    if side * (mark - stop) <= contract["min_stop"]:
        return dict(action="WAIT", reason="invalid_stop")
    # Equity is already marked to market: reserve the full drop from mark to stop.
    reserved = sum(max(0, side * (mark - p.stop)) * ounces * p.lots + p.costs for p in positions)
    if not 0 < risk <= 0.02:
        raise ValueError("Risk outside simulation limits")
    budget = min(book.equity * risk, book.equity - max(daily_floor, peak_floor) - reserved)
    risk_per_lot = round(abs(entry - stop) * ounces + cost_per_lot, 8)
    step = Decimal(str(contract["step"]))
    limit = min(contract["max_lot"], budget / risk_per_lot)
    lots = float((Decimal(str(limit)) // step) * step)
    if lots < contract["min_lot"]:
        return dict(action="WAIT", reason="below_minimum_lot")
    return dict(action="SIM_LONG" if side == 1 else "SIM_SHORT", entry=entry, stop=stop,
                lots=lots, risk_usd=round(lots * risk_per_lot, 6), reserved_usd=round(reserved, 6))


def load_calendar(path):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        # A list proves the presence of events, not coverage of absent dates.
        calendar = {}
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("date"), str):
                raise ValueError("Expected timestamped calendar events.")
            timestamp = datetime.fromisoformat(item["date"])
            if timestamp.tzinfo is None:
                raise ValueError("Missing calendar timezone.")
            if item.get("country") == "USD" and item.get("impact") == "High":
                calendar[timestamp.astimezone(THAI).date().isoformat()] = "HIGH"
        return calendar
    if not isinstance(data, dict):
        raise ValueError("Expected a date-to-status mapping or calendar events.")
    for day, status in data.items():
        if date.fromisoformat(day).isoformat() != day or status not in ("HIGH", "CLEAR"):
            raise ValueError("Use YYYY-MM-DD and HIGH or CLEAR.")
    return data


def preview(mt5, terminal, symbol, offset_hours, calendar_path, *, window=1, risk=None):
    calendar = load_calendar(calendar_path)
    audit, frames, _ = verified_snapshot(mt5, terminal, symbol, offset_hours, days=21)
    if audit["status"] != "PASS":
        raise ValueError("Price audit failed. Strategy blocked.")
    now = datetime.fromisoformat(audit["verified_at_utc"])
    if window == 1:
        prices = {name: [rows[t] for t in sorted(rows)] for name, rows in frames.items()}
        signal = signals(prices)
    else:
        from tradingagents.gold_v2 import latest_signal

        signal = latest_signal(frames, window, offset_hours, calendar, now)
    if risk is None:
        risk = .02 if window == 1 else .0075
    if window > 1 and risk not in (.0075, .01):
        raise ValueError("V2 supports 0.75% or 1% simulation risk.")
    book = Book()
    day = now.astimezone(THAI).date().isoformat()
    return dict(audit=audit, book=asdict(book), signal=signal, execution_allowed=False,
                thai_date=day, news_status=calendar.get(day, "UNKNOWN"),
                exit_studies=EXIT_STUDIES if window == 1 else ("kijun",),
                confirmation_bars=window, risk_pct=100 * risk,
                decision=decide(signal, book, audit["quote"], audit["contract"], now, calendar,
                                risk=risk, cost_per_lot=0 if window == 1 else 16))
