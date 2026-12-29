"""Read-only Tickmill XAUUSD checks over a single server UTC offset."""

import math
from datetime import UTC, datetime

from tradingagents.xauusd import HOUR, _demo_identity, utc_text

INTERVALS = {"M15": 900, "H1": HOUR, "H4": 4 * HOUR}
DAY = 24 * HOUR


def in_session(start, step):
    # Server clock labels. A bar is expected if it intersects 01:02–23:57.
    seconds = start % DAY
    return (
        datetime.fromtimestamp(start, UTC).weekday() < 5
        and seconds + step > HOUR + 120
        and seconds < DAY - 180
    )


def audit(rows, start, end, step, offset, digits):
    expected = {t for t in range(start, end, step) if in_session(t, step)}
    bars = {}
    duplicates = invalid = unordered = 0
    previous = None
    for row in rows:
        t = int(row["time"])
        if previous is not None and t < previous:
            unordered += 1
        previous = t
        if t in bars:
            duplicates += 1
        prices = tuple(float(row[key]) for key in ("open", "high", "low", "close"))
        opening, high, low, closing = prices
        if (
            any(not math.isfinite(p) or p <= 0 or abs(round(p, digits) - p) > 1e-8 for p in prices)
            or low > min(opening, closing)
            or high < max(opening, closing)
            or row["tick_volume"] <= 0
            or row["spread"] < 0
        ):
            invalid += 1
        bars[t] = (*prices, int(row["tick_volume"]))
    missing = expected.difference(bars)
    extra = bars.keys() - expected
    summary = {
        "expected": len(expected),
        "received": len(rows),
        "first_open_utc": utc_text(min(bars) - offset) if bars else None,
        "last_end_utc": utc_text(max(bars) + step - offset) if bars else None,
        "duplicates": duplicates,
        "out_of_order": unordered,
        "invalid_ohlc_volume_or_spread": invalid,
        "missing": len(missing),
        "unexpected_or_misaligned": len(extra),
        "missing_examples_utc": [utc_text(t - offset) for t in sorted(missing)[:5]],
        "unexpected_examples_utc": [utc_text(t - offset) for t in sorted(extra)[:5]],
        "passed": bool(expected) and not any((missing, extra, duplicates, invalid, unordered)),
    }
    return bars, summary


def compare(small, large, step, offset):
    checked = incomplete = 0
    price_errors, volume_errors = [], []
    for t, target in large.items():
        slots = [i for i in range(t, t + step, 900) if in_session(i, 900)]
        if not slots or any(i not in small for i in slots):
            incomplete += 1
            continue
        parts = [small[i] for i in slots]
        checked += 1
        ohlc = (parts[0][0], max(p[1] for p in parts), min(p[2] for p in parts), parts[-1][3])
        if ohlc != target[:4]:
            price_errors.append(utc_text(t - offset))
        if sum(p[4] for p in parts) != target[4]:
            volume_errors.append(utc_text(t - offset))
    return {
        "checked": checked,
        "incomplete": incomplete,
        "ohlc_mismatches": len(price_errors),
        "tick_volume_mismatches": len(volume_errors),
        "examples_utc": (price_errors + volume_errors)[:5],
        "passed": checked > 0 and not any((incomplete, price_errors, volume_errors)),
    }


def verify(mt5, terminal, symbol, offset_hours):
    return verified_snapshot(mt5, terminal, symbol, offset_hours)[0]


def verified_snapshot(mt5, terminal, symbol, offset_hours, *, days=14):
    if not terminal.is_file() or terminal.name.lower() != "terminal64.exe":
        raise ValueError("Expected a valid MT5 terminal path.")
    if symbol != "XAUUSD" or offset_hours not in (2, 3):
        raise ValueError("Tickmill verification requires XAUUSD and --server-offset-hours 2 or 3.")
    if not mt5.initialize(str(terminal), timeout=15000):
        raise ValueError(f"MT5 initialization failed (code {mt5.last_error()[0]}).")
    frames, checks = {}, {}
    try:
        identity = _demo_identity(mt5)

        def check_session():
            info = mt5.terminal_info()
            if not info or not info.connected or _demo_identity(mt5) != identity:
                raise ValueError("Demo session disconnected or changed.")

        check_session()
        instrument = mt5.symbol_info(symbol)
        if not instrument or (instrument.currency_base, instrument.currency_profit,
                              instrument.chart_mode) != ("XAU", "USD", 0):
            raise ValueError("Expected a gold/USD Bid chart.")
        tick = mt5.symbol_info_tick(symbol)
        now = int(datetime.now(UTC).timestamp())
        offset = offset_hours * HOUR
        if not tick or not -5 <= now + offset - tick.time <= 120:
            raise ValueError("No fresh Demo tick to verify server offset.")
        if not (0 < tick.bid <= tick.ask < math.inf):
            raise ValueError("Invalid Bid/Ask.")
        # Use the last observed tick as a common cutoff to avoid a bar rollover race.
        start = tick.time // DAY * DAY - days * DAY
        for name, step in INTERVALS.items():
            check_session()
            end = tick.time // step * step
            rows = mt5.copy_rates_range(symbol, getattr(mt5, "TIMEFRAME_" + name), start, end - 1)
            check_session()
            if rows is None:
                raise ValueError(f"{name} data unavailable.")
            frames[name], checks[name] = audit(rows, start, end, step, offset, instrument.digits)
    finally:
        mt5.shutdown()
    comparisons = {
        "M15_to_" + name: compare(frames["M15"], frames[name], INTERVALS[name], offset)
        for name in ("H1", "H4")
    }
    passed = all(c["passed"] for c in [*checks.values(), *comparisons.values()])
    report = {
        "status": "PASS" if passed else "REVIEW",
        "quote": {"bid": tick.bid, "ask": tick.ask},
        "contract": {
            "ounces": instrument.trade_contract_size,
            "tick": instrument.trade_tick_size,
            "min_lot": instrument.volume_min,
            "step": instrument.volume_step,
            "max_lot": instrument.volume_max,
            "min_stop": instrument.trade_stops_level * instrument.point,
        },
        "verified_at_utc": utc_text(now),
        "demo_connected": True,
        "symbol": symbol,
        "chart": "Bid",
        "digits": instrument.digits,
        "tick_age_seconds": now + offset - tick.time,
        "server_offset_hours": offset_hours,
        "window_start_utc": utc_text(start - offset),
        "schedule": "Mon-Fri 01:02-23:57 server time, fixed offset, no holiday overrides",
        "frames": checks,
        "comparisons": comparisons,
    }
    return report, frames, round(tick.ask - tick.bid, instrument.digits)
