from datetime import UTC, datetime, timedelta

import pytest

from tradingagents.gold_strategy import (
    Book, Position, decide, ichimoku, load_calendar, news_gate, rsi14, signals, swing,
)

NOW = datetime(2026, 12, 21, 12, tzinfo=UTC)
CLEAR = {"2026-12-21": "CLEAR"}
QUOTE = {"bid": 2000, "ask": 2000.1}
SPEC = dict(ounces=100, tick=0.01, min_lot=0.01, step=0.01, max_lot=100, min_stop=0)
LONG = dict(side=1, pullback=True, swing=1995.11)
WIN = Position(1, 1999, 1997, 0.01)


def plan(book=Book(), signal=LONG, now=NOW, calendar=CLEAR, **options):
    return decide(signal, book, QUOTE, SPEC, now, calendar, **options)


def bar(close):
    return close, close + 1, close - 1, close, 50


def test_cloud_shift_and_rsi():
    bars = [bar(100)] * 52 + [bar(110)] * 26
    cloud = ichimoku(bars)
    assert cloud["span_a"] == cloud["span_b"] == 100
    assert cloud["direction"] == 1 and cloud["kijun"] == 110
    with pytest.raises(ValueError):
        ichimoku(bars[1:])
    assert rsi14(bars) == 100
    assert rsi14(bars[::-1]) == 0
    assert rsi14(bars[:20]) == 50


@pytest.mark.parametrize("side", [1, -1])
def test_pullback_both_directions_and_disagreement(side):
    trend = [bar(100)] * 80 + [bar(100 + side * 2)]
    prices = [bar(100)] * 60 + [bar(100 + side * x) for x in [1, -1] * 15 + [2]]
    result = signals(dict(H4=trend, H1=trend, M15=prices))
    assert result["side"] == side and result["pullback"]
    mixed = signals(dict(H4=trend, H1=[bar(100)] * 80, M15=prices))
    assert mixed["side"] == 0 and not mixed["pullback"]


def test_pivot_needs_closed_right_bars():
    bars = list(map(bar, [10, 9, 6, 8, 9]))
    assert swing(bars[:-1], 1) is None
    assert swing(bars, 1) == 5


def test_size_at_both_sides_and_no_round_up():
    assert plan()["lots"] == 0.02 and plan()["risk_usd"] == 10
    short = plan(signal=dict(side=-1, pullback=True, swing=2004.99))
    assert short["action"] == "SIM_SHORT" and short["stop"] == 2005
    assert plan(cost_per_lot=7)["lots"] == 0.01
    assert plan(signal=dict(LONG, swing=1989))["reason"] == "below_minimum_lot"
    assert plan(signal=dict(LONG, swing=None))["action"] == "WAIT"


def test_exposure_reserves_remaining_room():
    assert plan(Book(equity=486, positions=(WIN,)))["lots"] == 0.01
    assert plan(Book(equity=481, positions=(WIN,)))["action"] == "WAIT"
    assert plan(Book(equity=406, start_day=410, positions=(WIN,)))["action"] == "WAIT"


def test_second_position_and_limits():
    assert plan(Book(positions=(WIN,)))["action"] == "SIM_LONG"
    for entry in (2000, 2001):
        assert plan(Book(positions=(Position(1, entry, 1990, 0.01),)))["action"] == "WAIT"
    assert plan(Book(positions=(WIN, WIN)))["action"] == "WAIT"
    assert plan(Book(entries_today=5))["action"] == "WAIT"
    assert plan(Book(entries_today=0), signal=dict(LONG, pullback=False))["action"] == "WAIT"


def test_all_day_thai_blackout_and_gaps():
    calendar = {**CLEAR, "2026-12-22": "HIGH", "2026-12-23": "CLEAR"}
    book = Book(positions=(WIN, WIN))
    midnight = NOW.replace(hour=17)
    assert news_gate(midnight - timedelta(minutes=16), calendar) is None
    for minutes in (-15, 0, 700, 1439):
        t = midnight + timedelta(minutes=minutes)
        assert plan(book, now=t, calendar=calendar)["action"] == "SIM_CLOSE_ALL"
        assert plan(now=t, calendar=calendar)["action"] == "WAIT"
    assert plan(book, calendar=calendar, next_check=NOW + timedelta(days=2))["action"] == "SIM_CLOSE_ALL"
    assert plan(book, calendar={})["reason"] == "calendar_unverified"
    assert plan(book, now=midnight + timedelta(days=1), calendar=calendar)["action"] == "WAIT"


def test_equity_locks_and_rollover():
    daily = Book(positions=(WIN,)).mark(475)
    assert plan(daily)["action"] == "SIM_CLOSE_ALL"
    assert plan(daily.mark(500))["reason"] == "daily_limit"
    assert plan(daily.mark(500, new_day=True))["action"] == "SIM_LONG"
    peak = Book().mark(600).mark(480)
    assert plan(peak.mark(600, new_day=True))["reason"] == "drawdown_limit"


def test_exit_on_loss_of_alignment_or_stop():
    assert plan(Book(positions=(WIN,)), signal=dict(LONG, side=0))["action"] == "SIM_CLOSE_ALL"
    stopped = Position(1, 2005, 2000, 0.01)
    assert plan(Book(positions=(WIN, stopped)))["indices"] == [1]


def test_news_converts_to_thai_day_without_assuming_clear_dates(tmp_path):
    path = tmp_path / "events.json"
    path.write_text('[{"date":"2026-12-20T14:00:00-05:00","country":"USD","impact":"High"}]')
    assert load_calendar(path) == {"2026-12-21": "HIGH"}
    assert plan(calendar=load_calendar(path))["reason"] == "high_impact_day"
    path.write_text('{"2026-12-21":"CLEAR"}')
    assert plan(calendar=load_calendar(path))["action"] == "SIM_LONG"
    path.write_text('[{"date":"2026-12-20T14:00:00","country":"USD","impact":"High"}]')
    with pytest.raises(ValueError):
        load_calendar(path)
