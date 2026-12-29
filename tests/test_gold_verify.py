from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tradingagents.gold_verify import audit, compare, in_session, verify

MONDAY = int(datetime(2026, 12, 14, tzinfo=UTC).timestamp())


def candle(t):
    return dict(time=t, open=10, high=12, low=9, close=11, tick_volume=2, spread=1)


def test_session_break_and_partial_first_h4():
    assert not in_session(MONDAY - 900, 900)
    assert not in_session(MONDAY, 3600)
    assert in_session(MONDAY, 14400)
    rows = [candle(t) for t in range(MONDAY + 3600, MONDAY + 14400, 900)]
    small, result = audit(rows, MONDAY, MONDAY + 14400, 900, 7200, 2)
    assert result["passed"] and result["expected"] == 12
    assert compare(small, {MONDAY: (10, 12, 9, 11, 24)}, 14400, 7200)["passed"]
    issues = compare(small, {MONDAY: (10, 13, 9, 11, 25)}, 14400, 7200)
    assert issues["ohlc_mismatches"] == issues["tick_volume_mismatches"] == 1
    small.pop(MONDAY + 3600)
    assert compare(small, {MONDAY: (10, 12, 9, 11, 24)}, 14400, 7200)["incomplete"] == 1


def test_missing_duplicate_misaligned_and_unordered():
    start = MONDAY + 3600
    rows = [candle(start + i) for i in (900, 0, 0, 2701)]
    _, result = audit(rows, start, start + 3600, 900, 7200, 2)
    assert not result["passed"]
    assert result["missing"] == 2
    assert result["out_of_order"] == result["duplicates"] == result["unexpected_or_misaligned"] == 1


@pytest.mark.parametrize("field,value", [
    ("low", 11), ("high", 10), ("close", float("nan")), ("open", 10.001),
    ("tick_volume", 0), ("spread", -1),
])
def test_bad_candle(field, value):
    start = MONDAY + 3600
    row = candle(start)
    row[field] = value
    _, result = audit([row], start, start + 900, 900, 7200, 2)
    assert not result["passed"] and result["invalid_ohlc_volume_or_spread"] == 1


@pytest.mark.parametrize("mode,connected", [(2, True), (1, True), (0, False)])
def test_verify_blocks_non_demo_or_disconnected(tmp_path, mode, connected):
    terminal = tmp_path / "terminal64.exe"
    terminal.touch()
    mt5 = Mock(ACCOUNT_TRADE_MODE_DEMO=0)
    mt5.account_info.return_value = SimpleNamespace(trade_mode=mode, login=1, server="test")
    mt5.terminal_info.return_value = SimpleNamespace(connected=connected)
    with pytest.raises(ValueError, match="Demo"):
        verify(mt5, terminal, "XAUUSD", 2)
    mt5.copy_rates_range.assert_not_called()
    mt5.shutdown.assert_called_once()
