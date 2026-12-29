from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tradingagents import xauusd


@pytest.fixture
def demo_feed(tmp_path):
    terminal = tmp_path / "terminal64.exe"
    terminal.touch()
    mt5 = Mock(ACCOUNT_TRADE_MODE_DEMO=0, TIMEFRAME_H1=16385)
    mt5.account_info.return_value = SimpleNamespace(trade_mode=0, login=1, server="Demo")
    mt5.symbol_info.return_value = SimpleNamespace(
        currency_base="XAU", currency_profit="USD", chart_mode=0
    )
    mt5.copy_rates_from_pos.return_value = [
        {"time": 1_750_000_000 + i * xauusd.HOUR, "open": 2_000 + i,
         "high": 2_005 + i, "low": 1_995 + i, "close": 2_001 + i, "tick_volume": 42}
        for i in reversed(range(250))
    ]
    return mt5, terminal


def test_demo_uses_closed_bars_and_produces_indicators(demo_feed):
    mt5, terminal = demo_feed
    bars, read_at = xauusd.read_demo_bars(mt5, terminal, "XAUUSD.demo", 250)
    mt5.copy_rates_from_pos.assert_called_once_with("XAUUSD.demo", mt5.TIMEFRAME_H1, 1, 250)
    mt5.shutdown.assert_called_once()
    result = xauusd.snapshot("XAUUSD.demo", bars, read_at)
    assert result["recent_bars"][-1]["close"] == 2250
    assert result["indicators"]["close_200_sma"] == pytest.approx(2150.5)


def test_server_offset_requires_fresh_matching_tick(demo_feed):
    mt5, terminal = demo_feed
    now = int(xauusd.datetime.now(xauusd.UTC).timestamp())
    mt5.symbol_info_tick.return_value = SimpleNamespace(time=now + 7200)
    bars, _ = xauusd.read_demo_bars(mt5, terminal, "XAUUSD", 250, 2)
    assert bars[0]["time"] == 1_750_000_000 - 7200
    with pytest.raises(ValueError, match="server offset"):
        xauusd.read_demo_bars(mt5, terminal, "XAUUSD", 250, 3)


@pytest.mark.parametrize("mode", [None, 1, 2])
def test_rejects_missing_contest_and_real_accounts(demo_feed, mode):
    mt5, terminal = demo_feed
    mt5.account_info.return_value = None if mode is None else SimpleNamespace(trade_mode=mode)
    with pytest.raises(ValueError, match="Demo account"):
        xauusd.read_demo_bars(mt5, terminal, "XAUUSD", 250)
    mt5.symbol_select.assert_not_called()
    mt5.copy_rates_from_pos.assert_not_called()
    mt5.shutdown.assert_called_once()


def test_rejects_account_switch(demo_feed):
    mt5, terminal = demo_feed
    mt5.account_info.side_effect = [
        mt5.account_info.return_value,
        SimpleNamespace(trade_mode=0, login=2, server="Demo"),
    ]
    with pytest.raises(ValueError, match="account changed"):
        xauusd.read_demo_bars(mt5, terminal, "XAUUSD", 250)
    mt5.shutdown.assert_called_once()


@pytest.mark.parametrize(("side", "pnl"), [("long", 1.6), ("short", -2.4)])
def test_paper_applies_spread_to_ask(side, pnl):
    bar = {"time": 1_750_000_000, "open": 2000., "close": 2001.}
    replay = xauusd.paper_replay(bar, side, 2, 0.2)
    assert replay["pnl_usd"] == pytest.approx(pnl)
