from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from tradingagents.gold_backtest import Step
from tradingagents.gold_v2 import bootstrap, confirmation_steps, latest_signal, score

NOW = datetime(2025, 1, 6, 10, tzinfo=UTC)


def candle(i, price, rsi, side=1, blocked=False):
    bar = dict(close=100 + side * price, previous_close=100 - side,
               kijun=100, previous_kijun=100, previous_rsi=50 - side * 5,
               rsi=50 + side * rsi, span_a=100, span_b=100)
    signal = dict(side=side, pullback=False, indicators={"M15": bar})
    return Step(NOW + timedelta(minutes=15*i), NOW.date(), (), 0, signal, blocked)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("first", ["price", "rsi"])
def test_window_and_no_repeat(side, first):
    a = candle(0, 1, -1, side) if first == "price" else candle(0, -1, 1, side)
    b = candle(1, 1, 1, side)
    c = candle(2, 1, 1, side)
    b.signal["indicators"]["M15"]["previous_close" if first == "price" else "previous_rsi"] = (
        100 + side if first == "price" else 50 + side
    )
    c.signal["indicators"]["M15"].update(previous_close=100 + side, previous_rsi=50 + side)
    assert [s.signal["pullback"] for s in confirmation_steps([a, b, c], 2)] == [False, True, False]
    assert not b.signal["pullback"]


def test_expiry_block_and_gap():
    a = candle(0, 1, -1)
    b = candle(1, 1, -1)
    c = candle(2, 1, 1)
    for row in (b, c):
        row.signal["indicators"]["M15"]["previous_close"] = 101
    assert not confirmation_steps([a, b, c], 2)[-1].signal["pullback"]
    assert confirmation_steps([a, b, c], 3)[-1].signal["pullback"]
    assert not confirmation_steps([a, c], 3)[-1].signal["pullback"]
    b.blocked = True
    assert not confirmation_steps([a, b, c], 3)[-1].signal["pullback"]
    b.blocked = False
    b.signal["side"] = -1
    assert not confirmation_steps([a, b, c], 3)[-1].signal["pullback"]


def test_bootstrap_intraday_and_reproducibility():
    x = np.array([[1.0, 1.2, .9, .25]])
    returns, dd = bootstrap(x, paths=100)
    assert np.allclose(returns, 0) and np.allclose(dd, 25)
    y = np.array([[1.1, 1.1, 1., 0.], [.9, 1., .9, .1]])
    assert np.array_equal(bootstrap(y, paths=100), bootstrap(y, paths=100))
    assert score(dict(return_pct=10, max_dd_pct=3), dict(return_pct=4, max_dd_pct=5)) == -1


def test_preview_only_uses_closed_bars():
    end = int(NOW.timestamp()) + 7200
    frames = {name: {end - i * step: (100, 101, 99, 100, 1) for i in range(1, 100)}
              for name, step in (("M15", 900), ("H1", 3600), ("H4", 14400))}
    frames["H4"][end] = (100, 999, 99, 999, 1)
    assert latest_signal(frames, 3, 2, {}, NOW)["side"] == 0
    with pytest.raises(ValueError, match="Stale"):
        latest_signal(frames, 3, 2, {}, NOW + timedelta(minutes=16))
