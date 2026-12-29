from datetime import UTC, datetime, timedelta
from dataclasses import replace

import pytest

from tradingagents.gold_backtest import Step
from tradingagents.gold_v3 import Replay, extend, session, setup

AT = datetime(2024, 7, 8, 13, tzinfo=UTC)


def sample(side=1):
    m = dict(tenkan=101, kijun=100, rsi=50+side*5, previous_rsi=50-side,
             span_a=99, span_b=101)
    sig = dict(side=side, pullback=False, indicators={"M15": m})
    return Step(AT, AT.date(), (100, 102, 98, 100+side, 20), .08, sig, False)


@pytest.mark.parametrize("side", [1, -1])
def test_closed_touch_and_rsi(side):
    s = sample(side)
    assert setup([s.bar]*3, s.signal) == "kijun"
    s.signal["indicators"]["M15"]["rsi"] = 50
    assert setup([s.bar]*3, s.signal) is None


def test_causality_and_reset():
    s = sample()
    steps = [replace(s, now=AT+timedelta(minutes=i*15)) for i in range(4)]
    steps[-1].bar = (1, 1, 1, 1, 1)
    assert extend(steps)[-1].signal["pullback"]
    for change in (dict(blocked=True), dict(now=AT), dict(signal=sample(-1).signal)):
        variant = steps.copy()
        variant[2] = replace(variant[2], **change)
        assert not extend(variant)[-1].signal["pullback"]


def test_guard_and_reentry():
    sim = Replay("kijun", .0075, {"ounces":100}, {})
    s = sample()
    s.signal.update(tag="breakout", guarded=True, epoch=AT-timedelta(hours=4))
    sim.log.append(dict(start=(AT-timedelta(hours=3)).isoformat(),
                        end=(AT-timedelta(hours=1)).isoformat(), net=1, side=1))
    assert sim.decision_step(s).signal["tag"] == "reentry"
    sim.log[-1]["net"] = -1
    assert not sim.decision_step(s).signal["pullback"]
    s.signal.update(tag="tenkan", pullback=True)
    assert sim.decision_step(s).signal["pullback"]
    sim.extra_day = AT.date()
    assert not sim.decision_step(s).signal["pullback"]
    sim.extra_day = None
    sim.book = replace(sim.book, equity=475)
    assert not sim.decision_step(s).signal["pullback"]


def test_local_time():
    assert session(AT) == "Overlap"
    assert session(AT.replace(month=1)) == "Overlap"
    assert session(AT.replace(hour=12)) == "Overlap"
    assert session(AT.replace(hour=12, month=1)) == "London"
