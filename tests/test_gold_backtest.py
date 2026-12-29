from datetime import date, datetime, timedelta

import pytest

from tradingagents.gold_backtest import Simulation, Step, rsi_series, thai_time
from tradingagents.gold_strategy import THAI, rsi14

SPEC = dict(ounces=100, tick=.01, min_lot=.01, step=.01, max_lot=100,
            min_stop=0, margin_rate=.01, point=.01, long=-50, short=30, triple=3)
START = datetime(2024, 1, 3, 23, 30, tzinfo=THAI)


def step(i, bid=2000, low=2000, high=2000, side=1, blocked=False, swing=1996.09):
    now = START + timedelta(minutes=15*i)
    signal = dict(side=side, pullback=i == 0, swing=swing, indicators={"M15": {"kijun": 1999}})
    return Step(now, date(2024, 1, 3) + timedelta(days=i // 25),
                (bid, high, low, bid, 1), .08, signal, blocked)


def simulate(steps, method="trend", risk=.02):
    sim = Simulation(method, risk, SPEC, {"2024-01-03": "CLEAR", "2024-01-04": "CLEAR"})
    sim.run(steps)
    return sim


def test_roundtrip_costs_and_news():
    sim = simulate([step(0), step(1, blocked=True), step(2)])
    trade = sim.log[0]
    assert trade["reason"] == "news" and trade["lots"] == .02
    assert trade["net"] == pytest.approx(-.48)


def test_same_bar_stop_first_and_gap():
    sim = simulate([step(0, low=1990, high=2020), step(1)], "1.5R")
    assert sim.log[0]["net"] == pytest.approx(-8.32)
    sim = simulate([step(0), step(1, bid=1994, low=1994, high=1994)])
    assert sim.log[0]["net"] == pytest.approx(-12.48)


def test_short_exit_pays_ask_and_commission():
    sim = simulate([step(0, side=-1, swing=2003.99), step(1, side=-1, bid=1998, low=1998)])
    assert sim.log[0]["net"] == pytest.approx(3.52)


def test_partial_and_minimum_volume():
    steps = [step(0, high=2005), step(1)]
    sim = simulate(steps, "half_1R_then_kijun")
    assert sim.log[0]["partial"] and sim.log[0]["net"] == pytest.approx(3.60)
    sim = simulate(steps, "half_1R_then_kijun", .01)
    assert not sim.log[0]["partial"] and sim.counts["unsplittable"] == 1


def test_wednesday_swap():
    sim = simulate([step(0), step(25)])
    assert sim.log[0]["swap"] == -3


def test_dst_and_wilder():
    assert thai_time(1704067200).hour == 5
    assert thai_time(1719792000).hour == 4
    closes = [float(i % 7) for i in range(100)]
    assert rsi_series(closes)[-1] == pytest.approx(rsi14([(0, 0, 0, c) for c in closes]))
@pytest.mark.parametrize("capital", [0, -1, float("nan"), float("inf")])
def test_invalid_capital(capital):
    with pytest.raises(ValueError, match="capital"):
        Simulation("trend", .005, SPEC, {}, capital=capital)


def test_larger_book():
    from tradingagents.gold_v2 import daily_factors
    sim = Simulation("trend", .005, SPEC, {"2024-01-03": "CLEAR"}, capital=1000)
    assert sim.cash == sim.book.peak == sim.book.start_day == sim.book.equity == 1000
    r = sim.run([step(0), step(1, blocked=True)])
    assert r["trades"] == 1
    assert r["net_usd"] == pytest.approx(-.24)
    assert r["return_pct"] == pytest.approx(-.024)
    assert daily_factors(sim)[0, 0] == pytest.approx(.99976)
