import pandas as pd
import pytest

from tradingagents.gold_nr7 import forward_inputs


@pytest.fixture
def sample():
    idx = pd.date_range("2026-12-01", "2027-02-02", freq="5min", tz="UTC")
    ny = idx.tz_convert("America/New_York")
    session_day = (ny.tz_localize(None) + pd.Timedelta(hours=6)).dayofweek
    bars = pd.DataFrame(dict(open=10, high=11, low=9, close=10, vol=1),
                        index=idx[(session_day < 5) & (ny.hour != 17)])
    news = pd.DataFrame(dict(date=pd.date_range("2027-01-01", periods=31), status="CLEAR"))
    return bars, news


def read(folder, bars, news, now="2027-02-03T00:00Z"):
    bars.to_csv(folder / "bars.csv", index_label="time")
    news.to_csv(folder / "news.csv", index=False)
    return forward_inputs(folder, now)


def test_complete(tmp_path, sample):
    assert read(tmp_path, *sample)[2:] == ("2027-01-01", "2027-02-01", 1)


@pytest.mark.parametrize("fault", ["duplicate", "irregular", "bar", "session", "ohlc",
                                   "volume", "calendar", "conflict", "future", "partial"])
def test_invalid(tmp_path, sample, fault):
    bars, news = sample
    now = bars.index[-1] + pd.Timedelta(minutes=5)
    if fault == "duplicate":
        bars = pd.concat([bars, bars.tail(1)])
    elif fault == "irregular":
        bars = bars.rename(index={bars.index[1]: bars.index[1] + pd.Timedelta(minutes=1)})
    elif fault == "bar":
        bars = bars.drop(bars.index[100])
    elif fault == "session":
        bars = bars.drop(bars.loc["2027-01-04T23":"2027-01-05T21"].index)
    elif fault == "ohlc":
        bars.loc[bars.index[1], "high"] = 8
    elif fault == "volume":
        bars.loc[bars.index[1], "vol"] = 0
    elif fault == "calendar":
        news = news.iloc[:-1]
    elif fault == "conflict":
        news = pd.concat([news.head(1).assign(status="HIGH"), news])
    elif fault == "future":
        now -= pd.Timedelta(minutes=6)
    elif fault == "partial":
        now -= pd.Timedelta(minutes=1)
    with pytest.raises(ValueError):
        read(tmp_path, bars, news, now)


def test_closure(tmp_path, sample):
    bars, news = sample
    (tmp_path / "closures.csv").write_text(
        "start,end,source\n2027-01-05T00:00Z,2027-01-05T01:00Z,fixture\n")
    with pytest.raises(ValueError, match="closure"):
        read(tmp_path, bars, news)
    assert read(tmp_path, bars.drop(bars.loc["2027-01-05T00"].index), news)[-1] == 1
