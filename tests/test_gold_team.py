import io
import json
import zipfile
from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tradingagents.agents import gold
from tradingagents.dataflows.vendors import gold as feeds
from tradingagents.graph import gold_team as team
from tradingagents.xauusd import main


@pytest.fixture
def sample(monkeypatch):
    cutoff = "2026-12-23T10:00:00+00:00"
    stamp = int(datetime.fromisoformat(cutoff).timestamp())
    titles = [
        ("Gold rises today", stamp - 50),
        ("Gold rises today!", stamp - 40),
        ("Gold slips", stamp + 1),
        ("Gold falls", stamp - 49 * 3600),
        ("Mining stocks rise on gold demand", stamp - 30),
        ("Bullion may drop", stamp - 10),
    ]
    feed = [{"title": title, "providerPublishTime": ts} for title, ts in titles]
    monkeypatch.setattr(feeds.yf, "Search", lambda *args, **kwargs: SimpleNamespace(news=feed))
    dates = {date(2026, 12, 21): 5, date(2026, 12, 22): 6, date(2026, 12, 24): 999}
    monkeypatch.setattr(feeds, "read_fred", lambda: {k: dates for k in feeds.SERIES})
    frames = {}
    for name in ("M15", "H1", "H4"):
        slope = -1 if name == "H4" else 1
        frames[name] = {
            t: (100, 102 + slope * t, 98 + slope * t, 100 + slope * t, 20)
            for t in range(30)
        }
    audit = dict(symbol="XAUUSD", demo_connected=True, status="PASS", verified_at_utc=cutoff,
                 frames={k: {"last_end_utc": cutoff} for k in frames})
    return audit, frames, 0.1


def test_seven_agents_and_evidence_cutoff(sample):
    result = team.analyze(*sample)
    assert set(result) == {"technical", "news", "macro", "bull", "bear", "risk", "manager"}
    assert all(r["status"] == "OK" for r in result.values())
    assert sorted(h["tone"] for h in result["news"]["evidence"]) == [0, 1]
    assert result["macro"]["evidence"]["DGS10"]["value"] == 6
    assert result["technical"]["evidence"]["H1"]["sma20"] == 119.5
    assert result["bull"]["evidence"]["M15"]["support"] == 19
    assert result["bear"]["evidence"]["H4"]["support"] == 19
    assert not result["risk"]["evidence"]["execution_allowed"]
    assert "กรอบเวลาให้ภาพต่างกัน" in result["manager"]["summary"]
    assert set(result["manager"]["evidence"]["inputs"]) == set(result) - {"manager"}


def test_subagent_isolation_and_failure_redaction(sample):
    def broken(snapshot):
        snapshot["prices"].clear()
        raise RuntimeError("fake_secret")

    result = team.analyze(*sample, extra_agents={"custom": broken})
    assert result["technical"]["status"] == "OK"
    assert result["custom"]["status"] == "ERROR"
    assert result["risk"]["status"] == result["manager"]["status"] == "REVIEW"
    assert "fake_secret" not in json.dumps(result)
    with pytest.raises(ValueError):
        team.analyze(*sample, extra_agents={"risk": broken})


def test_missing_news_and_stale_macro(sample, monkeypatch):
    monkeypatch.setattr(feeds.yf, "Search", lambda *a, **kw: SimpleNamespace(news=[]))
    old = {date(2026, 12, 1): 1, date(2026, 12, 2): 2}
    monkeypatch.setattr(feeds, "read_fred", lambda: {k: old for k in feeds.SERIES})
    result = team.analyze(*sample)
    assert result["news"]["status"] == "MISSING"
    assert result["macro"]["status"] == "STALE"
    assert result["manager"]["status"] == "REVIEW"


def test_ambiguous_headlines_and_macro_outage(sample, monkeypatch):
    article = dict(title="Gold price today", providerPublishTime=1798019000)
    monkeypatch.setattr(feeds.yf, "Search", lambda *a, **kw: SimpleNamespace(news=[article]))
    monkeypatch.setattr(feeds, "read_fred", Mock(side_effect=TimeoutError))
    result = team.analyze(*sample)
    assert result["news"]["status"] == "REVIEW"
    assert result["macro"]["status"] == "ERROR"
    assert result["manager"]["status"] == "REVIEW"


def test_risk_failure_blocks_completion(sample, monkeypatch):
    monkeypatch.setattr(gold, "risk", Mock(side_effect=RuntimeError))
    result = team.analyze(*sample)
    assert result["manager"]["status"] == "REVIEW"
    assert "risk" in result["manager"]["evidence"]["issues"]


def test_cli_uses_verified_demo_snapshot_only(sample, monkeypatch, tmp_path):
    import sys

    output = tmp_path / "run"
    mt5 = Mock()
    monkeypatch.setitem(sys.modules, "MetaTrader5", mt5)
    monkeypatch.setattr(team, "verified_snapshot", lambda *a: sample)
    monkeypatch.setattr(sys, "argv", ["xauusd", "--terminal", "terminal64.exe", "--server-offset-hours",
                                     "2", "team", "--output", str(output)])
    assert main() == 0
    payload = json.loads((output / "evidence.json").read_text(encoding="utf-8"))
    assert not payload["execution_allowed"] and len(payload["reports"]) == 7
    assert not mt5.mock_calls
    sample[0]["status"] = "REVIEW"
    monkeypatch.setattr(team, "analyze", Mock(side_effect=AssertionError))
    assert team.run_team(mt5, None, "XAUUSD", 2, tmp_path / "blocked")["status"] == "REVIEW"
    assert not mt5.mock_calls


def test_reject_real_account_before_fetching(tmp_path):
    terminal = tmp_path / "terminal64.exe"
    terminal.touch()
    mt5 = Mock(ACCOUNT_TRADE_MODE_DEMO=0)
    mt5.account_info.return_value = SimpleNamespace(trade_mode=2)
    with pytest.raises(ValueError, match="Demo"):
        team.run_team(mt5, terminal, "XAUUSD", 2, tmp_path / "blocked")
    mt5.copy_rates_range.assert_not_called()
    mt5.order_send.assert_not_called()
    mt5.shutdown.assert_called_once()


def test_fred_archive(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("daily.csv", "observation_date,DGS10,DTWEXBGS\n2026-12-21,5.02,.\n")
        archive.writestr("other.csv", "observation_date,DFF\n2026-12-21,4.14\n")
    monkeypatch.setattr(feeds.requests, "get", Mock(return_value=Mock(content=buf.getvalue())))
    result = feeds.read_fred()
    assert result["DFF"] == {date(2026, 12, 21): 4.14}
    assert result["DTWEXBGS"] == {}
