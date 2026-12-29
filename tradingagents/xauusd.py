"""XAUUSD analysis from an MT5 Demo feed and local paper replay."""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

HOUR = 3600
MIN_BARS = 201
INDICATORS = ("close_50_sma", "close_200_sma", "rsi", "macd", "atr")


def _demo_identity(mt5):
    account = mt5.account_info()
    demo_mode = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", None)
    if demo_mode is None or account is None or account.trade_mode != demo_mode:
        raise ValueError("MT5 must be connected to a Demo account.")
    return account.login, account.server


def read_demo_bars(mt5, terminal: Path, symbol: str, count: int, server_offset_hours=0):
    """Return a validated, chronological snapshot of completed H1 bars."""
    if not terminal.is_file() or terminal.name.lower() != "terminal64.exe":
        raise ValueError("Specify the path to the Demo terminal's terminal64.exe.")
    if not mt5.initialize(str(terminal)):
        raise ValueError(f"MT5 initialization failed (code {mt5.last_error()[0]}).")
    try:
        account = _demo_identity(mt5)
        if not mt5.symbol_select(symbol, True):
            raise ValueError(f"Symbol {symbol!r} is unavailable on this Demo server.")
        info = mt5.symbol_info(symbol)
        if info is None or (info.currency_base, info.currency_profit) != ("XAU", "USD"):
            raise ValueError("Select the exact broker symbol with base XAU and quote USD.")
        if info.chart_mode != 0:  # SYMBOL_CHART_MODE_BID
            raise ValueError("This workflow requires a Bid-price chart.")
        offset = server_offset_hours * HOUR
        if offset:
            tick = mt5.symbol_info_tick(symbol)
            now = int(datetime.now(UTC).timestamp())
            if tick is None or not -5 <= now - (tick.time - offset) <= 120:
                raise ValueError("Cannot verify server offset against a recent Demo tick.")
        read_at = int(datetime.now(UTC).timestamp())
        rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1, 1, count)
        if _demo_identity(mt5) != account:
            raise ValueError("The MT5 account changed during the data read.")
    finally:
        mt5.shutdown()

    if rates is None or len(rates) < count:
        raise ValueError(f"MT5 returned fewer than {count} completed H1 bars.")
    bars = []
    for row in sorted(rates, key=lambda row: row["time"]):
        opened = int(row["time"]) - offset
        prices = {field: float(row[field]) for field in ("open", "high", "low", "close")}
        if opened + HOUR > read_at or (
            bars and opened < bars[-1]["time"] + HOUR
        ):
            raise ValueError("MT5 returned an open, duplicate or overlapping bar.")
        if (
            any(not math.isfinite(price) or price <= 0 for price in prices.values())
            or prices["low"] > min(prices["open"], prices["close"])
            or prices["high"] < max(prices["open"], prices["close"])
        ):
            raise ValueError("MT5 returned invalid OHLC data.")
        bars.append({"time": opened, **prices, "tick_volume": int(row["tick_volume"])})
    return bars, read_at


def utc_text(timestamp):
    return datetime.fromtimestamp(timestamp, UTC).isoformat()


def paper_replay(bar, side, ounces, spread):
    """Simulate a user-selected side over one historical bar."""
    if side not in ("long", "short") or not math.isfinite(ounces) or ounces <= 0:
        raise ValueError("Choose a side and a positive finite number of ounces.")
    if not math.isfinite(spread) or spread < 0:
        raise ValueError("Provide a finite nonnegative spread in USD per ounce.")
    if side == "long":
        entry, exit_price = bar["open"] + spread, bar["close"]
        pnl = (exit_price - entry) * ounces
    else:
        entry, exit_price = bar["open"], bar["close"] + spread
        pnl = (entry - exit_price) * ounces
    if not all(map(math.isfinite, (entry, exit_price, pnl))):
        raise ValueError("Paper calculation exceeds the supported numeric range.")
    return {
        "side": side,
        "quantity_oz": ounces,
        "assumed_spread_usd_per_oz": spread,
        "entry_time_utc": utc_text(bar["time"]),
        "exit_time_utc": utc_text(bar["time"] + HOUR),
        "entry_usd_per_oz": entry,
        "exit_usd_per_oz": exit_price,
        "pnl_usd": round(pnl, 2),
        "assumptions": "Historical bar open/close fills with fixed spread. "
        "Commission, slippage, swap and margin are excluded.",
    }


def snapshot(symbol, bars, read_at):
    from pandas import DataFrame
    from stockstats import wrap

    frame = wrap(DataFrame(bars).rename(columns={"tick_volume": "volume"}))
    latest = bars[-1]
    return {
        "source": "MetaTrader 5 Demo Bid chart",
        "symbol": symbol,
        "timeframe": "H1",
        "bars": len(bars),
        "read_at_utc": utc_text(read_at),
        "latest_completed_bar_end_utc": utc_text(latest["time"] + HOUR),
        "data_age_seconds": read_at - latest["time"] - HOUR,
        "indicators": {name: float(frame[name].iloc[-1]) for name in INDICATORS},
        "recent_bars": [
            {**bar, "open_time_utc": utc_text(bar["time"])} for bar in bars[-24:]
        ],
    }


def run_agents(evidence, output):
    from tradingagents import __version__
    from tradingagents.dataflows.config import run_config
    from tradingagents.default_config import build_default_config
    from tradingagents.graph.conditional_logic import ConditionalLogic
    from tradingagents.graph.propagation import Propagator
    from tradingagents.graph.setup import GraphSetup
    from tradingagents.llm_clients.factory import create_tier_client
    from tradingagents.reporting import write_report_tree

    config = build_default_config()
    config["output_language"] = "Thai"
    propagator = Propagator(config["max_recur_limit"])
    context = (
        f"{evidence['symbol']} is the broker's XAU/USD instrument on an MT5 Demo account. "
        "Prices are USD per troy ounce from completed H1 bid bars. "
        f"Data ends at {evidence['latest_completed_bar_end_utc']}; "
        f"the snapshot was {evidence['data_age_seconds']} seconds old when collected. "
        "Tick volume counts quote updates. Use this instrument and its supplied bars only. "
        "Treat output as analysis for a simulation. Do not assume a position, account size, "
        "fresh prices, news or execution terms. Highlight stale data and missing inputs."
    )
    state = propagator.create_initial_state(
        evidence["symbol"],
        evidence["latest_completed_bar_end_utc"][:10],
        asset_type="commodity",
        instrument_context=context,
    )
    state["market_evidence"] = json.dumps(evidence, allow_nan=False)
    with run_config(config):
        setup = GraphSetup(
            create_tier_client(config, "quick").get_llm(),
            create_tier_client(config, "deep").get_llm(),
            ConditionalLogic(config["max_debate_rounds"], config["max_risk_discuss_rounds"]),
            config["max_tool_rounds"],
        )
        graph = setup.setup_graph(("market",)).compile()
        final = graph.invoke(state, **propagator.get_graph_args())
    settings = {
        **config,
        "analysts": ("market",),
        "version": __version__,
        "data_vendors": {"prices": evidence["source"]},
        "tool_vendors": {},
    }
    return write_report_tree(final, evidence["symbol"], output, settings=settings, html=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal", type=Path, required=True)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--bars", type=int, default=250)
    parser.add_argument("--server-offset-hours", type=int, choices=(0, 2, 3), default=0,
                        help="Broker clock offset for a window entirely within one UTC offset.")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("snapshot", help="Read Demo bars and calculate indicators.")
    modes.add_parser("verify", help="Audit 14 days of Tickmill Demo M15, H1 and H4 bars.")
    strategy = modes.add_parser("strategy", help="Inspect one simulated $500 portfolio decision.")
    strategy.add_argument("--calendar", type=Path, help="JSON events or Thai dates mapped to HIGH/CLEAR")
    strategy.add_argument("--window", type=int, choices=(1, 2, 3), default=1,
                          help="Confirmation window in M15 bars. 1 uses V1, 2 or 3 uses V2.")
    strategy.add_argument("--risk-pct", type=float, choices=(0.75, 1, 2))
    team = modes.add_parser("team", help="Run the seven analysis agents, with public news and FRED.")
    team.add_argument("--output", type=Path, required=True, help="New directory for this run")
    agents = modes.add_parser("agents", help="Run TradingAgents on the Demo snapshot.")
    agents.add_argument("--output", type=Path, required=True)
    replay = modes.add_parser("paper", help="Replay one historical bar locally.")
    replay.add_argument("--side", choices=("long", "short"), required=True)
    replay.add_argument("--ounces", type=float, required=True)
    replay.add_argument("--spread", type=float, required=True, help="USD per ounce")
    args = parser.parse_args()
    if not MIN_BARS <= args.bars <= 5000:
        parser.error(f"--bars must be between {MIN_BARS} and 5000.")
    try:
        import MetaTrader5 as mt5
    except ImportError:
        parser.exit(1, "Install TradingAgents with the mt5 extra in the Windows x64 venv.\n")
    try:
        if args.mode == "strategy":
            from tradingagents.gold_strategy import preview

            result = preview(mt5, args.terminal, args.symbol, args.server_offset_hours, args.calendar,
                             window=args.window, risk=args.risk_pct / 100 if args.risk_pct else None)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0
        if args.mode == "team":
            from tradingagents.graph.gold_team import run_team

            result = run_team(mt5, args.terminal, args.symbol, args.server_offset_hours, args.output)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["status"] == "COMPLETE" else 2
        if args.mode == "verify":
            from tradingagents.gold_verify import verify

            report = verify(mt5, args.terminal, args.symbol, args.server_offset_hours)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if report["status"] == "PASS" else 2
        bars, read_at = read_demo_bars(
            mt5, args.terminal, args.symbol, args.bars, args.server_offset_hours
        )
        if args.mode == "paper":
            result = {
                "mode": "local historical paper replay",
                "source": "MetaTrader 5 Demo Bid chart",
                "symbol": args.symbol,
                **paper_replay(bars[-1], args.side, args.ounces, args.spread),
            }
        else:
            result = snapshot(args.symbol, bars, read_at)
            if args.mode == "agents":
                report = run_agents(result, args.output)
                result["report"] = str(report)
        print(json.dumps(result, indent=2, allow_nan=False))
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
