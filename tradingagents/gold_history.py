"""Collect public instrument data only, from an already connected Tickmill Demo."""
import json
from datetime import UTC, datetime
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np

from tradingagents.xauusd import _demo_identity


def capture(directory):
    if not mt5.initialize(r"C:\Program Files\Tickmill MT5 Terminal\terminal64.exe", timeout=15000):
        raise ValueError("MT5 unavailable")
    try:
        account = _demo_identity(mt5)

        def guard():
            if not mt5.terminal_info().connected or _demo_identity(mt5) != account:
                raise ValueError("Demo session changed")

        guard()
        info = mt5.symbol_info("XAUUSD")
        if (info.currency_base, info.currency_profit, info.chart_mode, info.swap_mode) != ("XAU", "USD", 0, 1):
            raise ValueError("Expected gold bid chart and swap in points")
        contract = dict(ounces=info.trade_contract_size, tick=info.trade_tick_size,
                        min_lot=info.volume_min, step=info.volume_step, max_lot=info.volume_max,
                        min_stop=info.trade_stops_level * info.point, point=info.point,
                        long=info.swap_long, short=info.swap_short, triple=info.swap_rollover3days)
        if mt5.account_info().currency != "USD":
            raise ValueError("Check currency of simulated margin calculation")
        margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, "XAUUSD", 0.01, 2500.)
        if not margin:
            raise ValueError("Margin unavailable")
        contract["margin_rate"] = margin / (0.01 * info.trade_contract_size * 2500)
        history = {}
        for name in ("M15", "H1", "H4"):
            guard()
            rows = mt5.copy_rates_range("XAUUSD", getattr(mt5, "TIMEFRAME_" + name),
                                        datetime(2022, 11, 1, tzinfo=UTC),
                                        datetime(2025, 4, 2, tzinfo=UTC))
            guard()
            if rows is None or not len(rows):
                raise ValueError("Missing " + name)
            history[name] = rows
            print(name, len(rows))
    finally:
        mt5.shutdown()
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory / "bars.npz", **history)
    (directory / "spec.json").write_text(json.dumps(contract), encoding="utf8")


if __name__ == "__main__":
    capture(Path("../gold-data"))
