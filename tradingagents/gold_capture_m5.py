from datetime import datetime, UTC
from pathlib import Path
import numpy as np
import MetaTrader5 as mt
from tradingagents.xauusd import _demo_identity

if not mt.initialize(r"C:\Program Files\Tickmill MT5 Terminal\terminal64.exe",timeout=20000):
    raise SystemExit("MT5 unavailable: "+str(mt.last_error()[0]))
try:
    identity=_demo_identity(mt)
    print("demo verified, max bars",mt.terminal_info().maxbars)
    data=mt.copy_rates_range("XAUUSD",mt.TIMEFRAME_M5,datetime(2022,11,1,tzinfo=UTC),
                             datetime(2025,4,2,tzinfo=UTC))
    if data is None or not len(data):
        data=mt.copy_rates_from_pos("XAUUSD",mt.TIMEFRAME_M5,0,99999)
        if data is None or not len(data):
            raise SystemExit("Missing M5 "+str(mt.last_error()[0]))
    if identity!=_demo_identity(mt):
        raise SystemExit("session changed")
    print(len(data),datetime.fromtimestamp(int(data[0]["time"]),UTC),datetime.fromtimestamp(int(data[-1]["time"]),UTC))
    np.save(Path("../gold-data/m5.npy"),data)
finally:
    mt.shutdown()


