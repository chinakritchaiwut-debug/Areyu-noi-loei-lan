"""Only public XAUUSD daily minute files. Run explicitly, never during backtests."""
import time
from datetime import date,timedelta
from pathlib import Path
import subprocess,lzma
ROOT=Path(__file__).resolve().parents[2]/"gold-data"/"duka"

def fetch(item):
    d,side=item
    dest=ROOT/f"{d}_{side}.bi5"
    if dest.exists():
        return "cached"
    url=f"https://datafeed.dukascopy.com/datafeed/XAUUSD/{d.year}/{d.month-1:02}/{d.day:02}/{side}_candles_min_1.bi5"
    time.sleep(3)
    r=subprocess.run(["curl.exe","-fsS","--max-time","45",url],capture_output=True)
    if b"429" in r.stderr:
        raise SystemExit("HTTP 429, stopped. Respect provider cooldown.")
    if r.returncode:
        return "unavailable "+r.stderr.decode(errors="replace")[:100]
    if not r.returncode and r.stdout:
        try:
            decoded=lzma.decompress(r.stdout)
            if decoded and len(decoded)%24==0:
                dest.write_bytes(r.stdout)
                return "saved"
        except lzma.LZMAError:
            pass
    return "missing"

if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    dates=[date(2019,4,7),date(2019,4,8),date(2019,10,20),date(2019,10,21)]
    dates += [date(2025,4,1)+timedelta(days=i) for i in range(121)]
    items=[(d,s) for d in dates if d.weekday()!=5 for s in ("BID","ASK")]
    failures=0
    for item in items:
        status=fetch(item)
        print(*item,status,flush=True)
        failures=0 if status in ("saved","cached") else failures+1
        if failures>=3:
            break
