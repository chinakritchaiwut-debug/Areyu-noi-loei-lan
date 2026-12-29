"""Public feeds used by the gold analysts."""

import csv
import io
import math
import zipfile
from datetime import date

import requests
import yfinance as yf

from tradingagents.dataflows.vendors.yahoo.news import _extract_article_data

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10,DTWEXBGS,DFF"
SERIES = {"DGS10": "US 10Y (%)", "DTWEXBGS": "Broad USD index", "DFF": "Fed funds (%)"}


def headlines():
    items = []
    failed = []
    for query in ("gold price", "gold futures", "bullion"):
        try:
            items.extend(yf.Search(query, news_count=40, timeout=10).news)
        except Exception:
            failed.append(query)
    return [_extract_article_data(raw) for raw in items], failed


def read_fred():
    response = requests.get(FRED, timeout=12)
    response.raise_for_status()
    series = {code: {} for code in SERIES}
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for entry in archive.infolist():
            if not entry.filename.endswith(".csv") or entry.file_size > 5_000_000:
                continue
            with archive.open(entry) as stream:
                for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                    for code in SERIES:
                        if row.get(code) not in (None, "", "."):
                            value = float(row[code])
                            if math.isfinite(value):
                                series[code][date.fromisoformat(row["observation_date"])] = value
    return series
