"""
FRED data fetcher for the AI-Jobs-Apocalypse Phase 1 analysis.

No API key needed — uses the public fredgraph CSV endpoint.
Caches raw CSVs to data/raw/ so reruns are offline and fast.

Usage:
    from src.fetch import fetch_series, fetch_panel
    df = fetch_panel(["GDPC1", "OPHNFB", "COMPRNFB"])
"""
from __future__ import annotations
import io
import os
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
# Identify the client to FRED without exposing a personal email.
# Override via the FRED_CONTACT env var if you want to supply your own contact.
_CONTACT = os.environ.get("FRED_CONTACT", "")
UA = {
    "User-Agent": (
        f"ai-jobs-apocalypse-research/1.0 ({_CONTACT})"
        if _CONTACT
        else "ai-jobs-apocalypse-research/1.0"
    )
}


def fetch_series(sid: str, force: bool = False) -> pd.Series:
    """Fetch one FRED series as a pandas Series indexed by date.

    Caches the raw CSV to data/raw/{sid}.csv. Pass force=True to re-download.
    """
    path = RAW / f"{sid}.csv"
    if force or not path.exists():
        url = FRED_CSV.format(sid=sid)
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
        time.sleep(0.3)  # be polite

    df = pd.read_csv(path)
    date_col = df.columns[0]
    val_col = df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    # FRED uses "." for missing values
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    return df.set_index(date_col)[val_col].rename(sid)


def fetch_panel(sids: Iterable[str], force: bool = False) -> pd.DataFrame:
    """Fetch many FRED series and align them into a single DataFrame."""
    series = [fetch_series(s, force=force) for s in sids]
    return pd.concat(series, axis=1)


# Series catalog used in Phase 1.
SERIES = {
    # Productivity
    "OPHNFB":   "Nonfarm business output per hour (index, 2017=100)",
    "OUTNFB":   "Nonfarm business real output (index, 2017=100)",
    "HOANBS":   "Nonfarm business hours worked (index, 2017=100)",
    "OPHMFG":   "Manufacturing output per hour (index, 2017=100)",
    # GDP per capita decomposition
    "GDPC1":            "Real GDP, chained 2017 dollars (quarterly)",
    "A939RX0Q048SBEA":  "Real GDP per capita (quarterly)",
    "CNP16OV":          "Civilian noninstitutional population, 16+ (thousands)",
    "PAYEMS":           "Total nonfarm payrolls (establishment, thousands)",
    "CE16OV":           "Civilian employment level (household, thousands)",
    "CIVPART":          "Civilian labor force participation rate (%)",
    "AWHAETP":          "Avg weekly hours, all employees, private (hours)",
    # Wages and compensation
    "COMPRNFB":         "Real hourly compensation, nonfarm business (output-deflated, index)",
    "CES0500000003":    "Avg hourly earnings, all employees, total private (nominal $/hr)",
    "AHETPI":           "Avg hourly earnings, production & nonsupervisory, total private (nominal $/hr, since 1964)",  # Phase 2
    "LES1252881600Q":   "Median usual weekly real earnings, full-time (CPI-deflated $)",
    "ECIWAG":           "Employment Cost Index, wages & salaries, private",
    "COMPNFB":           "Nominal hourly compensation, nonfarm business (index, 2017=100)",  # Phase 2
    # Deflators
    "CPIAUCSL":  "CPI-U, all items (index, 1982-84=100)",
    "PCEPI":     "PCE price index (index, 2017=100)",
    "GDPDEF":    "GDP implicit price deflator (index, 2017=100)",
    "IPDNBS":    "Nonfarm business implicit price deflator (output deflator, index, 2017=100)",  # Phase 2
    # Depreciation (for net-vs-gross productivity wedge)
    "A024RC1Q027SBEA":  "Consumption of fixed capital ($ bn, SAAR)",  # Phase 2
    # Factor shares / profits
    "PRS85006173":      "Labor share, nonfarm business (index, 2017=100)",
    "COE":              "Compensation of employees, NIPA ($ bn, SAAR)",
    "CP":               "Corporate profits with IVA & CCAdj ($ bn, SAAR)",
    "GDP":              "Nominal GDP ($ bn, SAAR)",
    "A455RC1Q027SBEA":  "Gross value added, nonfinancial corp business ($ bn, SAAR)",
    "A466RD3Q052SBEA":  "Nonfin corp profits per unit of real GVA",
    "W328RC1Q027SBEA":  "Net operating surplus, nonfinancial corporate ($ bn, SAAR)",
}


if __name__ == "__main__":
    # quick smoke test
    df = fetch_panel(["GDPC1", "OPHNFB", "COMPRNFB"])
    print(df.tail())
