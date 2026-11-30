"""
Download daily prices for tickers whose FNSPID price file is missing or ends
early, from Yahoo Finance's public chart endpoint.

    CSCO  FNSPID file ends 2020-04-01
    BAC   FNSPID file ends 2020-07-02
    META  no FNSPID file (FB.csv ends 2020-07-02)

Output: data/raw/supplementary_prices/<TICKER>.csv
    columns: date, open, high, low, close, adj close, volume
    (adj close is split- and dividend-adjusted)

Each series is checked against FNSPID over the dates both cover: daily
returns must agree closely before the file is written.

Usage:
    python scripts/fetch_supplementary_prices.py
"""

import json
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = RAW_DIR / "supplementary_prices"
PRICE_ZIP = RAW_DIR / "Stock_price" / "full_history.zip"

# ticker -> FNSPID file used for the overlap check
TICKERS = {"CSCO": "CSCO", "BAC": "BAC", "META": "FB"}

START = pd.Timestamp("2015-01-01", tz="UTC")
END = pd.Timestamp("2024-01-31", tz="UTC")
URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{t}"
    "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"
)


def fetch(ticker):
    url = URL.format(t=ticker, p1=int(START.timestamp()), p2=int(END.timestamp()))
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    res = json.load(urlopen(req, timeout=60))["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": pd.to_datetime(res["timestamp"], unit="s", utc=True)
                  .tz_convert(res["meta"]["exchangeTimezoneName"])
                  .tz_localize(None).normalize(),
        "open": q["open"], "high": q["high"], "low": q["low"],
        "close": q["close"],
        "adj close": res["indicators"]["adjclose"][0]["adjclose"],
        "volume": q["volume"],
    })
    return df.dropna(subset=["adj close"]).drop_duplicates("date").sort_values("date")


def overlap_check(ticker, yahoo, fnspid_file, zf):
    f = pd.read_csv(zf.open(f"full_history/{fnspid_file}.csv"))
    f["date"] = pd.to_datetime(f["date"])
    # compare only before the FNSPID join (2020-07-02), which is one basis
    f = f[f["date"] <= "2020-07-02"]
    a = f.set_index("date")["adj close"].sort_index().pct_change()
    b = yahoo.set_index("date")["adj close"].pct_change()
    both = pd.concat([a, b], axis=1, keys=["fnspid", "yahoo"]).dropna()
    diff = (both["fnspid"] - both["yahoo"]).abs()
    return {
        "ticker": ticker,
        "overlap_days": len(both),
        "corr": round(both.corr().iloc[0, 1], 5),
        "median_abs_diff_bp": round(diff.median() * 1e4, 2),
        "days_diff_gt_50bp": int((diff > 0.005).sum()),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks = []
    with zipfile.ZipFile(PRICE_ZIP) as zf:
        for ticker, fnspid_file in TICKERS.items():
            df = fetch(ticker)
            chk = overlap_check(ticker, df, fnspid_file, zf)
            chk.update(first=df["date"].min().date(), last=df["date"].max().date(),
                       rows=len(df))
            checks.append(chk)
            if chk["corr"] < 0.99:
                print(f"{ticker}: overlap correlation {chk['corr']} too low; not saved")
                continue
            df.to_csv(OUT_DIR / f"{ticker}.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
