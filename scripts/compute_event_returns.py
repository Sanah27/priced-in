"""
Map news headlines to trading days and compute Fama-French 3-factor
abnormal returns for every (ticker, event day).

Inputs
    data/raw/Stock_price/full_history.zip        FNSPID prices
    data/processed/news_2017_2023.parquet        from build_news_dataset.py
    data/raw/ff3_daily.csv                       downloaded + cached on first run

Outputs (data/processed/)
    event_returns.parquet      one row per (ticker, event day): AR[-1..+4],
                               CARs, factor loadings, headline count, flags
    headline_returns.parquet   one row per headline, with its event's returns
    daily_abnormal_returns.parquet
                               every trading day per ticker with its AR and
                               a has_news flag (baseline for "quiet" days)

Method
    Event day 0: FNSPID timestamps are date-only (99.7% are 00:00 UTC), so a
    headline's calendar date is day 0, rolled forward to the next trading day
    for weekends / holidays. The few headlines with a real time are converted
    to New York time; those at or after the 16:00 close move to the next day.

    Model: FF3 fitted by OLS on 252 trading days ending at day -11
    (estimation window [-262, -11]), so the gap keeps pre-event drift and the
    event window [-1, +4] out of the estimate.

    AR_t = R_t - [rf_t + alpha + b_m*MKT_t + b_s*SMB_t + b_h*HML_t]

Usage
    python scripts/compute_event_returns.py
"""

import zipfile
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PRICE_ZIP = RAW_DIR / "Stock_price" / "full_history.zip"
NEWS_PATH = PROCESSED_DIR / "news_2017_2023.parquet"
FF3_CACHE = RAW_DIR / "ff3_daily.csv"
FF3_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/F-F_Research_Data_Factors_daily_CSV.zip"
)

TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "TSLA", "AMD", "INTC", "CSCO",
    "JPM", "BAC", "GS",
    "XOM", "CVX",
    "JNJ", "PFE",
    "WMT", "COST",
    "BA",
]
# Price file to use when it differs from the ticker:
#   nvda.csv is lower-case in the zip; GOOGL.csv stops in 2020-04 so the
#   near-identical GOOG class is used.
PRICE_FILE = {"NVDA": "nvda", "GOOGL": "GOOG"}

# Tickers whose FNSPID file is missing or ends early (CSCO 2020-04,
# BAC 2020-07, META none) use Yahoo prices from
# scripts/fetch_supplementary_prices.py for the whole period.
SUPPLEMENTARY_DIR = RAW_DIR / "supplementary_prices"

ANALYSIS_START = pd.Timestamp("2018-01-01")
ANALYSIS_END = pd.Timestamp("2023-12-31")

EST_WINDOW = 252
EST_END = -11                       # estimation window ends at day -11
EVENT_OFFSETS = range(-1, 5)        # AR for days -1 .. +4
QUIET_LOOKBACK = 5                  # trading days checked for prior news

# FNSPID's price files are two downloads joined between these dates: before
# the join, prices are not adjusted for later splits/dividends.
STITCH_LAST_OLD = pd.Timestamp("2020-07-02")
STITCH_FIRST_NEW = pd.Timestamp("2020-07-06")
SPLIT_FACTORS = [1, 2, 3, 4, 5, 10, 15, 20]

# Daily returns known to be wrong in the FNSPID price files; set to NaN
# (rows are kept so the trading calendar is unchanged).
#   PFE 2019-11-18: single row on a different adjustment basis (-17% / +22%).
#   PFE 2020-07-06: join date; the post-join basis also adjusts for the
#                   Nov-2020 Upjohn/Viatris spin-off, so the split/dividend
#                   repair leaves a ~5% residual.
BAD_RETURN_DATES = {
    "PFE": ["2019-11-18", "2019-11-19", "2020-07-06"],
}


def off(h):
    return f"m{-h}" if h < 0 else f"p{h}" if h > 0 else "0"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_ff3():
    if not FF3_CACHE.exists():
        raw = urlopen(FF3_URL).read()
        with zipfile.ZipFile(BytesIO(raw)) as z:
            text = z.read(z.namelist()[0]).decode("latin1")
        lines = text.splitlines()
        header_idx = next(
            i for i, line in enumerate(lines)
            if "Mkt-RF" in line and "SMB" in line and "HML" in line
        )
        rows = [
            line for line in lines[header_idx + 1:]
            if len(line.split(",")[0].strip()) == 8
            and line.split(",")[0].strip().isdigit()
        ]
        ff3 = pd.read_csv(StringIO("\n".join([lines[header_idx]] + rows)))
        ff3 = ff3.rename(columns={
            ff3.columns[0]: "date", "Mkt-RF": "mkt_rf",
            "SMB": "smb", "HML": "hml", "RF": "rf",
        })
        ff3["date"] = pd.to_datetime(ff3["date"].astype(str), format="%Y%m%d")
        for c in ["mkt_rf", "smb", "hml", "rf"]:
            ff3[c] = ff3[c] / 100          # percent -> decimal
        FF3_CACHE.parent.mkdir(parents=True, exist_ok=True)
        ff3.to_csv(FF3_CACHE, index=False)
    return pd.read_csv(FF3_CACHE, parse_dates=["date"])


def repair_stitch(prices):
    """Put pre-join prices on the post-join adjustment basis.

    Post-join adj close = close x (dividend factor as of 2023), with close
    already split-adjusted. Pre-join prices are on the 2020 basis. Scale them
    by  dividend factor at the join / split factor  so returns are continuous.
    """
    p = prices.set_index("date")
    if STITCH_LAST_OLD not in p.index or STITCH_FIRST_NEW not in p.index:
        return prices, 1, 1.0       # file ends before the join: one basis

    close_ratio = p.at[STITCH_LAST_OLD, "close"] / p.at[STITCH_FIRST_NEW, "close"]
    split = min(SPLIT_FACTORS, key=lambda k: abs(np.log(close_ratio / k)))
    div_factor = p.at[STITCH_FIRST_NEW, "adj close"] / p.at[STITCH_FIRST_NEW, "close"]
    scale = div_factor / split

    prices = prices.copy()
    pre = prices["date"] <= STITCH_LAST_OLD
    prices.loc[pre, "adj close"] = prices.loc[pre, "adj close"] * scale
    return prices, split, div_factor


def price_source(ticker):
    supp = SUPPLEMENTARY_DIR / f"{ticker}.csv"
    return ("yahoo", supp) if supp.exists() else ("fnspid", PRICE_FILE.get(ticker, ticker))


def load_prices(ticker, zf):
    kind, where = price_source(ticker)
    if kind == "yahoo":
        prices = pd.read_csv(where)
    else:
        prices = pd.read_csv(zf.open(f"full_history/{where}.csv"))
    prices["date"] = pd.to_datetime(prices["date"])
    prices = (
        prices.sort_values("date")
              .drop_duplicates(subset="date")
              .reset_index(drop=True)
    )
    if kind == "yahoo":
        split, div = 1, 1.0             # single adjustment basis, no join
    else:
        prices, split, div = repair_stitch(prices)
    prices["ret"] = prices["adj close"].pct_change(fill_method=None)
    bad = pd.to_datetime(BAD_RETURN_DATES.get(ticker, []))
    prices.loc[prices["date"].isin(bad), "ret"] = np.nan
    return prices[["date", "adj close", "ret"]], split, div


# ---------------------------------------------------------------------------
# Event-day mapping
# ---------------------------------------------------------------------------

def headline_calendar_date(ts_utc):
    """Calendar date a headline belongs to (naive date, NY trading sense)."""
    midnight = ts_utc == ts_utc.dt.floor("D")
    date_only = ts_utc.dt.tz_localize(None).dt.normalize()

    ny = ts_utc.dt.tz_convert("America/New_York")
    after_close = ny.dt.hour >= 16
    timed = ny.dt.tz_localize(None).dt.normalize() + pd.to_timedelta(
        after_close.astype(int), unit="D"
    )
    return date_only.where(midnight, timed)


# ---------------------------------------------------------------------------
# Per-ticker computation
# ---------------------------------------------------------------------------

def ticker_frame(prices, ff3):
    d = prices.merge(ff3, on="date", how="inner")
    # drop only the leading NaN return; interior NaNs (bad data) stay as rows
    d = d[d["ret"].notna().cummax()].reset_index(drop=True)
    d["excess"] = d["ret"] - d["rf"]

    X = sm.add_constant(d[["mkt_rf", "smb", "hml"]])
    fit = RollingOLS(
        d["excess"], X, window=EST_WINDOW,
        min_nobs=EST_WINDOW - 5, missing="drop",
    ).fit()
    params = fit.params.rename(columns={
        "const": "alpha", "mkt_rf": "b_mkt", "smb": "b_smb", "hml": "b_hml",
    })
    d = pd.concat([d, params], axis=1)
    d["sigma"] = np.sqrt(fit.mse_resid)
    return d


def predicted_excess(d, coef_rows, day_rows):
    c = d.loc[coef_rows, ["alpha", "b_mkt", "b_smb", "b_hml"]].to_numpy()
    f = d.loc[day_rows, ["mkt_rf", "smb", "hml"]].to_numpy()
    return c[:, 0] + (c[:, 1:] * f).sum(axis=1)


def event_returns_for_ticker(ticker, d, ticker_news):
    n = len(d)
    dates = d["date"].to_numpy()

    # map each headline to the first trading day on/after its calendar date
    idx = np.searchsorted(dates, ticker_news["cal_date"].to_numpy(), side="left")
    ticker_news = ticker_news.assign(event_idx=idx)
    ticker_news = ticker_news[ticker_news["event_idx"] < n]

    events = (
        ticker_news.groupby("event_idx")
                   .agg(n_headlines=("Article_title", "size"),
                        first_headline=("Date", "min"))
                   .reset_index()
    )
    e = events["event_idx"].to_numpy()
    events["event_date"] = dates[e]

    # prior news in the QUIET_LOOKBACK trading days before day 0
    has_news = np.zeros(n, dtype=bool)
    has_news[e] = True
    cum = np.concatenate([[0], np.cumsum(has_news)])
    lo = np.maximum(e - QUIET_LOOKBACK, 0)
    events[f"news_prev_{QUIET_LOOKBACK}d"] = (cum[e] - cum[lo]) > 0

    # coefficients estimated through day EST_END
    coef = e + EST_END
    ok = (coef >= 0)
    ok[ok] = d.loc[coef[ok], "b_mkt"].notna().to_numpy()
    events, e, coef = events[ok].reset_index(drop=True), e[ok], coef[ok]

    for name in ["alpha", "b_mkt", "b_smb", "b_hml", "sigma"]:
        events[name] = d.loc[coef, name].to_numpy()
    events["est_end"] = dates[coef]

    for h in EVENT_OFFSETS:
        rows = e + h
        valid = (rows >= 0) & (rows < n)
        ar = np.full(len(e), np.nan)
        ar[valid] = (
            d.loc[rows[valid], "excess"].to_numpy()
            - predicted_excess(d, coef[valid], rows[valid])
        )
        events[f"ar_{off(h)}"] = ar

    events["car_0_1"] = events[["ar_0", "ar_p1"]].sum(axis=1, min_count=2)
    events["car_m1_1"] = events[["ar_m1", "ar_0", "ar_p1"]].sum(axis=1, min_count=3)
    p04 = [f"ar_{off(h)}" for h in range(0, 5)]
    events["car_0_4"] = events[p04].sum(axis=1, min_count=5)
    events["sar_0"] = events["ar_0"] / events["sigma"]

    events.insert(0, "ticker", ticker)
    return events.drop(columns="event_idx"), ticker_news, has_news


def daily_ar_for_ticker(ticker, d, has_news):
    """AR for every trading day, coefficients through t + EST_END.

    in_coverage: the ticker has at least one headline in that calendar
    month. FNSPID's collection has holes (per-ticker caps, a batch that
    stops in mid-2020), so a day outside coverage is unobserved, not quiet.
    """
    n = len(d)
    t = np.arange(n)
    coef = t + EST_END
    ok = coef >= 0
    ok[ok] = d.loc[coef[ok], "b_mkt"].notna().to_numpy()
    out = pd.DataFrame({
        "ticker": ticker,
        "date": d["date"].to_numpy()[ok],
        "ret": d["ret"].to_numpy()[ok],
        "has_news": has_news[ok],
    })
    out["ar"] = d.loc[t[ok], "excess"].to_numpy() - predicted_excess(d, coef[ok], t[ok])
    out["sigma"] = d.loc[coef[ok], "sigma"].to_numpy()

    month = out["date"].dt.to_period("M")
    news_months = set(month[out["has_news"]])
    out["in_coverage"] = month.isin(news_months)
    return out


# ---------------------------------------------------------------------------

def main():
    ff3 = load_ff3()
    news = pd.read_parquet(NEWS_PATH)
    news["Date"] = pd.to_datetime(news["Date"], utc=True)
    news["cal_date"] = headline_calendar_date(news["Date"])

    all_events, all_daily, mapped_news, log = [], [], [], []
    with zipfile.ZipFile(PRICE_ZIP) as zf:
        for ticker in TICKERS:
            prices, split, div = load_prices(ticker, zf)
            d = ticker_frame(prices, ff3)
            tn = news[news["Stock_symbol"] == ticker]
            events, tn, has_news = event_returns_for_ticker(ticker, d, tn)

            tn = tn.assign(event_date=d["date"].to_numpy()[tn["event_idx"]])
            mapped_news.append(tn.drop(columns="event_idx"))
            all_events.append(events)
            all_daily.append(daily_ar_for_ticker(ticker, d, has_news))
            log.append({
                "ticker": ticker,
                "price_source": "{}:{}".format(*price_source(ticker)).replace(
                    str(SUPPLEMENTARY_DIR), "supp"),
                "prices_to": d["date"].max().date(),
                "stitch_split": split,
                "stitch_div": round(div, 3),
                "headlines": len(news[news["Stock_symbol"] == ticker]),
                "headlines_mapped": len(tn),
                "events": len(events),
            })

    events = pd.concat(all_events, ignore_index=True)
    events["in_sample"] = events["event_date"].between(ANALYSIS_START, ANALYSIS_END)
    daily = pd.concat(all_daily, ignore_index=True)
    daily["in_sample"] = daily["date"].between(ANALYSIS_START, ANALYSIS_END)

    headlines = pd.concat(mapped_news, ignore_index=True).merge(
        events[["ticker", "event_date", "n_headlines", "ar_m1", "ar_0",
                "ar_p1", "car_0_1", "car_m1_1", "car_0_4", "sar_0", "in_sample"]],
        left_on=["Stock_symbol", "event_date"],
        right_on=["ticker", "event_date"],
        how="left",
    ).drop(columns=["ticker", "cal_date", "Text_snippet"])

    events.to_parquet(PROCESSED_DIR / "event_returns.parquet", index=False)
    headlines.to_parquet(PROCESSED_DIR / "headline_returns.parquet", index=False)
    daily.to_parquet(PROCESSED_DIR / "daily_abnormal_returns.parquet", index=False)

    pd.set_option("display.width", 200)
    print(pd.DataFrame(log).to_string(index=False))
    print(f"\nevents: {len(events):,} ({events['in_sample'].sum():,} in 2018-2023) | "
          f"headlines with returns: {headlines['ar_0'].notna().sum():,} / {len(headlines):,}")


if __name__ == "__main__":
    main()
