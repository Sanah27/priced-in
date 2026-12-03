"""
Data-quality checks on the project's real data files (read only).

Runs completeness, uniqueness, validity and consistency checks on the news,
price, returns and sentiment datasets under data/, and writes
governance/quality_scorecard.csv with one row per check:

    dataset      news | prices | returns | sentiment
    check        what is tested
    dimension    completeness | uniqueness | validity | consistency
    rows_tested, rows_passed, rows_failed   integers
    pass_rate    rows_passed / rows_tested as a number from 0 to 1,
                 rounded down to 6 decimals (1 only when every row passed)
    status       see below
    issue_id     issue_log.csv ID explaining a KNOWN status, else empty
    run_date     date the checks ran (ISO, YYYY-MM-DD)

Status
    PASS    every tested row passed
    KNOWN   rows fail for a documented reason (issue_id, issue_log.csv)
    INFO    descriptive coverage figure, no pass/fail standard
    FAIL    unexpected failure: investigate before using results

Pipeline constants (ticker list, alias map, price-file join dates, nulled PFE
dates, analysis period) are imported from the scripts, so the checks test
the rules the pipeline actually applies.

Inputs (read only)
    data/processed/news_2017_2023.parquet
    data/processed/headline_returns.parquet, event_returns.parquet,
        daily_abnormal_returns.parquet
    data/processed/sentiment/title_scores.parquet, headline_sentiment.parquet,
        event_sentiment.parquet
    data/raw/Stock_price/full_history.zip, data/raw/supplementary_prices/*.csv,
        data/raw/ff3_daily.csv

Usage (main environment, from the project root):
    python governance/quality_checks.py
Exit code 1 if any check has status FAIL.
"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import build_news_dataset as bnd  # noqa: E402
import compute_event_returns as cer  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
SENT = PROCESSED / "sentiment"
OUT = PROJECT_ROOT / "governance" / "quality_scorecard.csv"

TICKERS = set(cer.TICKERS)
ALIAS = bnd.ALIAS_MAP                       # {"GOOG": "GOOGL", "FB": "META"}
NEWS_START = pd.Timestamp("2017-01-01", tz="UTC")
NEWS_END = pd.Timestamp("2023-12-31 23:59:59", tz="UTC")
PRICE_START = pd.Timestamp("2016-01-01")    # estimation look-back + analysis
PRICE_END = pd.Timestamp("2023-12-31")
MAX_ABS_RETURN = 0.50
MAX_ROLL_DAYS = 5                           # headline date -> event day
RUN_DATE = pd.Timestamp.today().strftime("%Y-%m-%d")

rows = []


def record(check, dimension, tested, passed, known=None, info=False):
    """check is written "<Dataset>: <description>"; the prefix becomes the
    dataset column."""
    dataset, check = check.split(": ", 1)
    tested, passed = int(tested), int(passed)
    if info:
        status = "INFO"
    elif passed == tested:
        status = "PASS"
    elif known:
        status = "KNOWN"
    else:
        status = "FAIL"
    # share of rows, rounded down so 1.0 only when every row passed
    rate = np.floor(1e6 * passed / tested) / 1e6 if tested else np.nan
    rows.append({"dataset": dataset.lower(), "check": check, "dimension": dimension,
                 "rows_tested": tested, "rows_passed": passed, "rows_failed": tested - passed,
                 "pass_rate": rate, "status": status,
                 "issue_id": known if status == "KNOWN" else "",
                 "run_date": RUN_DATE})


def title_key(df):
    """Duplicate key used by build_news_dataset.combine()."""
    return (df["Stock_symbol"] + "|" + df["Date"].dt.strftime("%Y-%m-%d") + "|"
            + df["Article_title"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True))


# ---------------------------------------------------------------------------
# news
# ---------------------------------------------------------------------------

def news_checks(news, hr):
    req = ["Date", "Article_title", "Stock_symbol", "Url"]
    ok = news[req].notna().all(axis=1) & news["Article_title"].str.strip().ne("")
    record("News: required fields present (date, title, ticker, URL)", "completeness",
           len(news), ok.sum())
    record("News: article text snippet present", "completeness",
           len(news), news["Text_snippet"].notna().sum(), known="I-12")
    record("News: no duplicate headlines (ticker + date + normalised title)", "uniqueness",
           len(news), (~title_key(news).duplicated()).sum())
    record("News: ticker is one of the 20 study tickers", "validity",
           len(news), news["Stock_symbol"].isin(TICKERS).sum())
    record("News: no leftover GOOG or FB tickers", "validity",
           len(news), (~news["Stock_symbol"].isin(ALIAS)).sum())
    mapped = news["Original_symbol"].map(lambda s: ALIAS.get(s, s))
    record("News: GOOG/FB rows mapped to GOOGL/META, others unchanged", "consistency",
           len(news), (news["Stock_symbol"] == mapped).sum())
    record("News: date within 2017-01-01 to 2023-12-31", "validity",
           len(news), news["Date"].between(NEWS_START, NEWS_END).sum())
    record("News: timestamp has a time of day (not 00:00 UTC)", "validity",
           len(news), (news["Date"] != news["Date"].dt.floor("D")).sum(), known="I-10")
    k = ["Date", "Stock_symbol", "Article_title", "Url"]
    reached = news[k].merge(hr[k].drop_duplicates(), on=k, how="left", indicator=True)
    record("News: every headline is mapped to a trading day (in headline_returns)",
           "completeness", len(news), (reached["_merge"] == "both").sum(), known="I-11")


# ---------------------------------------------------------------------------
# prices
# ---------------------------------------------------------------------------

def load_raw_prices():
    """Raw price rows per ticker, from the same source the pipeline uses."""
    out = []
    with zipfile.ZipFile(cer.PRICE_ZIP) as zf:
        for t in cer.TICKERS:
            kind, where = cer.price_source(t)
            p = (pd.read_csv(where) if kind == "yahoo"
                 else pd.read_csv(zf.open(f"full_history/{where}.csv")))
            p["date"] = pd.to_datetime(p["date"])
            out.append(p.assign(ticker=t, source=kind))
    return pd.concat(out, ignore_index=True)


def price_checks(raw, ff3, daily):
    w = raw[raw["date"].between(PRICE_START, PRICE_END)]
    record("Prices: one row per ticker and date (raw files, 2016-2023)", "uniqueness",
           len(w), (~w.duplicated(["ticker", "date"])).sum())
    ok = w["adj close"].notna() & (w["adj close"] > 0)
    record("Prices: adjusted close present and positive (raw files, 2016-2023)", "validity",
           len(w), ok.sum())

    # gaps: every trading day in the Fama-French calendar should have a price
    cal = ff3.loc[ff3["date"].between(PRICE_START, PRICE_END), "date"]
    have = set(zip(w["ticker"], w["date"]))
    expected = [(t, d) for t in cer.TICKERS for d in cal]
    record("Prices: no missing trading days vs the FF3 calendar (2016-2023)", "completeness",
           len(expected), sum(x in have for x in expected), known="I-11")

    # daily returns
    bad = {(t, pd.Timestamp(d)) for t, ds in cer.BAD_RETURN_DATES.items() for d in ds}
    key = list(zip(daily["ticker"], daily["date"]))
    nulled = pd.Series([k in bad for k in key], index=daily.index)
    record("Returns: daily return present, apart from deliberately nulled rows", "completeness",
           len(daily), (daily["ret"].notna() | nulled).sum())
    record("Prices: known bad PFE returns are nulled", "consistency",
           nulled.sum(), daily.loc[nulled, "ret"].isna().sum())

    used_from = estimation_start(daily)
    win = daily[daily["date"] >= used_from]
    r = win["ret"]
    record(f"Returns: |daily return| <= 50% where used ({used_from:%Y-%m-%d} on)", "validity",
           r.notna().sum(), (r.abs() <= MAX_ABS_RETURN).sum())
    r = daily["ret"]
    record("Returns: |daily return| <= 50% over each file's full history", "validity",
           r.notna().sum(), (r.abs() <= MAX_ABS_RETURN).sum(), known="I-14")

    # the July 2020 join: FNSPID-sourced tickers must not jump on the first new day
    fn = [t for t in cer.TICKERS if cer.price_source(t)[0] == "fnspid"]
    j = daily[(daily["date"] == cer.STITCH_FIRST_NEW) & daily["ticker"].isin(fn)]
    ok = (j["ret"].abs() < 0.20) | j["ret"].isna()
    record("Prices: no fake jump at the July 2020 price-file join (|ret| < 20%)", "consistency",
           len(j), ok.sum())


def estimation_start(daily):
    """First date any 2018-2023 news day's estimation window uses."""
    ev = pd.read_parquet(PROCESSED / "event_returns.parquet")
    first_end = ev.loc[ev["in_sample"], "est_end"].min()
    dates = np.sort(daily["date"].unique())
    i = np.searchsorted(dates, np.datetime64(first_end))
    return pd.Timestamp(dates[max(0, i - (cer.EST_WINDOW - 1))])


# ---------------------------------------------------------------------------
# returns
# ---------------------------------------------------------------------------

def returns_checks(ev, hr, daily, ff3):
    record("Returns: one row per ticker and news day (event_returns)", "uniqueness",
           len(ev), (~ev.duplicated(["ticker", "event_date"])).sum())
    record("Returns: one row per ticker and trading day (daily_abnormal_returns)", "uniqueness",
           len(daily), (~daily.duplicated(["ticker", "date"])).sum())

    ins = ev[ev["in_sample"]]
    record("Returns: 2018-2023 news days have a day-0 abnormal return", "completeness",
           len(ins), ins["ar_0"].notna().sum(), known="I-08")

    news_keys = set(zip(daily.loc[daily["has_news"], "ticker"], daily.loc[daily["has_news"], "date"]))
    record("Returns: every news day is flagged has_news in the daily file", "consistency",
           len(ev), sum(k in news_keys for k in zip(ev["ticker"], ev["event_date"])))

    nd = daily[daily["has_news"]]
    record("Returns: news days fall inside a news-coverage month", "consistency",
           len(nd), nd["in_coverage"].sum())
    di = daily[daily["in_sample"]]
    record("Returns: 2018-2023 trading days inside news coverage", "completeness",
           len(di), di["in_coverage"].sum(), known="I-06")

    cal = set(ff3["date"])
    head_day = hr["Date"].dt.tz_localize(None).dt.normalize()
    lag = (hr["event_date"] - head_day).dt.days
    ok = hr["event_date"].isin(cal) & lag.between(0, MAX_ROLL_DAYS)
    record(f"Returns: event day is a trading day 0-{MAX_ROLL_DAYS} days after the headline date",
           "validity", len(hr), ok.sum())

    counts = hr.groupby(["Stock_symbol", "event_date"]).size().rename("n")
    m = ev.merge(counts, left_on=["ticker", "event_date"], right_index=True, how="left")
    record("Returns: n_headlines equals headlines per news day", "consistency",
           len(m), (m["n_headlines"] == m["n"]).sum())

    d = ev.dropna(subset=["ar_0", "ar_p1", "car_0_1"])
    record("Returns: CAR[0,+1] equals AR(0) + AR(+1)", "consistency",
           len(d), np.isclose(d["car_0_1"], d["ar_0"] + d["ar_p1"], atol=1e-12).sum())


# ---------------------------------------------------------------------------
# sentiment
# ---------------------------------------------------------------------------

def sentiment_checks(ev):
    ts = pd.read_parquet(SENT / "title_scores.parquet")
    hs = pd.read_parquet(SENT / "headline_sentiment.parquet")
    es = pd.read_parquet(SENT / "event_sentiment.parquet")

    record("Sentiment: one score row per distinct title", "uniqueness",
           len(ts), (~ts["Article_title"].duplicated()).sum())
    record("Sentiment: every headline has a FinBERT score", "completeness",
           len(hs), hs["score"].notna().sum())
    p = ts[["p_pos", "p_neg", "p_neu"]]
    argmax = p.idxmax(axis=1).map({"p_pos": "positive", "p_neg": "negative", "p_neu": "neutral"})
    ok = (np.isclose(p.sum(axis=1), 1, atol=1e-4)
          & np.isclose(ts["score"], ts["p_pos"] - ts["p_neg"], atol=1e-9)
          & ts["score"].between(-1, 1) & (ts["label"] == argmax))
    record("Sentiment: probabilities sum to 1, score = p_pos - p_neg, label = argmax",
           "validity", len(ts), ok.sum())
    tot = es[["n_positive", "n_negative", "n_neutral"]].sum(axis=1)
    tone = (es["n_positive"] - es["n_negative"]) / es["n_headlines"]
    ok = (tot == es["n_headlines"]) & np.isclose(es["net_tone"], tone) & es["net_tone"].between(-1, 1)
    record("Sentiment: label counts add up to n_headlines; net_tone consistent", "consistency",
           len(es), ok.sum())
    m = ev.merge(es, on=["ticker", "event_date"], how="outer", indicator=True,
                 suffixes=("", "_s"))
    ok = (m["_merge"] == "both") & (m["in_sample"] == m["in_sample_s"])
    record("Sentiment: news days match event_returns one-to-one", "consistency",
           len(m), ok.sum())


def main():
    news = pd.read_parquet(PROCESSED / "news_2017_2023.parquet")
    hr = pd.read_parquet(PROCESSED / "headline_returns.parquet")
    ev = pd.read_parquet(PROCESSED / "event_returns.parquet")
    daily = pd.read_parquet(PROCESSED / "daily_abnormal_returns.parquet")
    ff3 = cer.load_ff3()

    news_checks(news, hr)
    price_checks(load_raw_prices(), ff3, daily)
    returns_checks(ev, hr, daily, ff3)
    sentiment_checks(ev)

    card = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    card.to_csv(OUT, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(card.to_string(index=False))
    print(f"\nwrote {OUT.relative_to(PROJECT_ROOT)} | "
          + " | ".join(f"{k}: {v}" for k, v in card["status"].value_counts().items()))
    return 1 if (card["status"] == "FAIL").any() else 0


if __name__ == "__main__":
    sys.exit(main())
