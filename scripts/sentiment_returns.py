"""
First test of signed news: do positive news days get positive abnormal
returns, negative ones negative, and does the effect continue after day 0?

Inputs (read only)
    data/processed/event_returns.parquet
    data/processed/sentiment/event_sentiment.parquet  (score_sentiment.py)
Outputs (data/processed/sentiment/)
    returns_by_tone.csv     mean AR by event day for negative / neutral /
                            positive news days, with t-stats
    returns_by_quintile.csv mean AR by quintile of the day's mean FinBERT score
    regression.csv          AR_h on mean score, SEs clustered by date

News days: 2018-2023, with a day-0 AR. Tone of a day = sign of net_tone
(positive minus negative headlines, divided by headlines).

Usage:
    python scripts/sentiment_returns.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
SENT_DIR = PROCESSED / "sentiment"

WINDOWS = ["ar_m1", "ar_0", "ar_p1", "ar_p2", "ar_p3", "ar_p4", "car_0_1", "car_0_4"]


def load():
    ev = pd.read_parquet(PROCESSED / "event_returns.parquet")
    ev = ev[ev["in_sample"] & ev["ar_0"].notna()]
    se = pd.read_parquet(SENT_DIR / "event_sentiment.parquet").drop(columns="in_sample")
    df = ev.merge(se, on=["ticker", "event_date"], how="inner", validate="1:1",
                  suffixes=("", "_sent"))
    assert len(df) == len(ev), (len(df), len(ev))
    df["tone"] = np.select([df["net_tone"] > 0, df["net_tone"] < 0],
                           ["positive", "negative"], "neutral")
    return df


def mean_table(df, by):
    rows = []
    for key, g in df.groupby(by, observed=True):
        row = {by: key, "n": len(g), "mean_score": g["mean_score"].mean()}
        for w in WINDOWS:
            x = g[w].dropna()
            row[f"{w}_%"] = x.mean() * 100
            row[f"{w}_t"] = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
        rows.append(row)
    return pd.DataFrame(rows)


def regressions(df):
    rows = []
    for w in WINDOWS:
        d = df[["mean_score", w, "event_date"]].dropna()
        d = d.assign(y=d[w] * 100)
        fit = smf.ols("y ~ mean_score", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["event_date"]})
        rows.append({
            "window": w, "n": int(fit.nobs),
            "slope_%_per_unit_score": fit.params["mean_score"],
            "t_clustered": fit.tvalues["mean_score"],
            "p": fit.pvalues["mean_score"],
            "r2": fit.rsquared,
        })
    return pd.DataFrame(rows)


def main():
    df = load()
    by_tone = mean_table(df, "tone")
    df["score_quintile"] = pd.qcut(df["mean_score"], 5, labels=[1, 2, 3, 4, 5])
    by_q = mean_table(df, "score_quintile")
    reg = regressions(df)

    by_tone.to_csv(SENT_DIR / "returns_by_tone.csv", index=False)
    by_q.to_csv(SENT_DIR / "returns_by_quintile.csv", index=False)
    reg.to_csv(SENT_DIR / "regression.csv", index=False)

    pd.set_option("display.width", 250)
    show = ["n", "mean_score"] + [f"{w}_%" for w in WINDOWS]
    print("Mean AR (%) by tone of the news day")
    print(by_tone.set_index("tone")[show].round(3).to_string())
    print("\nt-stats")
    print(by_tone.set_index("tone")[[f"{w}_t" for w in WINDOWS]].round(2).to_string())
    print("\nBy quintile of mean FinBERT score")
    print(by_q.set_index("score_quintile")[show].round(3).to_string())
    print("\nRegression of AR (%) on mean score, SEs clustered by date")
    print(reg.round(4).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
