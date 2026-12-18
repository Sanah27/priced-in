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

Robustness (robustness.csv), three versions side by side for day -1, day 0
and days +1 to +4 (CAR[+1,+4]):
    baseline    tone and score from all headlines
    ex_movers   "mover" headlines removed first: titles that report the
                price move itself ("shares fall", "stock is up", "today",
                "why ... stock"), which can make sentiment follow returns
                instead of the other way round
    demeaned    each day's mean score minus that ticker's average score, so
                tickers whose coverage is always upbeat don't dominate;
                tone = sign of the demeaned score
For each: mean AR on positive and negative days, their difference (t-stat
clustered by date), and the slope of AR on the score (clustered by date).

Versions (--version), matching score_sentiment.py --text:
    title           data/processed/sentiment/                (default)
    title_snippet   data/processed/sentiment_title_snippet/
Each reads and writes its own folder. For title_snippet it also writes
compare_with_title.csv: the positive-minus-negative gaps of both versions
side by side (needs the title version's robustness.csv). The mover filter
always matches on the headline title.

Usage:
    python scripts/sentiment_returns.py
    python scripts/sentiment_returns.py --version title_snippet
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
SENT_DIRS = {
    "title": PROCESSED / "sentiment",
    "title_snippet": PROCESSED / "sentiment_title_snippet",
}
SENT_DIR = SENT_DIRS["title"]       # set from --version in main()

WINDOWS = ["ar_m1", "ar_0", "ar_p1", "ar_p2", "ar_p3", "ar_p4", "car_0_1", "car_0_4"]
ROBUST_WINDOWS = {"day -1": "ar_m1", "day 0": "ar_0", "days +1 to +4": "car_p1_p4"}

# headlines that report the price move itself
MOVER_PATTERNS = [
    r"\bstocks? (?:is|are|was|were) (?:up|down)\b",
    r"\bshares? (?:are |were |is |was )?(?:up|down)\b",
    r"\b(?:shares?|stocks?) (?:of \S+ )?(?:rise|rises|rose|rising|fall|falls|fell|falling|"
    r"jump|jumps|jumped|jumping|soar|soars|soared|soaring|plunge|plunges|plunged|plunging|"
    r"tumble|tumbles|tumbled|tumbling|sink|sinks|sank|slide|slides|slid|surge|surges|surged|"
    r"drop|drops|dropped|climb|climbs|climbed|gain|gains|gained|slump|slumps|slumped)\b",
    r"\btoday\b",
    r"\bwhy\b.*\bstock\b",
]
MOVER_RE = re.compile("|".join(MOVER_PATTERNS), flags=re.IGNORECASE)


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


def tone_of(x):
    return np.select([x > 0, x < 0], ["positive", "negative"], "neutral")


def ex_mover_events(ev):
    """Recompute news-day sentiment without mover headlines."""
    h = pd.read_parquet(SENT_DIR / "headline_sentiment.parquet")
    h = h[h["in_sample"].fillna(False)]
    is_mover = h["Article_title"].str.contains(MOVER_RE, na=False)
    kept = h[~is_mover]
    g = kept.groupby(["Stock_symbol", "event_date"])
    agg = g.agg(
        n_kept=("score", "size"),
        mean_score=("score", "mean"),
        n_pos=("label", lambda s: (s == "positive").sum()),
        n_neg=("label", lambda s: (s == "negative").sum()),
    ).reset_index().rename(columns={"Stock_symbol": "ticker"})
    agg["net_tone"] = (agg["n_pos"] - agg["n_neg"]) / agg["n_kept"]
    out = ev.drop(columns=["mean_score", "net_tone", "tone"]).merge(
        agg[["ticker", "event_date", "mean_score", "net_tone"]],
        on=["ticker", "event_date"], how="inner")
    out["tone"] = tone_of(out["net_tone"])
    stats = {
        "headlines_in_sample": len(h),
        "mover_headlines_dropped": int(is_mover.sum()),
        "mover_share_%": round(is_mover.mean() * 100, 2),
        "news_days_before": len(ev),
        "news_days_after": len(out),
        "news_days_dropped_all_movers": len(ev) - len(out),
    }
    examples = h.loc[is_mover, "Article_title"].drop_duplicates().sample(
        min(15, int(is_mover.sum())), random_state=1).tolist()
    return out, stats, examples


def demeaned_events(ev):
    out = ev.copy()
    out["mean_score"] = out["mean_score"] - out.groupby("ticker")["mean_score"].transform("mean")
    out["tone"] = tone_of(out["mean_score"])
    return out


def robustness_rows(name, df):
    rows = []
    pn = df[df["tone"].isin(["positive", "negative"])].assign(
        is_pos=lambda d: (d["tone"] == "positive").astype(float))
    for label, w in ROBUST_WINDOWS.items():
        pos = pn.loc[pn["is_pos"] == 1, w].dropna() * 100
        neg = pn.loc[pn["is_pos"] == 0, w].dropna() * 100
        d = pn[["is_pos", w, "event_date"]].dropna().assign(y=lambda x: x[w] * 100)
        diff = smf.ols("y ~ is_pos", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d["event_date"]})
        s = df[["mean_score", w, "event_date"]].dropna().assign(y=lambda x: x[w] * 100)
        slope = smf.ols("y ~ mean_score", data=s).fit(
            cov_type="cluster", cov_kwds={"groups": s["event_date"]})
        rows.append({
            "version": name, "window": label,
            "n_pos": len(pos), "n_neg": len(neg),
            "mean_pos_%": pos.mean(), "mean_neg_%": neg.mean(),
            "pos_minus_neg_%": diff.params["is_pos"], "diff_t": diff.tvalues["is_pos"],
            "slope_%": slope.params["mean_score"], "slope_t": slope.tvalues["mean_score"],
        })
    return rows


def compare_with_title(rob):
    """Gaps of this version next to the title-only version's."""
    base = pd.read_csv(SENT_DIRS["title"] / "robustness.csv")
    keep = ["version", "window", "pos_minus_neg_%", "diff_t", "slope_%", "slope_t"]
    both = base[keep].merge(rob[keep], on=["version", "window"],
                            suffixes=("_title", "_title_snippet"))
    both.to_csv(SENT_DIR / "compare_with_title.csv", index=False)
    return both


def main():
    global SENT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=list(SENT_DIRS), default="title")
    args = ap.parse_args()
    SENT_DIR = SENT_DIRS[args.version]
    print(f"version: {args.version}  ({SENT_DIR.relative_to(PROJECT_ROOT)})\n")

    df = load()
    df["car_p1_p4"] = df[["ar_p1", "ar_p2", "ar_p3", "ar_p4"]].sum(axis=1, min_count=4)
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

    # --- robustness: three versions side by side ---------------------------
    ex, mover_stats, examples = ex_mover_events(df)
    versions = [("baseline", df), ("ex_movers", ex), ("demeaned", demeaned_events(df))]
    rob = pd.DataFrame([r for name, d in versions for r in robustness_rows(name, d)])
    rob.to_csv(SENT_DIR / "robustness.csv", index=False)
    pd.Series(mover_stats).to_csv(SENT_DIR / "mover_filter.csv", header=["value"])

    print("\nMover filter:", mover_stats)
    print("Example mover headlines dropped:")
    for t in examples:
        print("  -", t)
    print("\nRobustness: mean AR (%) on positive vs negative news days")
    print(rob.pivot(index="window", columns="version",
                    values=["pos_minus_neg_%", "diff_t", "slope_%", "slope_t"])
             .reindex(list(ROBUST_WINDOWS)).round(3).to_string())
    print(rob.round(3).to_string(index=False))

    if args.version != "title" and (SENT_DIRS["title"] / "robustness.csv").exists():
        print("\nPositive minus negative news days (%), title only vs title + snippet")
        print(compare_with_title(rob).round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
