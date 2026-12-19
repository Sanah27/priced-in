"""
Compare news-day and quiet-day abnormal returns before COVID, during COVID,
in between, and during the AI boom.

Universe: the 10 companies with news coverage in every year 2018-2023
(AMD, BA, COST, CVX, GOOGL, GS, INTC, NVDA, WMT, XOM). Only in-coverage
days are used (the ticker has headlines that calendar month), so a quiet
day is a day observed to have no news.

Periods (inclusive):
    Before COVID  2018-01-02 .. 2020-02-19
    COVID         2020-02-20 .. 2020-11-06   (up to the vaccine news)
    Between       2020-11-09 .. 2022-11-29
    AI boom       2022-11-30 .. 2023-12-29   (ChatGPT release onwards)
Also by calendar year, and the AI boom split into tech vs the rest.

Per company and group:
    n news / quiet days, mean |AR| on each, their ratio, variance ratio
    Brown-Forsythe test (Levene, median-centred) of day-0 AR, news vs quiet
    BMP test (Boehmer, Musumeci & Poulsen 1991) of mean news-day AR:
        SAR_i = AR_i / (s_i * sqrt(1 + x_i'(X'X)^-1 x_i)),
        t = mean(SAR) / (sd(SAR) / sqrt(N))
    where s_i and X are the event's own estimation window [-262, -11].
Averages: within-company statistics averaged across companies; the
Brown-Forsythe p-values are combined with Fisher's method and BMP t-stats
with Stouffer's Z.

Inputs: data/processed/daily_abnormal_returns.parquet and the price/factor
data used by compute_event_returns.py (read only).
Outputs: data/processed/period_comparison/{per_company,summary}.csv

Usage:
    python scripts/compare_periods.py
"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_event_returns as cer  # noqa: E402

OUT_DIR = cer.PROCESSED_DIR / "period_comparison"

COMPANIES = ["AMD", "BA", "COST", "CVX", "GOOGL", "GS", "INTC", "NVDA", "WMT", "XOM"]
TECH = ["AMD", "GOOGL", "INTC", "NVDA"]

PERIODS = [
    ("1 Before COVID", "2018-01-02", "2020-02-19"),
    ("2 COVID", "2020-02-20", "2020-11-06"),
    ("3 Between", "2020-11-09", "2022-11-29"),
    ("4 AI boom", "2022-11-30", "2023-12-29"),
]
MIN_QUIET = 10      # companies with fewer quiet days are left out of averages


# ---------------------------------------------------------------------------
# BMP prediction-error adjustment
# ---------------------------------------------------------------------------

def prediction_factor(d, rows):
    """1 + x_t'(X'X)^-1 x_t for each day t, X = estimation window of t."""
    F = np.column_stack([np.ones(len(d)), d[["mkt_rf", "smb", "hml"]].to_numpy()])
    valid = d["excess"].notna().to_numpy()
    out = np.full(len(rows), np.nan)
    for k, t in enumerate(rows):
        r = t + cer.EST_END
        lo = r - cer.EST_WINDOW + 1
        if lo < 0:
            continue
        w = slice(lo, r + 1)
        X = F[w][valid[w]]
        if len(X) < cer.EST_WINDOW - 5:
            continue
        x = F[t]
        out[k] = 1.0 + x @ np.linalg.solve(X.T @ X, x)
    return out


def load_daily():
    daily = pd.read_parquet(cer.PROCESSED_DIR / "daily_abnormal_returns.parquet")
    daily = daily[
        daily["ticker"].isin(COMPANIES)
        & daily["in_sample"]
        & daily["in_coverage"]
    ].dropna(subset=["ar"])

    ff3 = cer.load_ff3()
    parts = []
    with zipfile.ZipFile(cer.PRICE_ZIP) as zf:
        for tk in COMPANIES:
            prices, _, _ = cer.load_prices(tk, zf)
            d = cer.ticker_frame(prices, ff3)
            sub = daily[daily["ticker"] == tk]
            pos = pd.Index(d["date"]).get_indexer(sub["date"])
            assert (pos >= 0).all(), tk
            # consistency with the published results
            assert np.allclose(d["sigma"].to_numpy()[pos + cer.EST_END],
                               sub["sigma"].to_numpy()), tk
            parts.append(sub.assign(pred_factor=prediction_factor(d, pos)))
    daily = pd.concat(parts, ignore_index=True)
    daily["sar"] = daily["ar"] / (daily["sigma"] * np.sqrt(daily["pred_factor"]))
    return daily


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def company_stats(g):
    news = g.loc[g["has_news"], "ar"].to_numpy()
    quiet = g.loc[~g["has_news"], "ar"].to_numpy()
    sar = g.loc[g["has_news"], "sar"].dropna().to_numpy()
    res = {
        "n_news": len(news),
        "n_quiet": len(quiet),
        "mabs_news_%": np.abs(news).mean() * 100 if len(news) else np.nan,
        "mabs_quiet_%": np.abs(quiet).mean() * 100 if len(quiet) else np.nan,
        "mean_ar_news_%": news.mean() * 100 if len(news) else np.nan,
    }
    res["ratio"] = res["mabs_news_%"] / res["mabs_quiet_%"]
    res["var_ratio"] = (news.var(ddof=1) / quiet.var(ddof=1)
                        if len(news) > 1 and len(quiet) > 1 else np.nan)
    if len(news) > 1 and len(quiet) > 1:
        res["bf_stat"], res["bf_p"] = stats.levene(news, quiet, center="median")
    else:
        res["bf_stat"] = res["bf_p"] = np.nan
    if len(sar) > 1:
        res["bmp_t"] = sar.mean() / (sar.std(ddof=1) / np.sqrt(len(sar)))
        res["bmp_p"] = 2 * stats.t.sf(abs(res["bmp_t"]), len(sar) - 1)
    else:
        res["bmp_t"] = res["bmp_p"] = np.nan
    return pd.Series(res)


def average(per_co, daily_group):
    ok = per_co[per_co["n_quiet"] >= MIN_QUIET]
    bf = ok["bf_p"].dropna()
    bmp = per_co["bmp_t"].dropna()
    sar = daily_group.loc[daily_group["has_news"], "sar"].dropna()
    stouffer = bmp.sum() / np.sqrt(len(bmp)) if len(bmp) else np.nan
    return pd.Series({
        "companies": len(per_co),
        "companies_in_avg": len(ok),
        "news_days": int(per_co["n_news"].sum()),
        "quiet_days": int(per_co["n_quiet"].sum()),
        "mabs_news_%": ok["mabs_news_%"].mean(),
        "mabs_quiet_%": ok["mabs_quiet_%"].mean(),
        "ratio": ok["ratio"].mean(),
        # robustness: every company with >= 2 quiet days, no MIN_QUIET cut
        "ratio_all_cos": per_co.loc[per_co["n_quiet"] >= 2, "ratio"].mean(),
        "var_ratio": ok["var_ratio"].mean(),
        "bf_sig_5%": f"{int((bf < 0.05).sum())}/{len(bf)}",
        "bf_fisher_p": stats.combine_pvalues(bf, method="fisher")[1] if len(bf) else np.nan,
        "mean_ar_news_%": per_co["mean_ar_news_%"].mean(),
        "bmp_sig_5%": f"{int((per_co['bmp_p'] < 0.05).sum())}/{len(bmp)}",
        "bmp_stouffer_z": stouffer,
        "bmp_stouffer_p": 2 * stats.norm.sf(abs(stouffer)) if len(bmp) else np.nan,
        "bmp_pooled_t": sar.mean() / (sar.std(ddof=1) / np.sqrt(len(sar))) if len(sar) > 1 else np.nan,
    })


def analyse(daily, grouping, labels, companies=None):
    per_rows, sum_rows = [], []
    for label, mask in labels:
        g = daily[mask]
        if companies is not None:
            g = g[g["ticker"].isin(companies)]
        per_co = g.groupby("ticker").apply(company_stats, include_groups=False)
        per_rows.append(per_co.reset_index().assign(grouping=grouping, group=label))
        sum_rows.append(average(per_co, g).rename((grouping, label)))
    return pd.concat(per_rows), pd.DataFrame(sum_rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    daily = load_daily()
    date = daily["date"]

    period_labels = [(name, date.between(a, b)) for name, a, b in PERIODS]
    year_labels = [(str(y), date.dt.year == y) for y in range(2018, 2024)]
    ai = next(m for n, m in period_labels if n.endswith("AI boom"))

    results = [
        analyse(daily, "period", period_labels),
        analyse(daily, "year", year_labels),
        analyse(daily, "ai_boom_split", [("AI boom: tech", ai)], TECH),
        analyse(daily, "ai_boom_split", [("AI boom: rest", ai)],
                [c for c in COMPANIES if c not in TECH]),
    ]
    per_company = pd.concat([r[0] for r in results], ignore_index=True)
    summary = pd.concat([r[1] for r in results])
    summary.index.names = ["grouping", "group"]

    cols = ["grouping", "group", "ticker"]
    per_company = per_company[cols + [c for c in per_company.columns if c not in cols]]
    per_company.to_csv(OUT_DIR / "per_company.csv", index=False)
    summary.to_csv(OUT_DIR / "summary.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    fmt = summary.copy()
    for c in fmt.columns:
        if fmt[c].dtype.kind == "f":
            fmt[c] = fmt[c].map(lambda v: f"{v:.3g}" if abs(v) < 1e-3 else f"{v:.3f}")
    print(fmt.to_string())
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
