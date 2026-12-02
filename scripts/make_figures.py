"""
Make the project's figures (PNG, dpi=200) in figures/.

    coverage_map.png      headline counts, ticker x month, 2017-2023
    price_repair.png      TSLA around the July 2020 price-file join
    aapl_trial.png        AAPL actual vs FF3-expected returns, Dec 2023
    priced_in.png         mean |AR| by event day -1..+4 vs quiet days
    news_vs_quiet.png     distribution of day-0 AR, news vs quiet days
    by_company.png        news-to-quiet ratio per ticker
    periods_years.png     news-to-quiet ratio by period and calendar year
    sentiment.png         cumulative AR by news tone; day-0 AR by score quintile
    sentiment_by_company.png   day-0 positive-minus-negative gap per ticker
    sentiment_periods.png      the same gap by period and calendar year
                          (sentiment charts need score_sentiment.py output;
                           skipped otherwise)

Reads the processed data (read only); run compute_event_returns.py first.

Usage:
    python scripts/make_figures.py
"""

import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_periods as cp  # noqa: E402
import compute_event_returns as cer  # noqa: E402

FIG_DIR = cer.PROJECT_ROOT / "figures"
DPI = 200
RNG = np.random.default_rng(42)
N_BOOT = 1000

# GICS sectors, in display order
GICS = {
    "Information Technology": ["AAPL", "MSFT", "NVDA", "AMD", "INTC", "CSCO"],
    "Communication Services": ["GOOGL", "META"],
    "Consumer Discretionary": ["AMZN", "TSLA"],
    "Consumer Staples": ["WMT", "COST"],
    "Financials": ["JPM", "BAC", "GS"],
    "Energy": ["XOM", "CVX"],
    "Health Care": ["JNJ", "PFE"],
    "Industrials": ["BA"],
}
SECTOR_OF = {t: s for s, ts in GICS.items() for t in ts}
ORDER = [t for ts in GICS.values() for t in ts]

# palette (reference instance, light mode): slot 1 blue, slot 2 orange
NEWS = "#257de0"
QUIET = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NO_DATA = "#eeeeee"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# tone (diverging pair: blue <-> red, gray midpoint)
POS = "#257de0"
NEG = "#ec4647"
NEUTRAL = "#8a8a8a"
SENT_DIR = cer.PROCESSED_DIR / "sentiment"
MIN_TONE_DAYS = 10          # tone gap needs this many positive and negative days
UNRELIABLE_QUIET = 50      # by-company: fewer quiet days than this is flagged

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": "#bbbbbb",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.relative_to(cer.PROJECT_ROOT))


def subtitle(ax, text, y=1.02):
    ax.text(0, y, text, transform=ax.transAxes, color=TEXT_2, fontsize=8.5, va="bottom")


# ---------------------------------------------------------------------------
# helpers: bootstrap of mean|AR| ratios
# ---------------------------------------------------------------------------

def boot_mean_abs(x, n_boot=N_BOOT):
    x = np.abs(np.asarray(x))
    idx = RNG.integers(0, len(x), size=(n_boot, len(x)))
    return x[idx].mean(axis=1)


def ratio_with_ci(news, quiet):
    r = np.abs(news).mean() / np.abs(quiet).mean()
    draws = boot_mean_abs(news) / boot_mean_abs(quiet)
    return r, *np.percentile(draws, [2.5, 97.5])


def group_ratio_with_ci(g, min_quiet=cp.MIN_QUIET):
    """Average of within-company ratios (companies with >= min_quiet quiet
    days), with a bootstrap CI that resamples days within each company."""
    ratios, draws, n_quiet = [], [], 0
    for _, c in g.groupby("ticker"):
        news = c.loc[c["has_news"], "ar"].to_numpy()
        quiet = c.loc[~c["has_news"], "ar"].to_numpy()
        n_quiet += len(quiet)
        if len(quiet) < min_quiet or len(news) < 2:
            continue
        ratios.append(np.abs(news).mean() / np.abs(quiet).mean())
        draws.append(boot_mean_abs(news) / boot_mean_abs(quiet))
    if not ratios:
        return np.nan, np.nan, np.nan, 0, n_quiet
    d = np.mean(draws, axis=0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return np.mean(ratios), lo, hi, len(ratios), n_quiet


def covered_daily():
    d = pd.read_parquet(cer.PROCESSED_DIR / "daily_abnormal_returns.parquet")
    return d[d["in_sample"] & d["in_coverage"]].dropna(subset=["ar"])


# ---------------------------------------------------------------------------
# 1. coverage map
# ---------------------------------------------------------------------------

def fig_coverage_map():
    news = pd.read_parquet(cer.PROCESSED_DIR / "news_2017_2023.parquet")
    month = news["Date"].dt.tz_convert(None).dt.to_period("M")
    counts = (
        news.assign(month=month)
            .groupby(["Stock_symbol", "month"]).size()
            .unstack(fill_value=0)
    )
    months = pd.period_range("2017-01", "2023-12", freq="M")
    counts = counts.reindex(index=ORDER, columns=months, fill_value=0)

    data = counts.to_numpy().astype(float)
    data[data == 0] = np.nan
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    cmap.set_bad(NO_DATA)

    fig, ax = plt.subplots(figsize=(11, 6.2))
    im = ax.imshow(data, aspect="auto", cmap=cmap,
                   norm=LogNorm(vmin=1, vmax=np.nanmax(data)),
                   interpolation="nearest")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)

    ax.set_yticks(range(len(ORDER)), ORDER)
    years = [i for i, m in enumerate(months) if m.month == 1]
    ax.set_xticks(years, [str(months[i].year) for i in years])
    for i in years[1:]:
        ax.axvline(i - 0.5, color="white", lw=1.5)

    # sector bands: white separators + sector names on the right
    row = 0
    for sector, ts in GICS.items():
        if row:
            ax.axhline(row - 0.5, color="white", lw=3)
        ax.text(len(months) + 0.8, row + (len(ts) - 1) / 2, sector,
                va="center", fontsize=8, color=TEXT_2)
        row += len(ts)

    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04,
                      pad=0.08, aspect=50)
    cb.set_label("Headlines per month (log scale)   ·   light grey = no headlines collected",
                 color=TEXT_2)
    cb.outline.set_visible(False)

    ax.set_title("FNSPID news coverage has gaps", pad=34)
    subtitle(ax, "Headlines per ticker per month, 2017–2023. JPM, BAC, JNJ, PFE, CSCO and "
                 "META stop in mid-2020; NVDA, TSLA, AAPL and AMZN go blank from July 2020\n"
                 "for a year or more before resuming (BA has separate gaps in 2021 and 2022–23). "
                 "This suggests FNSPID collected news in two rounds.")
    save(fig, "coverage_map.png")


# ---------------------------------------------------------------------------
# 2. price-data repair
# ---------------------------------------------------------------------------

def fig_price_repair():
    with zipfile.ZipFile(cer.PRICE_ZIP) as zf:
        raw = pd.read_csv(zf.open("full_history/TSLA.csv"))
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    fixed, split, _ = cer.repair_stitch(raw)

    w = (raw["date"] >= "2020-06-01") & (raw["date"] <= "2020-09-30")
    r, f = raw[w], fixed[w]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(r["date"], r["adj close"], color=QUIET, lw=2, label="FNSPID file as downloaded")
    ax.plot(f["date"], f["adj close"], color=NEWS, lw=2, label=f"Repaired (pre-join prices ÷ {split})")
    ax.set_yscale("log")
    ax.set_ylabel("Adjusted close, USD (log scale)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.axvline(cer.STITCH_FIRST_NEW, color=TEXT_2, lw=1, ls="--")

    before = raw.loc[raw["date"] == cer.STITCH_LAST_OLD, "adj close"].iloc[0]
    after = raw.loc[raw["date"] == cer.STITCH_FIRST_NEW, "adj close"].iloc[0]
    true_ret = fixed.set_index("date")["adj close"].pct_change().loc[cer.STITCH_FIRST_NEW]
    ax.annotate(f"Fake {after / before - 1:.0%} ‘crash’ on 6 Jul 2020:\n"
                "two downloads joined, older prices\nnot adjusted for later splits",
                xy=(cer.STITCH_FIRST_NEW, after), xytext=(pd.Timestamp("2020-07-16"), 300),
                fontsize=8.5, color=TEXT, arrowprops=dict(arrowstyle="->", color=TEXT_2))
    ax.annotate(f"Repaired: {true_ret:+.1%} that day",
                xy=(cer.STITCH_FIRST_NEW, f.loc[f['date'] == cer.STITCH_FIRST_NEW, 'adj close'].iloc[0]),
                xytext=(pd.Timestamp("2020-06-03"), 160), fontsize=8.5, color=TEXT,
                arrowprops=dict(arrowstyle="->", color=TEXT_2))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    ax.set_title("Price-data repair: TSLA around the July 2020 join", pad=22)
    subtitle(ax, "The same repair is applied to every ticker; dividend adjustments "
                 "are aligned at the join as well.")
    save(fig, "price_repair.png")


# ---------------------------------------------------------------------------
# 3. Apple trial run
# ---------------------------------------------------------------------------

def fig_aapl_trial():
    ff3 = cer.load_ff3()
    with zipfile.ZipFile(cer.PRICE_ZIP) as zf:
        prices, _, _ = cer.load_prices("AAPL", zf)
    d = prices.merge(ff3, on="date").dropna(subset=["ret"]).reset_index(drop=True)
    d["excess"] = d["ret"] - d["rf"]

    event = pd.Timestamp("2023-12-15")
    est = d[d["date"] < event].tail(252)
    X = np.column_stack([np.ones(len(est)), est[["mkt_rf", "smb", "hml"]]])
    beta = np.linalg.lstsq(X, est["excess"], rcond=None)[0]

    win = d[d["date"] >= event].head(6).copy()
    Xw = np.column_stack([np.ones(len(win)), win[["mkt_rf", "smb", "hml"]]])
    win["expected"] = win["rf"] + Xw @ beta
    win["ar"] = win["ret"] - win["expected"]

    x = np.arange(len(win))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for xi, a, e in zip(x, win["ret"] * 100, win["expected"] * 100):
        ax.fill_between([xi - 0.18, xi + 0.18], e, a, color=NEWS, alpha=0.18, lw=0)
    ax.plot(x, win["ret"] * 100, "o-", color=NEWS, lw=2, ms=8, label="Actual return")
    ax.plot(x, win["expected"] * 100, "o--", color=QUIET, lw=2, ms=8,
            mfc="white", mew=2, label="FF3 expected return")
    for xi, a, e, ar in zip(x, win["ret"] * 100, win["expected"] * 100, win["ar"] * 100):
        ax.text(xi, max(a, e) + 0.1, f"AR {ar:+.2f}%", ha="center", va="bottom",
                fontsize=8, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.axhline(0, color="#bbbbbb", lw=1)
    labels = [f"{d:%a %d %b}\nday {k}" for k, d in enumerate(win["date"])]
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.4, len(win) - 0.1)
    lo_y = min(win["ret"].min(), win["expected"].min()) * 100
    hi_y = max(win["ret"].max(), win["expected"].max()) * 100
    ax.set_ylim(lo_y - 0.2, hi_y + 0.45)
    ax.set_ylabel("Daily return (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    car = win["ar"].iloc[1:].sum() * 100
    ax.set_title("Apple trial run: actual vs Fama–French expected return", pad=22)
    subtitle(ax, f"Model fitted on the 252 trading days before 15 Dec 2023. Shaded gap = "
                 f"abnormal return (AR); CAR over days 1–5 = {car:+.2f}%.")
    save(fig, "aapl_trial.png")


# ---------------------------------------------------------------------------
# 4. "priced in" chart
# ---------------------------------------------------------------------------

def fig_priced_in():
    ev = pd.read_parquet(cer.PROCESSED_DIR / "event_returns.parquet")
    # same news-day sample as the other charts: news days with a day-0 AR
    # (drops PFE 2019-11-18, whose return is nulled as bad price data)
    ev = ev[ev["in_sample"] & ev["ar_0"].notna()]
    daily = covered_daily()
    quiet = daily.loc[~daily["has_news"], "ar"].abs().mean() * 100

    offsets = list(cer.EVENT_OFFSETS)
    cols = [f"ar_{cer.off(h)}" for h in offsets]

    def profile(frame):
        m, ci = [], []
        for c in cols:
            v = frame[c].dropna().abs() * 100
            m.append(v.mean())
            ci.append(1.96 * v.std() / np.sqrt(len(v)))
        return np.array(m), np.array(ci)

    iso = ev[~ev[f"news_prev_{cer.QUIET_LOOKBACK}d"]]
    m_all, ci_all = profile(ev)
    m_iso, ci_iso = profile(iso)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.axhline(quiet, color=QUIET, lw=2)
    ax.text(offsets[-1] + 0.15, quiet, f"Quiet days\n{quiet:.2f}%", va="center",
            fontsize=8.5, color=TEXT)
    ax.fill_between(offsets, m_all - ci_all, m_all + ci_all, color=NEWS, alpha=0.15, lw=0)
    ax.plot(offsets, m_all, "o-", color=NEWS, lw=2, ms=8,
            label=f"All news days (n = {len(ev):,})")
    ax.errorbar(offsets, m_iso, yerr=ci_iso, fmt="o--", color=NEWS, lw=1.5, ms=8,
                mfc="white", mew=2, capsize=3, alpha=0.9,
                label=f"News after ≥5 quiet days (n = {len(iso)})")
    ax.text(offsets[-1] + 0.15, m_all[-1], f"All news days\n{m_all[-1]:.2f}%",
            va="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(offsets, [f"day {h:+d}" if h else "day 0" for h in offsets])
    ax.set_xlim(offsets[0] - 0.3, offsets[-1] + 1.1)
    ax.set_ylabel("Mean absolute abnormal return (%)")
    ax.set_ylim(0, max(m_all.max(), (m_iso + ci_iso).max()) * 1.15)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
    ax.set_title("Is news priced in? Typical abnormal move around news days", pad=22)
    subtitle(ax, "Shaded band / bars: 95% CI. Most news days sit inside runs of news, "
                 "so days −1 to +4 are usually news days too.")
    save(fig, "priced_in.png")
    return m_all, m_iso, quiet, len(iso)


# ---------------------------------------------------------------------------
# 5. distributions
# ---------------------------------------------------------------------------

def fig_news_vs_quiet():
    d = covered_daily()
    news = d.loc[d["has_news"], "ar"] * 100
    quiet = d.loc[~d["has_news"], "ar"] * 100
    lim = 6
    bins = np.arange(-lim, lim + 0.001, 0.25)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for x, color, name in [(quiet, QUIET, "Quiet days"), (news, NEWS, "News days")]:
        h, _ = np.histogram(x.clip(-lim, lim), bins=bins, density=True)
        ax.stairs(h, bins, color=color, lw=2,
                  label=f"{name} (n = {len(x):,}, sd {x.std():.2f}%)")
        ax.stairs(h, bins, color=color, alpha=0.12, fill=True)
    ax.set_xlabel(f"Day-0 abnormal return (%), clipped at ±{lim}%")
    ax.set_ylabel("Density")
    ax.set_xlim(-lim, lim)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    tail_n = (news.abs() > 3).mean() * 100
    tail_q = (quiet.abs() > 3).mean() * 100
    ax.set_title("News days have fatter tails than quiet days", pad=34)
    subtitle(ax, f"2018–2023, in-coverage days, all 20 tickers. |AR| > 3%: "
                 f"{tail_n:.1f}% of news days vs {tail_q:.1f}% of quiet days.\n"
                 f"Edge bars include all moves beyond ±{lim}%.")
    save(fig, "news_vs_quiet.png")


# ---------------------------------------------------------------------------
# 6. by company
# ---------------------------------------------------------------------------

def fig_by_company():
    d = covered_daily()
    rows = []
    for t in ORDER:
        c = d[d["ticker"] == t]
        news = c.loc[c["has_news"], "ar"].to_numpy()
        quiet = c.loc[~c["has_news"], "ar"].to_numpy()
        r, lo, hi = ratio_with_ci(news, quiet)
        rows.append((t, r, lo, hi, len(quiet)))
    res = pd.DataFrame(rows, columns=["ticker", "ratio", "lo", "hi", "n_quiet"])

    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    y = np.arange(len(res))[::-1]
    weak = res["n_quiet"] < UNRELIABLE_QUIET
    ax.barh(y[~weak], res.loc[~weak, "ratio"], height=0.62, color=NEWS,
            label=f"{UNRELIABLE_QUIET}+ quiet days")
    ax.barh(y[weak], res.loc[weak, "ratio"], height=0.62, color="white",
            edgecolor=NEWS, hatch="////", lw=1,
            label=f"Fewer than {UNRELIABLE_QUIET} quiet days: unreliable")
    ax.errorbar(res["ratio"], y, xerr=[res["ratio"] - res["lo"], res["hi"] - res["ratio"]],
                fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=2)
    ax.axvline(1, color=TEXT, lw=1)
    xmax = res["hi"].max() * 1.05
    for yi, (_, r) in zip(y, res.iterrows()):
        ax.text(xmax + 0.02, yi, f"{r['ratio']:.2f}   n quiet = {r['n_quiet']}",
                va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [f"{t}  ·  {SECTOR_OF[t]}" for t in res["ticker"]])
    ax.set_xlim(0, xmax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("News-day mean |AR| ÷ quiet-day mean |AR|   (1 = no difference)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2)
    ax.set_title("News vs quiet days, company by company", pad=22)
    subtitle(ax, "2018–2023, in-coverage days only. Whiskers: 95% bootstrap CI. "
                 "GICS sector after each ticker.")
    save(fig, "by_company.png")
    return res


# ---------------------------------------------------------------------------
# 7. periods and years
# ---------------------------------------------------------------------------

def fig_periods_years():
    d = covered_daily()
    d = d[d["ticker"].isin(cp.COMPANIES)]
    groups = {
        "period": [(n.split(" ", 1)[1], d["date"].between(a, b)) for n, a, b in cp.PERIODS],
        "year": [(str(y), d["date"].dt.year == y) for y in range(2018, 2024)],
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True,
                             gridspec_kw={"width_ratios": [4, 6]})
    out = {}
    for ax, (kind, labels) in zip(axes, groups.items()):
        res = [(lab, *group_ratio_with_ci(d[m])) for lab, m in labels]
        res = pd.DataFrame(res, columns=["group", "ratio", "lo", "hi", "cos", "n_quiet"])
        out[kind] = res
        x = np.arange(len(res))
        weak = ((res["lo"] <= 1) & (res["hi"] >= 1)).to_numpy()
        res["ci_includes_1"] = weak
        ax.bar(x[~weak], res.loc[~weak, "ratio"], width=0.6, color=NEWS,
               label="95% interval excludes 1")
        ax.bar(x[weak], res.loc[weak, "ratio"], width=0.6, color="white",
               edgecolor=NEWS, hatch="////", lw=1,
               label="95% interval includes 1: no clear difference")
        ax.errorbar(x, res["ratio"], yerr=[res["ratio"] - res["lo"], res["hi"] - res["ratio"]],
                    fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=4)
        ax.axhline(1, color=TEXT, lw=1)
        ax.set_xticks(x, [f"{g}\nquiet: {q}\n{c}/10 cos"
                          for g, q, c in zip(res["group"], res["n_quiet"], res["cos"])],
                      fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title("By period" if kind == "period" else "By calendar year",
                     fontsize=10, pad=6)
    handles, labels = axes[1].get_legend_handles_labels()
    if len(labels) < 2:
        handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.06, -0.08), ncol=2,
               frameon=False)
    axes[0].set_ylabel("News-day mean |AR| ÷ quiet-day mean |AR|")
    axes[0].set_ylim(0, max(r["hi"].max() for r in out.values()) * 1.08)
    fig.suptitle("Did news move stocks more in some periods?", x=0.06, ha="left",
                 fontsize=11, fontweight="bold", y=1.04)
    fig.text(0.06, 0.94, "10 companies with news every year; in-coverage days only. Bar = average "
             "of within-company ratios over companies with ≥10 quiet days;\nwhiskers: 95% "
             "bootstrap CI. Below each bar: quiet days, and how many companies are in the average.",
             color=TEXT_2, fontsize=8.5)
    save(fig, "periods_years.png")
    return out


# ---------------------------------------------------------------------------
# 8. sentiment: good vs bad news
# ---------------------------------------------------------------------------

def sentiment_events():
    """In-sample news days with a day-0 AR, joined to their FinBERT tone."""
    ev = pd.read_parquet(cer.PROCESSED_DIR / "event_returns.parquet")
    ev = ev[ev["in_sample"] & ev["ar_0"].notna()]
    se = pd.read_parquet(SENT_DIR / "event_sentiment.parquet").drop(columns="in_sample")
    df = ev.merge(se, on=["ticker", "event_date"], how="inner", validate="1:1")
    df["tone"] = np.select([df["net_tone"] > 0, df["net_tone"] < 0],
                           ["positive", "negative"], "neutral")
    return df


def tone_gap(g):
    """Day-0 mean AR on positive minus negative days (%), 95% CI with SEs
    clustered by date (within one ticker each date is its own cluster)."""
    d = g[g["tone"].isin(["positive", "negative"])]
    d = d.assign(y=d["ar_0"] * 100, is_pos=(d["tone"] == "positive").astype(float))
    n_pos, n_neg = int(d["is_pos"].sum()), int((1 - d["is_pos"]).sum())
    if min(n_pos, n_neg) < MIN_TONE_DAYS:
        return np.nan, np.nan, np.nan, n_pos, n_neg
    fit = smf.ols("y ~ is_pos", data=d).fit(cov_type="cluster",
                                            cov_kwds={"groups": d["event_date"]})
    lo, hi = fit.conf_int().loc["is_pos"]
    return fit.params["is_pos"], lo, hi, n_pos, n_neg


def gap_bars(ax, pos, res, horizontal=False):
    """Bars of the tone gap; hatched where the 95% CI includes 0."""
    weak = ((res["lo"] <= 0) & (res["hi"] >= 0)).to_numpy()
    bar = ax.barh if horizontal else ax.bar
    size = {"height": 0.62} if horizontal else {"width": 0.6}
    # draw only the kinds present, so the legend never shows an empty entry
    if (~weak).any():
        bar(pos[~weak], res.loc[~weak, "gap"], color=POS, label="95% interval excludes 0",
            **size)
    if weak.any():
        bar(pos[weak], res.loc[weak, "gap"], color="white", edgecolor=POS, hatch="////", lw=1,
            label="95% interval includes 0: no clear difference", **size)
    err = [res["gap"] - res["lo"], res["hi"] - res["gap"]]
    if horizontal:
        ax.errorbar(res["gap"], pos, xerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        ax.axvline(0, color=TEXT, lw=1)
    else:
        ax.errorbar(pos, res["gap"], yerr=err, fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=4)
        ax.axhline(0, color=TEXT, lw=1)
    return weak


def fig_sentiment_by_company():
    df = sentiment_events()
    res = pd.DataFrame([(t, *tone_gap(df[df["ticker"] == t])) for t in ORDER],
                       columns=["ticker", "gap", "lo", "hi", "n_pos", "n_neg"])
    pooled = tone_gap(df)

    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    y = np.arange(len(res))[::-1]
    res["ci_includes_0"] = gap_bars(ax, y, res, horizontal=True)
    ax.axvline(pooled[0], color=TEXT_2, lw=1, ls="--")
    ax.text(pooled[0] + 0.03, y[0] + 0.75, f"All 20 pooled: {pooled[0]:+.2f}", ha="left",
            va="center", fontsize=8, color=TEXT_2)
    xmin = min(res["lo"].min(), 0) - 0.05
    xmax = res["hi"].max() + 0.05
    for yi, (_, r) in zip(y, res.iterrows()):
        ax.text(xmax + 0.03, yi, f"{r['gap']:+.2f}   +{r['n_pos']} / −{r['n_neg']}",
                va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [f"{t}  ·  {SECTOR_OF[t]}" for t in res["ticker"]])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.7, y[0] + 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Day-0 mean AR, positive news days minus negative news days (percentage points)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2)
    ax.set_title("Good news vs bad news, company by company", pad=22)
    subtitle(ax, "2018–2023. Whiskers: 95% CI. Right: the gap, then positive / negative "
                 "news days. Dashed line: all 20 companies pooled.")
    save(fig, "sentiment_by_company.png")
    return res, pooled


def fig_sentiment_periods():
    df = sentiment_events()
    dates = df["event_date"]
    groups = {
        "period": [(n.split(" ", 1)[1], dates.between(a, b)) for n, a, b in cp.PERIODS],
        "year": [(str(y), dates.dt.year == y) for y in range(2018, 2024)],
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True,
                             gridspec_kw={"width_ratios": [4, 6]})
    out = {}
    for ax, (kind, labels) in zip(axes, groups.items()):
        res = pd.DataFrame(
            [(lab, *tone_gap(df[m]), df.loc[m, "ticker"].nunique()) for lab, m in labels],
            columns=["group", "gap", "lo", "hi", "n_pos", "n_neg", "cos"])
        x = np.arange(len(res))
        res["ci_includes_0"] = gap_bars(ax, x, res)
        out[kind] = res
        ax.set_xticks(x, [f"{g}\n+{p:,}\n−{n:,}\n{c}/20 cos"
                          for g, p, n, c in zip(res["group"], res["n_pos"], res["n_neg"],
                                                res["cos"])], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title("By period" if kind == "period" else "By calendar year",
                     fontsize=10, pad=6)
    seen = {}
    for a in axes:
        for h, lab in zip(*a.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(seen.values(), seen.keys(), loc="lower left", bbox_to_anchor=(0.06, -0.12),
               ncol=2, frameon=False)
    axes[0].set_ylabel("Day-0 mean AR, positive minus negative days (pp)")
    axes[0].set_ylim(0, max(r["hi"].max() for r in out.values()) * 1.1)
    fig.suptitle("Did good and bad news move stocks apart more in some periods?", x=0.06,
                 ha="left", fontsize=11, fontweight="bold", y=1.04)
    fig.text(0.06, 0.94, "All 20 companies, pooled; whiskers: 95% CI, SEs clustered by date. "
             "Below each bar: positive / negative news days, and how many companies\nhave news "
             "in that window. News coverage changes over time (see the coverage map), so the "
             "mix of companies differs between bars.", color=TEXT_2, fontsize=8.5)
    save(fig, "sentiment_periods.png")
    return out


def fig_sentiment():
    """Cumulative AR by tone of the news day, and day-0 AR by score quintile."""
    df = sentiment_events()

    offsets = list(cer.EVENT_OFFSETS)
    cols = [f"ar_{cer.off(h)}" for h in offsets]
    tones = [("positive", POS, "Positive news days"),
             ("neutral", NEUTRAL, "Neutral news days"),
             ("negative", NEG, "Negative news days")]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5),
                                 gridspec_kw={"width_ratios": [6, 4]})

    # left: cumulative AR from day -1, starting at 0 the day before
    x = [offsets[0] - 1] + offsets
    out = {}
    for tone, color, name in tones:
        g = df.loc[df["tone"] == tone, cols].dropna() * 100
        cum = g.cumsum(axis=1)
        m = np.r_[0, cum.mean().to_numpy()]
        ci = np.r_[0, 1.96 * cum.std().to_numpy() / np.sqrt(len(cum))]
        out[tone] = m
        ax.fill_between(x, m - ci, m + ci, color=color, alpha=0.15, lw=0)
        ax.plot(x, m, "o-", color=color, lw=2, ms=6, mec="white", mew=1.5)
        # neutral ends near 0: lift its label off the zero line
        ax.text(x[-1] + 0.15, m[-1] + (0.06 if tone == "neutral" else 0),
                f"{name}\n{m[-1]:+.2f}%  (n = {len(cum):,})",
                va="center", fontsize=8.5, color=TEXT)
    ax.axhline(0, color=TEXT, lw=1)
    ax.axvspan(-0.5, 0.5, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.set_xticks(x, ["start"] + [f"day {h:+d}" if h else "day 0" for h in offsets])
    ax.set_xlim(x[0] - 0.3, x[-1] + 2.3)
    ax.set_ylabel("Cumulative abnormal return from day −1 (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("The move happens on day 0, then stops", fontsize=10, pad=6)

    # right: day-0 AR by quintile of the day's mean FinBERT score
    df["q"] = pd.qcut(df["mean_score"], 5, labels=False) + 1
    q = df.groupby("q")["ar_0"].agg(["mean", "std", "size"])
    m = q["mean"] * 100
    ci = 1.96 * q["std"] * 100 / np.sqrt(q["size"])
    colors = [NEG, NEG, NEUTRAL, POS, POS]
    shades = [1.0, 0.55, 1.0, 0.55, 1.0]
    for i, (mi, c, a) in enumerate(zip(m, colors, shades)):
        bx.bar(i + 1, mi, width=0.6, color=c, alpha=a)
    bx.errorbar(q.index, m, yerr=ci, fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=4)
    for i, mi, ci_i in zip(q.index, m, ci):
        off = ci_i + 0.02
        bx.text(i, mi + (off if mi >= 0 else -off), f"{mi:+.2f}%",
                ha="center", va="bottom" if mi >= 0 else "top", fontsize=8, color=TEXT)
    bx.axhline(0, color=TEXT, lw=1)
    lim = (m.abs() + ci).max() * 1.3
    bx.set_ylim(-lim, lim)
    bx.set_xticks(q.index, ["1\nmost\nnegative", "2", "3", "4", "5\nmost\npositive"])
    bx.set_xlabel("Fifth of news days by mean headline score")
    bx.set_ylabel("Day-0 abnormal return (%)")
    bx.grid(axis="x", visible=False)
    bx.set_title("More positive headlines, higher day-0 return", fontsize=10, pad=6)

    fig.suptitle("Good news and bad news: FinBERT headline tone vs abnormal returns",
                 x=0.06, ha="left", fontsize=11, fontweight="bold", y=1.04)
    fig.text(0.06, 0.94, f"2018–2023, {len(df):,} news days, 20 tickers. A day is positive "
             "(negative) if it has more positive (negative) headlines. Bands and whiskers: 95% CI.\n"
             "Day 0 is shaded. Headlines carry a date but no time, so part of the day −1 move "
             "is likely news that broke the day before.", color=TEXT_2, fontsize=8.5)
    save(fig, "sentiment.png")
    return out, m


def main():
    FIG_DIR.mkdir(exist_ok=True)
    fig_coverage_map()
    fig_price_repair()
    fig_aapl_trial()
    m_all, m_iso, quiet, n_iso = fig_priced_in()
    fig_news_vs_quiet()
    res = fig_by_company()
    py = fig_periods_years()
    if (SENT_DIR / "event_sentiment.parquet").exists():
        cum, quint = fig_sentiment()
        sc, pooled = fig_sentiment_by_company()
        sp = fig_sentiment_periods()
        print("\nsentiment cumulative AR:", {k: np.round(v, 3) for k, v in cum.items()})
        print("day-0 AR by quintile:", np.round(quint.to_numpy(), 3))
        print("tone gap pooled:", np.round(pooled, 3))
        print(sc.round(3).to_string(index=False))
        for v in sp.values():
            print(v.round(3).to_string(index=False))

    print("\npriced-in profile (all):", np.round(m_all, 3), "| isolated:",
          np.round(m_iso, 3), f"(n={n_iso}) | quiet {quiet:.3f}")
    print(res.round(2).to_string(index=False))
    for k, v in py.items():
        print(v.round(2).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
