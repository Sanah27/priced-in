# Priced In

**Investigating news-driven abnormal returns in US large caps, 2018 to 2023**

Does a news headline move a stock beyond what the market, size and value factors already explain? Or is the information priced in before anyone can trade on it?

This project pairs financial news headlines with **factor-adjusted abnormal returns** for 20 large-cap US stocks. It's a classic event study: estimate what a stock *should* have returned given the market that day, then measure how far the actual return departed from that.

## Method

For each news event (ticker *i*, event day 0):

1. **Estimation window.** Fit a Fama–French 3-factor model on the 252 trading days from day −262 to day −11:

   $$R_{i} - R_f = \alpha + \beta_{m}(R_m - R_f) + \beta_{s}\,\text{SMB} + \beta_{h}\,\text{HML} + \varepsilon$$

   The 10-day gap before the event window keeps pre-event drift out of the betas.
2. **Event window.** Use those coefficients to predict the expected return on each of days −1 to +4.
3. **Abnormal return.** Abnormal return (AR) = actual return − expected return. The project reports:
   - **AR** for each of days −1 to +4
   - **CAR[0,+1], CAR[−1,+1] and CAR[0,+4]:** cumulative abnormal returns summed over those days

Coefficients come from a 252-day rolling OLS (`statsmodels.RollingOLS`) computed once per ticker, so each event uses the estimate that ends at its own day −11.

The notebook's first version used a simpler design: estimation on the 252 days immediately before the event, an event window of the next 5 days, and AR(1d) plus CAR(5d). The AAPL example below uses that version.

**Timing.** FNSPID headline timestamps carry the date only: 99.7% are stamped exactly 00:00:00 UTC. There's no way to tell whether a story broke before the open, during the session or after the close, so the event window has to include the event date itself as well as the next trading day.

**Per-headline returns** (`scripts/compute_event_returns.py`):
- **Day 0** is the headline's date. Weekend and holiday news rolls forward to the next trading day.
- **Same-day headlines** for a ticker count as one event.
- **Estimation window:** the FF3 model is fitted on [−262, −11], which leaves a gap so pre-event drift doesn't contaminate the betas.
- **Event window:** abnormal returns are reported for each of days −1 to +4, plus CAR[0,+1], CAR[−1,+1] and CAR[0,+4].
- **Quiet days:** the script also computes the abnormal return for every trading day, flagged news or no-news, as the baseline.

### Price-data quirks (handled in the script)

- **Join error.** FNSPID's price files are two downloads joined between 2020-07-02 and 2020-07-06. Older prices aren't adjusted for later splits or dividends, which creates fake one-day crashes (AAPL −75%, TSLA −92%, AMZN and GOOG −95%). Older prices are rescaled by the split factor and the dividend adjustment factor.
- **PFE.** The join date, plus one bad row on 2019-11-18, are set to missing. PFE's 2020 Upjohn spin-off adjustment can't be repaired exactly.
- **Missing or short price files:**
  - NVDA is stored as `nvda.csv`.
  - GOOGL uses GOOG prices, because the GOOGL file stops in April 2020.
  - CSCO's FNSPID file ends in April 2020, BAC's in July 2020, and META has none. These three use Yahoo Finance prices for the whole period (`scripts/fetch_supplementary_prices.py`). Over 1,300+ overlapping days their daily returns match FNSPID's (correlation 1.000).

### News-coverage gaps

FNSPID's news collection has holes that no other file in the dataset fills:

- **Two collection rounds.** Coverage looks like FNSPID collected news twice:
  - **One round ends in June 2020.** JPM, BAC, JNJ, PFE, CSCO and META come only from this round.
  - **A later round counts back from 2023.** AAPL, AMZN, NVDA and TSLA go blank from July 2020 for 13 to 22 months, until this second round picks them up again.
  - **No documented cap.** Most tickers end up with roughly 10k headlines, so heavily covered stocks reach back less far. This is a rough pattern in the data, not a documented rule.
- **No help from the second file.** FNSPID's other news file, `All_external.csv`, turns out to be that same batch: 18,197 of its 18,206 matching headlines are already in the Nasdaq file.

**The gaps are in the source file, not the pipeline.** `scripts/audit_news_coverage.py` re-reads the full 23 GB CSV with Python's `csv` module instead of pandas:
- **Same row count.** It finds the same 15,549,299 rows as the pandas build.
- **No malformed rows.** Every row parses correctly, so nothing was skipped.
- **Identical yearly counts.** After the same cleaning, the counts for AAPL, MSFT, AMZN, JPM and PFE match `news_nasdaq_2017_2023.parquet` exactly in every year.
- **The missing years really are empty.** The raw file has zero rows for those tickers in those years, for example AAPL in 2017–2019 and 2021, or JPM and PFE after 2020.

To handle this, `in_coverage` marks the months in which a ticker has any headlines. A day outside coverage is unobserved, not quiet, so quiet-day baselines only use covered months.

## First look

The sample is 2018–2023, counting only months where the ticker has news coverage. That gives 16,494 news days and 2,285 quiet days.

| | Quiet days | News days |
|---|---:|---:|
| Mean \|AR\| | 0.73% | 1.12% |
| Std. dev. of AR | 1.03% | 1.79% |

The typical abnormal move on a news day is about 53% larger than on a quiet day, and 18 of the 20 tickers show the same pattern individually. The exceptions are AAPL and JPM, which each have only about 30 quiet days in coverage.

Before the coverage fix, the gap looked much smaller (0.96% against 1.12%), because 11,000+ uncollected days were being counted as quiet.

The average AR on news days is close to zero, as you'd expect before headlines are classed as good or bad news (see [Good news and bad news](#good-news-and-bad-news)).

Days −1 to +4 around a news day all move about as much as day 0. That's because news comes in runs: for most tickers the neighbouring days are news days too.

## Good news and bad news

FinBERT scored every distinct headline (94,174): 61% neutral, 20% positive and 18% negative. A news day is **positive** if it has more positive than negative headlines, **negative** if it has more negative ones, and **neutral** otherwise. The sample is the same 16,494 news days as above.

| Mean AR | Negative days (4,865) | Neutral days (5,396) | Positive days (6,233) |
|---|---:|---:|---:|
| Day −1 | −0.04% | −0.00% | +0.08% |
| **Day 0** | **−0.24%** | **−0.00%** | **+0.23%** |
| Days +1 to +4 | +0.07% | +0.03% | +0.01% |

- **The news moves the price on the day itself.** Positive news days beat the factor model by about 0.23%, negative ones fall short by about 0.24%, and neutral days sit at zero (day-0 t-statistics: +9.6 and −8.1). The pattern is steady across score quintiles, from −0.34% in the most negative fifth to +0.25% in the most positive.
- **No drift afterwards.** Over days +1 to +4, positive and negative days differ by −0.06% (t = −0.8), so nothing carries on after day 0. By this measure the news is priced in on the day.
- **A small day −1 effect** (+0.11%, t = 2.9). Headlines carry a date but no time, and news comes in runs, so this most likely reflects stories that broke the day before rather than the market seeing news early.

### Robustness

Positive minus negative news days, mean AR (t-statistic clustered by date):

| | All headlines | Without "mover" headlines | Score relative to the ticker's average |
|---|---:|---:|---:|
| Day −1 | +0.11% (2.9) | +0.09% (2.2) | +0.05% (1.8) |
| **Day 0** | **+0.47% (12.7)** | **+0.41% (10.8)** | **+0.31% (11.2)** |
| Days +1 to +4 | −0.06% (−0.8) | −0.06% (−0.8) | −0.04% (−0.7) |

- **Without "mover" headlines.** Some headlines just report the price move ("Why Nvidia stock just jumped"), which would make tone follow returns rather than the other way round. Dropping titles that match "stock is up/down", "shares rise/fall/jump/…", "today" or "why … stock" removes 6,367 of 118,694 headlines (5.4%), and 84 news days had nothing else left. The day-0 gap only falls from 0.47% to 0.41%. The filter is rough: "today" also catches unrelated titles, and it removes some market-wide headlines.
- **Relative to the ticker's average.** Each day's score minus that ticker's average score, so stocks whose coverage is always upbeat don't drive the result. The gap shrinks to 0.31%, partly because every day is now classed as above or below average, including days only slightly either side. The slope of AR on score is unchanged at about 0.6% per unit of score.

The tables are in `data/processed/sentiment/` (`returns_by_tone.csv`, `returns_by_quintile.csv`, `regression.csv`, `robustness.csv`, `mover_filter.csv`).

## Figures

Generated by `python scripts/make_figures.py` into `figures/`.

**News coverage.** FNSPID's coverage has gaps. Heavily covered stocks start late, and six tickers stop in mid-2020. Months shown in grey have no headlines and aren't used as quiet days.

![News coverage map](figures/coverage_map.png)

**Price-data repair.** FNSPID's price files join two downloads in July 2020, which creates fake crashes. The script rescales older prices so returns are continuous.

![Price-data repair](figures/price_repair.png)

**Apple trial run.** The method on a single event: actual vs Fama–French expected return, with the gap being the abnormal return.

![Apple trial run](figures/aapl_trial.png)

**Is news priced in?** Across all news days, the typical abnormal move is about 1.1% on every day from −1 to +4, well above the 0.73% quiet-day level. The line is flat, with no spike or fade.

The reason is that news arrives in runs: the days around a news day are usually news days too. The 63 news days that follow at least 5 quiet days do show a bump on day 0, but the sample is too small for a firm conclusion.

![Priced in](figures/priced_in.png)

**News vs quiet days.** Day-0 abnormal returns on news days are spread much wider. Moves bigger than 3% happen on 6.7% of news days, against 1.8% of quiet days.

![News vs quiet days](figures/news_vs_quiet.png)

**By company.** Most tickers move more on news days. Hatched bars have fewer than 50 quiet days and shouldn't be relied on, including AAPL (33) and JPM (31), the only two below 1.

![By company](figures/by_company.png)

**By period and year.** The gap between news and quiet days was largest in 2020 and during COVID. Hatched bars are those whose 95% interval includes 1, so there's no clear difference between news and quiet days: the AI boom (0.93–1.65), 2022 (0.94–2.55) and 2023 (0.95–1.87).

These three also rest on few quiet days (87, 39 and 82). Every other period and year has an interval entirely above 1.

![Periods and years](figures/periods_years.png)

**Good news and bad news.** On the left, the cumulative abnormal return from day −1 for positive, neutral and negative news days. Almost all of the move comes by day 0: about +0.30% for positive days and −0.28% for negative days. Positive days then stay flat. Negative days drift back by about 0.1 point over days +2 to +4, but the bands are wide and the change isn't statistically clear. On the right, the day-0 return rises steadily across the five groups of news days sorted by headline score. See [Good news and bad news](#good-news-and-bad-news) for the robustness checks.

![Sentiment](figures/sentiment.png)

**Good news vs bad news, by company.** Each bar is the day-0 gap between positive and negative news days for one company. The gap is positive for all 20 companies and clear for 11 of them. It's largest for TSLA (+2.05 points) and BA (+1.03), and close to zero for the banks (JPM, BAC), the retailers (WMT, COST) and the oil companies (XOM, CVX). Hatched bars are those whose 95% interval includes 0. META rests on only 56 positive or negative days.

![Sentiment by company](figures/sentiment_by_company.png)

**Good news vs bad news, by period and year.** The same gap with all companies pooled. It's clear in every period and every year. It was largest during COVID (+0.72) and in 2020 (+0.66), and smallest between COVID and the AI boom (+0.31) and in 2021 (+0.27). News coverage changes over time, so each bar mixes a different set of companies (10 to 19 of 20).

![Sentiment by period and year](figures/sentiment_periods.png)

**Example.** AAPL, event date 15 Dec 2023:

| Market β | SMB β | HML β | AR(1d) | CAR(5d) |
|---:|---:|---:|---:|---:|
| 1.166 | −0.279 | −0.398 | −1.65% | −2.56% |

## Universe

| GICS sector | Tickers |
|---|---|
| Information Technology | AAPL, MSFT, NVDA, AMD, INTC, CSCO |
| Communication Services | GOOGL\*, META\* |
| Consumer Discretionary | AMZN, TSLA |
| Consumer Staples | WMT, COST |
| Financials | JPM, BAC, GS |
| Energy | XOM, CVX |
| Health Care | JNJ, PFE |
| Industrials | BA |

\* FNSPID files most Alphabet news under GOOG and older Meta news under FB. These are merged into GOOGL and META, and the symbol FNSPID used is kept in `Original_symbol`. Even after merging, META has only 431 headlines, all from 2020, so it's too thin for a reliable per-ticker result.

The analysis covers 2018–2023. Headlines from 2017 are kept only as a look-back buffer, so early-2018 days can be correctly classed as news or no-news days.

## Data

| Source | Used for |
|---|---|
| [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) (Dong, Fan & Peng, 2024) | Daily prices (`Stock_price/full_history.zip`) and Nasdaq news headlines (`Stock_news/nasdaq_exteral_data.csv`) |
| [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Daily Fama–French 3 factors and risk-free rate |
| Yahoo Finance (public chart endpoint) | Daily prices for CSCO, BAC and META, where FNSPID's files are missing or end early |
| [FinBERT](https://huggingface.co/ProsusAI/finbert) (`ProsusAI/finbert`, pinned revision `0bc2ac1`) | Headline sentiment: positive / negative / neutral probabilities |

The data files are not included in this repo.

> **Use the original FNSPID repo for news.** The `khaihernlow/fnspid` mirror's `nasdaq_exteral_data.jsonl` is truncated. It covers only tickers A–ARTLW and ends mid-line, so most of this universe has no news in it.

## Repository layout

```
├── 01_data_and_eda.ipynb          # prices, FF3 factors, event-study functions, news EDA
├── scripts/
│   ├── build_news_dataset.py      # streams + filters FNSPID news CSVs, merges sources
│   ├── fetch_supplementary_prices.py  # Yahoo prices for CSCO, BAC, META
│   ├── compute_event_returns.py   # headline -> trading day, FF3 abnormal returns
│   ├── compare_periods.py         # news vs quiet days by period / year
│   ├── audit_news_coverage.py     # independent csv-module check of FNSPID coverage
│   ├── make_figures.py            # figures/*.png
│   ├── score_sentiment.py         # FinBERT headline scores (runs in .venv-sentiment)
│   └── sentiment_returns.py       # abnormal returns by news tone
├── figures/                       # charts embedded below
├── governance/                    # data dictionary, quality checks, issue log, lineage, policies
├── .venv-sentiment/               # not tracked: isolated torch + transformers env
└── data/                          # not tracked
    ├── raw/Stock_price/full_history.zip
    ├── raw/supplementary_prices/  # CSCO.csv, BAC.csv, META.csv
    ├── raw/ff3_daily.csv          # cached on first run
    └── processed/
        ├── news_nasdaq_2017_2023.parquet   # per-source extracts
        ├── news_external_2017_2023.parquet
        ├── news_2017_2023.parquet          # combined, de-duplicated
        ├── event_returns.parquet           # one row per (ticker, news day)
        ├── headline_returns.parquet        # one row per headline
        ├── daily_abnormal_returns.parquet  # every trading day, has_news flag
        ├── period_comparison/              # compare_periods.py tables
        ├── audit/                          # audit_news_coverage.py results
        └── sentiment/                      # title, headline and news-day scores; tone tables
```

## Setup

Python 3.11. Install the dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels pyarrow huggingface_hub
```

**1. Price data (≈590 MB).** Download it into `data/raw/`:

```bash
huggingface-cli download Zihan1004/FNSPID Stock_price/full_history.zip \
    --repo-type dataset --local-dir data/raw
```

**2. News headlines.** Build the filtered news files:

```bash
python scripts/build_news_dataset.py --source nasdaq     # 23 GB, ~30-45 min
python scripts/build_news_dataset.py --source external   # 5.7 GB, ~15 min
python scripts/build_news_dataset.py --combine
```

The script streams each news CSV over HTTP and keeps only the 20 tickers for 2017–2023. It saves date, title, ticker (plus `Original_symbol`), URL, publisher, `Source` and `Text_snippet`, which is the first 500 characters of the article, ready for later sentiment work. The outputs are small parquet files in `data/processed/`, and the raw CSVs are never written to disk. A dropped connection resumes from the same byte.

`--combine` merges the two sources and keeps one copy of each headline. The external file adds almost nothing at present, so this step is mainly for completeness.

**Extra prices.** Download them with:

```bash
python scripts/fetch_supplementary_prices.py
```

This gets CSCO, BAC and META prices from Yahoo and checks them against FNSPID before saving.

**3. Abnormal returns.** Compute them with:

```bash
python scripts/compute_event_returns.py
```

This takes about 1.5 minutes. On its first run it downloads the Fama–French factors and caches them in `data/raw/ff3_daily.csv`.

**4. Periods and figures.** Run:

```bash
python scripts/compare_periods.py
python scripts/make_figures.py
```

**5. Headline sentiment.** FinBERT needs `torch` and `transformers`. Current `transformers` requires `huggingface_hub` 2.x, which conflicts with packages that need 1.x (such as `datasets` 4.x). So scoring runs in its own virtual environment inside the project:

```bash
python -m venv .venv-sentiment
.venv-sentiment/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-sentiment/Scripts/python -m pip install transformers pandas pyarrow
.venv-sentiment/Scripts/python scripts/score_sentiment.py   # ~85 min on 10 CPU threads
python scripts/sentiment_returns.py                         # main environment
```

On Linux or macOS, use `.venv-sentiment/bin/python` instead.

`score_sentiment.py` does the following:
- Scores each distinct headline once.
- Saves progress as it goes, so an interrupted run can resume.
- Records the model revision and library versions in `data/processed/sentiment/run_info.json`.

For each headline, the score is P(positive) − P(negative), from −1 to +1. A news day's **tone** is the sign of (positive headlines − negative headlines).

`sentiment_returns.py` reports mean abnormal returns by tone and by score quintile on days −1 to +4, plus a regression of AR on score with standard errors clustered by date. It also runs the two robustness versions (without mover headlines; score relative to the ticker's average).

**6. Run the notebook.** Open `01_data_and_eda.ipynb`. First update `PROJECT_ROOT` in the price-loading cell to point at your clone.

## Governance

[`governance/`](governance/) documents the data and checks it. Everything in it is built from what the pipeline actually does and the problems found along the way.

| File | What it is |
|---|---|
| [`data_dictionary.csv`](governance/data_dictionary.csv) | Every field in the news, price, factor, returns and sentiment datasets: type, meaning, source, allowed values or observed range, and whether it can be null (with the reason). |
| [`quality_checks.py`](governance/quality_checks.py) | 31 completeness, uniqueness, validity and consistency checks on the real `data/` files. Writes `quality_scorecard.csv`. |
| [`quality_scorecard.csv`](governance/quality_scorecard.csv) | One row per check: dataset, dimension, rows tested and passed, pass rate (0–1), status. |
| [`issue_log.csv`](governance/issue_log.csv) | 14 data issues: how each was found, its root cause, the fix, status, and the file or commit. |
| [`lineage.md`](governance/lineage.md) | Diagram and table showing how the raw FNSPID, Yahoo, Fama–French and FinBERT inputs flow through each script to the results. |
| [`classification_retention.md`](governance/classification_retention.md) | Sensitivity, licences (FNSPID, Yahoo, FinBERT), access and retention. These are project policies, not formal regulatory compliance. |

Latest run: 24 checks pass and 7 fail on rows for documented reasons (status KNOWN, linked to an issue), with no unexpected failures. The largest known gaps are date-only timestamps (I-10) and FNSPID's news-coverage holes (I-06). Run it with `python governance/quality_checks.py`; it exits with code 1 if any check fails unexpectedly.

## Quality dashboard

A Power BI page built from `quality_scorecard.csv` and `issue_log.csv`. It shows the overall pass rate, the number of checks, pass rate by quality dimension, a table of checks with failing rows, a dataset slicer, and issues by status. Open [`governance/powerbi/QualityDashboard.pbip`](governance/powerbi/QualityDashboard.pbip) in Power BI Desktop for the ready-made page. First set the `ProjectFolder` parameter (**Home → Transform data → Edit parameters**) to the folder you cloned this repo into; it ships as the placeholder `C:\path\to\priced-in`. Then press **Refresh**. [`governance/powerbi_steps.md`](governance/powerbi_steps.md) has the steps to open it or rebuild it from scratch, and the DAX measures.

![Quality dashboard](governance/quality_dashboard.png)

## Status

- [x] Price loading, return calculations, market-adjusted returns
- [x] FF3 estimation and event-window abnormal returns (single and rolling)
- [x] Full-coverage news extraction pipeline
- [x] Map headline dates to trading days (date-only timestamps; weekend and holiday news rolls forward)
- [x] Compute AR / CAR for every headline, plus a daily no-news baseline
- [x] Fill price gaps (CSCO, BAC, META) and flag news-coverage holes (`in_coverage`)
- [x] Compare news and quiet days within each ticker (covered months only)
- [x] Period comparison (COVID, AI boom, calendar years) and figures
- [x] Audit: the news gaps are in FNSPID's source file, not the pipeline
- [x] Sign the news: FinBERT headline scoring and directional ARs, with robustness checks
- [x] Governance: data dictionary, quality checks and scorecard, issue log, lineage, data policies
- [ ] Power BI quality dashboard (steps in `governance/powerbi_steps.md`)
- [ ] Aggregate analysis: do abnormal returns differ by ticker, publisher or headline type?

**Not planned:** filling the news-coverage holes from a non-FNSPID source. Mixing in a second news feed with different publishers and timing would make news days inconsistent across tickers and years, so the holes are flagged (`in_coverage`) instead.

## Citation

FNSPID is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Non-commercial use only.

```bibtex
@misc{dong2024fnspid,
  title={FNSPID: A Comprehensive Financial News Dataset in Time Series},
  author={Zihan Dong and Xinyu Fan and Zhiyuan Peng},
  year={2024},
  eprint={2402.06698},
  archivePrefix={arXiv},
  primaryClass={q-fin.ST}
}
```
