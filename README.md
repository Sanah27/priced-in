# Priced In

**Investigating news-driven abnormal returns in US large caps, 2018 to 2023**

[Key findings](#key-findings) · [Method](#method-in-brief) · [Data](#data) · [Limitations](#limitations) · [Governance](#governance) · [Quick start](#quick-start)

Does a news headline move a stock beyond what the market, size and value factors already explain? Or is the information priced in before anyone can trade on it?

Read the full research write-up: [Priced In: How much does the news really move stocks?](https://medium.com/@sanah_27/priced-in-how-much-does-the-news-really-move-stocks-ce19c094f566)

An empirical study of **118,807 financial headlines** collected for **20 US large-cap companies** across **eight GICS sectors**, 2018 to 2023. After removing duplicates across FNSPID's two news files and matching each headline to a trading day, **118,694** are used in the analysis.

## Key findings

- **News days move about 53% more.** The typical abnormal move, measured as the mean absolute abnormal return (|AR|), is 1.12% on news days against 0.73% on quiet days. The comparison covers 16,494 news days and 2,285 quiet days in months with news coverage, and 18 of the 20 stocks show the same pattern.
- **Positive minus negative news days: a gap of 0.46 percentage points on day 0** (t = 12.7). The average abnormal return is about +0.23% on positive news days and about −0.24% on negative ones.
- **No detectable drift afterwards.** Over days +1 to +4 the gap is −0.06 percentage points (t = −0.8): no statistically significant continuation was detected over the following four trading days.
- **The effect changes over time.** News days moved about 61% more than quiet days during COVID, the largest of any period, but only about 12% more in the AI boom, which isn't clearly different from quiet days (that period rests on 87 quiet days).
- **A small day −1 effect** (+0.11 percentage points, t = 2.9). Headlines carry a date but no time, so this may reflect timestamp ambiguity or news reported after the price had already moved.

![Priced in](figures/priced_in.png)

![Sentiment](figures/sentiment.png)

All tables, figures and robustness checks: [docs/results.md](docs/results.md).

## Method in brief

1. For each news day, fit a Fama–French 3-factor model on the 252 trading days from day −262 to day −11. The gap keeps pre-event drift out of the betas.
2. Use the model's prediction as the expected return on each of days −1 to +4.
3. Abnormal return = actual return − expected return.
4. Apply the same calculation to every trading day, so news days can be compared with a baseline of quiet (no-news) days in the same covered months.
5. Score headlines positive, negative or neutral with FinBERT to sign the news.

Full method and price-data fixes: [docs/method.md](docs/method.md).

## Data

- [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) (Dong, Fan & Peng, 2024): news headlines and daily prices
- [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): daily Fama–French factors
- Yahoo Finance: prices for CSCO, BAC and META, where FNSPID's files are missing or end early
- [FinBERT](https://huggingface.co/ProsusAI/finbert) (`ProsusAI/finbert`, pinned revision `0bc2ac1`): headline sentiment

## Limitations

- **Coverage gaps.** FNSPID's news has gaps: for example, AAPL has no news before 2020, and JPM, BAC, JNJ, PFE, CSCO and META stop in mid-2020. Details and the coverage audit: [docs/data_coverage.md](docs/data_coverage.md).
- **Date-only timestamps.** 99.7% of headline timestamps are date only. Date-only headlines can't establish the precise timing of a move, or that the news caused it.

## Governance

[`governance/`](governance/) holds a data dictionary, 31 automated data quality checks with a scorecard (24 passed, and 7 identified known, documented data limitations), a 14-item issue log, data lineage and data-handling policies. The Power BI dashboard is [`governance/powerbi/QualityDashboard.pbip`](governance/powerbi/QualityDashboard.pbip); set its `ProjectFolder` parameter to your clone before refreshing ([steps](governance/powerbi_steps.md)).

![Quality dashboard](governance/quality_dashboard.png)

## Repository layout

```
├── 01_data_and_eda.ipynb   # exploration notebook
├── scripts/                # pipeline: news, prices, returns, sentiment, figures
├── figures/                # charts
├── governance/             # data dictionary, quality checks, issue log, lineage, policies, Power BI
├── docs/                   # method, data coverage, results, setup
└── data/                   # not tracked; built by the scripts
```

## Quick start

Python 3.11, in five steps. Full setup, including the separate FinBERT environment: [docs/setup.md](docs/setup.md).

```bash
# 1. Prices (~590 MB)
huggingface-cli download Zihan1004/FNSPID Stock_price/full_history.zip --repo-type dataset --local-dir data/raw
# 2. News: streams the FNSPID CSVs, keeps the 20 tickers, writes small parquet files
python scripts/build_news_dataset.py --source nasdaq
python scripts/build_news_dataset.py --source external
python scripts/build_news_dataset.py --combine
# 3. Missing prices from Yahoo, then abnormal returns
python scripts/fetch_supplementary_prices.py
python scripts/compute_event_returns.py
# 4. Sentiment (in .venv-sentiment), then returns by news tone
.venv-sentiment/Scripts/python scripts/score_sentiment.py
python scripts/sentiment_returns.py
# 5. Periods, figures and quality checks
python scripts/compare_periods.py
python scripts/make_figures.py
python governance/quality_checks.py
```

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
