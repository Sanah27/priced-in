# Setup

[← Back to README](../README.md)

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

## Repository layout (full)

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
├── figures/                       # charts used in the README and docs/results.md
├── governance/                    # data dictionary, quality checks, issue log, lineage, policies
├── docs/                          # method, data coverage, results, setup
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

## Governance and quality dashboard

[`governance/`](../governance/) documents the data and checks it. Everything in it is built from what the pipeline actually does and the problems found along the way.

| File | What it is |
|---|---|
| [`data_dictionary.csv`](../governance/data_dictionary.csv) | Every field in the news, price, factor, returns and sentiment datasets: type, meaning, source, allowed values or observed range, and whether it can be null (with the reason). |
| [`quality_checks.py`](../governance/quality_checks.py) | 31 completeness, uniqueness, validity and consistency checks on the real `data/` files. Writes `quality_scorecard.csv`. |
| [`quality_scorecard.csv`](../governance/quality_scorecard.csv) | One row per check: dataset, dimension, rows tested and passed, pass rate (0–1), status. |
| [`issue_log.csv`](../governance/issue_log.csv) | 14 data issues: how each was found, its root cause, the fix, status, and the file or commit. |
| [`lineage.md`](../governance/lineage.md) | Diagram and table showing how the raw FNSPID, Yahoo, Fama–French and FinBERT inputs flow through each script to the results. |
| [`classification_retention.md`](../governance/classification_retention.md) | Sensitivity, licences (FNSPID, Yahoo, FinBERT), access and retention. These are project policies, not formal regulatory compliance. |

Latest run: 24 checks pass and 7 fail on rows for documented reasons (status KNOWN, linked to an issue), with no unexpected failures. The largest known gaps are date-only timestamps (I-10) and FNSPID's news-coverage holes (I-06). Run it with `python governance/quality_checks.py`; it exits with code 1 if any check fails unexpectedly.

**Quality dashboard.** A Power BI page built from `quality_scorecard.csv` and `issue_log.csv`. It shows the number of checks passed, known (explained) and failed, the date of the last run, the average check pass rate by quality dimension, a table of checks with failing rows and their root causes, a dataset slicer, and issues by status. Open [`governance/powerbi/QualityDashboard.pbip`](../governance/powerbi/QualityDashboard.pbip) in Power BI Desktop for the ready-made page. First set the `ProjectFolder` parameter (**Home → Transform data → Edit parameters**) to the folder you cloned this repo into; it ships as the placeholder `C:\path\to\priced-in`. Then press **Refresh**. [`governance/powerbi_steps.md`](../governance/powerbi_steps.md) has the steps to open it or rebuild it from scratch, and the DAX measures.
