# Data lineage

This page traces how raw FNSPID, Yahoo, Fama–French and FinBERT inputs become the results in the README. It names every script, what it reads, what it writes, and the issues from [issue_log.csv](issue_log.csv) that each step handles.

All data lives under `data/`, which git ignores. Only code, figures and these governance files are in the repository.

## Diagram

```mermaid
flowchart TD
    subgraph Sources["External sources"]
        N1["FNSPID news CSV, 23.2 GB<br/>nasdaq_exteral_data.csv<br/>(Hugging Face, streamed)"]
        N2["FNSPID news CSV, 5.7 GB<br/>All_external.csv<br/>(Hugging Face, streamed)"]
        P1["FNSPID prices<br/>Stock_price/full_history.zip"]
        P2["Yahoo Finance chart endpoint<br/>CSCO, BAC, META"]
        F1["Kenneth R. French Data Library<br/>FF3 daily factors"]
        M1["FinBERT model<br/>ProsusAI/finbert, rev 0bc2ac1"]
    end

    N1 --> B["build_news_dataset.py<br/>--source nasdaq / external"]
    N2 --> B
    B --> NS["news_nasdaq_2017_2023.parquet<br/>news_external_2017_2023.parquet"]
    NS --> C["build_news_dataset.py --combine"]
    C --> NEWS["news_2017_2023.parquet<br/>124,638 headlines"]

    P2 --> Y["fetch_supplementary_prices.py"]
    P1 --> Y
    Y --> SP["raw/supplementary_prices/*.csv"]

    NEWS --> R["compute_event_returns.py"]
    P1 --> R
    SP --> R
    F1 --> R
    R --> FF["raw/ff3_daily.csv (cache)"]
    R --> EV["event_returns.parquet"]
    R --> HR["headline_returns.parquet"]
    R --> DA["daily_abnormal_returns.parquet"]

    NEWS --> S["score_sentiment.py<br/>(.venv-sentiment)"]
    HR --> S
    M1 --> S
    S --> TS["sentiment/title_scores,<br/>headline_sentiment,<br/>event_sentiment.parquet"]

    EV --> SR["sentiment_returns.py"]
    TS --> SR
    SR --> SRT["sentiment/*.csv tables"]

    DA --> CP["compare_periods.py"]
    P1 --> CP
    F1 --> CP
    CP --> CPT["period_comparison/*.csv"]

    NEWS --> MF["make_figures.py"]
    DA --> MF
    EV --> MF
    TS --> MF
    MF --> FIG["figures/*.png"]

    SRT --> RD["README results"]
    CPT --> RD
    FIG --> RD

    N1 -. independent check .-> AU["audit_news_coverage.py"]
    NEWS -. compare .-> AU
    AU -.-> AUO["audit/*.csv, summary.json"]

    NEWS -. checks .-> QC["governance/quality_checks.py"]
    DA -. checks .-> QC
    TS -. checks .-> QC
    QC -.-> QCO["governance/quality_scorecard.csv"]
```

Solid arrows are the pipeline. Dotted arrows are checks that read the data but never change it.

## Steps

| # | Script | Reads | Writes | Issues handled |
|---|---|---|---|---|
| 1 | `scripts/build_news_dataset.py --source nasdaq` and `--source external` | FNSPID news CSVs, streamed over HTTP from `Zihan1004/FNSPID` with a resumable byte-offset reader; read in chunks with lines that fail to parse skipped; never saved to disk | `data/processed/news_nasdaq_2017_2023.parquet`, `news_external_2017_2023.parquet` | I-05 (truncated mirror), I-01 (GOOG to GOOGL, FB to META) |
| 2 | `scripts/build_news_dataset.py --combine` | both per-source parquets | `data/processed/news_2017_2023.parquet` (one row per headline) | I-13 (headlines duplicated across the two files) |
| 3 | `scripts/fetch_supplementary_prices.py` | Yahoo chart endpoint; FNSPID `full_history.zip` for the overlap check | `data/raw/supplementary_prices/{CSCO,BAC,META}.csv` | I-03 (missing or short price files) |
| 4 | `scripts/compute_event_returns.py` | news parquet; FNSPID `full_history.zip`; supplementary prices; FF3 factors (downloaded once, cached to `data/raw/ff3_daily.csv`) | `event_returns.parquet`, `headline_returns.parquet`, `daily_abnormal_returns.parquet` | I-02 (July 2020 join), I-07 (GOOGL and NVDA files), I-08 (bad PFE returns), I-04 (coverage flag), I-10 (date-only timestamps) |
| 5 | `scripts/score_sentiment.py` (runs in `.venv-sentiment`) | news parquet; `headline_returns.parquet`; FinBERT weights from Hugging Face (pinned revision) | `data/processed/sentiment/title_scores.parquet`, `headline_sentiment.parquet`, `event_sentiment.parquet`, `run_info.json` | none |
| 6 | `scripts/sentiment_returns.py` | `event_returns.parquet`; `sentiment/event_sentiment.parquet`; `sentiment/headline_sentiment.parquet` | `data/processed/sentiment/returns_by_tone.csv`, `returns_by_quintile.csv`, `regression.csv`, `robustness.csv`, `mover_filter.csv` | none |
| 7 | `scripts/compare_periods.py` | `daily_abnormal_returns.parquet`; prices and factors through step 4's loaders | `data/processed/period_comparison/per_company.csv`, `summary.csv` | relies on I-04 |
| 8 | `scripts/make_figures.py` | news parquet, `daily_abnormal_returns`, `event_returns`, `sentiment/event_sentiment`; raw TSLA and AAPL prices and factors for the price-repair and Apple-example charts | `figures/*.png` (embedded in the README) | I-09 (consistent news-day sample) |
| — | `scripts/audit_news_coverage.py` (check) | the 23 GB Nasdaq news CSV, streamed and read with Python's `csv` module; news parquet | `data/processed/audit/coverage_by_year.csv`, `bad_rows.csv`, `summary.json` | confirmed I-06 is FNSPID's, not the pipeline's |
| — | `governance/quality_checks.py` (check) | all processed datasets, raw prices, FF3 | `governance/quality_scorecard.csv` | found I-11, I-12, I-14 |
| — | `01_data_and_eda.ipynb` | news parquet and the three returns parquets | nothing (exploration only) | — |

Run order: 1 → 2 → 3 → 4, then 5 → 6, and 7 and 8 in any order. Step 8 needs step 5 for the sentiment charts; it skips them if the sentiment files are missing. The README's Setup section gives the commands.

## Key transformations

- **Headline to news day.** FNSPID timestamps are UTC and almost all are date only (I-10). Day 0 is the headline's date, rolled forward to the next trading day. The few headlines with a real time that falls at or after 16:00 New York time move to the next day. All headlines for one ticker on one day form a single news day.
- **Prices to returns.** Daily simple returns of `adj close`. FNSPID files are first put on a single adjustment basis (I-02), and the PFE rows known to be bad are nulled (I-08).
- **Abnormal returns.** Fama–French 3-factor OLS on 252 trading days ending 11 days before the news day. The abnormal return is the actual return minus the predicted return, for days −1 to +4, plus cumulative sums.
- **Quiet days.** Trading days without news, counted only in months where the ticker has at least one headline (I-04, I-06).
- **Sentiment.** Each distinct title is scored once. Score = P(positive) − P(negative). A news day's tone is the sign of (positive − negative headlines) ÷ headlines.
