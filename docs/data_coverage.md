# Data and news coverage

[← Back to README](../README.md)

## Sources

| Source | Used for |
|---|---|
| [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) (Dong, Fan & Peng, 2024) | Daily prices (`Stock_price/full_history.zip`) and Nasdaq news headlines (`Stock_news/nasdaq_exteral_data.csv`) |
| [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Daily Fama–French 3 factors and risk-free rate |
| Yahoo Finance (public chart endpoint) | Daily prices for CSCO, BAC and META, where FNSPID's files are missing or end early |
| [FinBERT](https://huggingface.co/ProsusAI/finbert) (`ProsusAI/finbert`, pinned revision `0bc2ac1`) | Headline sentiment: positive / negative / neutral probabilities |

The data files are not included in this repo.

> **Use the original FNSPID repo for news.** The `khaihernlow/fnspid` mirror's `nasdaq_exteral_data.jsonl` is truncated. It covers only tickers A–ARTLW and ends mid-line, so most of this universe has no news in it.

## News-coverage gaps

FNSPID's news collection has holes that no other file in the dataset fills:

- **Two collection rounds.** Coverage looks like FNSPID collected news twice:
  - **One round ends in June 2020.** JPM, BAC, JNJ, PFE, CSCO and META come only from this round.
  - **A later round counts back from 2023.** AAPL, AMZN, NVDA and TSLA go blank from July 2020 for 13 to 22 months, until this second round picks them up again.
  - **No documented cap.** Most tickers end up with roughly 10k headlines, so heavily covered stocks reach back less far. This is a rough pattern in the data, not a documented rule.
- **No help from the second file.** FNSPID's other news file, `All_external.csv`, turns out to be that same batch: 18,197 of its 18,206 matching headlines are already in the Nasdaq file.

![News coverage map](../figures/coverage_map.png)

FNSPID's coverage has gaps. Heavily covered stocks start late, and six tickers stop in mid-2020. Months shown in grey have no headlines and aren't used as quiet days.

## Audit: the gaps are in the source file, not the pipeline

`scripts/audit_news_coverage.py` re-reads the full 23 GB CSV with Python's `csv` module instead of pandas:

- **Same row count.** It finds the same 15,549,299 rows as the pandas build.
- **No malformed rows.** Every row parses correctly, so nothing was skipped.
- **Identical yearly counts.** After the same cleaning, the counts for AAPL, MSFT, AMZN, JPM and PFE match `news_nasdaq_2017_2023.parquet` exactly in every year.
- **The missing years really are empty.** The raw file has zero rows for those tickers in those years, for example AAPL in 2017–2019 and 2021, or JPM and PFE after 2020.

## How the gaps are handled

`in_coverage` marks the months in which a ticker has any headlines. A day outside coverage is unobserved, not quiet, so quiet-day baselines only use covered months.

Before the coverage fix, the news-versus-quiet gap looked much smaller (quiet-day mean |AR| 0.96% against 1.12% on news days), because 11,000+ uncollected days were being counted as quiet.

Exact first and last coverage months per ticker, and the other data issues found and fixed, are in [`governance/issue_log.csv`](../governance/issue_log.csv) (I-06 for the coverage gaps).
