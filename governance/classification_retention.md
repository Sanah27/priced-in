# Data classification, licensing, access and retention

> **These are project policies for a personal research project, not formal regulatory compliance.** Nothing here is legal advice. No GDPR, CCPA, SOC 2 or similar assessment has been done. The licence notes record what each source states as of December 2026; check the source before any new use.

## Classification levels

| Level | Meaning in this project |
|---|---|
| **Public** | Can be in the public GitHub repository. |
| **Internal** | Kept on the project owner's machine; may be regenerated from sources; not published. |
| **Restricted** | Kept local, never committed or shared: secrets, or third-party content whose licence does not allow redistribution. |

## Datasets

| Data | Where it lives | Class | Why | Personal data |
|---|---|---|---|---|
| FNSPID news extracts: titles, URLs, 500-character snippets (`news_*.parquet`, `headline_returns.parquet`, `sentiment/headline_sentiment.parquet`, `sentiment/title_scores.parquet`) | `data/processed/` | Restricted | Third-party article text; FNSPID's licence terms (below) and the publishers' copyright | The `Publisher` field mostly holds author bylines, i.e. journalists' names. These are publicly published, so low sensitivity, but they are personal data and are not republished. |
| FNSPID prices (`full_history.zip`, 590 MB) | `data/raw/Stock_price/` | Internal | Licensed with the dataset; not redistributed | none |
| Yahoo prices for CSCO, BAC, META | `data/raw/supplementary_prices/` | Internal | Fetched from Yahoo's public chart endpoint for this research; not redistributed | none |
| Fama–French factors (`ff3_daily.csv`) | `data/raw/` | Internal | Freely downloadable; cached copy only | none |
| Derived returns and sentiment scores (`event_returns`, `daily_abnormal_returns`, `event_sentiment` and the summary CSVs) | `data/processed/` | Internal | Can be rebuilt from the sources; row-level files are not published | none |
| Aggregated results: figures, README tables, these governance files (counts and statistics, no article text) | repository | Public | Aggregates only | none |
| API credentials (`.env`, Alpaca keys) | project root | Restricted | Secrets | account identifiers |

The repository's `.gitignore` excludes `data/`, `.env` and the virtual environments. A scan of the full git history before the repository was made public found no committed keys, tokens or data files.

## Licensing

| Source | What it states | How the project uses it |
|---|---|---|
| **FNSPID** (news and prices; Dong, Fan and Peng, KDD 2024) | The GitHub repository's LICENSE file is **CC BY-NC 4.0** (attribution, non-commercial). Its README has a "Prohibition of Commercial Use" section, and a note dated 2025-07-24 says the authors are ending maintenance and that commercial and research rights are "released". The Hugging Face dataset card lists no licence. The underlying articles belong to their publishers. | Non-commercial research, with FNSPID cited (see README Citation). Article text and the extracted files are not redistributed. Given the conflicting statements, the project follows the stricter terms: non-commercial use. |
| **Yahoo Finance** prices | No licence is published with the chart endpoint; use falls under Yahoo's terms of service, which were not reviewed in detail for this project. | Used only to fill three missing price series for this research, checked against FNSPID. Not redistributed. |
| **Kenneth R. French Data Library** (FF3 factors) | Freely available for download from the library's website. | Cached locally; cite the library when publishing results. |
| **FinBERT** (`ProsusAI/finbert`, revision `0bc2ac1`) | The model card on Hugging Face lists **CC BY-NC-SA 4.0** (non-commercial, share-alike). The separate ProsusAI/finBERT GitHub code repository is Apache-2.0. | Model weights are downloaded at run time and not stored in the repository. Scores are used for non-commercial research. Share-alike may apply to anything derived from the model itself. |

**Bottom line:** every licence above allows non-commercial research. The project should not be used commercially without re-checking FNSPID and FinBERT terms and getting permission where needed.

## Access

| Who | Can access |
|---|---|
| Project owner | Everything, on their own computer. The project folder sits inside a OneDrive-synced folder, so `data/` and `.env` are also in the owner's OneDrive account. |
| Anyone (public GitHub repository) | Code, README, figures, `governance/` files. No data files, article text or keys. |
| Anyone a secret was shared with | Any key that has left `.env`, for example pasted into a chat, email or document, counts as exposed and should be rotated. The Alpaca paper-trading keys fall in this group. |

## Retention

| Data | Keep | Then |
|---|---|---|
| Raw FNSPID price zip, Yahoo price CSVs, FF3 cache | Until the project is finished and its results are written up | Delete. All can be downloaded again (sources and versions are in the README and `run_info.json`). |
| Processed news and returns parquets | Same as above | Delete; rebuild with the Setup commands (the news stream takes about 30–45 minutes; FinBERT scoring about 85 minutes). |
| Sentiment outputs | Same as above | Delete, keeping `run_info.json` with the model revision so the scores can be reproduced. |
| Governance outputs (scorecard, issue log, dictionary) | For as long as the repository exists | Regenerate the scorecard whenever data changes. |
| `.env` credentials | Only while an API is in use | Revoke the keys at the provider, then delete the file. Keys exposed outside `.env` should be rotated immediately. |
| Trial pulls (`data/raw/alpaca_news_trial/`) | Not needed (both files are empty) | Delete. |

Nothing in the raw 23 GB FNSPID news files is retained: they are streamed and filtered in memory (I-05).
