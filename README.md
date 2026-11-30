# Priced In

**News-driven abnormal returns in US large caps, 2018 to 2023**

Does a news headline move a stock beyond what the market, size and value factors already explain? Or is the information priced in before anyone can trade on it?

This project pairs financial news headlines with **factor-adjusted abnormal returns** for 20 large-cap US stocks. It's a classic event study: estimate what a stock *should* have returned given the market that day, then measure how far the actual return departed from that.

## Method

For each news event (ticker *i*, date *t*):

1. **Estimation window.** Fit a Fama–French 3-factor model on the 252 trading days before the event:

   $$R_{i} - R_f = \alpha + \beta_{m}(R_m - R_f) + \beta_{s}\,\text{SMB} + \beta_{h}\,\text{HML} + \varepsilon$$

2. **Event window.** Use those pre-event coefficients to predict the expected return on each of the next 5 trading days.
3. **Abnormal return.** Abnormal return (AR) = actual return − expected return. The project reports:
   - **AR(1d):** the abnormal return on the first trading day after the event
   - **CAR(5d):** the cumulative abnormal return, summed over the 5-day window

Coefficients come from a 252-day rolling OLS (`statsmodels.RollingOLS`) computed once per ticker. Each event then uses the most recent estimate made strictly before the event date, so nothing from the event window leaks into the model.

**Timing.** FNSPID headline timestamps carry the date only: 99.7% are stamped exactly 00:00:00 UTC. There's no way to tell whether a story broke before the open, during the session or after the close, so the event window has to include the event date itself as well as the next trading day.

**Example.** AAPL, event date 15 Dec 2023:

| Market β | SMB β | HML β | AR(1d) | CAR(5d) |
|---:|---:|---:|---:|---:|
| 1.166 | −0.279 | −0.398 | −1.65% | −2.56% |

## Universe

| Sector | Tickers |
|---|---|
| Tech | AAPL, MSFT, NVDA, AMZN, GOOGL\*, META\*, TSLA, AMD, INTC, CSCO |
| Financials | JPM, BAC, GS |
| Energy | XOM, CVX |
| Healthcare | JNJ, PFE |
| Consumer | WMT, COST |
| Industrials | BA |

\* FNSPID files most Alphabet news under GOOG and older Meta news under FB. These are merged into GOOGL and META, and the symbol FNSPID used is kept in `Original_symbol`. Even after merging, META has only 431 headlines, all from 2020, so it's too thin for a reliable per-ticker result.

The analysis covers 2018–2023. Headlines from 2017 are kept only as a look-back buffer, so early-2018 days can be correctly classed as news or no-news days.

## Data

| Source | Used for |
|---|---|
| [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) (Dong, Fan & Peng, 2024) | Daily prices (`Stock_price/full_history.zip`) and Nasdaq news headlines (`Stock_news/nasdaq_exteral_data.csv`) |
| [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Daily Fama–French 3 factors and risk-free rate |

The data files are not included in this repo.

> **Use the original FNSPID repo for news.** The `khaihernlow/fnspid` mirror's `nasdaq_exteral_data.jsonl` is truncated. It covers only tickers A–ARTLW and ends mid-line, so most of this universe has no news in it.

## Repository layout

```
├── 01_data_and_eda.ipynb          # prices, FF3 factors, event-study functions, news EDA
├── scripts/
│   └── build_news_dataset.py      # streams + filters the 23 GB FNSPID news CSV
└── data/                          # not tracked
    ├── raw/Stock_price/full_history.zip
    └── processed/news_2017_2023.parquet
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

**2. News headlines.** Build the filtered news file:

```bash
python scripts/build_news_dataset.py
```

The script streams the full 23 GB news CSV over HTTP and keeps only the 20 tickers for 2017–2023. It saves date, title, ticker (plus `Original_symbol`), URL, publisher and `Text_snippet`, which is the first 500 characters of the article, ready for later sentiment work. The output is a small parquet file in `data/processed/`, and the raw CSV is never written to disk. A dropped connection resumes from the same byte. A full pass takes about 30 minutes at ~13 MB/s.

**3. Fama–French factors.** The notebook downloads these from the Kenneth French site when it runs.

**4. Run the notebook.** Open `01_data_and_eda.ipynb`. First update `PROJECT_ROOT` in the price-loading cell to point at your clone.

## Status

- [x] Price loading, return calculations, market-adjusted returns
- [x] FF3 estimation and event-window abnormal returns (single and rolling)
- [x] Full-coverage news extraction pipeline
- [ ] Map headline dates to trading days (date-only timestamps; weekend and holiday news rolls forward)
- [ ] Compute AR / CAR for every headline
- [ ] Aggregate analysis: do abnormal returns differ by ticker, publisher, headline type or sentiment?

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
