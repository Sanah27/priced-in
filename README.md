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
  - META uses FB prices, which end in July 2020.
  - CSCO prices end in April 2020 and BAC in July 2020, so news after those dates is dropped.

## First look

Across 2018–2023 there are 16,453 ticker news days and 11,007 no-news days.

| | No news | News |
|---|---:|---:|
| Mean \|AR\| | 0.96% | 1.12% |
| Std. dev. of AR | 1.49% | 1.79% |

News days carry about 44% more abnormal-return variance. The average AR on news days is close to zero, as you'd expect before headlines are classed as good or bad news. Day −1 moves about as much as day 0, which fits date-only timestamps.

News coverage is uneven: some tickers have news on nearly every trading day, while others have only a few years of coverage. So the no-news group isn't a random sample yet, and this comparison should be repeated within each ticker.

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
│   ├── build_news_dataset.py      # streams + filters the 23 GB FNSPID news CSV
│   └── compute_event_returns.py   # headline -> trading day, FF3 abnormal returns
└── data/                          # not tracked
    ├── raw/Stock_price/full_history.zip
    ├── raw/ff3_daily.csv          # cached on first run
    └── processed/
        ├── news_2017_2023.parquet
        ├── event_returns.parquet           # one row per (ticker, news day)
        ├── headline_returns.parquet        # one row per headline
        └── daily_abnormal_returns.parquet  # every trading day, has_news flag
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

**3. Abnormal returns.** Compute them with:

```bash
python scripts/compute_event_returns.py
```

This takes about 1.5 minutes. On its first run it downloads the Fama–French factors and caches them in `data/raw/ff3_daily.csv`.

**4. Run the notebook.** Open `01_data_and_eda.ipynb`. First update `PROJECT_ROOT` in the price-loading cell to point at your clone.

## Status

- [x] Price loading, return calculations, market-adjusted returns
- [x] FF3 estimation and event-window abnormal returns (single and rolling)
- [x] Full-coverage news extraction pipeline
- [x] Map headline dates to trading days (date-only timestamps; weekend and holiday news rolls forward)
- [x] Compute AR / CAR for every headline, plus a daily no-news baseline
- [ ] Compare news and quiet days within each ticker and year (coverage is uneven)
- [ ] Sign the news (headline sentiment) and test directional ARs
- [ ] Aggregate analysis: do abnormal returns differ by ticker, publisher or headline type?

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
