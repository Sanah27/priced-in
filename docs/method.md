# Method

[← Back to README](../README.md)

This project pairs financial news headlines with **factor-adjusted abnormal returns** for 20 large-cap US stocks. It's a classic event study: estimate what a stock *should* have returned given the market that day, then measure how far the actual return departed from that.

## Event study

For each news event (ticker *i*, event day 0):

1. **Estimation window.** Fit a Fama–French 3-factor model on the 252 trading days from day −262 to day −11:

   $$R_{i} - R_f = \alpha + \beta_{m}(R_m - R_f) + \beta_{s}\,\text{SMB} + \beta_{h}\,\text{HML} + \varepsilon$$

   The 9-day gap between the two windows (days −10 to −2) keeps pre-event drift out of the betas.
2. **Event window.** Use those coefficients to predict the expected return on each of days −1 to +4.
3. **Abnormal return.** Abnormal return (AR) = actual return − expected return. The project reports:
   - **AR** for each of days −1 to +4
   - **CAR[0,+1], CAR[−1,+1] and CAR[0,+4]:** cumulative abnormal returns summed over those days

Coefficients come from a 252-day rolling OLS (`statsmodels.RollingOLS`) computed once per ticker, so each event uses the estimate that ends at its own day −11.

The notebook's first version used a simpler design: estimation on the 252 days immediately before the event, an event window of the next 5 days, and AR(1d) plus CAR(5d). The [AAPL example](results.md#example) uses that version.

**Timing.** FNSPID headline timestamps carry the date only: 99.7% are stamped exactly 00:00:00 UTC. There's no way to tell whether a story broke before the open, during the session or after the close, so the event window has to include the event date itself as well as the next trading day.

## Per-headline returns

`scripts/compute_event_returns.py`:

- **Day 0** is the headline's date. Weekend and holiday news rolls forward to the next trading day.
- **Same-day headlines** for a ticker count as one event.
- **Estimation window:** the FF3 model is fitted on [−262, −11], which leaves a gap so pre-event drift doesn't contaminate the betas.
- **Event window:** abnormal returns are reported for each of days −1 to +4, plus CAR[0,+1], CAR[−1,+1] and CAR[0,+4].
- **Quiet days:** the script also computes the abnormal return for every trading day, flagged news or no-news, as the baseline.

## Price-data fixes (handled in the script)

- **Join error.** FNSPID's price files are two downloads joined between 2020-07-02 and 2020-07-06. Older prices aren't adjusted for later splits or dividends, which creates fake one-day crashes (AAPL −75%, TSLA −92%, AMZN and GOOG −95%). Older prices are rescaled by the split factor and the dividend adjustment factor.
- **PFE.** The join date, plus one bad row on 2019-11-18, are set to missing. PFE's 2020 Upjohn spin-off adjustment can't be repaired exactly.
- **Missing or short price files:**
  - NVDA is stored as `nvda.csv`.
  - GOOGL uses GOOG prices, because the GOOGL file stops in April 2020.
  - CSCO's FNSPID file ends in April 2020, BAC's in July 2020, and META has none. These three use Yahoo Finance prices for the whole period (`scripts/fetch_supplementary_prices.py`). Over 1,300+ overlapping days their daily returns match FNSPID's (correlation 1.000).

News days are only compared with quiet days in months where the ticker has news coverage; see [data_coverage.md](data_coverage.md).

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

\* FNSPID files most Alphabet news under GOOG and older Meta news under FB. These are merged into GOOGL and META, and the symbol FNSPID used is kept in `Original_symbol`. Even after merging, META has only 430 headlines, all from 2020, so it's too thin for a reliable per-ticker result.

The analysis covers 2018–2023. Headlines from 2017 are kept only as a look-back buffer, so early-2018 days can be correctly classed as news or no-news days.
