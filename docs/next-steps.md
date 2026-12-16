# Next steps

Follow-up work for `notebooks/births_timeseries_exploration.py`, checked against
`monthly-models-py314` at e478f87 (training cutoff 2026-10). It picks up from
[issue #1](https://github.com/RoryLawless/dc-births-forecasting/issues/1) and
[project-review.md](project-review.md).

## Already done on the branch

- **Candidates compared together.** One monthly section and one annual section
  each score every candidate on the same validation split and backtest. The
  annual table also includes each monthly candidate summed to calendar years.
- **Lucky-winner safeguards.** The annual table reports bias and how many
  backtest years each model beats damped Holt, and warns that gaps of a few
  tenths of a point are noise.
- **Averages that mix an annual model with a summed monthly one.** Damped Holt +
  Prophet leads the December-origin annual backtest: 1.86% MAPE, beating damped
  Holt in 13 of 20 years.
- **AutoARIMA with D=1** is now a separate candidate, with a shared monthly
  backtest start (`bt_start`, 2006-01). Its backtest MAPE is 5.22%, against 5.62%
  for the automatic choice.
- **SES dropped.** Its smoothing weight is about 1 on this series, so it gave
  the same forecasts as naive.
- **Partial-year nowcast.** The current-year total is actual births Jan–Oct
  2026 plus a Prophet forecast for the remaining months.
- **Future forecast with intervals.**
  - The next 12 months come from Prophet, with empirical 80% and 95% intervals
    from backtest errors at each horizon.
  - The 2027 calendar-year forecast is backtested at real forecast-time lags. At
    those lags Prophet summed beats damped Holt and the average (see
    `AGENTS.md`).

## Open, in priority order

### 1. Births per day as a monthly transform

Divide each month's births by its number of days, model that, and multiply the
forecast back. Month length alone moves monthly counts by up to about 10%
(February against a 31-day month), and leap-year Februaries differ again. The
seasonal terms in Prophet, ETS and ARIMA only approximate this.

- Apply it as a wrapper around every monthly candidate, scored as new rows
  (for example "Prophet (per day)"), not as a replacement.
- Score it on the original monthly counts, so MAPEs stay comparable.
- Check whether it narrows the high bias of the summed monthly models
  (+1.2% to +2.2%).

### 2. Log versions of AutoARIMA and Prophet

Seasonality here grows with the level of the series, and AutoETS already picks
multiplicative seasonality. Fit on log births and exponentiate the forecasts.
Exponentiating gives roughly the median rather than the mean, so check the
bias column. A bias correction may be needed.

### 3. AutoCES

`AutoCES(season_length=12)` for monthly and `AutoCES(season_length=1)` for
annual. It is built in, fast, and often strong on short, smooth series.

### 4. Check interval coverage out of sample

The notebook says the empirical intervals have "not yet been assessed out of
sample".

- Build the intervals from errors before a cutoff, and count how often later
  actuals fall inside them.
- Aim for about 80% inside the 80% band and 95% inside the 95% band.
- Do this before publishing the 12-month or 2027 intervals as calibrated.

### 5. Rate × population model

This is still the TODO cell at the end of the notebook. It is the only
candidate that brings in new information rather than reworking the same series.

- It needs two downloads, which have to be done by hand:
  - DC births by mother's age group, exported from the CDC WONDER Natality web
    tool.
  - Census population estimates of DC women aged 15–44.
- Forecast the rates and the population separately, multiply them, and add the
  result as an annual candidate on the same backtest.

### 6. Optional: AutoMFLES and AutoTBATS

Both model seasonality differently from ETS and ARIMA, so they are more useful
as members of an average than as standalone winners. AutoTBATS is slow in a
12-step monthly backtest, so run it on yearly origins (stride 12) if needed.

### 7. Optional: one pretrained foundation model

Try `Chronos2Model` or `TimesFM2p5Model`, both in darts 0.48.1. They forecast
without fitting, so a backtest is cheap once the model loads. They need torch
and a one-time weights download, which adds a dependency and network access.
Add one at most, as a check on whether the statistical models are leaving
accuracy on the table.

### 8. Later: temporal reconciliation

Reconcile the annual and monthly forecasts so that the months add up to the
year (temporal hierarchies, THieF-style). The mixed averages winning the
annual backtest suggest that combining the two levels pays off. This is a
structured way to do it, but it is more work than items 1–7.

## Keep in mind

- **Keep the candidate list short.** Each added row raises the chance that a
  model tops the ~20-year annual backtest by luck. Add items 1–3 and at most one
  of 6–7. Pick the final model from a short list chosen in advance, and look at
  win counts as well as MAPE.
- **Not worth testing here.** Trained ML and deep models (LightGBM, XGBoost,
  N-BEATS, TFT and similar) are unlikely to beat ETS or Prophet on one series of
  about 280 monthly points. Croston, FFT and Kalman variants suit other kinds of
  series.
- **Search-trend data stays ruled out** as a leading indicator.
