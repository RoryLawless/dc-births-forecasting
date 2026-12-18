# DC Births Forecasting: Project Review

This document records an early review of the repository's data processing,
forecasting methodology, reproducibility and development tooling, and what has
become of each finding. Follow-up work on the models is tracked in
[next-steps.md](next-steps.md); this file only covers the engineering findings.

The review made no source changes and did not rerun the expensive backtests.

## Findings and their status

### Resolved

- **The AutoARIMA backtest failed on short training windows.** Every monthly
  backtest now starts at `bt_start` (2006-01), the first forecast month, so each
  fit has at least three years of data and all models share the same forecast
  origins. `AutoARIMA (D=1)` also sets `min_train_length=36`.
- **The project produced no future forecast.** The notebook now refits on every
  month through the latest provisional one and writes a 12-month forecast with
  empirical 80% and 95% intervals, a nowcast of the current calendar year
  (actual months plus a forecast for the rest), and a calendar-year forecast for
  next year. Files in `reports/` are named by training cutoff.
- **Two analyses had diverged.** The Quarto notebook was deleted on purpose. The
  marimo notebook is the only implementation.
- **The README was template content.** It now describes how to run the notebook
  and how the project is organised.
- **Development commands depended on an activated shell.** The Makefile is gone.
  `pixi run --frozen ...` is the documented way to run everything, and
  `ruff check` covers the notebook as well as the package.
- **Python versions were declared inconsistently.** `pyproject.toml` and the
  lock file now agree on 3.14.11.

### Partly resolved

- **Validation and backtest scores cover different horizons.** The single
  validation split still averages horizons of 1 to 46 months from one origin,
  next to a 12-months-ahead backtest MAPE. The notebook labels them as separate
  columns, but errors are still not reported by horizon (1, 3, 6 and 12 months)
  or per forecast origin, and only aggregate scores are saved to `reports/`.
- **Overlapping exports need deterministic handling.** The notebook drops
  identical duplicate rows and fails on a duplicate timestamp, and the
  refresh-cdc-data skill says to keep months in one file only. There are still
  no explicit checks for missing months or invalid counts in the notebook.

### Still open

- **Reusable logic lives in notebook cells and has no tests.**
  `src/dc_births_forecasting/` is an empty package stub. Data loading, annual
  aggregation, scoring and interval construction are defined in notebook cells.
  The functions most worth testing are the complete-year filter in
  `annual_rows` and the common-year filter in `score_annual`, which guard
  against scoring incomplete years.
- **There is no continuous integration.** Lint, type checks and a notebook
  smoke test run only by hand.

## Data check

Annual totals summed from the monthly series match for all 23 complete years
from 2003 to 2025, and the monthly series is continuous from January 2003 to
the latest provisional month with no duplicate timestamps.
