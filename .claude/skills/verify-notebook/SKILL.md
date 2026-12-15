---
name: verify-notebook
description: Run the births forecasting marimo notebook headless from a clean start, confirm every cell succeeds, and summarise changes in the generated reports. Use after changing the notebook or the data.
---

# Verify the notebook

1. Lint first, because it is fast:
   `pixi run --frozen ruff check notebooks/births_timeseries_exploration.py` and
   `pixi run --frozen marimo check notebooks/births_timeseries_exploration.py`.
2. Run the whole notebook as a script, in the background, with output to a log:
   `pixi run --frozen python notebooks/births_timeseries_exploration.py > "$TMPDIR/nbrun.log" 2>&1`
   It takes several minutes: the monthly backtests refit both AutoARIMA candidates at
   about 240 origins each. Wait for it to finish; do not poll.
3. A nonzero exit or a Python traceback in the log means a cell failed. Report the
   failing cell's traceback. Ignore `cmdstanpy` INFO lines and matplotlib cache warnings.
4. On success, summarise `git diff --stat reports/ data/processed/`: the top rows of
   `reports/monthly-model-comparison-*.csv` and `reports/annual-model-comparison-*.csv`,
   and the forecast totals in `reports/dc-births-forecast-*.csv` and
   `reports/dc-births-calendar-year-forecast-*.csv`. Rerunning on unchanged data should
   leave the reports unchanged; any difference there is a finding.

If the person has the notebook open in marimo, its kernel does not see a headless run.
Tell them to reload the notebook rather than save over the file.
