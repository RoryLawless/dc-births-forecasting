# DC births forecasting

## Environment

- Use pixi for everything Python: `pixi run --frozen python ...`, `pixi run --frozen ruff ...`.
  `pixi.lock` is the lock file in use; do not edit lock files by hand.
- Ruff's `include` covers only `dc_births_forecasting/`, so check the notebook explicitly:
  `pixi run --frozen ruff check notebooks/births_timeseries_exploration.py`.
- Type check with ty: `pixi run --frozen ty check` (or `make typecheck`). It covers the
  package and the notebook. `pyproject.toml` points ty at `.pixi/envs/default`, so a bare
  `ty check` outside pixi also resolves imports.

## The notebook

- `notebooks/births_timeseries_exploration.py` is a marimo notebook and the canonical
  analysis. The old Quarto notebook was deleted on purpose.
- If the person has it open in marimo, edit through the live kernel (marimo pair), not
  the file: the open notebook can save over direct file edits.
- A full run takes several minutes (AutoARIMA backtests). Use the verify-notebook skill.
- Running it rewrites `data/processed/` and `reports/`. Report files are named by
  training cutoff and carry no run date, so unchanged data gives unchanged files.

## Methodology decisions

- `bt_start` (2006-01) is the first forecast month of every monthly backtest. It exists
  because AutoARIMA with `D=1` fails on training windows shorter than about three years,
  and it keeps all models on the same forecast origins.
- The calendar-year forecast is backtested at real forecast-time lags (monthly data
  through the cutoff month, final annual totals two years back). At those lags Prophet
  summed to calendar years beats damped Holt and their average, even though the average
  leads the December-origin annual backtest.
- Search-trend data (for example Google Trends) is ruled out as a leading indicator.

## Data

- `data/raw/` holds CDC WONDER exports. Never edit them; replace them with fresh downloads
  (see the refresh-cdc-data skill).
- Only monthly data is downloaded. Annual totals from 2003 on are summed from complete,
  final years of the monthly series; `data/raw/annual-births/` holds only the frozen
  1995-2002 export.
- Provisional months are kept in the monthly series, so its latest calendar year is
  partial. Annual totals must use complete final years only.
