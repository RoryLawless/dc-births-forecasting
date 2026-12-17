# DC Births Forecasting: Project Review

## Purpose and scope

This document records a review of the repository's data processing, forecasting methodology, reproducibility, and development tooling. It is intended for another agent to verify the findings and prioritize follow-up work.

The review covered:

- `notebooks/births_timeseries_exploration.py`
- `notebooks/births-timeseries-exploration.qmd`
- Raw and processed CDC WONDER data
- `README.md`, `Makefile`, `pixi.toml`, and `pyproject.toml`
- The locally saved marimo session output

No source files were changed during the review. The full, expensive forecasting backtests were not rerun. Checks performed included data consistency checks, configured Ruff and dependency checks, direct Ruff checks on the marimo notebook, and the Make commands.

## Overall assessment

The project is a solid exploratory analysis. Particularly good choices include:

- Establishing naive baselines before trying more complex models.
- Using expanding-window backtests instead of relying only on one train/validation split.
- Cutting model backtests to common dates before comparing their scores.
- Aggregating monthly forecasts to annual totals and excluding incomplete years.
- Explicitly documenting final versus provisional data behavior.
- Committing raw data snapshots and the Pixi lock file.

The highest-value follow-up work is to fix the failing AutoARIMA backtest, clarify the evaluation protocol, produce a genuine future forecast with uncertainty, and consolidate the analysis into tested reusable code.

## Priority findings

### P0: The current AutoARIMA backtest fails

**Location:** `notebooks/births_timeseries_exploration.py:359-382`

The working-tree change to:

```python
m_sarima = AutoARIMA(season_length=12, D=1)
```

causes `historical_forecasts()` to fail on an early, short training window. The locally saved session at `notebooks/__marimo__/session/births_timeseries_exploration.py.json` contains an `IndexError` from StatsForecast (`index 0 is out of bounds for axis 0 with size 0`). Downstream model-comparison cells consequently have no current results.

**Recommended action:**

- Set an explicit, sufficiently late, common start date for every monthly historical forecast. `pd.Timestamp("2006-01-01")` is already used by the annual roll-up backtest and provides a reasonable candidate to verify.
- Apply the same start to seasonal naive, Prophet, AutoETS, and AutoARIMA rather than computing model-specific early windows and slicing them afterward.
- Confirm the forced seasonal difference is intentional. If retained, update the prose to distinguish the fixed `D=1` from the remaining automatically selected ARIMA parameters.
- Add a fast smoke test that exercises the backtest setup and catches short-training-window failures.

**Acceptance criteria:**

- All monthly backtest and comparison cells complete from a fresh kernel.
- Every monthly model is evaluated over the same forecast origins and target dates.
- The displayed backtest window matches the configured start and end dates.

### P1: The project does not yet produce a future forecast

**Locations:** `notebooks/births_timeseries_exploration.py`, `models/`, `reports/`

The notebook currently produces validation predictions and retrospective backtests. It does not refit the selected model on all usable observations and forecast beyond the latest observation. The `models/` and `reports/` directories contain no results.

**Recommended action:**

1. Select a model using the evaluation results.
2. Refit it on all observations intended for the final fit.
3. Forecast at least the next 12 months, and longer if that is a project objective.
4. Save monthly forecasts and complete-calendar-year totals.
5. Add 80% and 95% prediction intervals, preferably checked or calibrated using backtest errors.
6. Keep the partial current calendar year separate from complete-year annual totals.
7. Record the training cutoff, model configuration, forecast generation date, and data vintage with the output.

**Acceptance criteria:**

- A reproducible command or clearly identified notebook section writes a dated forecast artifact.
- The artifact contains point forecasts, intervals, timestamps, and training-cutoff metadata.
- Annual outputs never present a partial year as a complete annual total.

### P1: Validation and backtest results represent different forecast horizons

**Location:** `notebooks/births_timeseries_exploration.py:277-334,386-447`

The single validation split predicts January 2023 through the latest provisional month from one origin. With data through October 2026, this reaches a 46-month horizon. The main rolling backtest instead evaluates 12-month-ahead forecasts. Both analyses are legitimate, but their MAPE values answer different operational questions.

The recent observations and full-sample backtests also inform model and ensemble choices, so the displayed comparisons should be treated as model-selection evidence rather than a completely untouched final evaluation.

**Recommended action:**

- Make one-year-ahead annual totals the primary metric if annual births are the main objective.
- Report rolling-origin monthly errors at horizons 1, 3, 6, and 12 months.
- Show errors by forecast origin or year to expose changes in performance over time, especially around and after 2020.
- Add MAE, expressed in births, and consider MASE as a scale-independent complement to MAPE.
- Keep the three-observation annual validation score secondary to the longer backtest.
- Clearly label exploratory/model-selection scores. For a more independent evaluation, reserve future observations or use a predefined final test period that is not used for further tuning.

**Acceptance criteria:**

- Every score is labeled with its forecast origin scheme, horizon, and scoring window.
- Model rankings can be reproduced from a saved forecast-level results table.
- The report does not imply that the long-horizon validation MAPE and rolling 12-month MAPE are directly equivalent.

### P1: The Quarto and marimo analyses have diverged

**Location:** `notebooks/births-timeseries-exploration.qmd`

The Quarto notebook is stale relative to the marimo notebook:

- It lacks the annual provisional-year filter.
- It hard-codes 30 monthly predictions at lines 156 and 163 despite the longer current validation set.
- It references undefined `month_historical` at line 191.
- It lacks the newer AutoARIMA/AutoETS comparisons and improved annual aggregation.
- It writes differently named processed outputs and duplicates the data-cleaning logic.

**Recommended action:**

Make one analysis canonical. The marimo notebook is the more current candidate. Delete/archive the Quarto notebook or regenerate its report from shared package functions rather than maintaining two implementations.

**Acceptance criteria:**

- There is one maintained implementation of each data-processing and modeling operation.
- The documented report-generation path executes without undefined variables or hard-coded horizon mismatches.

### P1: Overlapping source revisions need deterministic handling

**Location:** `notebooks/births_timeseries_exploration.py:63-139`

The monthly `.unique()` call removes only identical rows. As the existing comment notes, if CDC revises an overlapping month, both values survive and `TimeSeries.from_dataframe()` can fail on duplicate timestamps. Similar assumptions exist for annual data.

**Recommended action:**

- Define source precedence for overlapping records, normally preferring the newest applicable provisional export.
- Deduplicate by timestamp using that precedence, not by entire-row equality.
- Add assertions for unique timestamps, continuous monthly coverage, valid birth counts, and expected final/provisional status.
- Assert that complete annual totals agree between annual and monthly sources.
- Document CDC WONDER query settings, residence versus occurrence definitions, download date, and data-as-of date. A small acquisition script would make refreshes more repeatable.

**Acceptance criteria:**

- A test with conflicting values for the same month resolves according to documented precedence.
- Missing months, duplicate timestamps, and invalid counts fail with clear errors.
- Complete annual totals are calculated only from exactly 12 monthly observations.

**Observed data check:** The currently committed annual and monthly processed data agree exactly for every complete year from 2003 through 2025. No null key/value fields or duplicate timestamps were found in those processed files.

### P2: Reusable logic is embedded in notebook cells and has no tests

**Locations:** `dc_births_forecasting/`, `notebooks/births_timeseries_exploration.py`

The package contains only an empty `__init__.py`. Data ingestion, annual aggregation, scoring, model construction, and backtest configuration are embedded in notebook cells. This makes the Quarto/marimo drift more likely and prevents focused unit testing.

**Recommended action:**

Extract reusable functions into modules such as:

- `dataset.py`: source loading, source precedence, validation, and processed-data writing.
- `modeling/`: named model factories and backtest configuration.
- `evaluation.py`: common-window alignment, metrics, and annual roll-up scoring.
- `forecast.py`: final fit, future prediction, and output serialization.

Add tests for:

- Provisional filtering.
- Revised overlapping exports.
- Missing and duplicate months.
- Exclusion of incomplete annual totals.
- Forecast/actual date alignment.
- Identical indexes for ensemble members.
- A small end-to-end model/backtest smoke test.

**Acceptance criteria:**

- Notebook cells orchestrate tested functions rather than defining the core transformations themselves.
- Unit tests run quickly without executing all expensive backtests.
- A separate integration check verifies that the canonical notebook or workflow runs from a fresh process.

### P2: README and result documentation remain template content

**Location:** `README.md`

The README still contains “A short description of the project” and a generic Cookiecutter directory listing. It does not explain how to run or interpret the analysis.

**Recommended action:**

Document:

- The forecasting objective and target horizon.
- Data sources and final/provisional conventions.
- Setup, notebook, test, lint, and report commands.
- Expected runtime of expensive backtests.
- Output locations and artifact schemas.
- Current findings and limitations, especially the small annual sample.
- The proposed fertility-rate by population model.

The fertility-rate by population approach is a strong modeling extension. For DC, female population changes and migration may explain birth-count changes better than additional univariate model complexity. Compare that approach against the existing baselines using the same rolling-origin protocol.

**Acceptance criteria:**

- A new contributor can reproduce the current results using only the README and committed files.
- The README identifies the canonical analysis and where final forecasts are published.

### P2: Development commands omit important checks

**Locations:** `Makefile`, `pyproject.toml:19-22`, `pixi.toml`, `.gitignore`

Observed issues:

- `make help` fails outside an activated Pixi shell because it invokes `python`, which is not available on the base PATH.
- Make targets call bare `ruff` and `python`, making them dependent on shell activation.
- Ruff's configured include list covers only `pyproject.toml` and `dc_births_forecasting/**/*.py`; the main marimo notebook is skipped.
- Direct `ruff format --check notebooks/births_timeseries_exploration.py` reports that the notebook would be reformatted.
- Python constraints differ between `pyproject.toml`, `pixi.toml`, and the Makefile.
- `notebooks/__marimo__/` is generated local session state and is currently untracked rather than ignored.
- Pixi currently targets only `osx-arm64`; this is fine for a local-only project but should be documented or broadened if collaboration/portability is intended.

**Recommended action:**

- Use Pixi tasks or `pixi run ...` consistently in Make targets and documentation.
- Include the canonical notebook in formatting/lint checks.
- Align Python version declarations.
- Add `notebooks/__marimo__/` to `.gitignore` unless persisted session output is an intentional artifact.
- Add CI for fast tests, linting, and an analysis smoke test. Keep expensive backtests as a separate manual or scheduled job.
- Review unused/heavy dependencies and separate development tools from runtime dependencies if environment size becomes a concern.

**Acceptance criteria:**

- Documented commands work from a clean checkout after the documented environment setup, without manually activating a shell.
- CI checks all maintained Python analysis files.
- A failing notebook smoke test fails CI.

## Suggested implementation sequence

1. Fix AutoARIMA with an explicit common monthly backtest start and verify all comparison cells.
2. Make marimo canonical and remove or regenerate the stale Quarto analysis.
3. Extract and test source precedence, data validation, annual aggregation, and scoring.
4. Add horizon-specific rolling evaluation and save forecast-level result tables.
5. Refit the selected model and publish a future forecast with calibrated intervals.
6. Replace the template README and repair Pixi/Make/CI commands.
7. Implement the fertility-rate by population model and evaluate it against the same baselines.

## Verification notes from this review

- Configured `ruff format --check` and `ruff check` passed, but their include configuration excluded the marimo notebook.
- Direct formatting check of the marimo notebook failed.
- `pip check` reported no broken requirements.
- `make help` failed with `python: command not found` outside the Pixi environment.
- Annual and monthly processed totals matched for all complete shared years, 2003-2025.
- The saved local marimo session showed the AutoARIMA historical-forecast traceback described above.
- The full expensive backtests were not rerun during this review.
