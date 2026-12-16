---
name: refresh-cdc-data
description: Refresh the DC births data from new CDC WONDER exports, rerun the analysis, and review what changed in the forecasts.
disable-model-invocation: true
---

# Refresh CDC WONDER data

Use this after downloading new CDC WONDER Natality exports. The person downloads the
files; Claude never downloads or edits raw data.

## 1. Place the exports

Only monthly exports are downloaded. Raw exports live in `data/raw/`:

- `data/raw/monthly-births/`: births by year and month. It holds the final-data exports
  (`Natality, 2003-2006.csv` and `Natality, 2007-<last final year>.csv`) and one
  provisional export (`Provisional Natality, 2023 through Last Month.csv`, the CDC
  dataset name; the file holds only the provisional year). A refresh normally replaces
  only the provisional file, with the same name.
- `data/raw/annual-births/`: only `Natality, 1995-2002.csv`, for the years before the
  monthly series starts. It never changes. The notebook sums annual totals for 2003 on
  from complete final years of the monthly data (this matches CDC's annual export
  exactly), and stops with an error if this folder holds any year from 2003 on.

### Query settings

The CDC WONDER API returns national data only, so these exports come from the web forms.
Both queries count births by mother's state of residence, filtered to District of
Columbia (11), grouped by state, year and month, with Show Totals on.

| Export | Form | Group by | Year filter |
|---|---|---|---|
| Final (`Natality, 2007-<last final year>.csv`) | https://wonder.cdc.gov/natality-current.html | State; Year; Month | all years |
| Provisional | https://wonder.cdc.gov/natality-expanded-provisional.html | State of Residence; Year; Month | the provisional year only |

When CDC publishes a new final year, replace the final file with one ending in that year,
delete the old one, and narrow the provisional query to the new provisional year, so no
month appears in two files. The new final year then enters the annual series
automatically.

The two forms name the state column differently (`State` vs `State of Residence`); the
notebook reads only `Year`, `Year Code`, `Month Code` and `Births`, so this is harmless.
The notebook relies on the provisional form's `Year` label containing "(Provisional)" to
keep the provisional year out of the annual totals, even once all 12 of its months are
in.

## 2. Check the new files before running anything

- The provisional file must keep the same columns (`Notes`, `Year`, `Year Code`,
  `Month Code`, `Births`). CDC footer rows carry text in `Notes`; the notebook drops
  them.
- Months that overlap between files must agree. The notebook dedupes only identical rows,
  so a revised overlapping month causes a duplicate-timestamp error in
  `TimeSeries.from_dataframe`. If that happens, stop and report which months differ.

## 3. Rerun the analysis

Use the verify-notebook skill: it runs the notebook headless and regenerates
`data/processed/` and `reports/`.

## 4. Review what changed

- `git diff --stat data/ reports/`
- New report files are named by training cutoff (for example `*-2026-11.csv`), so a
  new provisional month produces new files rather than changing old ones. Compare them
  with the previous cutoff's files.
- Report: the new latest month, the change in the 12-month and calendar-year forecasts,
  and any change in which model ranks first.

Do not commit; leave that to the person.
