# DC Births Forecasting

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Forecasting monthly and calendar-year births in Washington, DC from CDC WONDER natality data.

## Running

The environment is managed with [pixi](https://pixi.sh); the workspace is defined in
`pyproject.toml`.

```sh
pixi run --frozen marimo edit notebooks/births_timeseries_exploration.py  # interactive
pixi run --frozen python notebooks/births_timeseries_exploration.py      # headless, regenerates outputs
pixi run --frozen ruff check && pixi run --frozen ty check                # lint and type check
```

## Project organization

```
├── data
│   ├── raw            <- CDC WONDER exports, never edited by hand
│   │   ├── annual-births    <- frozen 1995-2002 annual export
│   │   └── monthly-births   <- final and provisional monthly exports, 2003 on
│   └── processed      <- annual and monthly series written by the notebook
├── docs               <- project review and next steps
├── notebooks
│   └── births_timeseries_exploration.py  <- marimo notebook: the full analysis
├── reports            <- model comparisons, backtest errors and forecasts, named by training cutoff
├── src/dc_births_forecasting  <- package stub
├── pyproject.toml     <- package metadata, pixi workspace and tool settings
└── pixi.lock          <- locked environment
```
