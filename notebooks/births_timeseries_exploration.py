import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import polars as pl
    from darts import TimeSeries, concatenate
    from darts.metrics import mape
    from darts.models import (
        AutoARIMA,
        AutoETS,
        AutoTheta,
        ExponentialSmoothing,
        NaiveDrift,
        NaiveSeasonal,
        Prophet,
    )

    return (
        AutoARIMA,
        AutoETS,
        AutoTheta,
        ExponentialSmoothing,
        NaiveDrift,
        NaiveSeasonal,
        Prophet,
        TimeSeries,
        concatenate,
        mape,
        mo,
        pd,
        pl,
        plt,
    )


@app.cell
def _(mo, pd):
    root = mo.notebook_dir().parent
    # Only years before the monthly series (1995-2002); later annual totals are
    # summed from the monthly data.
    annual_path = str(root / "data/raw/annual-births/*.csv")
    monthly_path = str(root / "data/raw/monthly-births/*.csv")
    processed_dir = root / "data/processed"

    # split_after() keeps val_start in the training set, so validation begins the
    # period after it: Jan 2023 for monthly data, and 2023 for annual data (annual
    # points are stamped Jan 1, so 2022-01-01 is the last one on or before this date).
    val_start = pd.Timestamp("2022-12-01")

    # Every monthly backtest uses this first forecast month, so all models share the
    # same forecast origins and every fit has at least three years (2003-2005) of
    # data. Shorter windows break AutoARIMA's search once D=1 is fixed.
    bt_start = pd.Timestamp("2006-01-01")
    return annual_path, bt_start, monthly_path, processed_dir, root, val_start


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load and wrangle data

    ## Monthly
    """)


@app.cell
def _(TimeSeries, monthly_path, pl, processed_dir):
    monthly_births = (
        pl.scan_csv(monthly_path, missing_columns="insert")
        # Rows with Notes are CDC WONDER footers and "Total" subtotals.
        .filter(pl.col("Notes").is_null())
        # Unlike the annual cell, provisional months are kept on purpose: monthly
        # points are complete even when the year is not. The series therefore ends
        # mid-year (currently Oct 2026), which matters for any annual roll-up below.
        .select(
            pl.col("Year Code").cast(pl.String).alias("year"),
            pl.col("Month Code").cast(pl.String).str.pad_start(2, "0").alias("month"),
            pl.col("Births").alias("births"),
            # CDC labels provisional years "2026 (Provisional)"; the annual cell sums
            # only final years.
            pl.col("Year")
            .cast(pl.String)
            .str.contains("Provisional")
            .alias("provisional"),
        )
        .with_columns(
            pl.concat_str([pl.col("year"), pl.col("month")], separator="-")
            .str.to_date("%Y-%m")
            .alias("month_year")
        )
        # Overlapping final months across files are identical, so unique() dedupes them.
        # If a refresh ever revises a month, both versions would survive here and
        # TimeSeries.from_dataframe would fail on a duplicate timestamp.
        .unique()
        .sort("month_year")
        .collect()
    )

    month_series = TimeSeries.from_dataframe(
        monthly_births, time_col="month_year", value_cols="births", freq="MS"
    )

    m_first, m_last = monthly_births["year"].min(), monthly_births["year"].max()
    monthly_births.drop("provisional").write_csv(
        processed_dir / f"dc-monthly-births-{m_first}-{m_last}.csv"
    )
    return month_series, monthly_births


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Annual

    Annual totals from 2003 on are the monthly series summed over complete final years,
    which matches CDC WONDER's annual export exactly. Years before the monthly series
    starts come from a frozen annual export (1995-2002) that never changes.
    """)


@app.cell
def _(TimeSeries, annual_path, monthly_births, pl, processed_dir):
    _frozen = (
        pl.scan_csv(annual_path)
        .filter(pl.col("Notes").is_null())
        .select(
            pl.col("Year Code").cast(pl.String).alias("year"),
            pl.col("Births").alias("births"),
        )
        .collect()
    )
    _summed = (
        monthly_births.group_by("year")
        .agg(
            pl.col("births").sum(),
            pl.len().alias("n_months"),
            pl.col("provisional").any(),
        )
        # A provisional year stays out even once all 12 months are in, so annual
        # totals are always final.
        .filter((pl.col("n_months") == 12) & ~pl.col("provisional"))
        .select("year", "births")
    )
    _overlap = set(_frozen["year"]) & set(_summed["year"])
    if _overlap:
        raise ValueError(
            f"Years {sorted(_overlap)} are in both data/raw/annual-births/ and the "
            "monthly series; keep only the pre-2003 annual export there."
        )

    annual_births = (
        pl.concat([_frozen, _summed.cast({"births": _frozen["births"].dtype})])
        .with_columns(pl.col("year").str.to_date("%Y").alias("year_date"))
        .sort("year_date")
    )

    annual_series = TimeSeries.from_dataframe(
        annual_births, time_col="year_date", value_cols="births"
    )

    # Side effect: writes a processed copy named by the year range it covers.
    a_first, a_last = annual_births["year"].min(), annual_births["year"].max()
    annual_births.write_csv(processed_dir / f"dc-annual-births-{a_first}-{a_last}.csv")
    return (annual_series,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Forecasts

    Each section compares a set of candidate models together, using the same
    validation split and backtest for every model in it:

    - **Monthly**: forecasts of monthly births, scored on monthly MAPE.
    - **Annual**: forecasts of calendar-year totals, scored on annual MAPE. The
      candidates are models fit directly to the annual series, plus every monthly
      candidate with its forecasts summed to calendar years.

    The statsforecast auto models (`AutoARIMA`, `AutoETS`, `AutoTheta`) choose their
    specification by information criterion inside `fit()`. Every backtest refit
    therefore re-selects using only the data before it, so there is no look-ahead
    from picking settings on later data. AutoARIMA's seasonal differencing is fixed
    at `D=1` in one monthly candidate; its other orders are searched.
    """)


@app.cell
def _(
    AutoARIMA,
    AutoETS,
    AutoTheta,
    ExponentialSmoothing,
    NaiveDrift,
    NaiveSeasonal,
    Prophet,
):
    # Candidates are factories, so every fit starts from a fresh, unfitted model.
    annual_candidates = {
        "Naive": lambda: NaiveSeasonal(K=1),  # repeats the last year
        "Naive drift": NaiveDrift,  # line through the first and last points
        # No SES: its fitted smoothing weight is ~1 on this series, so it
        # reproduces the naive forecast exactly.
        "Holt": lambda: ExponentialSmoothing(seasonal=None),
        # Damping flattens the trend over the horizon instead of extrapolating it.
        "Damped Holt": lambda: ExponentialSmoothing(seasonal=None, damped=True),
        "AutoETS": lambda: AutoETS(season_length=1),
        "AutoARIMA": lambda: AutoARIMA(season_length=1),
        "AutoTheta": lambda: AutoTheta(season_length=1),
    }
    monthly_candidates = {
        # Each forecast month repeats the same month from the last year of training.
        "Seasonal naive": lambda: NaiveSeasonal(K=12),
        # Yearly seasonality is on; weekly/daily are auto-disabled for monthly data.
        "Prophet": Prophet,
        "AutoARIMA": lambda: AutoARIMA(season_length=12),
        # Force seasonal differencing as a distinct candidate rather than replacing
        # the automatically selected specification. The shared backtest start and
        # min_train_length both ensure enough history for the lag-12 difference.
        "AutoARIMA (D=1)": lambda: AutoARIMA(
            season_length=12, D=1, min_train_length=36
        ),
        "AutoETS": lambda: AutoETS(season_length=12),
        "AutoTheta": lambda: AutoTheta(season_length=12),
    }
    return annual_candidates, monthly_candidates


@app.cell
def _():
    # Simple averages of candidate forecasts (no refitting needed). Combining
    # forecasts is one of the most reliable accuracy gains in the forecasting
    # literature. The annual mean is the M3 "Comb S-H-D" benchmark, with naive
    # standing in for SES (identical here). Kept apart from the candidates so that
    # editing them reruns only the scoring, not the backtests.
    annual_ensembles = (["Naive", "Holt", "Damped Holt"],)
    monthly_ensembles = (
        ["AutoARIMA", "AutoETS"],
        ["AutoARIMA", "AutoETS", "Prophet"],
        ["AutoETS", "AutoTheta", "Prophet"],
    )
    # The reference annual model: win counts and the calendar-year forecast use it.
    annual_benchmark = "Damped Holt"
    return annual_benchmark, annual_ensembles, monthly_ensembles


@app.cell
def _():
    def fit_predict(candidates, train, n):
        """Fit every candidate on train and forecast n steps ahead.
        Returns (fitted models, forecasts), both keyed by candidate name."""
        models = {_k: _make() for _k, _make in candidates.items()}
        for _m in models.values():
            _m.fit(train)
        return models, {_k: _m.predict(n) for _k, _m in models.items()}

    def backtest(candidates, series, horizon, **kwargs):
        """Expanding-window historical forecasts for every candidate, refit at
        every forecast origin (darts' default retrain=True)."""
        return {
            _k: _make().historical_forecasts(series, forecast_horizon=horizon, **kwargs)
            for _k, _make in candidates.items()
        }

    return backtest, fit_predict


@app.cell
def _(concatenate):
    def last_points(forecasts):
        """Join the final point of each origin's forecast into one series: the
        horizon-h forecasts, one per origin."""
        return concatenate([_f[-1:] for _f in forecasts])

    def common_window(forecasts):
        """Cut forecasts to the dates every model covers, so all are scored on
        the same points. Returns (forecasts, start, end)."""
        _start = max(_s.start_time() for _s in forecasts.values())
        _end = min(_s.end_time() for _s in forecasts.values())
        return (
            {_k: _s.slice(_start, _end) for _k, _s in forecasts.items()},
            _start,
            _end,
        )

    def _mean(forecasts):
        return sum(forecasts[1:], forecasts[0]) / len(forecasts)

    def add_means(forecasts, ensembles):
        """Add a simple average for each group of members. Values are either
        TimeSeries, or lists of TimeSeries (one per forecast origin) that are
        averaged origin by origin."""
        forecasts = dict(forecasts)
        for _members in ensembles:
            _parts = [forecasts[_m] for _m in _members]
            _name = "Mean of " + " + ".join(_members)
            if isinstance(_parts[0], list):
                # Members must share forecast origins, or the average mixes years.
                _origins = [[_f.start_time() for _f in _p] for _p in _parts]
                assert all(_o == _origins[0] for _o in _origins), _name
                forecasts[_name] = [_mean(list(_fs)) for _fs in zip(*_parts)]
            else:
                forecasts[_name] = _mean(_parts)
        return forecasts

    return add_means, common_window, last_points


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Monthly

    Validation runs from Jan 2023 through the latest provisional month. The backtest
    uses 12-months-ahead forecasts, refit at every month on all data before it. Every
    candidate starts at `bt_start`, so all are scored on the same months.
    """)


@app.cell
def _(month_series, plt):
    month_series.plot()
    plt.gca()


@app.cell
def _(month_series, val_start):
    m_train, m_val = month_series.split_after(val_start)
    return m_train, m_val


@app.cell
def _(fit_predict, m_train, m_val, mo, monthly_candidates):
    _models, m_val_forecasts = fit_predict(monthly_candidates, m_train, len(m_val))

    # Specifications the auto models chose on the training data. statsforecast
    # stores the ARIMA orders as arma = (p, q, P, Q, period, d, D).
    def _arima(m):
        _p, _q, _P, _Q, _s, _d, _D = m.model.model_["arma"]
        return f"SARIMA({_p},{_d},{_q})({_P},{_D},{_Q}){_s}"

    mo.md(
        "Chosen on training data: "
        f"AutoARIMA **{_arima(_models['AutoARIMA'])}**, "
        f"AutoARIMA (D=1) **{_arima(_models['AutoARIMA (D=1)'])}**, "
        f"AutoETS **{_models['AutoETS'].model.model_['method']}**"
    )
    return (m_val_forecasts,)


@app.cell
def _(backtest, bt_start, month_series, monthly_candidates):
    # The slowest cell: Prophet and both AutoARIMAs refit (and re-select) at every
    # month, several minutes each. Each entry is a list with one full 12-month
    # forecast per origin (Dec 2005 onward); the cells below take what they need:
    # the 12-months-ahead points for scoring, every 12th origin for calendar-year
    # totals, and every horizon for the forecast intervals.
    m_hf = backtest(
        monthly_candidates,
        month_series,
        horizon=12,
        start=bt_start,
        last_points_only=False,
    )
    return (m_hf,)


@app.cell
def _(
    add_means,
    common_window,
    last_points,
    m_hf,
    m_val,
    m_val_forecasts,
    mape,
    mo,
    month_series,
    monthly_ensembles,
    pl,
):
    # The shared start already aligns the candidates; keep common_window as a guard.
    _hf, _start, _end = common_window({_k: last_points(_f) for _k, _f in m_hf.items()})
    _hf = add_means(_hf, monthly_ensembles)
    _val = add_means(m_val_forecasts, monthly_ensembles)

    monthly_comparison = pl.DataFrame(
        {
            "model": list(_val),
            "val_mape": [mape(m_val, _val[_k]) for _k in _val],
            "backtest_mape": [mape(month_series, _hf[_k]) for _k in _val],
        }
    ).sort("backtest_mape")

    mo.vstack(
        [
            mo.md(
                f"**Monthly candidates.** Backtest window: {_start:%b %Y} to "
                f"{_end:%b %Y} (12-months-ahead forecasts). MAPE, lower is better."
            ),
            monthly_comparison,
        ]
    )
    return (monthly_comparison,)


@app.cell
def _(m_val, m_val_forecasts, plt):
    # Validation period: actuals against each candidate's forecast
    m_val.plot(label="Actual", lw=2, c="k")
    for _k, _s in m_val_forecasts.items():
        _s.plot(label=_k, lw=1)
    plt.gca()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Annual

    Two kinds of candidate forecast the calendar-year total:

    - **Annual models**, fit directly to the annual series.
    - **Monthly models, summed**: each monthly candidate's forecasts summed to
      calendar years. Only complete years count, since the monthly series ends at
      the latest provisional month.

    Validation covers 2023 onward: only a few years, so treat it as a sanity check.
    The backtest is the more reliable comparison: every December from 2005, each
    model refits on all data so far and forecasts the next year (12 months for the
    monthly models). Both are scored against the official annual totals, on the
    years every candidate covers.
    """)


@app.cell
def _(annual_series, plt):
    annual_series.plot()
    plt.gca()


@app.cell
def _(annual_series, val_start):
    a_train, a_val = annual_series.split_after(val_start)
    return a_train, a_val


@app.cell
def _(a_train, a_val, annual_candidates, fit_predict):
    _, a_val_forecasts = fit_predict(annual_candidates, a_train, len(a_val))
    return (a_val_forecasts,)


@app.cell
def _(annual_candidates, annual_series, backtest, common_window):
    # One-year-ahead forecasts, refit every year. Models need different amounts of
    # history, so cut them to the years all of them cover.
    a_hf = common_window(backtest(annual_candidates, annual_series, horizon=1))[0]
    return (a_hf,)


@app.cell
def _(annual_series, pl):
    a_actual = pl.DataFrame(
        {
            "year": annual_series.time_index.year.to_numpy().astype("int32"),
            "actual": annual_series.values().ravel(),
        }
    )

    def annual_rows(series, model, source):
        """Forecast rows (source, model, year, forecast) from a TimeSeries. Annual
        series (points stamped Jan 1) pass through; monthly series are summed to
        calendar years, complete years only."""
        _df = pl.DataFrame(
            {
                "date": series.time_index.to_numpy().astype("datetime64[D]"),
                "forecast": series.values().ravel(),
            }
        )
        return (
            _df.group_by(year=pl.col("date").dt.year().cast(pl.Int32))
            .agg(pl.col("forecast").sum(), n=pl.len())
            .filter(pl.col("n") == (12 if series.freq_str == "MS" else 1))
            .select(
                pl.lit(source).alias("source"),
                pl.lit(model).alias("model"),
                "year",
                "forecast",
            )
        )

    def score_annual(rows):
        """Join forecasts to actual totals, keep only the years every model covers,
        and return (per-year % errors, per-model MAPE and mean % error)."""
        _n_models = rows.select(pl.struct("source", "model").n_unique()).item()
        _scored = (
            rows.join(a_actual, on="year")
            .filter(pl.len().over("year") == _n_models)
            .with_columns(
                pct_error=(pl.col("forecast") - pl.col("actual"))
                / pl.col("actual")
                * 100
            )
            .sort("source", "model", "year")
        )
        _summary = _scored.group_by("source", "model").agg(
            mape=pl.col("pct_error").abs().mean(),
            mean_pct_error=pl.col("pct_error").mean(),
        )
        return _scored, _summary

    return annual_rows, score_annual


@app.cell
def _(
    a_hf,
    a_val_forecasts,
    add_means,
    annual_benchmark,
    annual_ensembles,
    annual_rows,
    m_hf,
    m_val_forecasts,
    mo,
    monthly_ensembles,
    pl,
    score_annual,
):
    _annual, _monthly = "Annual model", "Monthly model, summed"
    _benchmark = (_annual, annual_benchmark)

    # Averages that mix an annual model with a summed monthly one. The summed
    # monthly models tend to run high, so pairing them with an annual model can
    # cancel some of that bias.
    _mixed = (
        [_benchmark, (_monthly, "Prophet")],
        [_benchmark, (_monthly, "AutoETS")],
    )

    def _rows(annual_forecasts, monthly_forecasts):
        _all = pl.concat(
            [annual_rows(_s, _k, _annual) for _k, _s in annual_forecasts.items()]
            + [
                annual_rows(_s, _k, _monthly)
                for _k, _fs in monthly_forecasts.items()
                for _s in (_fs if isinstance(_fs, list) else [_fs])
            ]
        )
        _means = [
            _all.join(
                pl.DataFrame(_members, schema=["source", "model"], orient="row"),
                on=["source", "model"],
            )
            .group_by("year")
            .agg(pl.col("forecast").mean(), n=pl.len())
            .filter(pl.col("n") == len(_members))
            .select(
                pl.lit("Annual + monthly mean").alias("source"),
                pl.lit(" + ".join(_m for _, _m in _members)).alias("model"),
                "year",
                "forecast",
            )
            for _members in _mixed
        ]
        return pl.concat([_all, *_means])

    annual_val_errors, _val = score_annual(
        _rows(
            add_means(a_val_forecasts, annual_ensembles),
            add_means(m_val_forecasts, monthly_ensembles),
        )
    )
    annual_backtest_errors, _bt = score_annual(
        _rows(
            add_means(a_hf, annual_ensembles),
            # Every 12th monthly backtest origin is a December, whose 12-month
            # forecast is one calendar year.
            add_means({_k: _fs[::12] for _k, _fs in m_hf.items()}, monthly_ensembles),
        )
    )

    # Small MAPE gaps over ~20 years are mostly noise, so also count the backtest
    # years in which each model's total is closer to the actual than the benchmark's.
    _abs = annual_backtest_errors.with_columns(abs_error=pl.col("pct_error").abs())
    _bench = _abs.filter(
        pl.col("source") == _benchmark[0], pl.col("model") == _benchmark[1]
    ).select("year", bench=pl.col("abs_error"))
    _wins = (
        _abs.join(_bench, on="year")
        .group_by("source", "model")
        .agg(years_beating_benchmark=(pl.col("abs_error") < pl.col("bench")).sum())
    )

    annual_comparison = (
        _val.select("source", "model", val_mape="mape")
        .join(
            _bt.rename({"mape": "backtest_mape", "mean_pct_error": "backtest_bias"}),
            on=["source", "model"],
        )
        .join(_wins, on=["source", "model"])
        # Ties are real (annual naive = summed seasonal naive); break them by name so
        # the report's row order does not change between runs.
        .sort("backtest_mape", "source", "model")
    )

    _years = annual_backtest_errors["year"]
    _val_years = annual_val_errors["year"]
    mo.vstack(
        [
            mo.md(
                f"**Annual candidates.** Validation years {_val_years.min()}–"
                f"{_val_years.max()}; backtest years {_years.min()}–{_years.max()} "
                f"({_years.n_unique()} one-year-ahead totals). MAPE, lower is better; "
                "bias is the mean % error (positive means forecasts too high). "
                "Gaps of a few tenths of a point are within noise at this sample "
                f"size: check the count of years beating {annual_benchmark} too."
            ),
            annual_comparison,
            mo.md("**Validation years: % error of each annual total**"),
            annual_val_errors.pivot(
                on="year", index=["source", "model"], values="pct_error"
            ),
        ]
    )
    return annual_backtest_errors, annual_comparison, annual_val_errors


@app.cell
def _(a_hf, annual_series, plt):
    # One-year-ahead backtest forecasts of the annual models
    annual_series.plot(label="Actual", lw=2, c="k")
    for _k, _s in a_hf.items():
        _s.plot(label=_k, lw=1)
    plt.gca()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12-month forecast

    The single monthly candidate with the lowest backtest MAPE (currently Prophet),
    refit on every month through the latest provisional one. For calendar-year
    totals, see the next section.

    The intervals come from the model's backtest errors, not its own uncertainty
    bands. For each horizon (1 to 12 months ahead), the 2.5/10/90/97.5% quantiles of
    actual ÷ forecast across every monthly origin since `bt_start` scale the point
    forecast. Totals use the same ratios computed on summed months. These are empirical
    intervals; their coverage has not yet been assessed out of sample. The current
    calendar year is reported as actual births so far plus the forecast for its
    remaining months, never as a forecast of a full year.
    """)


@app.cell
def _(m_hf, month_series, monthly_candidates, monthly_comparison, pl):
    # The best single candidate (ensembles have no model to refit).
    fc_model_name = monthly_comparison.filter(
        pl.col("model").is_in(list(monthly_candidates))
    )[0, "model"]
    # Intervals from the model's own track record: from the monthly backtest,
    # actual / forecast at every horizon (1 = next month).
    fc_errors = pl.concat(
        pl.DataFrame(
            {
                "first_month": [_f.start_time().date()] * len(_f),
                "h": range(1, len(_f) + 1),
                "forecast": _f.values().ravel(),
                "actual": month_series.slice_intersect(_f).values().ravel(),
            }
        )
        for _f in m_hf[fc_model_name]
    ).with_columns(ratio=pl.col("actual") / pl.col("forecast"))

    # Interval bounds as quantiles of actual / forecast: 80% and 95% intervals.
    fc_levels = {"lo95": 0.025, "lo80": 0.10, "hi80": 0.90, "hi95": 0.975}
    fc_ratio_q = (
        fc_errors.group_by("h")
        .agg(
            **{
                _k: pl.col("ratio").quantile(_q, interpolation="linear")
                for _k, _q in fc_levels.items()
            }
        )
        .sort("h")
    )

    def total_ratio_q(k):
        """Ratio quantiles for the total of the first k forecast months."""
        return (
            fc_errors.filter(pl.col("h") <= k)
            .group_by("first_month")
            .agg(
                ratio=pl.col("actual").sum() / pl.col("forecast").sum(),
                n=pl.len(),
            )
            .filter(pl.col("n") == k)
            .select(
                **{
                    _k: pl.col("ratio").quantile(_q, interpolation="linear")
                    for _k, _q in fc_levels.items()
                }
            )
            .row(0, named=True)
        )

    return fc_levels, fc_model_name, fc_ratio_q, total_ratio_q


@app.cell
def _(
    fc_levels,
    fc_model_name,
    fc_ratio_q,
    mo,
    month_series,
    monthly_births,
    monthly_candidates,
    pl,
    total_ratio_q,
):
    # Refit on every month through the latest provisional one; forecast the next 12.
    fc_cutoff = month_series.end_time()
    fc_model = monthly_candidates[fc_model_name]()
    fc_model.fit(month_series)
    _point = fc_model.predict(12)
    forecast_12m = (
        pl.DataFrame(
            {
                "month": _point.time_index.to_numpy().astype("datetime64[D]"),
                "h": range(1, 13),
                "forecast": _point.values().ravel(),
            }
        )
        .join(fc_ratio_q, on="h")
        .with_columns(pl.col(_k) * pl.col("forecast") for _k in fc_levels)
    )

    def _total_row(label, months, actual=0):
        """Point and interval for (actual so far +) the sum of the first `months`
        forecast months."""
        _sum = forecast_12m["forecast"].head(months).sum()
        _q = total_ratio_q(months)
        return {"period": label, "forecast": actual + _sum} | {
            _k: actual + _sum * _q[_k] for _k in fc_levels
        }

    # The current calendar year is partly observed: its total is actual births so far
    # plus the forecast for the remaining months, labelled as such.
    _left = 12 - fc_cutoff.month
    _ytd = monthly_births.filter(pl.col("year") == str(fc_cutoff.year))["births"].sum()
    _end = forecast_12m["month"][-1]
    forecast_totals = pl.DataFrame(
        (
            [
                _total_row(
                    f"{fc_cutoff.year} (actual Jan-{fc_cutoff:%b} + forecast)",
                    _left,
                    _ytd,
                )
            ]
            if _left
            else []
        )
        + [
            _total_row(
                f"Next 12 months ({forecast_12m['month'][0]:%b %Y}-{_end:%b %Y})",
                12,
            )
        ]
    )

    _cols = ["forecast", *fc_levels]
    mo.vstack(
        [
            mo.md(
                f"**{fc_model_name}, trained through {fc_cutoff:%b %Y}.** "
                "Births, with empirical 80% and 95% intervals."
            ),
            forecast_totals.with_columns(pl.col(_cols).round(0).cast(pl.Int64)),
            forecast_12m.select(
                pl.col("month").dt.strftime("%b %Y"),
                pl.col(_cols).round(0).cast(pl.Int64),
            ),
        ]
    )
    return fc_cutoff, fc_model, forecast_12m, forecast_totals


@app.cell
def _(fc_model_name, forecast_12m, month_series, pd, plt):
    _recent = month_series.drop_before(pd.Timestamp("2021-12-01"))
    _x = forecast_12m["month"].to_numpy()
    _fig, _ax = plt.subplots(figsize=(9, 4))
    _ax.plot(
        _recent.time_index,
        _recent.values().ravel(),
        color="black",
        label="Actual",
    )
    _ax.fill_between(
        _x,
        forecast_12m["lo95"],
        forecast_12m["hi95"],
        alpha=0.2,
        color="C0",
        label="95% interval",
    )
    _ax.fill_between(
        _x,
        forecast_12m["lo80"],
        forecast_12m["hi80"],
        alpha=0.35,
        color="C0",
        label="80% interval",
    )
    _ax.plot(
        _x,
        forecast_12m["forecast"],
        color="C0",
        label=f"{fc_model_name} forecast",
    )
    _ax.set_ylabel("Births per month")
    _ax.legend(loc="lower left")
    _ax  # noqa: B018 - marimo displays the cell's final expression


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Calendar-year forecast

    The annual comparison is led by the mean of damped Holt (annual series) and the
    best monthly model (currently Prophet) summed to calendar years. Treat that lead with care: the mixed means were
    added after seeing that summed monthly forecasts run high, and the gap to damped
    Holt alone is within noise. So this section reports all three.

    The annual backtest above forecasts each year from the December before it. A real
    forecast of next year is made earlier: from the latest provisional month, with
    final annual totals only through two years back. The backtest here repeats that
    timing every year. The 80% interval scales the forecast by the 10% and 90%
    quantiles of actual ÷ forecast in that backtest. With about 20 years, a 95%
    interval would only be the most extreme years, so none is given.
    """)


@app.cell
def _(
    annual_benchmark,
    annual_candidates,
    annual_rows,
    annual_series,
    bt_start,
    fc_cutoff,
    fc_levels,
    fc_model,
    fc_model_name,
    mo,
    month_series,
    monthly_candidates,
    pd,
    pl,
    score_annual,
):
    cy_year = fc_cutoff.year + 1
    # Lead times at forecast time: years past the last final annual total, and
    # months from the cutoff through December of cy_year.
    _years_ahead = cy_year - annual_series.end_time().year
    _months_ahead = 24 - fc_cutoff.month
    _annual_model = annual_candidates[annual_benchmark]

    def _rows(annual, monthly):
        """Calendar-year rows for the annual model, the summed monthly forecasts
        (one per origin) and their mean."""
        _parts = pl.concat(
            [annual_rows(annual, annual_benchmark, "Annual model")]
            + [
                annual_rows(_f, fc_model_name, "Monthly model, summed")
                for _f in monthly
            ]
        )
        _mean = (
            _parts.group_by("year")
            .agg(pl.col("forecast").mean(), n=pl.len())
            .filter(pl.col("n") == 2)
            .select(
                pl.lit("Annual + monthly mean").alias("source"),
                pl.lit(f"{annual_benchmark} + {fc_model_name}").alias("model"),
                "year",
                "forecast",
            )
        )
        return pl.concat([_parts, _mean])

    # Backtest at the same lead times: monthly origins in the cutoff's calendar month
    # each year, annual forecasts _years_ahead steps out.
    _errors, _summary = score_annual(
        _rows(
            _annual_model().historical_forecasts(
                annual_series, forecast_horizon=_years_ahead
            ),
            monthly_candidates[fc_model_name]().historical_forecasts(
                month_series,
                start=bt_start - pd.DateOffset(months=_months_ahead - 12),
                forecast_horizon=_months_ahead,
                stride=12,
                last_points_only=False,
            ),
        )
    )
    _ratio_q = _errors.group_by("source", "model").agg(
        **{
            _k: (pl.col("actual") / pl.col("forecast")).quantile(
                fc_levels[_k], interpolation="linear"
            )
            for _k in ("lo80", "hi80")
        }
    )

    cy_forecast = (
        _rows(
            _annual_model().fit(annual_series).predict(_years_ahead),
            [fc_model.predict(_months_ahead)],
        )
        .filter(pl.col("year") == cy_year)
        .join(_ratio_q, on=["source", "model"])
        .join(
            _summary.rename(
                {"mape": "backtest_mape", "mean_pct_error": "backtest_bias"}
            ),
            on=["source", "model"],
        )
        .with_columns(pl.col("lo80", "hi80") * pl.col("forecast"))
        .sort("backtest_mape", "source", "model")
    )

    _years = _errors["year"]
    mo.vstack(
        [
            mo.md(
                f"**{cy_year} births**, forecast from data through {fc_cutoff:%b %Y} "
                f"and final totals through {annual_series.end_time().year}. Backtest "
                f"at the same lead times: {_years.min()}–{_years.max()} "
                f"({_years.n_unique()} years)."
            ),
            cy_forecast.with_columns(
                pl.col("forecast", "lo80", "hi80").round(0).cast(pl.Int64)
            ),
        ]
    )
    return (cy_forecast,)


@app.cell
def _(
    annual_backtest_errors,
    annual_comparison,
    annual_val_errors,
    bt_start,
    cy_forecast,
    fc_cutoff,
    fc_levels,
    fc_model_name,
    forecast_12m,
    forecast_totals,
    mo,
    monthly_comparison,
    pl,
    root,
):
    # Side effect: save comparisons and forecasts, named by the training cutoff. No
    # run date, so rerunning on the same data leaves the files unchanged.
    _cutoff = f"{fc_cutoff:%Y-%m}"
    _reports = root / "reports"
    monthly_comparison.with_columns(
        training_cutoff=pl.lit(_cutoff), backtest_start=pl.lit(f"{bt_start:%Y-%m}")
    ).write_csv(_reports / f"monthly-model-comparison-{_cutoff}.csv")
    annual_comparison.with_columns(training_cutoff=pl.lit(_cutoff)).write_csv(
        _reports / f"annual-model-comparison-{_cutoff}.csv"
    )
    annual_backtest_errors.write_csv(_reports / f"annual-backtest-errors-{_cutoff}.csv")
    annual_val_errors.write_csv(_reports / f"annual-validation-errors-{_cutoff}.csv")
    cy_forecast.with_columns(training_cutoff=pl.lit(_cutoff)).write_csv(
        _reports / f"dc-births-calendar-year-forecast-{_cutoff}.csv"
    )

    fc_path = _reports / f"dc-births-forecast-{_cutoff}.csv"
    pl.concat(
        [
            forecast_12m.select(
                pl.lit("month").alias("kind"),
                pl.col("month").dt.strftime("%Y-%m").alias("period"),
                "forecast",
                *fc_levels,
            ),
            forecast_totals.select(
                pl.lit("total").alias("kind"), "period", "forecast", *fc_levels
            ),
        ]
    ).with_columns(
        pl.col("forecast", *fc_levels).round(1),
        model=pl.lit(f"darts monthly_candidates[{fc_model_name!r}]"),
        training_cutoff=pl.lit(_cutoff),
        interval_method=pl.lit(
            f"quantiles of backtest actual/forecast, forecasts from {bt_start:%Y-%m}"
        ),
    ).write_csv(fc_path)
    mo.md(f"Saved forecasts and comparison tables to `{_reports.relative_to(root)}/`.")


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(r"""
    **TODO: rate × population model**

    Forecast births as *fertility rate × women at risk* instead of forecasting the count directly:

    1. Get DC births by mother's age group from CDC WONDER, and DC female population by
       age (15–44) from Census population estimates.
    2. Compute age-specific fertility rates, or the general fertility rate if the age
       groups get too sparse.
    3. Forecast the rates (they move slowly) and the female population separately.
       DC's high migration makes the population side important.
    4. Multiply them to get projected births, then add them as a candidate in the
       annual section, with the same validation split, backtest window and MAPE.
    """),
        kind="info",
    )


if __name__ == "__main__":
    app.run()
