import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import polars as pl
    from darts import TimeSeries
    from darts.metrics import mape
    from darts.models import (
        AutoARIMA,
        AutoETS,
        ExponentialSmoothing,
        NaiveDrift,
        NaiveSeasonal,
        Prophet,
    )

    return (
        AutoARIMA,
        AutoETS,
        ExponentialSmoothing,
        NaiveDrift,
        NaiveSeasonal,
        Prophet,
        TimeSeries,
        mape,
        mo,
        pd,
        pl,
        plt,
    )


@app.cell
def _(mo, pd):
    root = mo.notebook_dir().parent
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

    ## Annual
    """)


@app.cell
def _(TimeSeries, annual_path, pl, processed_dir):
    annual_births = (
        pl.scan_csv(annual_path, missing_columns="insert")
        .filter(pl.col("Notes").is_null())
        # Drop provisional years: the latest one is usually a partial year
        .filter(~pl.col("Year").cast(pl.String).str.contains("Provisional"))
        .select(
            pl.col("Year Code").cast(pl.String).alias("year"),
            pl.col("Births").alias("births"),
        )
        .with_columns(pl.col("year").str.to_date("%Y").alias("year_date"))
        # Final years overlap across export files (e.g. 2023-2024 appear in both the
        # 2007-2024 and provisional exports); unique() drops the identical duplicates.
        .unique()
        .sort("year_date")
        .collect()
    )

    annual_series = TimeSeries.from_dataframe(
        annual_births, time_col="year_date", value_cols="births"
    )

    # Side effect: writes a processed copy named by the year range it covers.
    a_first, a_last = annual_births["year"].min(), annual_births["year"].max()
    annual_births.write_csv(
        processed_dir / f"dc-annual-births-{a_first}-{a_last}.csv"
    )
    return (annual_series,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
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
            pl.col("Month Code")
            .cast(pl.String)
            .str.pad_start(2, "0")
            .alias("month"),
            pl.col("Births").alias("births"),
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
    monthly_births.write_csv(
        processed_dir / f"dc-monthly-births-{m_first}-{m_last}.csv"
    )
    return month_series, monthly_births


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Forecasts

    ## Forecast with annual data
    """)


@app.cell
def _(annual_series, plt):
    annual_series.plot()
    plt.gca()


@app.cell
def _(annual_series, val_start):
    a_train, a_val = annual_series.split_after(val_start)
    return a_train, a_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Baseline model
    """)


@app.cell
def _(NaiveDrift, a_train, a_val, mape):
    # NaiveDrift extends the straight line from the first to the last training point.
    a_baseline = NaiveDrift()
    a_baseline.fit(a_train)
    annual_baseline = a_baseline.predict(len(a_val))
    annual_baseline_mape = mape(a_val, annual_baseline)
    annual_baseline
    return a_baseline, annual_baseline, annual_baseline_mape


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Damped Holt model
    """)


@app.cell
def _(ExponentialSmoothing, a_train, a_val, mape):
    # Holt's linear trend (darts defaults to an additive trend) with damping, so the
    # trend flattens out over the horizon instead of extrapolating indefinitely.
    a_model = ExponentialSmoothing(seasonal=None, damped=True)
    a_model.fit(a_train)
    annual_forecast = a_model.predict(len(a_val))
    annual_model_mape = mape(a_val, annual_forecast)
    annual_forecast
    return a_model, annual_forecast, annual_model_mape


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model comparison
    """)


@app.cell
def _(annual_baseline_mape, annual_model_mape):
    # The annual validation set has only 3 points (2023-2025), so these MAPEs are
    # noisy; the backtests below are the more reliable comparison.
    print(
        f"Baseline: Mean Absolute Percentage Error (MAPE): {annual_baseline_mape:.2f}%"
    )
    print(
        f"Damped Holt: Mean Absolute Percentage Error (MAPE): {annual_model_mape:.2f}%"
    )


@app.cell
def _(a_baseline, a_model, annual_series):
    # Expanding-window, one-step-ahead forecasts: the model is refit at every step
    # (retrain=True by default) and predicts the next year, from the earliest
    # start darts allows through to the end of the series.
    a_hf = a_model.historical_forecasts(
        annual_series, forecast_horizon=1, stride=1
    )
    a_hf_baseline = a_baseline.historical_forecasts(
        annual_series, forecast_horizon=1, stride=1
    )
    return a_hf, a_hf_baseline


@app.cell
def _(a_baseline, a_hf_baseline, annual_series):
    # backtest() defaults to MAPE, so this is the mean MAPE across the historical forecasts.
    a_baseline.backtest(
        annual_series, historical_forecasts=a_hf_baseline, last_points_only=True
    )


@app.cell
def _(a_hf, a_model, annual_series):
    a_model.backtest(annual_series, historical_forecasts=a_hf, last_points_only=True)


@app.cell
def _(
    a_hf,
    a_hf_baseline,
    annual_baseline,
    annual_forecast,
    annual_series,
    plt,
):
    annual_series.plot(label="Actual")
    a_hf.plot(label="Damped Holt historical forecast")
    annual_forecast.plot(label="Damped Holt val predictions")
    a_hf_baseline.plot(label="Baseline historical forecast")
    annual_baseline.plot(label="Baseline val predictions")
    plt.gca()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Forecast with monthly data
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
def _(NaiveSeasonal, m_train, m_val, mape):
    # Seasonal naive: each forecast month repeats the same month from the last year of training.
    m_baseline = NaiveSeasonal(K=12)
    m_baseline.fit(m_train)
    month_baseline = m_baseline.predict(n=len(m_val))
    baseline_mape = mape(m_val, month_baseline)
    return baseline_mape, m_baseline, month_baseline


@app.cell
def _(Prophet, m_train, m_val):
    # Default Prophet on monthly data: yearly seasonality is on; weekly/daily are
    # auto-disabled because the data has no sub-monthly resolution.
    m_model = Prophet()
    m_model.fit(m_train)
    month_forecast = m_model.predict(n=len(m_val))
    return m_model, month_forecast


@app.cell
def _(bt_start, m_baseline, m_model, month_series):
    # With last_points_only=True (the default) each point is a 12-months-ahead
    # forecast, refit on all data before it. Prophet refits at every step, so this
    # cell is slow; stride=12 or retrain=False would speed it up.
    m_hf_baseline = m_baseline.historical_forecasts(
        month_series, start=bt_start, forecast_horizon=12
    )
    m_hf = m_model.historical_forecasts(
        month_series, start=bt_start, forecast_horizon=12
    )
    return m_hf, m_hf_baseline


@app.cell
def _(m_baseline, m_hf_baseline, month_series):
    # Mean MAPE (backtest default) of the 12-month-ahead historical forecasts.
    m_baseline.backtest(
        month_series, historical_forecasts=m_hf_baseline, last_points_only=True
    )


@app.cell
def _(m_hf, m_model, month_series):
    m_model.backtest(month_series, historical_forecasts=m_hf, last_points_only=True)


@app.cell
def _(baseline_mape, m_val, mape, month_forecast):
    # Validation is Jan 2023 through the latest provisional month.
    error_mape = mape(m_val, month_forecast)
    print(
        f"Baseline: Mean Absolute Percentage Error (MAPE): {baseline_mape:.2f}%"
    )
    print(f"Prophet: Mean Absolute Percentage Error (MAPE): {error_mape:.2f}%")


@app.cell
def _(m_hf, month_forecast, month_series, plt):
    month_series.plot(label="Actual Births")
    month_forecast.plot(label="Forecasted Births")
    m_hf.plot(label="Historical forecast")
    plt.gca()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### More models: seasonal ARIMA, ETS and ensembles

    darts' `AutoARIMA` and `AutoETS` (from `statsforecast`) choose each model's
    specification by information criterion. Because the search runs inside `fit()`,
    every backtest refit re-selects the specification using only the data before it,
    so there is no look-ahead from picking settings on later data. The one fixed
    choice is AutoARIMA's seasonal differencing, `D=1`; the other orders are searched.
    """)


@app.cell
def _(AutoARIMA, AutoETS, m_train, m_val, mo):
    m_sarima = AutoARIMA(season_length=12, D=1)
    m_ets = AutoETS(season_length=12)
    m_sarima.fit(m_train)
    m_ets.fit(m_train)
    month_sarima = m_sarima.predict(len(m_val))
    month_ets = m_ets.predict(len(m_val))

    # Specifications chosen on the training data. statsforecast stores the ARIMA
    # orders as arma = (p, q, P, Q, period, d, D).
    _p, _q, _P, _Q, _s, _d, _D = m_sarima.model.model_["arma"]
    mo.md(
        f"Chosen on training data: **SARIMA({_p},{_d},{_q})({_P},{_D},{_Q}){_s}** "
        f"and **{m_ets.model.model_['method']}**"
    )
    return m_ets, m_sarima, month_ets, month_sarima


@app.cell
def _(bt_start, m_ets, m_sarima, month_series):
    # Same setup as the existing monthly backtests: 12-months-ahead forecasts, refit
    # (and re-selected) at every step on all the data before it. AutoARIMA's search
    # makes this the slowest cell, about 5 minutes; AutoETS takes under 30 seconds.
    m_hf_sarima = m_sarima.historical_forecasts(
        month_series, start=bt_start, forecast_horizon=12
    )
    m_hf_ets = m_ets.historical_forecasts(
        month_series, start=bt_start, forecast_horizon=12
    )
    return m_hf_ets, m_hf_sarima


@app.cell
def _(
    m_hf,
    m_hf_baseline,
    m_hf_ets,
    m_hf_sarima,
    m_val,
    mape,
    mo,
    month_baseline,
    month_ets,
    month_forecast,
    month_sarima,
    month_series,
    pl,
):
    # Compare every monthly model on (1) the single validation split and (2) the
    # backtest. Every backtest starts at bt_start; the slice below is a guard that
    # keeps scoring on the same months if a model ever covers a different window. MAPE throughout; lower is better.
    month_val_forecasts = {
        "Seasonal naive": month_baseline,
        "Prophet": month_forecast,
        "AutoARIMA": month_sarima,
        "AutoETS": month_ets,
    }
    _hf = {
        "Seasonal naive": m_hf_baseline,
        "Prophet": m_hf,
        "AutoARIMA": m_hf_sarima,
        "AutoETS": m_hf_ets,
    }
    _start = max(_s.start_time() for _s in _hf.values())
    _end = min(_s.end_time() for _s in _hf.values())
    _hf = {_k: _s.slice(_start, _end) for _k, _s in _hf.items()}

    # Simple averages of model forecasts (no refitting needed). Combining forecasts
    # is one of the most reliable accuracy gains in the forecasting literature (M4).
    ensembles = (["AutoARIMA", "AutoETS"], ["AutoARIMA", "AutoETS", "Prophet"])
    for _members in ensembles:
        _name = "Mean of " + " + ".join(_members)
        for _d in (month_val_forecasts, _hf):
            _d[_name] = sum(
                (_d[_m] for _m in _members[1:]), _d[_members[0]]
            ) / len(_members)

    monthly_comparison = pl.DataFrame(
        {
            "model": list(month_val_forecasts),
            "val_mape": [
                mape(m_val, _s) for _s in month_val_forecasts.values()
            ],
            "backtest_mape": [mape(month_series, _s) for _s in _hf.values()],
        }
    ).sort("backtest_mape")

    mo.vstack(
        [
            mo.md(
                f"Backtest window: {_start:%b %Y} to {_end:%b %Y} (12-months-ahead forecasts)"
            ),
            monthly_comparison,
        ]
    )
    return ensembles, month_val_forecasts


@app.cell
def _(m_val, month_ets, month_forecast, month_sarima, plt):
    # Validation period: actuals against each model's forecast
    m_val.plot(label="Actual")
    month_forecast.plot(label="Prophet")
    month_sarima.plot(label="AutoARIMA")
    month_ets.plot(label="AutoETS")
    ((month_sarima + month_ets) / 2).plot(label="Mean of AutoARIMA + AutoETS")
    plt.gca()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Aggregate to annual count

    Sum each monthly model's forecasts to calendar-year totals and compare them with
    the annual damped Holt model. Only complete years count: the latest year is
    partial (the series ends at the latest provisional month).
    """)


@app.cell
def _(monthly_births, pl):
    # Actual annual totals from monthly data, complete years only. The latest
    # provisional year is dropped because its partial total looks like a sharp drop.
    agg_month = (
        monthly_births.group_by(pl.col("year").cast(pl.Int32))
        .agg(actual=pl.col("births").sum(), n_months=pl.len())
        .filter(pl.col("n_months") == 12)
        .drop("n_months")
        .sort("year")
    )
    return (agg_month,)


@app.cell
def _(agg_month, pl):
    def annual_totals(series, name):
        """Sum a monthly TimeSeries to calendar-year totals, complete years only."""
        return (
            pl.DataFrame(
                {
                    "month_year": series.time_index.to_numpy().astype(
                        "datetime64[D]"
                    ),
                    "births": series.values().ravel(),
                }
            )
            .group_by(year=pl.col("month_year").dt.year())
            .agg(forecast=pl.col("births").sum(), n_months=pl.len())
            .filter(pl.col("n_months") == 12)
            .select("year", pl.lit(name).alias("model"), "forecast")
        )

    def annual_points(series, name):
        """An annual TimeSeries (points stamped Jan 1) as year/model/forecast rows."""
        return pl.DataFrame(
            {
                "year": series.time_index.year.to_numpy().astype("int32"),
                "forecast": series.values().ravel(),
            }
        ).select("year", pl.lit(name).alias("model"), "forecast")

    def score_annual(rows):
        """Join forecasts to actual totals, keep only years every model covers,
        and return (per-year errors, per-model MAPE)."""
        _n_models = rows["model"].n_unique()
        _scored = (
            rows.join(agg_month, on="year")
            .filter(pl.len().over("year") == _n_models)
            .with_columns(
                pct_error=(pl.col("forecast") - pl.col("actual"))
                / pl.col("actual")
                * 100
            )
            .sort("model", "year")
        )
        _summary = (
            _scored.group_by("model")
            .agg(
                mape=pl.col("pct_error").abs().mean(),
                mean_pct_error=pl.col("pct_error").mean(),
            )
            .sort("mape")
        )
        return _scored, _summary

    return annual_points, annual_totals, score_annual


@app.cell
def _(
    annual_forecast,
    annual_points,
    annual_totals,
    mo,
    month_val_forecasts,
    pl,
    score_annual,
):
    # Validation years (2023 onward): each monthly model's validation forecast summed
    # to calendar years, next to the annual damped Holt forecast for the same years.
    # Only a few years, so treat this as a sanity check; the backtest below is the
    # more reliable comparison.
    agg_comparison, _summary = score_annual(
        pl.concat(
            [annual_totals(_s, _k) for _k, _s in month_val_forecasts.items()]
            + [annual_points(annual_forecast, "Damped Holt (annual)")]
        )
    )
    mo.vstack(
        [
            mo.md("**Validation years: % error of the annual total**"),
            mo.hstack(
                [
                    _summary,
                    agg_comparison.pivot(
                        on="year", index="model", values="pct_error"
                    ),
                ]
            ),
        ]
    )


@app.cell
def _(
    a_hf,
    annual_points,
    annual_totals,
    bt_start,
    ensembles,
    m_baseline,
    m_ets,
    m_model,
    m_sarima,
    mo,
    month_series,
    pl,
    score_annual,
):
    # Annual backtest of the monthly models. Each December from 2005 on, refit on all
    # data so far, forecast the next 12 months and sum them to a calendar-year total.
    # That matches the damped Holt backtest above: one year ahead, refit every year.
    _models = {
        "Seasonal naive": m_baseline,
        "Prophet": m_model,
        "AutoARIMA": m_sarima,
        "AutoETS": m_ets,
    }
    _yearly = {
        _k: _m.historical_forecasts(
            month_series,
            start=bt_start,
            forecast_horizon=12,
            stride=12,
            last_points_only=False,
        )
        for _k, _m in _models.items()
    }
    for _members in ensembles:
        _yearly["Mean of " + " + ".join(_members)] = [
            sum(_fs[1:], _fs[0]) / len(_fs)
            for _fs in zip(*(_yearly[_m] for _m in _members))
        ]

    annual_backtest, _summary = score_annual(
        pl.concat(
            [
                annual_totals(_s, _k)
                for _k, _forecasts in _yearly.items()
                for _s in _forecasts
            ]
            + [annual_points(a_hf, "Damped Holt (annual)")]
        )
    )
    mo.vstack(
        [
            mo.md(
                f"**Annual backtest, {annual_backtest['year'].min()}–"
                f"{annual_backtest['year'].max()}** (one-year-ahead totals)"
            ),
            _summary,
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12-month forecast

    Prophet, refit on every month through the latest provisional one. Among the monthly
    models it has the lowest 12-months-ahead backtest MAPE and the most accurate
    one-year-ahead annual totals, about level with the annual damped Holt model.

    The intervals come from Prophet's backtest errors, not from Prophet's own uncertainty
    bands. For each horizon (1 to 12 months ahead), the 2.5/10/90/97.5% quantiles of
    actual ÷ forecast across every monthly origin since `bt_start` scale the point
    forecast. Totals use the same ratios computed on summed months. Past forecasts ran
    about 1–2% high as births fell, so the intervals sit mostly below the point forecast.
    The current calendar year is reported as actual births so far plus the forecast
    for its remaining months, never as a forecast of a full year.
    """)


@app.cell
def _(bt_start, m_model, month_series, pl):
    # Intervals from Prophet's own track record rather than its model-based bands:
    # refit every month from bt_start, forecast the next 12 months each time, and
    # record actual / forecast at every horizon (1 = next month).
    _hf = m_model.historical_forecasts(
        month_series,
        start=bt_start,
        forecast_horizon=12,
        stride=1,
        last_points_only=False,
    )
    fc_errors = pl.concat(
        pl.DataFrame(
            {
                "first_month": [_f.start_time().date()] * len(_f),
                "h": range(1, len(_f) + 1),
                "forecast": _f.values().ravel(),
                "actual": month_series.slice_intersect(_f).values().ravel(),
            }
        )
        for _f in _hf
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

    return fc_levels, fc_ratio_q, total_ratio_q


@app.cell
def _(
    Prophet,
    fc_levels,
    fc_ratio_q,
    mo,
    month_series,
    monthly_births,
    pl,
    total_ratio_q,
):
    # Refit on every month through the latest provisional one; forecast the next 12.
    fc_cutoff = month_series.end_time()
    fc_model = Prophet()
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
    _ytd = monthly_births.filter(pl.col("year") == str(fc_cutoff.year))[
        "births"
    ].sum()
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
                f"**Prophet, trained through {fc_cutoff:%b %Y}.** "
                "Births, with 80% and 95% intervals."
            ),
            forecast_totals.with_columns(pl.col(_cols).round(0).cast(pl.Int64)),
            forecast_12m.select(
                pl.col("month").dt.strftime("%b %Y"),
                pl.col(_cols).round(0).cast(pl.Int64),
            ),
        ]
    )
    return fc_cutoff, forecast_12m, forecast_totals


@app.cell
def _(forecast_12m, month_series, pd, plt):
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
    _ax.plot(_x, forecast_12m["forecast"], color="C0", label="Prophet forecast")
    _ax.set_ylabel("Births per month")
    _ax.legend(loc="lower left")
    _ax


@app.cell
def _(
    bt_start,
    fc_cutoff,
    fc_levels,
    forecast_12m,
    forecast_totals,
    mo,
    pd,
    pl,
    root,
):
    # Side effect: save the forecast, named by its training cutoff, with metadata.
    fc_path = root / "reports" / f"dc-births-forecast-{fc_cutoff:%Y-%m}.csv"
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
        model=pl.lit("darts Prophet() defaults"),
        training_cutoff=pl.lit(f"{fc_cutoff:%Y-%m}"),
        interval_method=pl.lit(
            f"quantiles of backtest actual/forecast, forecasts from {bt_start:%Y-%m}"
        ),
        generated_on=pl.lit(str(pd.Timestamp.today().date())),
    ).write_csv(fc_path)
    mo.md(f"Saved `{fc_path.relative_to(root)}`")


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
    4. Multiply them to get projected births, then backtest against the models above
       with the same window and MAPE.
    """),
        kind="info",
    )


if __name__ == "__main__":
    app.run()
