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
    from darts.models import ExponentialSmoothing, NaiveDrift, NaiveSeasonal, Prophet

    return (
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
    return annual_path, monthly_path, processed_dir, val_start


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
def _(m_baseline, m_model, month_series):
    # With last_points_only=True (the default) each point is a 12-months-ahead
    # forecast, refit on all data before it. Prophet refits at every step, so this
    # cell is slow; stride=12 or retrain=False would speed it up.
    m_hf_baseline = m_baseline.historical_forecasts(
        month_series, forecast_horizon=12
    )
    m_hf = m_model.historical_forecasts(month_series, forecast_horizon=12)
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

    darts' `AutoARIMA` and `AutoETS` need `statsforecast`, which can't be installed here
    (it requires pandas < 3 and has no build for Python 3.15). Instead, each model's
    settings are chosen by AICc on the training data using statsmodels, which is what
    the auto versions do.
    """)


@app.cell
def _(m_train, mo, pl):
    # Choose the SARIMA order and Holt-Winters configuration by AICc on the training
    # data only. AICc is only comparable within a model family, not across them.
    # The chosen settings stay fixed in the backtest below, so early backtest points
    # use settings picked with later data (a small look-ahead).
    import itertools
    import warnings

    from statsmodels.tsa.arima.model import ARIMA as SMARIMA
    from statsmodels.tsa.holtwinters import (
        ExponentialSmoothing as SMExponentialSmoothing,
    )

    _y = m_train.to_series()
    _sarima_fits, _ets_fits = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # statsmodels convergence warnings
        # d = D = 1: difference once for the trend and once for the 12-month season
        for _p, _q, _P, _Q in itertools.product(
            range(3), range(3), range(2), range(2)
        ):
            _res = SMARIMA(
                _y, order=(_p, 1, _q), seasonal_order=(_P, 1, _Q, 12)
            ).fit()
            _sarima_fits.append(
                {"p": _p, "q": _q, "P": _P, "Q": _Q, "aicc": _res.aicc}
            )
        for (_trend, _damped), _seasonal in itertools.product(
            [(None, False), ("add", False), ("add", True)], ["add", "mul"]
        ):
            _res = SMExponentialSmoothing(
                _y,
                trend=_trend,
                damped_trend=_damped,
                seasonal=_seasonal,
                seasonal_periods=12,
            ).fit()
            _ets_fits.append(
                {
                    "trend": _trend,
                    "damped": _damped,
                    "seasonal": _seasonal,
                    "aicc": _res.aicc,
                }
            )

    sarima_selection = pl.DataFrame(_sarima_fits).sort("aicc")
    ets_selection = pl.DataFrame(_ets_fits).sort("aicc")
    mo.hstack([sarima_selection.head(5), ets_selection])
    return ets_selection, sarima_selection, warnings


@app.cell
def _(
    ExponentialSmoothing,
    ets_selection,
    m_train,
    m_val,
    sarima_selection,
    warnings,
):
    from darts.models import ARIMA
    from darts.utils.utils import ModelMode, SeasonalityMode

    # Build the darts models from the best (lowest AICc) settings above
    _best = sarima_selection.row(0, named=True)
    m_sarima = ARIMA(
        p=_best["p"],
        d=1,
        q=_best["q"],
        seasonal_order=(_best["P"], 1, _best["Q"], 12),
    )

    _best = ets_selection.row(0, named=True)
    m_ets = ExponentialSmoothing(
        trend=ModelMode.ADDITIVE if _best["trend"] == "add" else None,
        damped=_best["damped"],
        seasonal=SeasonalityMode.ADDITIVE
        if _best["seasonal"] == "add"
        else SeasonalityMode.MULTIPLICATIVE,
        seasonal_periods=12,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_sarima.fit(m_train)
        m_ets.fit(m_train)
    month_sarima = m_sarima.predict(len(m_val))
    month_ets = m_ets.predict(len(m_val))
    return m_ets, m_sarima, month_ets, month_sarima


@app.cell
def _(m_ets, m_sarima, month_series, warnings):
    # Same setup as the existing monthly backtests: 12-months-ahead forecasts, refit
    # at every step on all the data before it. Takes a minute or two.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_hf_sarima = m_sarima.historical_forecasts(
            month_series, forecast_horizon=12
        )
        m_hf_ets = m_ets.historical_forecasts(month_series, forecast_horizon=12)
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
    # backtest, cut to the dates all models cover so every model is scored on the
    # same months. MAPE throughout; lower is better.
    _val = {
        "Seasonal naive": month_baseline,
        "Prophet": month_forecast,
        "SARIMA": month_sarima,
        "ETS": month_ets,
    }
    _hf = {
        "Seasonal naive": m_hf_baseline,
        "Prophet": m_hf,
        "SARIMA": m_hf_sarima,
        "ETS": m_hf_ets,
    }
    _start = max(_s.start_time() for _s in _hf.values())
    _end = min(_s.end_time() for _s in _hf.values())
    _hf = {_k: _s.slice(_start, _end) for _k, _s in _hf.items()}

    # Simple averages of model forecasts (no refitting needed). Combining forecasts
    # is one of the most reliable accuracy gains in the forecasting literature (M4).
    for _members in (["SARIMA", "ETS"], ["SARIMA", "ETS", "Prophet"]):
        _name = "Mean of " + " + ".join(_members)
        for _d in (_val, _hf):
            _d[_name] = sum(
                (_d[_m] for _m in _members[1:]), _d[_members[0]]
            ) / len(_members)

    monthly_comparison = pl.DataFrame(
        {
            "model": list(_val),
            "val_mape": [mape(m_val, _s) for _s in _val.values()],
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


@app.cell
def _(m_val, month_ets, month_forecast, month_sarima, plt):
    # Validation period: actuals against each model's forecast
    m_val.plot(label="Actual")
    month_forecast.plot(label="Prophet")
    month_sarima.plot(label="SARIMA")
    month_ets.plot(label="ETS")
    ((month_sarima + month_ets) / 2).plot(label="Mean of SARIMA + ETS")
    plt.gca()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Aggregate to annual count
    """)


@app.cell
def _(month_forecast, pl):
    # Roll the monthly validation forecast up to annual totals, keeping only years
    # where the forecast covers all 12 months. The latest year is partial (the
    # series ends at the latest provisional month), so its total isn't comparable.
    agg = (
        pl.DataFrame(
            {
                "month_year": month_forecast.time_index.to_numpy().astype(
                    "datetime64[D]"
                ),
                "births": month_forecast.values().ravel(),
            }
        )
        .with_columns(year=pl.col("month_year").dt.year())
        .group_by("year")
        .agg(total=pl.col("births").sum(), n_months=pl.len())
        .filter(pl.col("n_months") == 12)
        .drop("n_months")
        .sort("year")
    )
    agg
    return (agg,)


@app.cell
def _(monthly_births, pl):
    # Actual annual totals from monthly data, complete years only. The latest
    # provisional year is dropped because its partial total looks like a sharp drop.
    agg_month = (
        monthly_births.group_by(pl.col("year").cast(pl.Int32))
        .agg(total=pl.col("births").sum(), n_months=pl.len())
        .filter(pl.col("n_months") == 12)
        .drop("n_months")
        .sort("year")
    )
    agg_month
    return (agg_month,)


@app.cell(hide_code=True)
def _(agg, agg_month, pl):
    # Prophet's annual totals vs actuals for the complete validation years.
    agg_comparison = (
        agg.join(agg_month, on="year", suffix="_actual")
        .rename({"total": "forecast", "total_actual": "actual"})
        .with_columns(
            pct_error=(pl.col("forecast") - pl.col("actual"))
            / pl.col("actual")
            * 100
        )
    )
    agg_comparison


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
