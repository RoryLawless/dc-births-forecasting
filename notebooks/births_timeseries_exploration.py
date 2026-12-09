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
        .unique()
        .sort("year_date")
        .collect()
    )

    annual_series = TimeSeries.from_dataframe(
        annual_births, time_col="year_date", value_cols="births"
    )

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
        .filter(pl.col("Notes").is_null())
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
    print(f"Baseline: Mean Absolute Percentage Error (MAPE): {annual_baseline_mape:.2f}%")
    print(f"Damped Holt: Mean Absolute Percentage Error (MAPE): {annual_model_mape:.2f}%")


@app.cell
def _(a_baseline, a_model, annual_series):
    a_hf = a_model.historical_forecasts(annual_series, forecast_horizon=1, stride=1)
    a_hf_baseline = a_baseline.historical_forecasts(annual_series, forecast_horizon=1, stride=1)
    return a_hf, a_hf_baseline


@app.cell
def _(a_baseline, a_hf_baseline, annual_series):
    a_baseline.backtest(annual_series, historical_forecasts=a_hf_baseline, last_points_only=True)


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
    m_baseline = NaiveSeasonal(K=12)
    m_baseline.fit(m_train)
    month_baseline = m_baseline.predict(n=len(m_val))
    baseline_mape = mape(m_val, month_baseline)
    return baseline_mape, m_baseline


@app.cell
def _(Prophet, m_train, m_val):
    m_model = Prophet()
    m_model.fit(m_train)
    month_forecast = m_model.predict(n=len(m_val))
    return m_model, month_forecast


@app.cell
def _(m_baseline, m_model, month_series):
    m_hf_baseline = m_baseline.historical_forecasts(month_series, forecast_horizon=12)
    m_hf = m_model.historical_forecasts(month_series, forecast_horizon=12)
    return m_hf, m_hf_baseline


@app.cell
def _(m_baseline, m_hf_baseline, month_series):
    m_baseline.backtest(month_series, historical_forecasts=m_hf_baseline, last_points_only=True)


@app.cell
def _(m_hf, m_model, month_series):
    m_model.backtest(month_series, historical_forecasts=m_hf, last_points_only=True)


@app.cell
def _(baseline_mape, m_val, mape, month_forecast):
    error_mape = mape(m_val, month_forecast)
    print(f"Baseline: Mean Absolute Percentage Error (MAPE): {baseline_mape:.2f}%")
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
    ### Aggregate to annual count
    """)


@app.cell
def _(month_forecast, pl):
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
        .agg(total=pl.col("births").sum())
        .sort("year")
    )
    agg


@app.cell
def _(monthly_births, pl):
    agg_month = monthly_births.group_by("year").agg(total=pl.col("births").sum()).sort("year")
    agg_month


if __name__ == "__main__":
    app.run()
