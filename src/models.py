"""The forecasting models. Each one plugs into `backtest.run`."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from trees import BoostedTrees


def same_as_today(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    """Baseline: the coming days will be like the last 24 hours."""
    return test_x["pm25_last_24h"].to_numpy()


def usual_for_the_date(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    """Baseline: the average of past years, within 10 days of the same date."""
    past, now = train_x.index.day_of_year.to_numpy(), test_x.index.day_of_year.to_numpy()
    apart = np.abs(now[:, None] - past)
    near = np.minimum(apart, 365 - apart) <= 10   # 31 December is next to 1 January
    return near @ train_y.to_numpy() / near.sum(axis=1)


PM25_FEATURES = ["pm25_last_6h", "pm25_last_24h", "pm25_day_before", "pm25_last_7d"]
SKEWED = PM25_FEATURES + ["fires_3d", "fires_upwind_3d", "rain_24h", "boundary_layer_height_24h"]


def regression_inputs(x: pd.DataFrame) -> pd.DataFrame:
    """Reshape the features so that straight lines can fit them."""
    x = x.copy()
    for name in PM25_FEATURES:
        x[name] = x[name].fillna(x["pm25_last_24h"])
    # Going from 50 to 100 matters more than going from 400 to 450. Logs capture that.
    x[SKEWED] = np.log1p(x[SKEWED])
    # A line can't rise before Diwali and fall after it, so use closeness instead.
    x["diwali_closeness"] = 10 - x.pop("days_to_diwali").abs()
    return x


def fit_line(x: pd.DataFrame, y: np.ndarray) -> tuple[pd.Series, Callable[[pd.DataFrame], np.ndarray]]:
    """Least squares. Returns the weights and a function that forecasts.

    Features are scaled to the same spread first, so weights can be compared.
    A missing value counts as average.
    """
    middle, spread = x.mean(), x.std(ddof=0)
    spread = spread.where(spread > 0, 1)

    def scale(table: pd.DataFrame) -> np.ndarray:
        return ((table - middle) / spread).fillna(0).to_numpy()

    base = y.mean()
    weights = np.linalg.lstsq(scale(x), y - base, rcond=None)[0]
    return pd.Series(weights, index=x.columns), lambda table: base + scale(table) @ weights


def linear_regression(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    """Weighted sum of the features, fitted to the log of PM2.5."""
    past, log_y = regression_inputs(train_x), np.log(train_y.to_numpy())
    _, forecast = fit_line(past, log_y)
    # Undoing the log gives a typical value, which sits below the average.
    # Scaling by the average leftover corrects for that (Duan's smearing).
    correction = np.exp(log_y - forecast(past)).mean()
    return np.exp(forecast(regression_inputs(test_x))) * correction


def fit_trees(train_x: pd.DataFrame, train_y: pd.Series) -> tuple[BoostedTrees, float]:
    """Many small decision trees, also fitted to the log of PM2.5. Returns the correction too."""
    x, log_y = train_x.to_numpy(), np.log(train_y.to_numpy())
    model = BoostedTrees(trees=100, depth=3).fit(x, log_y)
    return model, np.exp(log_y - model.predict(x)).mean()


def boosted_trees(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    model, correction = fit_trees(train_x, train_y)
    return np.exp(model.predict(test_x.to_numpy())) * correction
