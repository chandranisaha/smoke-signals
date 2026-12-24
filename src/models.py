"""The forecasting models. Each one plugs into `backtest.run`."""

import numpy as np
import pandas as pd


def same_as_today(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    """Baseline: the coming days will be like the last 24 hours."""
    return test_x["pm25_last_24h"].to_numpy()


def usual_for_the_date(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    """Baseline: the average of past years, within 10 days of the same date."""
    past, now = train_x.index.dayofyear.to_numpy(), test_x.index.dayofyear.to_numpy()
    apart = np.abs(now[:, None] - past)
    near = np.minimum(apart, 365 - apart) <= 10   # 31 December is next to 1 January
    return near @ train_y.to_numpy() / near.sum(axis=1)
