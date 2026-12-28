"""Test forecasting models the way they would really be used.

A model learns from the past and forecasts a season it has never seen. Then
time moves on a year, that season joins the training data, and we repeat.

A "season" runs from 1 July to 30 June, so one winter is never cut in two.
Three seasons are for trying things out. The last three are the final test:
look at them once, when all choices are made, or the result stops being fair.

A model is any function (train_features, train_target, test_features) that
returns one forecast per test row.
"""

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "features.csv"
PACKED_FILE = FEATURES_FILE.parents[1] / "live" / "training_table.csv"   # the copy in the repo

HORIZONS = [1, 2, 3]
PRACTICE_SEASONS = [2021, 2022, 2023]   # named by the year they start
FINAL_SEASONS = [2024, 2025, 2026]      # 2026 has data up to November only
SMOG_MONTHS = [10, 11, 12, 1]

Model = Callable[[pd.DataFrame, pd.Series, pd.DataFrame], np.ndarray]


def load() -> pd.DataFrame:
    file = FEATURES_FILE if FEATURES_FILE.exists() else PACKED_FILE
    return pd.read_csv(file, parse_dates=["day"], index_col="day")


def feature_names(table: pd.DataFrame) -> list[str]:
    return [c for c in table if not c.startswith("target_")]


def usable(table: pd.DataFrame, ahead: int) -> pd.DataFrame:
    """Days we can score. Every model gets the same days, or scores can't be compared."""
    return table.dropna(subset=[f"target_{ahead}d", "pm25_last_24h"])


def splits(table: pd.DataFrame, ahead: int, seasons: list[int]) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    rows = usable(table, ahead)
    forecast_for = rows.index + pd.Timedelta(days=ahead)
    for season in seasons:
        start, end = pd.Timestamp(season, 7, 1), pd.Timestamp(season + 1, 7, 1)
        # Compare the day being forecast, not the day the forecast is made.
        # Otherwise the last training answers would lie inside the test season.
        train = rows[forecast_for < start]
        test = rows[(rows.index >= start) & (rows.index < end)]
        yield season, train, test


def run(model: Model, table: pd.DataFrame, final: bool = False) -> pd.DataFrame:
    """Forecast every test day. Returns one row per forecast."""
    names = feature_names(table)
    results = []
    for ahead in HORIZONS:
        target = f"target_{ahead}d"
        for season, train, test in splits(table, ahead, FINAL_SEASONS if final else PRACTICE_SEASONS):
            # Only features go in, so a model can't see the answers by accident.
            forecast = np.asarray(model(train[names], train[target], test[names]), dtype=float)
            if forecast.shape != (len(test),) or np.isnan(forecast).any():
                raise ValueError(f"Season {season}, {ahead} days ahead: need one forecast per test day")
            results.append(pd.DataFrame({
                "made_on": test.index,
                "forecast_for": test.index + pd.Timedelta(days=ahead),
                "ahead": ahead,
                "season": season,
                "actual": test[target].to_numpy(),
                "forecast": forecast,
            }))
    return pd.concat(results, ignore_index=True)


def score(results: pd.DataFrame, by: str | list[str] = "ahead", smog_only: bool = True) -> pd.DataFrame:
    """Average miss (MAE), a version that punishes big misses (RMSE), and bias.

    Smog months only by default: in the monsoon the air is clean every day, so
    easy days would hide how a model does when it matters.
    """
    if smog_only:
        results = results[results["forecast_for"].dt.month.isin(SMOG_MONTHS)]
    miss = results["forecast"] - results["actual"]
    parts = results.assign(size=miss.abs(), square=miss**2, bias=miss).groupby(by)
    return pd.DataFrame({
        "days": parts.size(),
        "mae": parts["size"].mean(),
        "rmse": np.sqrt(parts["square"].mean()),
        "bias": parts["bias"].mean(),
    }).round(1)


def main() -> None:
    table = load()
    print("Days per split (smog-season test days in brackets):")
    for ahead in HORIZONS:
        for season, train, test in splits(table, ahead, PRACTICE_SEASONS + FINAL_SEASONS):
            smog = (test.index + pd.Timedelta(days=ahead)).month.isin(SMOG_MONTHS).sum()
            kind = "practice" if season in PRACTICE_SEASONS else "final"
            print(f"  {ahead}d ahead, {season}-{(season + 1) % 100} ({kind}): "
                  f"train {len(train):,} up to {train.index[-1].date()}, test {len(test)} ({smog})")


if __name__ == "__main__":
    main()
