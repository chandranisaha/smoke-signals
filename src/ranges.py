"""Turn each forecast into a range that should hold the real value 90% of the time.

This is conformal prediction. We make the model forecast past seasons it was
not trained on, record how far off it was, and use those misses as the range.
It works with any model and assumes nothing about the shape of the errors. It
does assume that the coming season behaves like the past ones.
"""

import numpy as np
import pandas as pd

from backtest import FINAL_SEASONS, HORIZONS, PRACTICE_SEASONS, SMOG_MONTHS, Model, feature_names, load, splits
from models import linear_regression

LEVEL = 0.9


def past_misses(model: Model, train_x: pd.DataFrame, train_y: pd.Series, ahead: int) -> np.ndarray:
    """How far off the model is on past seasons it hasn't seen, as log(actual / forecast).

    Each past season takes a turn at being left out. Misses on the training
    data itself would be too small, because the model has seen those answers.
    Only October to January counts, since summer misses are different.
    """
    forecast_for = train_x.index + pd.Timedelta(days=ahead)
    season = (forecast_for - pd.DateOffset(months=6)).year.to_numpy()
    forecast = np.empty(len(train_x))
    for s in np.unique(season):
        out = season == s
        forecast[out] = model(train_x[~out], train_y[~out], train_x[out])
    misses = np.log(train_y.to_numpy() / forecast)
    return np.sort(misses[forecast_for.month.isin(SMOG_MONTHS)])


def limits(misses: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    """The misses to add on each side, leaving out an equal share at both ends.

    Counting n + 1 instead of n makes room for the new day itself.
    """
    n = len(misses)
    skip = int(np.floor((n + 1) * (1 - level) / 2))
    if skip < 1:
        raise ValueError(f"{n} past misses are too few for a {level:.0%} range")
    return misses[skip - 1], misses[n - skip]


def chance_of_reaching(limit: float, forecast: np.ndarray, misses: np.ndarray) -> np.ndarray:
    """The share of past misses that would carry this forecast to the limit or beyond."""
    needed = np.log(limit / forecast)
    return 1 - np.searchsorted(misses, needed, side="left") / len(misses)


def run_ranges(table: pd.DataFrame, model: Model = linear_regression, final: bool = False,
               alert_limit: float = 250) -> pd.DataFrame:
    """A range for every October to January test day."""
    names, results = feature_names(table), []
    for ahead in HORIZONS:
        target = f"target_{ahead}d"
        for season, train, test in splits(table, ahead, FINAL_SEASONS if final else PRACTICE_SEASONS):
            misses = past_misses(model, train[names], train[target], ahead)
            low, high = limits(misses)
            forecast = model(train[names], train[target], test[names])
            results.append(pd.DataFrame({
                "forecast_for": test.index + pd.Timedelta(days=ahead),
                "ahead": ahead,
                "season": season,
                "today": test["pm25_last_24h"].to_numpy(),
                "forecast": forecast,
                "low": forecast * np.exp(low),
                "high": forecast * np.exp(high),
                "chance": chance_of_reaching(alert_limit, forecast, misses),
                "actual": test[target].to_numpy(),
            }))
    results = pd.concat(results, ignore_index=True)
    return results[results["forecast_for"].dt.month.isin(SMOG_MONTHS)].reset_index(drop=True)


def score_ranges(results: pd.DataFrame, by: str | list[str] = "ahead") -> pd.DataFrame:
    """How often the range held the real value (in %), and how wide it was."""
    below, above = results["actual"] < results["low"], results["actual"] > results["high"]
    parts = results.assign(held=100.0 * ~(below | above), below=100.0 * below, above=100.0 * above,
                           width=results["high"] - results["low"]).groupby(by, observed=True)
    return parts[["held", "below", "above", "width"]].mean().round(0).astype(int).assign(days=parts.size())


def main() -> None:
    results = run_ranges(load())
    print(f"Aiming for {LEVEL:.0%}, practice seasons, October to January:")
    print(score_ranges(results).to_string())
    print("\nBy season:")
    print(score_ranges(results, ["ahead", "season"]).to_string())
    print("\nBy size of the forecast, all days ahead together:")
    size = pd.cut(results["forecast"], [0, 150, 220, np.inf], labels=["under 150", "150 to 220", "over 220"])
    print(score_ranges(results, size).to_string())


if __name__ == "__main__":
    main()
