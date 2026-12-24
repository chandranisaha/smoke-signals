"""Check the ranges on made-up data where the right answer is known."""

import numpy as np
import pandas as pd

from backtest import PRACTICE_SEASONS, feature_names, load, splits
from models import linear_regression
from ranges import chance_of_reaching, limits, past_misses


def check_coverage() -> None:
    """When new days really are like past ones, ranges must hold 90% of the time."""
    rng = np.random.default_rng(0)
    for name, draw in {"normal": rng.normal, "lopsided": rng.exponential}.items():
        held = []
        for _ in range(4000):
            low, high = limits(np.sort(draw(size=60)))
            held.append(np.mean((new := draw(size=50)) >= low) - np.mean(new > high))
        assert 0.895 < np.mean(held) < 0.91, (name, np.mean(held))
        print(f"Ranges: hold {np.mean(held):.1%} of new values with {name} errors")


def check_chance() -> None:
    misses = np.sort(np.random.default_rng(0).normal(0, 0.4, 5000))
    forecast = np.array([50.0, 150.0, 250.0, 400.0])
    chance = chance_of_reaching(250, forecast, misses)
    counted = [(f * np.exp(misses) >= 250).mean() for f in forecast]
    assert np.allclose(chance, counted) and (np.diff(chance) > 0).all()
    print("Alerts: the chance matches a direct count and rises with the forecast")


def check_seasons_left_out() -> None:
    """While a past season is being forecast, its own answers must stay hidden."""
    table = load()
    names = feature_names(table)
    _, train, _ = next(splits(table, 1, PRACTICE_SEASONS))
    calls = []

    def spy(train_x, train_y, test_x):
        calls.append((train_x.index + pd.Timedelta(days=1), test_x.index + pd.Timedelta(days=1)))
        return linear_regression(train_x, train_y, test_x)

    past_misses(spy, train[names], train["target_1d"], 1)
    for learned, asked in calls:
        start = pd.Timestamp((asked[0] - pd.DateOffset(months=6)).year, 7, 1)
        assert asked.min() >= start and asked.max() < start + pd.DateOffset(years=1)
        assert not ((learned >= start) & (learned < start + pd.DateOffset(years=1))).any()
    assert sum(len(asked) for _, asked in calls) == len(train)
    print(f"Ranges: all {len(calls)} past seasons were forecast without their own answers")


if __name__ == "__main__":
    check_coverage()
    check_chance()
    check_seasons_left_out()
