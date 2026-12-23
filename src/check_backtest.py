"""Check the time splits, and show what goes wrong without them.

The demonstration scores one simple model twice on the same days. First the
test days are picked at random, which is the usual default. Then whole seasons
are held out. The random version looks better mostly because the days right
before and after each test day, with nearly the same air, are in training.
"""

import numpy as np
import pandas as pd

from backtest import FINAL_SEASONS, HORIZONS, PRACTICE_SEASONS, feature_names, load, splits, usable


def check_splits(table: pd.DataFrame) -> None:
    for ahead in HORIZONS:
        step = pd.Timedelta(days=ahead)
        seen = pd.DatetimeIndex([])
        for season, train, test in splits(table, ahead, PRACTICE_SEASONS + FINAL_SEASONS):
            assert (train.index + step).max() < pd.Timestamp(season, 7, 1) <= test.index.min()
            assert train.index.intersection(test.index).empty
            assert seen.intersection(test.index).empty
            seen = seen.append(test.index)
    print("Splits: training answers always come before the test season, and no day is tested twice")


def nearest_days(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, k: int = 5) -> np.ndarray:
    """Forecast the average of what followed the k most similar past days."""
    middle, spread = np.nanmean(train_x, axis=0), np.nanstd(train_x, axis=0)
    a = np.nan_to_num((train_x - middle) / spread)
    b = np.nan_to_num((test_x - middle) / spread)
    # Squared distance, written as (a - b)^2 = a^2 + b^2 - 2ab because that is fast.
    distance = (b**2).sum(axis=1)[:, None] + (a**2).sum(axis=1) - 2 * b @ a.T
    return train_y[np.argsort(distance, axis=1)[:, :k]].mean(axis=1)


def show_leakage(table: pd.DataFrame) -> None:
    print("\nAverage miss (MAE) of the same model on the same days, before July 2024:")
    names = feature_names(table)
    for ahead in HORIZONS:
        rows = usable(table, ahead)
        rows = rows[rows.index + pd.Timedelta(days=ahead) < pd.Timestamp(FINAL_SEASONS[0], 7, 1)]
        x, y = rows[names].to_numpy(), rows[f"target_{ahead}d"].to_numpy()
        season = (rows.index - pd.DateOffset(months=6)).year.to_numpy()

        def average_miss(group: np.ndarray) -> float:
            forecast = np.empty(len(y))
            for g in np.unique(group):
                test = group == g
                forecast[test] = nearest_days(x[~test], y[~test], x[test])
            return np.abs(forecast - y).mean()

        # Shuffling the season labels keeps the group sizes identical, and ten
        # shuffles make sure the result isn't luck.
        rng = np.random.default_rng(0)
        shuffled = np.mean([average_miss(rng.permutation(season)) for _ in range(10)])
        honest = average_miss(season)
        print(f"  {ahead}d ahead: random days {shuffled:.1f}, whole seasons {honest:.1f} "
              f"(random looks {1 - shuffled / honest:.0%} better than it is)")


def main() -> None:
    table = load()
    check_splits(table)
    show_leakage(table)


if __name__ == "__main__":
    main()
