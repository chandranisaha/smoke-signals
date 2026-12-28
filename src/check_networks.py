"""Check the neural networks: no peeking, same answer twice, and they do use the order of days."""

import numpy as np
import pandas as pd

from backtest import feature_names, load, splits
from models import linear_regression
from networks import LSTM, Transformer, network

KINDS = [LSTM, Transformer]


def small(kind, table):
    return network(kind, table, days=7, size=16, restarts=1)


def check_no_future(table: pd.DataFrame) -> None:
    """Scramble everything after one day. Forecasts made up to that day must not move."""
    _, train, test = next(splits(table, 1, [2021]))
    names, target = feature_names(table), "target_1d"
    until = pd.Timestamp("2021-11-15")
    changed = table.copy()
    changed.loc[changed.index > until, names] *= 3
    early = test[test.index <= until]
    for kind in KINDS:
        before, again, after = (small(kind, t)(train[names], train[target], early[names])
                                for t in (table, table, changed))
        assert np.array_equal(before, again), "two runs differ"
        assert np.array_equal(before, after), "a forecast used the future"
        # The test must be able to fail: changing an earlier day has to matter.
        past = table.copy()
        past.loc[until - pd.Timedelta(days=3), names] *= 3
        assert not np.array_equal(before, small(kind, past)(train[names], train[target], early[names]))
        print(f"{kind.__name__}: no peeking, and the same answer twice")


def check_uses_order(table: pd.DataFrame) -> None:
    """Made-up smog that depends only on the temperature 3 days ago. One row can't show that."""
    names = feature_names(table)
    made_up = table.copy()
    rng = np.random.default_rng(0)
    made_up["temperature_2m_24h"] = rng.normal(20, 5, len(table))   # no pattern from day to day
    answer = np.exp(4 + 0.1 * (made_up["temperature_2m_24h"].shift(3) - 20))
    rows = made_up.iloc[10:].dropna(subset=["pm25_last_24h"])
    train, test = rows[rows.index < "2023-07-01"], rows[rows.index >= "2023-07-01"]
    y, truth = answer[train.index], answer[test.index].to_numpy()

    def miss(model) -> float:
        return np.abs(model(train[names], y, test[names]) - truth).mean()

    one_row = miss(linear_regression)
    for kind in KINDS:
        error = miss(small(kind, made_up))
        print(f"{kind.__name__}: misses made-up smog by {error:.1f}, regression on one row by {one_row:.1f}")
        assert error < one_row / 2


if __name__ == "__main__":
    data = load()
    check_no_future(data)
    check_uses_order(data)
