"""Check the boosted trees and SHAP values against slow, simple versions."""

from itertools import combinations
from math import factorial

import numpy as np

from trees import BoostedTrees, Node


def made_up_data(rows: int = 1500, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 5))
    # Features 1 and 2 only matter together. A straight line can't learn that.
    y = 2 * x[:, 0] + 3 * (x[:, 1] > 0) * (x[:, 2] > 0) + rng.normal(0, 0.1, rows)
    x[rng.random(x.shape) < 0.05] = np.nan
    return x, y


def check_first_split() -> None:
    """The first cut must be the one a brute-force search finds."""
    x, y = made_up_data()
    model = BoostedTrees(trees=1, depth=1, rate=1, shrink=1e-9, row_share=1, column_share=1).fit(x, y)
    best = np.inf
    for j in range(x.shape[1]):
        for cut in model.cuts[j]:
            for missing_left in (True, False):
                left = np.where(np.isnan(x[:, j]), missing_left, x[:, j] <= cut)
                if min(left.sum(), (~left).sum()) >= model.min_rows:
                    best = min(best, ((y[left] - y[left].mean())**2).sum() + ((y[~left] - y[~left].mean())**2).sum())
    assert np.isclose(((y - model.predict(x))**2).sum(), best)
    print("Trees: the first split matches a brute-force search")


def check_learning() -> None:
    x, y = made_up_data()
    new_x, new_y = made_up_data(seed=1)
    explained = 1 - ((new_y - BoostedTrees().fit(x, y).predict(new_x))**2).mean() / new_y.var()
    assert explained > 0.85, explained
    print(f"Trees: explain {explained:.0%} of the variation in made-up data they haven't seen")


def expected(node: Node, row: np.ndarray, known: set) -> float:
    """A tree's average forecast when only some features are known."""
    if node.feature < 0:
        return node.value
    if node.feature in known:
        return expected(node.left if node.goes_left(row[None])[0] else node.right, row, known)
    return sum(child.rows / node.rows * expected(child, row, known) for child in (node.left, node.right))


def check_shap() -> None:
    x, y = made_up_data()
    model = BoostedTrees(trees=30, depth=4).fit(x, y)
    start, shares = model.shap(x)
    assert np.allclose(start + shares.sum(axis=1), model.predict(x))
    width = x.shape[1]
    for i in range(5):
        for feature in range(width):
            others, slow = [f for f in range(width) if f != feature], 0.0
            for size in range(width):
                weight = factorial(size) * factorial(width - size - 1) / factorial(width)
                for known in combinations(others, size):
                    slow += weight * sum(expected(t, x[i], {*known, feature}) - expected(t, x[i], set(known))
                                         for t in model.forest)
            assert np.isclose(shares[i, feature], slow)
    print("SHAP: shares add up to each forecast and match the textbook formula")


if __name__ == "__main__":
    check_first_split()
    check_learning()
    check_shap()
