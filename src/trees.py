"""Gradient-boosted trees and SHAP values, written in numpy.

This follows the method XGBoost uses for squared error: many small trees, each
fitted to what the earlier ones still get wrong. XGBoost itself can't run on
the machine this was built on, because Windows blocks its library.
"""

from dataclasses import dataclass
from itertools import combinations
from math import factorial

import numpy as np

MAX_BINS = 32


@dataclass
class Node:
    value: float                  # forecast if we stop here
    rows: int                     # training rows that got here
    feature: int = -1             # -1 marks a leaf
    cut: float = 0.0              # go left if the feature is at or below this
    missing_left: bool = True     # which way rows with a missing value go
    left: "Node | None" = None
    right: "Node | None" = None

    def goes_left(self, x: np.ndarray) -> np.ndarray:
        column = x[:, self.feature]
        return np.where(np.isnan(column), self.missing_left, column <= self.cut)


class BoostedTrees:
    def __init__(self, trees: int = 200, depth: int = 3, rate: float = 0.05, min_rows: int = 20,
                 shrink: float = 1.0, row_share: float = 0.7, column_share: float = 0.7, seed: int = 0):
        self.trees, self.depth, self.rate, self.min_rows = trees, depth, rate, min_rows
        self.shrink, self.row_share, self.column_share, self.seed = shrink, row_share, column_share, seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> "BoostedTrees":
        rng = np.random.default_rng(self.seed)
        n, width = x.shape
        # Only try up to 31 cut points per feature. Much faster, and hardly less accurate.
        steps = np.linspace(0, 1, MAX_BINS + 1)[1:-1]
        self.cuts = [np.unique(np.nanquantile(x[:, j], steps)) for j in range(width)]
        # Each value becomes a bin number. Missing values get the last bin.
        bins = np.column_stack([np.where(np.isnan(x[:, j]), MAX_BINS, np.searchsorted(self.cuts[j], x[:, j]))
                                for j in range(width)])
        self.flat_bins = bins + np.arange(width) * (MAX_BINS + 1)

        self.base = y.mean()
        self.forest = []
        forecast = np.full(n, self.base)
        for _ in range(self.trees):
            rows = rng.choice(n, int(n * self.row_share), replace=False)
            columns = rng.choice(width, max(1, int(width * self.column_share)), replace=False)
            tree = self._grow(x, y - forecast, rows, columns, self.depth)
            self.forest.append(tree)
            forecast += tree_values(tree, x)
        del self.flat_bins
        return self

    def _grow(self, x: np.ndarray, left_over: np.ndarray, rows: np.ndarray, columns: np.ndarray, depth: int) -> Node:
        total, count = left_over[rows].sum(), len(rows)
        node = Node(value=self.rate * total / (count + self.shrink), rows=count)
        if depth == 0 or count < 2 * self.min_rows:
            return node

        # Add up the leftovers in every bin of every feature at once.
        width = x.shape[1]
        size = width * (MAX_BINS + 1)
        where = self.flat_bins[rows].ravel()
        sums = np.bincount(where, np.repeat(left_over[rows], width), size).reshape(width, -1)
        counts = np.bincount(where, minlength=size).reshape(width, -1)

        best = total**2 / (count + self.shrink) + 1e-12
        for missing_left in (True, False):
            left_sum = sums[:, :-1].cumsum(axis=1) + (sums[:, -1:] if missing_left else 0)
            left_count = counts[:, :-1].cumsum(axis=1) + (counts[:, -1:] if missing_left else 0)
            right_count = count - left_count
            quality = left_sum**2 / (left_count + self.shrink) + (total - left_sum)**2 / (right_count + self.shrink)
            quality[(left_count < self.min_rows) | (right_count < self.min_rows)] = -np.inf
            for j in columns:
                b = quality[j, :len(self.cuts[j])].argmax()
                if quality[j, b] > best:
                    best = quality[j, b]
                    node.feature, node.cut, node.missing_left = int(j), self.cuts[j][b], missing_left
        if node.feature >= 0:
            left = node.goes_left(x[rows])
            node.left = self._grow(x, left_over, rows[left], columns, depth - 1)
            node.right = self._grow(x, left_over, rows[~left], columns, depth - 1)
        return node

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.base + sum(tree_values(tree, x) for tree in self.forest)

    def shap(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Split each forecast into a starting value plus one share per feature.

        The shares are SHAP values. They always add up to the forecast exactly.
        """
        start, shares = self.base, np.zeros(x.shape)
        for tree in self.forest:
            for leaf, path in leaves(tree):
                start += leaf.value * np.prod([share for _, share, _ in path])
                add_leaf_shares(leaf.value, path, x, shares)
        return start, shares


def tree_values(node: Node, x: np.ndarray) -> np.ndarray:
    if node.feature < 0:
        return np.full(len(x), node.value)
    return np.where(node.goes_left(x), tree_values(node.left, x), tree_values(node.right, x))


def leaves(node: Node, path: tuple = ()):
    """Every leaf, with the steps to it: (node, share of rows taking this step, went left)."""
    if node.feature < 0:
        yield node, path
        return
    for child, went_left in ((node.left, True), (node.right, False)):
        yield from leaves(child, path + ((node, child.rows / node.rows, went_left),))


def add_leaf_shares(value: float, path: tuple, x: np.ndarray, shares: np.ndarray) -> None:
    """Share out one leaf's value among the features on its path.

    If we know a feature, a row either follows the path (1) or not (0). If we
    don't, we use the share of training rows that did. A feature's SHAP value is
    how much knowing it changes the result, averaged over every order in which
    the features could be revealed.
    """
    known, unknown = {}, {}
    for node, share, went_left in path:
        follows = (node.goes_left(x) == went_left).astype(float)
        known[node.feature] = known.get(node.feature, 1.0) * follows
        unknown[node.feature] = unknown.get(node.feature, 1.0) * share
    count = len(known)
    for feature in known:
        others = [f for f in known if f != feature]
        for size in range(count):
            weight = factorial(size) * factorial(count - size - 1) / factorial(count)
            for revealed in combinations(others, size):
                rest = value * weight
                for f in others:
                    rest = rest * (known[f] if f in revealed else unknown[f])
                shares[:, feature] += rest * (known[feature] - unknown[feature])
