"""Check the regression maths, and that no model learns from the test days."""

import numpy as np
import pandas as pd

from backtest import HORIZONS, PRACTICE_SEASONS, feature_names, load, splits
from compare_models import MODELS
from models import fit_line, regression_inputs


def check_fit() -> None:
    """Make data from known weights and see if the fit finds them."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(500, 3)) * [1, 10, 100] + 5, columns=["a", "b", "c"])
    y = 7 + 2 * x["a"] - 0.3 * x["b"]
    weights, forecast = fit_line(x, y.to_numpy())
    assert np.allclose(weights / x.std(ddof=0), [2, -0.3, 0])
    assert np.allclose(forecast(x), y)
    print("Regression: finds the weights it should")


def check_one_day_at_a_time(table: pd.DataFrame) -> None:
    """Each forecast must be the same whether or not other test days are present."""
    names = feature_names(table)
    for name, model in MODELS.items():
        for ahead in HORIZONS:
            _, train, test = next(splits(table, ahead, PRACTICE_SEASONS))
            together = model(train[names], train[f"target_{ahead}d"], test[names])
            for i in range(0, len(test), 40):
                alone = model(train[names], train[f"target_{ahead}d"], test[names].iloc[[i]])
                assert np.isclose(alone[0], together[i]), (name, ahead, test.index[i])
    print("Models: a forecast never depends on other test days")


def show_weights(table: pd.DataFrame) -> None:
    """What the regression leans on, trained on everything before the last practice season."""
    names, columns = feature_names(table), {}
    for ahead in HORIZONS:
        *_, (_, train, _) = splits(table, ahead, PRACTICE_SEASONS)
        columns[f"{ahead}d"], _ = fit_line(regression_inputs(train[names]),
                                           np.log(train[f"target_{ahead}d"].to_numpy()))
    weights = pd.DataFrame(columns)
    print("\nWeights (effect on log PM2.5 of a typical-sized rise in each feature):")
    print(weights.loc[weights["1d"].abs().sort_values(ascending=False).index].round(3).to_string())


def main() -> None:
    table = load()
    check_fit()
    check_one_day_at_a_time(table)
    show_weights(table)


if __name__ == "__main__":
    main()
