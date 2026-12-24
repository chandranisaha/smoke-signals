"""Score every model on the practice seasons, on exactly the same days."""

import numpy as np
import pandas as pd

from backtest import SMOG_MONTHS, load, run, score
from models import boosted_trees, linear_regression, same_as_today, usual_for_the_date

MODELS = {
    "same as today": same_as_today,
    "usual for the date": usual_for_the_date,
    "linear regression": linear_regression,
    "boosted trees": boosted_trees,
}


def gap_range(results: pd.DataFrame, model: str, other: str, draws: int = 2000) -> pd.DataFrame:
    """How much smaller is the average miss of `model`, and could that be luck?

    Smoggy days come in runs, so we redraw whole weeks rather than single days
    and see how much the gap moves. The range holds the middle 95% of draws.
    """
    rng = np.random.default_rng(0)
    smog = results[results["forecast_for"].dt.month.isin(SMOG_MONTHS)]
    miss = (smog["forecast"] - smog["actual"]).abs()
    wide = miss.groupby([smog["ahead"], smog["forecast_for"], smog["model"]]).first().unstack("model")
    rows = {}
    for ahead, days in wide.groupby(level="ahead"):
        gain = days[other] - days[model]
        week = days.index.get_level_values("forecast_for").to_period("W")
        weeks = gain.groupby(week).agg(["sum", "size"]).to_numpy()
        picks = weeks[rng.integers(len(weeks), size=(draws, len(weeks)))].sum(axis=1)
        low, high = np.percentile(picks[:, 0] / picks[:, 1], [2.5, 97.5])
        rows[ahead] = {"gain": gain.mean(), "low": low, "high": high}
    return pd.DataFrame(rows).T.rename_axis("ahead").round(1)


def main() -> None:
    table = load()
    results = pd.concat([run(model, table).assign(model=name) for name, model in MODELS.items()],
                        ignore_index=True)
    print("Practice seasons, October to January:")
    print(score(results, by=["ahead", "model"]).to_string())
    print("\nAverage miss (MAE) by season:")
    print(score(results, by=["ahead", "season", "model"])["mae"].unstack("model").to_string())
    for model, other in [("linear regression", "same as today"), ("linear regression", "usual for the date"),
                         ("boosted trees", "linear regression")]:
        print(f"\nHow much smaller the average miss is with '{model}' than with '{other}':")
        print(gap_range(results, model, other).to_string())


if __name__ == "__main__":
    main()
