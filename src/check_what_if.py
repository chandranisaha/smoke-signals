"""Check the no-fires question on made-up smog where the true effect is known."""

import numpy as np
import pandas as pd

from backtest import FINAL_SEASONS, HORIZONS, load
from what_if import ask, burning_season, season_of, swap_fires


def made_up(table: pd.DataFrame, effect: float) -> pd.DataFrame:
    """Smog from a sharp yearly cycle, plus a known push from upwind fires."""
    rng = np.random.default_rng(1)
    day = table.index.day_of_year.to_numpy()
    cycle = 3.8 + 1.4 * np.exp(-(((day - 330 + 182) % 365 - 182) / 35)**2)
    push = effect * np.log1p(table["fires_upwind_3d"].fillna(0))
    log_target = cycle + push + rng.normal(0, 0.3, len(table))
    return table.assign(**{f"target_{h}d": np.exp(log_target) for h in HORIZONS})


def main() -> None:
    table = load()
    table = table[table.index < pd.Timestamp(FINAL_SEASONS[0], 6, 1)]

    swapped = swap_fires(table, np.random.default_rng(0), 3)
    for copy in swapped:
        autumn = burning_season(table.index)
        for year in np.unique(season_of(table.index))[1:]:
            rows = autumn & (season_of(table.index) == year)
            assert not np.allclose(copy.loc[rows, "fires_3d"], table.loc[rows, "fires_3d"])
        assert copy.drop(columns=["fires_3d", "fires_upwind_3d"]).equals(
            table.drop(columns=["fires_3d", "fires_upwind_3d"]))
    print("Fake fires: every autumn gets another year's fires, and nothing else changes")

    autumn = table[burning_season(table.index)]
    for effect in (0.0, 0.08):
        made = made_up(table, effect)
        smog = made.loc[autumn.index, "target_1d"]
        push = effect * np.log1p(autumn["fires_upwind_3d"].fillna(0))
        truth = 100 * (1 - (smog / np.exp(push)).sum() / smog.sum())
        answer = ask(("linear regression", False), made)
        low, middle, high = np.percentile(answer["fake"], [2.5, 50, 97.5])
        print(f"True effect {truth:.0f}%: the model says {answer['real']:.0f}%, "
              f"fake fires say {middle:.0f}% ({low:.0f} to {high:.0f})")
        assert (answer["real"] > high) == (effect > 0)


if __name__ == "__main__":
    main()
