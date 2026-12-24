"""What would the model forecast if there were no farm fires?

We set the fire features to zero and see how far the forecasts fall. That is
easy to do and easy to over-read, so the answer is tested in two ways:

- Other weeks: refit on redrawn weeks and see how much the answer moves.
- Fake fires: give each year another year's fires and ask again. These fires
  can't have caused that year's smog, so any "effect" they show comes from fires
  and smog sharing a season. The real answer has to stand clear of it.

Only data before July 2024 is used, so the final test seasons stay unseen.

Output: figures/7_no_fires.png
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import FINAL_SEASONS, feature_names, load, usable
from explore import BLUE, INK, ORANGE, headline, save
from models import PM25_FEATURES, fit_line, regression_inputs
from trees import BoostedTrees

FIRES = ["fires_3d", "fires_upwind_3d"]
AHEAD = 1
SETUPS = [("linear regression", True), ("boosted trees", True), ("linear regression", False), ("boosted trees", False)]
REPEATS = {"linear regression": 200, "boosted trees": 30}


def burning_season(days: pd.DatetimeIndex) -> np.ndarray:
    date = days.month * 100 + days.day
    return (date >= 1015) & (date <= 1130)


def season_of(days: pd.DatetimeIndex) -> np.ndarray:
    return (days - pd.DateOffset(months=6)).year.to_numpy()


def drop_without_fires(rows: pd.DataFrame, kind: str, recent_air: bool, seed: int = 0) -> float:
    """How much lower the average burning-season forecast is with fires set to zero, in %."""
    names = [n for n in feature_names(rows) if recent_air or n not in PM25_FEATURES]
    log_y = np.log(rows[f"target_{AHEAD}d"].to_numpy())
    with_fires = rows[burning_season(rows.index)]
    without = with_fires.assign(**dict.fromkeys(FIRES, 0.0))
    if kind == "linear regression":
        def inputs(x: pd.DataFrame) -> pd.DataFrame:
            x = regression_inputs(x[feature_names(x)])
            return x if recent_air else x.drop(columns=PM25_FEATURES)
        _, forecast = fit_line(inputs(rows), log_y)
    else:
        def inputs(x: pd.DataFrame) -> np.ndarray:
            return x[names].to_numpy()
        forecast = BoostedTrees(trees=100, depth=3, seed=seed).fit(inputs(rows), log_y).predict
    return 100 * (1 - np.exp(forecast(inputs(without))).mean() / np.exp(forecast(inputs(with_fires))).mean())


def redraw_weeks(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    weeks = list(rows.groupby(rows.index.to_period("W").astype(str)).indices.values())
    return rows.iloc[np.concatenate([weeks[i] for i in rng.integers(len(weeks), size=len(weeks))])]


def swap_fires(table: pd.DataFrame, rng: np.random.Generator, how_many: int) -> list[pd.DataFrame]:
    """Copies of the table where every burning season has another year's fires.

    Seasons run July to June. The first one has no autumn, so it is left alone.
    """
    season = season_of(table.index)
    years = np.unique(season)[1:]
    mixes = [m for m in permutations(years) if all(a != b for a, b in zip(m, years))]
    copies = []
    for i in rng.choice(len(mixes), how_many, replace=False):
        giver = dict(zip(years, mixes[i]))
        same_date = pd.DatetimeIndex([day + pd.DateOffset(years=int(giver.get(s, s) - s))
                                      for day, s in zip(table.index, season)])
        copies.append(table.assign(**{f: table[f].reindex(same_date).to_numpy() for f in FIRES}))
    return copies


def ask(setup: tuple[str, bool], table: pd.DataFrame | None = None) -> dict:
    """The answer for one kind of model, with both tests."""
    kind, recent_air = setup
    rng = np.random.default_rng(0)
    if table is None:
        table = load()
        table = table[table.index + pd.Timedelta(days=AHEAD) < pd.Timestamp(FINAL_SEASONS[0], 7, 1)]
    rows, repeats = usable(table, AHEAD), REPEATS[kind]
    # Trees use random rows and columns, so average a few.
    seeds = range(5 if kind == "boosted trees" else 1)
    return {
        "model": kind,
        "recent_air": recent_air,
        "real": float(np.mean([drop_without_fires(rows, kind, recent_air, s) for s in seeds])),
        "weeks": [drop_without_fires(redraw_weeks(rows, rng), kind, recent_air, i) for i in range(repeats)],
        "fake": [drop_without_fires(usable(t, AHEAD), kind, recent_air, i)
                 for i, t in enumerate(swap_fires(table, rng, repeats))],
    }


def chart(answers: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.4))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.68, bottom=0.11)
    labels = []
    for y, a in enumerate(reversed(answers)):
        low, high = np.percentile(a["fake"], [2.5, 97.5])
        ax.barh(y, high - low, left=low, height=0.34, color=ORANGE, alpha=0.45, linewidth=0,
                label="With another year's fires (95% of tries)" if y == 0 else None)
        ax.plot(a["real"], y, "o", ms=12, color=BLUE, markeredgecolor="white",
                label="With the real fires" if y == 0 else None)
        ax.text(a["real"] + 2.2, y, f"{a['real']:.0f}%", va="center", color=INK, fontweight="bold")
        knows = "knows recent PM2.5" if a["recent_air"] else "no recent PM2.5"
        labels.append(f"{a['model'].capitalize()},\n{knows}")
    ax.set_yticks(range(len(labels)), labels, color=INK)
    ax.set_xlim(0, 75)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
    ax.grid(False)
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(0.02, 0.79), ncols=2, frameon=False, fontsize=12.5,
               handletextpad=0.5, columnspacing=1.5)
    headline(fig, "The wrong year's fires get blamed too,\nso the model can't size the smoke",
             "How much of the next day's PM2.5 forecast goes away with zero fires,\n15 October to 30 November")
    save(fig, "7_no_fires.png")


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        answers = list(pool.map(ask, SETUPS))
    print("How much lower forecasts for the next day are with no fires, 15 October to 30 November, in %:\n")
    print(f"{'model':<20}{'knows recent PM2.5':<20}{'answer':>7}{'other weeks':>14}{'fake fires':>12}{'range':>10}")
    for a in answers:
        weeks, fake = (np.percentile(a[k], [2.5, 50, 97.5]) for k in ("weeks", "fake"))
        print(f"{a['model']:<20}{'yes' if a['recent_air'] else 'no':<20}{a['real']:>7.0f}"
              f"{f'{weeks[0]:.0f} to {weeks[2]:.0f}':>14}{fake[1]:>12.0f}{f'{fake[0]:.0f} to {fake[2]:.0f}':>10}")
    print()
    chart(answers)


if __name__ == "__main__":
    main()
