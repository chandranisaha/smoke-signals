"""Use SHAP values to show what pushes the boosted trees' forecasts up or down.

Only forecasts for unseen practice seasons are explained, October to January.
A SHAP value says what the model leaned on. It does not say what caused the smog.

Output: figures/5_what_drives_forecasts.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import HORIZONS, PRACTICE_SEASONS, SMOG_MONTHS, feature_names, load, splits
from explore import BLUE, INK, MUTED, ORANGE, headline, save
from models import fit_trees

# Features in a family overlap a lot, so their shares only make sense together.
FAMILIES = {
    "Recent PM2.5": ["pm25_last_6h", "pm25_last_24h", "pm25_day_before", "pm25_last_7d"],
    "Temperature, humidity,\nrain, pressure": ["temperature_2m_24h", "relative_humidity_2m_24h", "rain_24h",
                                               "surface_pressure_24h"],
    "Wind and mixing height": ["wind_speed_10m_24h", "wind_from_east", "wind_from_north",
                               "boundary_layer_height_24h"],
    "Time of year, Diwali": ["season_sin", "season_cos", "days_to_diwali"],
    "Farm fires": ["fires_3d", "fires_upwind_3d"],
}


def explain(table: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast: how far each family moved it, on the log scale."""
    names, parts = feature_names(table), []
    assert sorted(sum(FAMILIES.values(), [])) == sorted(names), "every feature needs one family"
    for ahead in HORIZONS:
        for _, train, test in splits(table, ahead, PRACTICE_SEASONS):
            model, correction = fit_trees(train[names], train[f"target_{ahead}d"])
            start, shares = model.shap(test[names].to_numpy())
            shares = pd.DataFrame(shares, index=test.index, columns=names)
            part = pd.DataFrame({family: shares[members].sum(axis=1) for family, members in FAMILIES.items()})
            part["start"] = np.exp(start) * correction
            part["forecast"] = part["start"] * np.exp(shares.sum(axis=1))
            part["actual"], part["ahead"] = test[f"target_{ahead}d"], ahead
            part[["fires_3d", "fires_upwind_3d"]] = test[["fires_3d", "fires_upwind_3d"]]
            parts.append(part[(part.index + pd.Timedelta(days=ahead)).month.isin(SMOG_MONTHS)])
    return pd.concat(parts)


def percent(log_push):
    return 100 * (np.exp(log_push) - 1)


def chart(shares: pd.DataFrame) -> None:
    families = list(FAMILIES)
    typical = percent(shares[families].abs().groupby(shares["ahead"]).mean()).T
    typical = typical.sort_values(1)
    print("Typical push on a forecast, up or down, in %:")
    print(typical.iloc[::-1].round(1).rename(index=lambda name: name.replace("\n", " ")).to_string())

    fig, ax = plt.subplots(figsize=(8, 6.2))
    fig.subplots_adjust(left=0.33, right=0.93, top=0.74, bottom=0.05)
    where = np.arange(len(typical))
    for ahead, colour, shift in [(1, BLUE, 0.19), (3, ORANGE, -0.19)]:
        bars = ax.barh(where + shift, typical[ahead], height=0.34, color=colour,
                       label=f"{ahead} day{'s' if ahead > 1 else ''} ahead")
        ax.bar_label(bars, fmt="%.0f%%", padding=5, color=INK, fontsize=13)
    ax.set_yticks(where, typical.index, color=INK)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False,
              handlelength=1, handleheight=1, borderaxespad=0.2)
    headline(fig, "Recent air drives tomorrow's forecast,\nbut counts for less three days out",
             "Typical push on a forecast, up or down (average SHAP value), October to January")
    save(fig, "5_what_drives_forecasts.png")


def fires_by_wind(shares: pd.DataFrame) -> None:
    """Does the model react to fires only when the wind blows from them?"""
    burning = shares[(shares["ahead"] == 1) & (shares["fires_3d"] >= 2000)]
    upwind = burning["fires_upwind_3d"] / burning["fires_3d"] >= 0.5
    print("Days with 2,000 or more fires in 3 days, median push from fires (1 day ahead):")
    for label, days in [("wind mostly from the fires", burning[upwind]), ("wind from elsewhere", burning[~upwind])]:
        print(f"  {label}: {percent(days['Farm fires'].median()):+.0f}% ({len(days)} days)")


def one_day(shares: pd.DataFrame) -> None:
    """Walk through the highest one-day-ahead forecast."""
    row = shares[shares["ahead"] == 1].sort_values("forecast").iloc[-1]
    print(f"\nThe highest forecast, made on {row.name.date()} for the next day:")
    print(f"  start from {row['start']:.0f}")
    for family in FAMILIES:
        print(f"  {family.replace(chr(10), ' ')}: {percent(row[family]):+.0f}%")
    print(f"  forecast {row['forecast']:.0f}, actual {row['actual']:.0f}")


def main() -> None:
    shares = explain(load())
    chart(shares)
    fires_by_wind(shares)
    one_day(shares)


if __name__ == "__main__":
    main()
