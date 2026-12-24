"""Smog alerts: warn when there is a real chance of a severe day.

India calls a day "severe" when average PM2.5 goes above 250. Waiting until the
forecast itself reaches 250 misses many of these days, because forecasts for
the worst days are too low. The past misses tell us the chance instead.

Output: figures/6_ranges.png
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import load
from explore import BLUE, INK, MUTED, ORANGE, headline, save
from ranges import run_ranges

SEVERE = 250
# Alert at a 30% chance. That is the right choice if missing a severe day is a
# bit over twice as bad as a false alarm. It was not picked for the best score.
ALERT_CHANCE = 0.3


def score_alerts(results: pd.DataFrame) -> pd.DataFrame:
    severe = results["actual"] >= SEVERE
    rules = {
        "today was severe": results["today"] >= SEVERE,
        "forecast is severe": results["forecast"] >= SEVERE,
        f"chance is {ALERT_CHANCE:.0%} or more": results["chance"] >= ALERT_CHANCE,
    }
    rows = []
    for rule, alert in rules.items():
        table = pd.DataFrame({"severe days": severe, "caught": alert & severe, "missed": ~alert & severe,
                              "false alarms": alert & ~severe}).groupby(results["ahead"]).sum()
        rows.append(table.assign(rule=rule).set_index("rule", append=True))
    return pd.concat(rows).sort_index(level="ahead", sort_remaining=False)


def check_chances(results: pd.DataFrame) -> pd.DataFrame:
    """If we say 20%, does it happen about 20% of the time?"""
    group = pd.cut(results["chance"], [-1, 0.05, 0.15, 0.3, 0.5, 1],
                   labels=["under 5%", "5 to 15%", "15 to 30%", "30 to 50%", "over 50%"])
    severe = 100.0 * (results["actual"] >= SEVERE)
    return pd.DataFrame({"we said": 100 * results["chance"], "it happened": severe}).groupby(
        group, observed=True).mean().round(0).astype(int).assign(days=group.value_counts())


def chart(results: pd.DataFrame, name: str = "6_ranges.png") -> None:
    results = results[results["ahead"] == 1]
    seasons = results["season"].unique()
    fig, axes = plt.subplots(len(seasons), 1, figsize=(8, 10), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.85, bottom=0.05, hspace=0.38)
    for ax, season in zip(axes, seasons):
        # Every calendar day gets a row, so gaps in the data stay gaps.
        days = results[results["season"] == season].set_index("forecast_for").reindex(
            pd.date_range(f"{season}-10-01", f"{season + 1}-01-31"))
        held = days["actual"].between(days["low"], days["high"])
        known = days["actual"].notna()
        # Bars, not a band, so days without neighbours still show.
        ax.bar(days.index, days["high"] - days["low"], bottom=days["low"], width=1, color=BLUE, alpha=0.22,
               label="90% range")
        ax.plot(days.index[held], days["actual"][held], "o", ms=5, color=INK, label="Actual, inside")
        ax.plot(days.index[known & ~held], days["actual"][known & ~held], "o", ms=8, color=ORANGE,
                markeredgecolor="white", label="Actual, outside")
        ax.axhline(SEVERE, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_title(f"{season}-{(season + 1) % 100}: {held.sum()} of {known.sum()} days inside",
                     loc="left", fontsize=14, color=INK)
        ax.set_xlim(pd.Timestamp(season, 9, 30), pd.Timestamp(season + 1, 2, 1))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_ylim(0)
    axes[0].text(pd.Timestamp(seasons[0], 10, 1), SEVERE + 8, "Severe: 250", fontsize=12, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(name) for name in ["90% range", "Actual, inside", "Actual, outside"]]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.02, 0.925), ncols=3, frameon=False, handletextpad=0.5)
    share = results["actual"].between(results["low"], results["high"]).mean()
    headline(fig, f"The 90% ranges held {share:.0%} of the time",
             "Daily average PM2.5 in Delhi (µg/m³), forecast one day ahead. Gaps are days without data")
    save(fig, name)


def main() -> None:
    results = run_ranges(load(), alert_limit=SEVERE)
    print("Alerts for severe days, practice seasons, October to January:")
    print(score_alerts(results).to_string())
    print("\nAre the chances right? All days ahead together, in %:")
    print(check_chances(results).to_string())
    chart(results)


if __name__ == "__main__":
    main()
