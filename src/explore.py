"""Stage 3: charts that show what drives Delhi's smog.

Run build_hourly.py first. Each chart prints the numbers behind it.

Output: figures/*.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_FILE = ROOT / "data" / "processed" / "hourly.csv"
OUT_DIR = ROOT / "figures"

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

INDIA_DAILY_LIMIT = 60   # India's 24-hour standard for PM2.5, µg/m³
MIN_HOURS = 18           # a day needs this many readings to get an average

# Diwali nights with at least 5 of 12 hourly readings. 2019 and 2022 have none,
# 2024 has 1 and 2026 has 2, so those years can't be shown.
DIWALI = ["2018-11-07", "2020-11-14", "2021-11-04", "2023-11-12", "2025-10-20"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 14,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 1, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2.5, "lines.solid_capstyle": "round",
})


def headline(fig, title: str, subtitle: str) -> None:
    """Title and subtitle at the top left, a fixed distance from the edge."""
    height = fig.get_size_inches()[1]
    fig.text(0.03, 1 - 0.2 / height, title, fontsize=20, fontweight="bold", va="top")
    fig.text(0.03, 1 - 0.95 / height if "\n" in title else 1 - 0.62 / height,
             subtitle, fontsize=13, color=MUTED, va="top")


def save(fig, name: str) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / name, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Saved figures/{name}\n")


def daily_table(hourly: pd.DataFrame) -> pd.DataFrame:
    by_day = hourly.resample("D")
    pm25 = by_day["pm25"].mean().where(by_day["pm25"].count() >= MIN_HOURS)
    # Directions can't be averaged as numbers (350 and 10 degrees would give 180,
    # the opposite way), so split the wind into east and north parts first.
    angle = np.deg2rad(hourly["wind_direction_10m"])
    east = (hourly["wind_speed_10m"] * np.sin(angle)).resample("D").mean()
    north = (hourly["wind_speed_10m"] * np.cos(angle)).resample("D").mean()
    return pd.DataFrame({
        "pm25": pm25,
        "fires": by_day["fires"].sum(),
        "wind_from": np.rad2deg(np.arctan2(east, north)) % 360,
    })


def seasons(hourly: pd.DataFrame) -> None:
    pm25 = hourly["pm25"]
    month = pm25.groupby(pm25.index.month).median()
    winter = pm25[pm25.index.month.isin([11, 12, 1])]
    monsoon = pm25[pm25.index.month.isin([7, 8, 9])]
    winter = winter.groupby(winter.index.hour).median()
    monsoon = monsoon.groupby(monsoon.index.hour).median()
    print("Median PM2.5 by month:", month.round().astype(int).to_dict())
    print(f"Winter day: worst {winter.max():.0f} at {winter.idxmax()}:00, best {winter.min():.0f} at {winter.idxmin()}:00")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9.2))
    fig.subplots_adjust(left=0.1, right=0.96, top=0.83, bottom=0.07, hspace=0.42)
    headline(fig, "Delhi's smog is a winter problem,\nand it is worst at night",
             "Typical (median) hourly PM2.5 in µg/m³, 2018 to 2026")

    top.bar(month.index, month, width=0.6, color=BLUE)
    for m in (8, 11):
        top.text(m, month[m] + 4, f"{month[m]:.0f}", ha="center", color=INK, fontweight="bold")
    top.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    top.set_title("By month", loc="left", fontsize=15, fontweight="bold")
    top.set_ylim(0, 215)

    bottom.plot(winter.index, winter, color=BLUE)
    bottom.plot(monsoon.index, monsoon, color=ORANGE)
    bottom.text(23, winter.iloc[-1] + 10, "November to January", ha="right", color=INK)
    bottom.text(23, monsoon.iloc[-1] + 10, "July to September", ha="right", color=INK)
    bottom.set_xticks([0, 6, 12, 18, 23], ["midnight", "6 am", "noon", "6 pm", "11 pm"])
    bottom.set_title("By hour of the day", loc="left", fontsize=15, fontweight="bold")
    bottom.set_ylim(0, 250)
    save(fig, "1_seasons.png")


def diwali(hourly: pd.DataFrame) -> None:
    top_value = 800
    fig, axes = plt.subplots(len(DIWALI), 1, figsize=(8, 11), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.96, top=0.86, bottom=0.05, hspace=0.38)
    headline(fig, "Diwali night brings a sharp spike in most years",
             "Hourly PM2.5 in µg/m³. Shaded: 6 pm to 6 am on Diwali night.\nBreaks are missing readings. 2019, 2022, 2024 and 2026 had too few to show.")
    for ax, date in zip(axes, DIWALI):
        day = pd.Timestamp(date)
        pm25 = hourly.loc[day - pd.Timedelta(days=2):day + pd.Timedelta(days=3), "pm25"]
        hours = (pm25.index - day) / pd.Timedelta(hours=1)
        night = pm25[(hours >= 18) & (hours < 30)]
        before = pm25[(hours >= -6) & (hours < 6)]
        print(f"{date}: Diwali night average {night.mean():.0f} ({night.count()} of 12 hours), "
              f"night before {before.mean():.0f}, highest {night.max():.0f}")
        ax.axvspan(18, 30, color=ORANGE, alpha=0.15, linewidth=0)
        # Small dots keep single readings between two gaps visible.
        ax.plot(hours, pm25, color=BLUE, marker="o", markersize=3)
        ax.set_title(f"{day:%d %B %Y}".lstrip("0"), loc="left", fontsize=14, fontweight="bold")
        if pm25.max() > top_value:
            ax.text(36, top_value * 0.84, f"peaks at {pm25.max():,.0f}", color=INK)
    axes[0].set_ylim(0, top_value)
    axes[0].set_yticks([0, 400, 800])
    axes[-1].set_xlim(-48, 72)
    axes[-1].set_xticks([-36, -12, 12, 36, 60], ["2 days before", "day before", "Diwali", "day after", "2 days after"])
    save(fig, "2_diwali.png")


def fires_by_year(hourly: pd.DataFrame) -> None:
    season = hourly[(hourly.index.month * 100 + hourly.index.day >= 1015)
                    & (hourly.index.month * 100 + hourly.index.day <= 1115)]
    years = season.groupby(season.index.year).agg(fires=("fires", "sum"), pm25=("pm25", "mean"))
    print("15 October to 15 November:")
    print(years.round().astype(int).to_string())
    early, late = years.loc[2018:2021].mean(), years.loc[2024:2026].mean()
    print("Change, 2018-21 to 2024-26:", ((late / early - 1) * 100).round().astype(int).to_dict(), "%")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.83, bottom=0.06, hspace=0.25)
    headline(fig, "Satellites now see far fewer fires,\nbut Delhi's air is only a little better",
             "15 October to 15 November each year")
    top.bar(years.index, years["fires"] / 1000, width=0.55, color=ORANGE)
    top.set_title("Fires detected in Punjab, Haryana and around Delhi (thousands)", loc="left", fontsize=14, fontweight="bold")
    for y in (2021, 2026):
        top.text(y, years.loc[y, "fires"] / 1000 + 2, f"{years.loc[y, 'fires'] / 1000:.0f}", ha="center", fontweight="bold")
    top.set_ylim(0, 100)

    bottom.bar(years.index, years["pm25"], width=0.55, color=BLUE)
    for y in (2021, 2026):
        bottom.text(y, years.loc[y, "pm25"] + 5, f"{years.loc[y, 'pm25']:.0f}", ha="center", fontweight="bold")
    bottom.axhline(INDIA_DAILY_LIMIT, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    bottom.set_title(f"Average PM2.5 in Delhi (µg/m³). Dashed: India's daily limit, {INDIA_DAILY_LIMIT}",
                     loc="left", fontsize=14, fontweight="bold")
    bottom.set_ylim(0, 260)
    bottom.set_xticks(years.index)
    save(fig, "3_fires_by_year.png")


def wind_and_fires(daily: pd.DataFrame) -> None:
    """Do fires matter more when the wind blows from them towards Delhi?

    Only 1 to 20 November: over the whole season, fires and cold still air both
    build up together, so the calendar alone would make them look linked.
    """
    daily = daily.assign(recent_fires=daily["fires"].rolling(3).sum().shift(1))
    days = daily[(daily.index.month == 11) & (daily.index.day <= 20)].dropna().copy()
    # Compare days within the same year, because fire counts fell so much.
    usual = days.groupby(days.index.year)["recent_fires"].transform("median")
    days["many_fires"] = days["recent_fires"] >= usual
    days["from_fires"] = days["wind_from"] >= 270
    groups = days.groupby(["from_fires", "many_fires"])["pm25"].agg(["median", "size"])
    print("Daily PM2.5, 1 to 20 November:")
    print(groups.round().to_string())

    fig, ax = plt.subplots(figsize=(8, 6.6))
    fig.subplots_adjust(left=0.1, right=0.96, top=0.71, bottom=0.12)
    headline(fig, "Fires go with worse air mainly when\nthe wind blows from them",
             "Typical daily PM2.5 in µg/m³, 1 to 20 November, 2018 to 2026.\nFires are counted over the 3 days before.")
    for offset, many, color, label in [(-0.12, False, BLUE, "Fewer fires than usual that year"),
                                       (0.12, True, ORANGE, "More fires than usual that year")]:
        values = [groups.loc[(from_fires, many), "median"] for from_fires in (True, False)]
        ax.bar(np.arange(2) + offset, values, width=0.21, color=color, label=label)
        for x, value in enumerate(values):
            ax.text(x + offset, value + 4, f"{value:.0f}", ha="center", fontweight="bold")
    ax.set_xticks([0, 1], ["Wind from the north-west\n(Punjab side)", "Wind from anywhere else"], color=INK)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 300)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, frameon=False, fontsize=12,
              handlelength=1, columnspacing=1.2)
    save(fig, "4_wind_and_fires.png")


def main() -> None:
    hourly = pd.read_csv(IN_FILE, parse_dates=["time"], index_col="time")
    seasons(hourly)
    diwali(hourly)
    fires_by_year(hourly)
    wind_and_fires(daily_table(hourly))


if __name__ == "__main__":
    main()
