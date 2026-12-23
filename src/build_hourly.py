"""Join PM2.5, weather and fires into one table with a row for every hour.

Run clean_pm25.py and clean_fires.py first.

Boundary layer height (the "lid" that traps smoke) is missing from January to
June 2024. We estimate it from the rest of the weather, which we do have, and
mark those hours in boundary_layer_filled. PM2.5 gaps stay empty.

Output: data/processed/hourly.csv, India time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WEATHER_FILE = ROOT / "data" / "raw" / "weather_delhi_era5.csv"
PROCESSED = ROOT / "data" / "processed"
OUT_FILE = PROCESSED / "hourly.csv"

BLH = "boundary_layer_height"


def fill_inputs(weather: pd.DataFrame) -> np.ndarray:
    """What the estimate is based on: the season and the other weather."""
    temperature = weather["temperature_2m"]
    last_day = temperature.rolling(24, min_periods=1)
    season = 2 * np.pi * weather.index.day_of_year / 365.25
    inputs = pd.DataFrame({
        "season_sin": np.sin(season),
        "season_cos": np.cos(season),
        "half_season_sin": np.sin(2 * season),
        "half_season_cos": np.cos(2 * season),
        "temperature": temperature,
        "temperature_change": temperature.diff().fillna(0),
        "above_daily_low": temperature - last_day.min(),
        "daily_range": last_day.max() - last_day.min(),
        "humidity": weather["relative_humidity_2m"],
        "wind": weather["wind_speed_10m"],
        "wind_sqrt": np.sqrt(weather["wind_speed_10m"]),
        "rain": np.log1p(weather["precipitation"]),
        "pressure": weather["surface_pressure"],
    }, index=weather.index)
    scaled = (inputs - inputs.mean()) / inputs.std()
    return np.column_stack([np.ones(len(scaled)), scaled])


def estimate_blh(weather: pd.DataFrame, wanted: np.ndarray) -> pd.Series:
    """Linear regression, one per hour of the day, learned from the other years.

    The lid rises and falls with the sun, so 3 am and 3 pm need different
    rules. We fit the logarithm because heights run from 10 to 5,000 m.
    """
    known = weather[BLH].notna().to_numpy() & ~wanted
    # The gap is January to June, so learn from those months and their neighbours.
    known &= weather.index.month.isin([12, 1, 2, 3, 4, 5, 6, 7])
    x = fill_inputs(weather)
    y = np.log(weather[BLH].to_numpy())

    estimate = pd.Series(np.nan, index=weather.index)
    for hour in range(24):
        this_hour = weather.index.hour == hour
        learn, apply = known & this_hour, wanted & this_hour
        weights = np.linalg.lstsq(x[learn], y[learn], rcond=None)[0]
        # Undoing a logarithm gives values that are too low on average; correct for it.
        correction = np.exp(y[learn] - x[learn] @ weights).mean()
        estimate[apply] = np.exp(x[apply] @ weights) * correction
    return estimate[wanted].clip(weather[BLH].min(), weather[BLH].max())


def test_estimate(weather: pd.DataFrame) -> None:
    """Hide January to June of a year we do have, estimate it, and compare."""
    print("Boundary layer estimate, tested on years with real values:")
    for year in [2019, 2021, 2022, 2023, 2025, 2026]:
        hidden = (weather.index.year == year) & (weather.index.month <= 6)
        real, guess = weather.loc[hidden, BLH], estimate_blh(weather, hidden)
        error = (guess - real).abs().mean()
        print(f"  {year}: correlation {real.corr(guess):.2f}, "
              f"typical miss {error:.0f} m, average {real.mean():.0f} m real, {guess.mean():.0f} m estimated")


def fires_per_hour() -> pd.DataFrame:
    """Fires seen in each hour, over the whole download area.

    The satellites pass at about 1-3 am and 12-3 pm, so other hours are zero
    because nobody was looking. Always add up a day or more of these.
    """
    fires = pd.read_csv(PROCESSED / "fires.csv", usecols=["time", "frp", "weight"], parse_dates=["time"])
    fires["frp"] *= fires["weight"]
    hourly = fires.groupby(fires["time"].dt.floor("h"))[["weight", "frp"]].sum()
    return hourly.rename(columns={"weight": "fires", "frp": "fire_power"})


def main() -> None:
    weather = pd.read_csv(WEATHER_FILE, parse_dates=["time"], index_col="time")
    pm25 = pd.read_csv(PROCESSED / "pm25_hourly.csv", parse_dates=["time"], index_col="time")

    test_estimate(weather)
    missing = weather[BLH].isna().to_numpy()
    weather["boundary_layer_filled"] = missing.astype(int)
    weather.loc[missing, BLH] = estimate_blh(weather, missing).round()

    table = pm25.join(weather, how="outer", validate="one_to_one")
    table = table.join(fires_per_hour(), how="left", validate="one_to_one")
    table[["fires", "fire_power"]] = table[["fires", "fire_power"]].fillna(0).round(2)

    table.to_csv(OUT_FILE)
    print(f"\nSaved {OUT_FILE}: {len(table):,} hours, {table.shape[1]} columns")
    print(f"Boundary layer hours filled: {missing.sum():,}")
    print("Empty values per column:")
    print(table.isna().sum().to_string())


if __name__ == "__main__":
    main()
