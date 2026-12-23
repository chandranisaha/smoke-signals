"""Turn the hourly table into one row per day, ready for forecasting.

Every forecast is made at 6 pm. A row holds what we knew by then (features)
and the average PM2.5 of the next three days (targets). Nothing measured after
6 pm may go into a feature: check_features.py tests that.

Run build_hourly.py first.

Output: data/processed/features.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT_FILE = PROCESSED / "features.csv"

FORECAST_HOUR = 18    # 6 pm: the afternoon satellite pass is in by then
HORIZONS = [1, 2, 3]  # days ahead
MIN_HOURS = 18        # readings a day needs before we trust its average

DELHI = (28.61, 77.21)
FIRE_DAYS = 3         # one day is not enough: cloud can hide nearly every fire
WIND_HOURS = 12

DIWALI = pd.to_datetime([
    "2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24",
    "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08",
])


def at_forecast_time(series: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    """Value at 6 pm each day. The 5 pm row is the last full hour before it."""
    return series.reindex(days + pd.Timedelta(hours=FORECAST_HOUR - 1)).to_numpy()


def wind_parts(hourly: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Split wind into how much comes from the east and from the north."""
    angle = np.deg2rad(hourly["wind_direction_10m"])
    speed = hourly["wind_speed_10m"]
    return speed * np.sin(angle), speed * np.cos(angle)


def bearing_from_delhi(fires: pd.DataFrame) -> np.ndarray:
    """Compass direction from Delhi to each fire (0 = north, 270 = west)."""
    lat0, lon0 = np.deg2rad(DELHI)
    lat, lon = np.deg2rad(fires["latitude"]), np.deg2rad(fires["longitude"])
    x = np.sin(lon - lon0) * np.cos(lat)
    y = np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(lon - lon0)
    return (np.rad2deg(np.arctan2(x, y)) % 360).to_numpy()


def fire_features(fires: pd.DataFrame, wind_from: np.ndarray, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Count recent fires, and count them again by how upwind they are.

    A fire exactly where the wind comes from counts fully. The further it is
    from that direction the less it counts, down to zero at 90 degrees.
    """
    # Fires after 6 pm belong to the next day's forecast.
    day = (fires["time"] + pd.Timedelta(hours=24 - FORECAST_HOUR)).dt.normalize()
    sector = (bearing_from_delhi(fires) // 10).astype(int) % 36
    counts = fires["weight"].groupby([day, sector]).sum().unstack(fill_value=0)
    counts = counts.reindex(index=days, columns=range(36), fill_value=0).fillna(0)
    recent = counts.rolling(FIRE_DAYS).sum().to_numpy()

    middle_of_sector = np.arange(36) * 10 + 5
    off_wind = np.deg2rad(middle_of_sector[None, :] - wind_from[:, None])
    upwind = np.clip(np.cos(off_wind), 0, None) ** 2
    return pd.DataFrame({
        "fires_3d": recent.sum(axis=1),
        "fires_upwind_3d": (recent * upwind).sum(axis=1),
    }, index=days)


def days_to_diwali(days: pd.DatetimeIndex) -> np.ndarray:
    """Days until the nearest Diwali, negative after it, capped at 10."""
    gaps = (DIWALI.to_numpy()[None, :] - days.to_numpy()[:, None]) / np.timedelta64(1, "D")
    nearest = np.abs(gaps).argmin(axis=1)
    return np.clip(gaps[np.arange(len(days)), nearest], -10, 10)


def build(hourly: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    days = pd.date_range(hourly.index[0].normalize(), hourly.index[-1].normalize(), name="day")
    table = pd.DataFrame(index=days)
    pm25 = hourly["pm25"]

    # The air so far
    table["pm25_last_6h"] = at_forecast_time(pm25.rolling(6, min_periods=3).mean(), days)
    table["pm25_last_24h"] = at_forecast_time(pm25.rolling(24, min_periods=12).mean(), days)
    table["pm25_day_before"] = table["pm25_last_24h"].shift(1)
    table["pm25_last_7d"] = at_forecast_time(pm25.rolling(168, min_periods=84).mean(), days)

    # The weather over the last 24 hours
    for column in ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                   "boundary_layer_height", "surface_pressure"]:
        table[f"{column}_24h"] = at_forecast_time(hourly[column].rolling(24).mean(), days)
    table["rain_24h"] = at_forecast_time(hourly["precipitation"].rolling(24).sum(), days)

    # Where the wind has been coming from
    east, north = (at_forecast_time(part.rolling(WIND_HOURS).mean(), days) for part in wind_parts(hourly))
    table["wind_from_east"], table["wind_from_north"] = east, north
    wind_from = np.rad2deg(np.arctan2(east, north)) % 360
    table = table.join(fire_features(fires, wind_from, days))

    # The calendar. Sine and cosine put 31 December next to 1 January.
    season = 2 * np.pi * days.day_of_year / 365.25
    table["season_sin"], table["season_cos"] = np.sin(season), np.cos(season)
    table["days_to_diwali"] = days_to_diwali(days)

    # What we want to predict
    by_day = pm25.resample("D")
    daily = by_day.mean().where(by_day.count() >= MIN_HOURS)
    for ahead in HORIZONS:
        table[f"target_{ahead}d"] = daily.shift(-ahead).reindex(days)
    return table


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    hourly = pd.read_csv(PROCESSED / "hourly.csv", parse_dates=["time"], index_col="time")
    fires = pd.read_csv(PROCESSED / "fires.csv", parse_dates=["time"],
                        usecols=["time", "latitude", "longitude", "weight"])
    return hourly, fires


def main() -> None:
    table = build(*load())
    table.round(4).to_csv(OUT_FILE)
    targets = [f"target_{ahead}d" for ahead in HORIZONS]
    features = [c for c in table if c not in targets]
    print(f"Saved {OUT_FILE}: {len(table):,} days, {len(features)} features, {len(targets)} targets")
    print("\nEmpty values per column:")
    print(table.isna().sum().to_string())
    usable = table.dropna(subset=["pm25_last_24h", "target_1d"])
    print("\nDays usable for a 1-day forecast, per year (all year / October to January):")
    smog = usable[usable.index.month.isin([10, 11, 12, 1])]
    print(pd.DataFrame({"all": usable.groupby(usable.index.year).size(),
                        "smog": smog.groupby(smog.index.year).size()}).to_string())


if __name__ == "__main__":
    main()
