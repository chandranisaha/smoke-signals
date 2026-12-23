"""Download hourly weather for Delhi from the Open-Meteo archive (ERA5).

ERA5 is a "reanalysis": a best-estimate record of past weather, rebuilt from
observations. It is what actually happened, which matters later: on a real
forecast day we would NOT know this yet (see Stage 5, data leakage).

Output: data/raw/weather_delhi_era5.csv, one row per hour, India time.
"""

from pathlib import Path
import time

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"

# Central Delhi. Open-Meteo snaps this to the nearest ERA5 grid point.
LATITUDE = 28.61
LONGITUDE = 77.21

# Name the model. Without this, Open-Meteo mixes ERA5 with a forecasting model
# (ECMWF IFS) whose night wind drops by a third from late 2024. A learner
# would take that for a change in Delhi's weather.
MODEL = "era5"

START_YEAR = 2018
END_DATE = "2026-11-30"

VARIABLES = [
    "temperature_2m",          # air temperature 2 m above ground, deg C
    "relative_humidity_2m",    # %
    "precipitation",           # mm in that hour; rain washes smoke out
    "wind_speed_10m",          # km/h; still air lets smoke build up
    "wind_direction_10m",      # degrees the wind blows FROM (270 = from the west)
    "boundary_layer_height",   # m; the "lid" that traps smoke near the ground
    "surface_pressure",        # hPa
]

OUT_FILE = Path(__file__).resolve().parent.parent / "data" / "raw" / "weather_delhi_era5.csv"


def download_year(year: int) -> pd.DataFrame:
    """Ask the API for one year at a time, so one failure doesn't lose everything."""
    end = min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(END_DATE))
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": f"{year}-01-01",
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(VARIABLES),
        "timezone": "Asia/Kolkata",
        "models": MODEL,
    }
    response = requests.get(URL, params=params, timeout=120)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def check(df: pd.DataFrame) -> None:
    """Basic checks on raw data before we trust it."""
    expected_hours = pd.date_range(df["time"].min(), df["time"].max(), freq="h")
    missing_hours = expected_hours.difference(df["time"])
    print(f"Rows: {len(df):,}  from {df['time'].min()} to {df['time'].max()}")
    print(f"Duplicate timestamps: {df['time'].duplicated().sum()}")
    print(f"Missing hours: {len(missing_hours)}")
    print("Empty values per column:")
    print(df.isna().sum().to_string())
    print("\nValue ranges:")
    print(df[VARIABLES].describe().loc[["min", "mean", "max"]].round(1).to_string())


def main() -> None:
    frames = []
    for year in range(START_YEAR, pd.Timestamp(END_DATE).year + 1):
        print(f"Downloading {year}...")
        frames.append(download_year(year))
        time.sleep(1)  # be polite to a free service

    df = pd.concat(frames, ignore_index=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE}\n")
    check(df)


if __name__ == "__main__":
    main()
