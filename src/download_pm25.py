"""Download hourly PM2.5 from the US Embassy monitor in New Delhi, via OpenAQ.

Why this one station: OpenAQ's copy of the Indian government (CPCB) network
has a hole from 2018 to early 2025, which swallows the 2023 and 2024 smog
seasons. The embassy monitor (reported through AirNow) has 330+ days of data
in every year since 2017, so it is our forecasting target.

Each value is the average PM2.5 (micrograms per cubic metre) over one hour.

Output: data/raw/pm25_us_embassy_hourly.csv, one row per hour, India time.
"""

from pathlib import Path
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
OUT_FILE = ROOT / "data" / "raw" / "pm25_us_embassy_hourly.csv"

SENSOR_ID = 23534  # OpenAQ sensor: PM2.5 at "New Delhi" (AirNow, US Embassy)
START = "2018-01-01"
END = "2026-12-01"   # exclusive, matches the weather data ending 30 Nov 2026

URL = f"https://api.openaq.org/v3/sensors/{SENSOR_ID}/hours"


def fetch_month(key: str, month_start: pd.Timestamp) -> list[dict]:
    """One month is at most 744 hours, which fits in a single 1000-row page."""
    month_end = month_start + pd.offsets.MonthBegin(1)
    params = {
        # Months are cut in India time so each file month is a full local month.
        "datetime_from": month_start.tz_localize("Asia/Kolkata").isoformat(),
        "datetime_to": month_end.tz_localize("Asia/Kolkata").isoformat(),
        "limit": 1000,
    }
    for attempt in range(3):
        try:
            r = requests.get(URL, params=params, headers={"X-API-Key": key}, timeout=120)
            r.raise_for_status()
            return r.json()["results"]
        except requests.RequestException as err:
            if attempt == 2:
                raise
            print(f"  retrying {month_start:%Y-%m} after error: {err}")
            time.sleep(10 * (attempt + 1))


def to_rows(results: list[dict]) -> list[dict]:
    rows = []
    for x in results:
        start_utc = pd.Timestamp(x["period"]["datetimeFrom"]["utc"])
        rows.append({
            # Start of the hour, in India time, without the timezone tag,
            # so it lines up with the weather file.
            "time": start_utc.tz_convert("Asia/Kolkata").tz_localize(None),
            "pm25": x["value"],
        })
    return rows


def check(df: pd.DataFrame) -> None:
    all_hours = pd.date_range(START, END, freq="h", inclusive="left")
    print(f"Rows: {len(df):,}  from {df['time'].min()} to {df['time'].max()}")
    print(f"Duplicate hours: {df['time'].duplicated().sum()}")
    print(f"Missing hours: {len(all_hours.difference(df['time'])):,} of {len(all_hours):,}")
    print(f"Hours not on the hour (bad alignment): {(df['time'].dt.minute != 0).sum()}")
    print(f"Negative values: {(df['pm25'] < 0).sum()}   Above 999: {(df['pm25'] > 999).sum()}")
    print("\nShare of hours present, per year:")
    per_year = df.groupby(df["time"].dt.year).size()
    expected = pd.Series(all_hours.year).value_counts().sort_index()
    print((per_year / expected).round(3).to_string())
    print("\nPM2.5 summary:")
    print(df["pm25"].describe().round(1).to_string())


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        raise SystemExit("OPENAQ_API_KEY is missing from .env")

    rows = []
    for month_start in pd.date_range(START, END, freq="MS", inclusive="left"):
        results = fetch_month(key, month_start)
        rows.extend(to_rows(results))
        print(f"{month_start:%Y-%m}: {len(results)} hours")
        time.sleep(1.1)  # stay under 60 requests per minute

    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved {OUT_FILE}\n")
    check(df)


if __name__ == "__main__":
    main()
