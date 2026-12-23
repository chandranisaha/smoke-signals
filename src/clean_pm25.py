"""Clean the raw PM2.5 readings into one value per hour.

Only bad readings are removed here. Gaps are left empty on purpose: PM2.5 is
what we want to predict, and filling it with guesses would mean training and
scoring a model on numbers nobody measured.

Output: data/processed/pm25_hourly.csv, one row for every hour, India time.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN_FILE = ROOT / "data" / "raw" / "pm25_us_embassy_hourly.csv"
OUT_FILE = ROOT / "data" / "processed" / "pm25_hourly.csv"

START = "2018-01-01"
END = "2026-12-01"   # exclusive, same span as the weather file

ERROR_CODE = 1990    # what the feed reports when the monitor has a fault
REAL_PEAK = 900      # an "error" with neighbours this high is a real peak
BLENDED = 500        # a jump this high right beside an error is part error
STUCK_HOURS = 8      # the same value this many hours in a row is a stuck sensor


def merge_copies(raw: pd.DataFrame) -> pd.Series:
    """Until 2024 most hours appear twice, at HH:00 and HH:30. Make them one.

    The copies are identical except in July to November 2023, where they
    differ slightly, so we take the average.
    """
    hour = raw["time"].dt.floor("h")
    hourly = raw.groupby(hour)["pm25"].mean()
    return hourly.reindex(pd.date_range(START, END, freq="h", inclusive="left", name="time"))


def find_error_codes(pm25: pd.Series) -> pd.Series:
    """1990 is an error code, except on the morning after Diwali 2018.

    There the hours on each side read 1680 and 1020, so the air really was
    that bad. Everywhere else 1990 sits among ordinary readings or gaps.
    """
    real = (pm25.shift(1) >= REAL_PEAK) & (pm25.shift(-1) >= REAL_PEAK)
    # A run of error codes also has high "neighbours", so require them to differ.
    real &= (pm25.shift(1) != ERROR_CODE) & (pm25.shift(-1) != ERROR_CODE)
    return (pm25 == ERROR_CODE) & ~real


def find_stuck(pm25: pd.Series) -> pd.Series:
    run = (pm25 != pm25.shift()).cumsum()
    return pm25.notna() & (pm25.groupby(run).transform("size") >= STUCK_HOURS)


def find_bad(pm25: pd.Series) -> dict[str, pd.Series]:
    error = find_error_codes(pm25)
    beside_error = error.shift(1, fill_value=False) | error.shift(-1, fill_value=False)
    return {
        "error code 1990": error,
        "part-error hour": beside_error & ~error & (pm25 >= BLENDED),
        "negative": pm25 < 0,
        "stuck sensor": find_stuck(pm25) & ~error & (pm25 >= 0),
    }


def main() -> None:
    raw = pd.read_csv(IN_FILE, parse_dates=["time"])
    pm25 = merge_copies(raw)
    print(f"Hours: {len(pm25):,}  with a reading: {pm25.notna().sum():,}")

    bad = find_bad(pm25)
    for reason, hours in bad.items():
        print(f"  removed, {reason}: {hours.sum()}")
        pm25 = pm25.mask(hours)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    pm25.to_csv(OUT_FILE)
    print(f"Saved {OUT_FILE}")
    print(f"Hours with a good reading: {pm25.notna().sum():,} ({pm25.notna().mean():.0%})")
    print("\nShare of hours with a good reading, per year:")
    print(pm25.notna().groupby(pm25.index.year).mean().round(2).to_string())
    print("\nPM2.5 after cleaning:")
    print(pm25.describe().round(1).to_string())


if __name__ == "__main__":
    main()
