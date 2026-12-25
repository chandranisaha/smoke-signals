"""Combine both satellites' fire detections into one clean table, in India time.

Two satellites photograph the same fields less than an hour apart, so adding
their detections would count most fires twice. Instead each detection gets a
weight: 1/2 on days both satellites worked, 1 on days only one did. Summing
the weights gives the average count per working satellite, for any area.

Output:
  data/processed/fires.csv        one row per detection, with its weight
  data/processed/fires_daily.csv  one row per day, and which satellites worked
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIRMS_DIR = ROOT / "data" / "raw" / "firms"
OUT_DIR = ROOT / "data" / "processed"

COLUMNS = ["latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "type"]
NAMES = {"N": "snpp", "N20": "noaa20"}   # NASA's satellite codes

# Full India days covered by each satellite's download.
COVERAGE = {
    "snpp": ("2018-01-01", "2026-09-30"),
    "noaa20": ("2018-04-02", "2026-11-30"),
}

# A satellite is "out" when it sees under a tenth of what the other one sees,
# on a day with enough fires for that not to be chance.
OUTAGE_RATIO = 0.1
OUTAGE_MIN_FIRES = 40

SITE_GRID = 0.01      # degrees, about 1 km
SITE_MIN_DETECTIONS = 10


def load() -> pd.DataFrame:
    files = sorted(FIRMS_DIR.glob("VIIRS_*.csv"))
    # The real-time file has no "type" column, so it comes out empty there.
    fires = pd.concat(
        (pd.read_csv(f, usecols=lambda c: c in COLUMNS) for f in files), ignore_index=True
    )
    utc = pd.to_datetime(
        fires["acq_date"] + fires["acq_time"].astype(str).str.zfill(4), format="%Y-%m-%d%H%M"
    )
    fires["time"] = utc + pd.Timedelta(hours=5, minutes=30)
    fires["day"] = fires["time"].dt.normalize()
    fires["satellite"] = fires["satellite"].map(NAMES)
    return fires.drop(columns=["acq_date", "acq_time"])


def square_of(fires: pd.DataFrame) -> pd.Series:
    """One number for the 1 km square each detection is in."""
    return (
        np.round(fires["latitude"] / SITE_GRID).astype(int) * 100_000
        + np.round(fires["longitude"] / SITE_GRID).astype(int)
    )


def factory_squares(fires: pd.DataFrame) -> pd.Index:
    """Squares where the archive repeatedly found a fixed heat source (type 2)."""
    per_square = square_of(fires[fires["type"] == 2]).value_counts()
    return per_square.index[per_square >= SITE_MIN_DETECTIONS]


def find_not_farm_fires(fires: pd.DataFrame) -> pd.Series:
    """Factories, power plants and brick kilns are hot too, but aren't farm fires.

    NASA labels them in the archive (type 0 is a vegetation fire). Real-time
    data has no labels, so there we drop detections in the factory squares.
    """
    in_factory = square_of(fires).isin(factory_squares(fires))
    unlabelled = fires["type"].isna()
    return (~unlabelled & (fires["type"] != 0)) | (unlabelled & in_factory)


def find_working(counts: pd.DataFrame) -> pd.DataFrame:
    """For each day and satellite: did it work?"""
    working = pd.DataFrame(False, index=counts.index, columns=counts.columns)
    for satellite, (first, last) in COVERAGE.items():
        working.loc[first:last, satellite] = True

    both = working.all(axis=1)
    most = counts.max(axis=1)
    for satellite in counts:
        out = both & (most >= OUTAGE_MIN_FIRES) & (counts[satellite] < OUTAGE_RATIO * most)
        working.loc[out, satellite] = False
    return working


def main() -> None:
    fires = load()
    print(f"Detections: {len(fires):,}")

    not_farm = find_not_farm_fires(fires)
    print(f"  removed, factories and other non-vegetation heat: {not_farm.sum():,}")
    fires = fires[~not_farm]

    days = pd.date_range(COVERAGE["snpp"][0], COVERAGE["noaa20"][1], name="day")
    counts = fires.groupby(["day", "satellite"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=days, columns=list(COVERAGE), fill_value=0)
    working = find_working(counts)

    weights = working.div(working.sum(axis=1), axis=0).stack().rename("weight")
    weights.index.names = ["day", "satellite"]
    fires = fires.join(weights, on=["day", "satellite"])
    unused = ~(fires["weight"] > 0)
    print(f"  removed, from a satellite that was out or outside its dates: {unused.sum():,}")
    fires = fires[~unused].sort_values("time")

    daily = counts.add_suffix("_count").join(working.add_suffix("_ok"))
    daily["fires"] = fires.groupby("day")["weight"].sum()
    daily["frp"] = (fires["frp"] * fires["weight"]).groupby(fires["day"]).sum()
    daily[["fires", "frp"]] = daily[["fires", "frp"]].fillna(0).round(2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["time", "latitude", "longitude", "frp", "confidence", "satellite", "weight"]
    fires[columns].to_csv(OUT_DIR / "fires.csv", index=False)
    daily.to_csv(OUT_DIR / "fires_daily.csv")
    print(f"Saved {len(fires):,} detections and {len(daily):,} days in {OUT_DIR}")

    overlap = daily.loc[COVERAGE["noaa20"][0]:COVERAGE["snpp"][1]]
    print("\nOutage days while both satellites were in use:")
    print((~overlap[["snpp_ok", "noaa20_ok"]]).sum().to_string())
    print("\nFires per year (average per working satellite):")
    print(daily["fires"].groupby(daily.index.year).sum().round().astype(int).to_string())


if __name__ == "__main__":
    main()
