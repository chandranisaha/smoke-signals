"""Sanity checks on the downloaded fire data before we use it.

Prints, for each satellite source: how many detections, the date span, any
days with no detections at all (often a satellite outage, not a fire-free
day), and duplicates. Then compares the two satellites where both exist.
"""

from pathlib import Path

import pandas as pd

FIRMS_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "firms"


def load(source: str) -> pd.DataFrame:
    files = sorted(FIRMS_DIR.glob(f"{source}_*.csv"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    return df


def check(source: str, df: pd.DataFrame) -> pd.Series:
    daily = df.groupby("acq_date").size()
    all_days = pd.date_range(df["acq_date"].min(), df["acq_date"].max(), freq="D")
    daily = daily.reindex(all_days, fill_value=0)
    dupes = df.duplicated(["latitude", "longitude", "acq_date", "acq_time"]).sum()

    print(f"\n== {source}")
    print(f"Detections: {len(df):,}  from {all_days[0].date()} to {all_days[-1].date()}")
    print(f"Duplicate detections: {dupes}")
    zero_days = daily[daily == 0]
    print(f"Days with zero detections: {len(zero_days)} of {len(daily)}")
    print("Detections per year:")
    print(df.groupby(df["acq_date"].dt.year).size().to_string())
    return daily


def main() -> None:
    daily = {}
    for source in ["VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT"]:
        daily[source] = check(source, load(source))

    # Where both satellites have archive data, do they agree?
    both = pd.concat(
        [daily["VIIRS_SNPP_SP"], daily["VIIRS_NOAA20_SP"]], axis=1, join="inner"
    )
    both.columns = ["snpp", "noaa20"]
    print("\n== S-NPP vs NOAA-20 daily counts, overlapping days")
    print(f"Correlation: {both['snpp'].corr(both['noaa20']):.3f}")
    print(f"NOAA-20 / S-NPP total ratio: {both['noaa20'].sum() / both['snpp'].sum():.2f}")


if __name__ == "__main__":
    main()
