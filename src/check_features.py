"""Prove that no feature uses anything from after 6 pm.

For several days we delete everything after 6 pm, as if the future had not
happened yet, and rebuild the table. If a feature changes, it was peeking.
"""

import pandas as pd

from build_features import FORECAST_HOUR, build, load

DAYS = ["2018-11-06", "2019-11-14", "2021-11-04", "2023-06-30", "2024-11-18", "2026-11-08"]


def main() -> None:
    hourly, fires = load()
    full = build(hourly, fires)
    features = [c for c in full if not c.startswith("target_")]

    for day in DAYS:
        now = pd.Timestamp(day) + pd.Timedelta(hours=FORECAST_HOUR)
        past = build(hourly[hourly.index < now], fires[fires["time"] < now])
        assert past.index[-1] == pd.Timestamp(day)
        pd.testing.assert_frame_equal(past[features], full.loc[:day, features], check_freq=False)
        assert past.iloc[-1].filter(like="target_").isna().all()
        print(f"{day}: all {len(features)} features identical without the future")

    # The targets should be the opposite: real averages of later days.
    row = full.loc["2024-11-17"]
    for ahead in (1, 2, 3):
        later = hourly.loc[str((row.name + pd.Timedelta(days=ahead)).date()), "pm25"].mean()
        assert abs(row[f"target_{ahead}d"] - later) < 1e-9
    print("Targets match the averages of the following days")


if __name__ == "__main__":
    main()
