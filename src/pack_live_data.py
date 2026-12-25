"""Save the small part of the past that the live forecast needs.

live.py then runs without the raw downloads, for example on GitHub.
Run it after the whole pipeline, whenever the training data is extended.

Output: four files in data/live/
"""

import pandas as pd

from backtest import FEATURES_FILE
from clean_fires import FIRMS_DIR, factory_squares
from download_weather import OUT_FILE as ERA5_ALL
from live import ERA5_FILE, FACTORIES_FILE, IFS_FILE, LIVE_DIR, TABLE_FILE, fetch_weather

START, END = "2024-10-01", "2026-11-30"   # days with both kinds of weather, to learn the correction


def main() -> None:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_FILE.write_bytes(FEATURES_FILE.read_bytes())

    fetch_weather(START, END).to_csv(IFS_FILE)
    era5 = pd.read_csv(ERA5_ALL, parse_dates=["time"], index_col="time")
    era5.loc[START:END].to_csv(ERA5_FILE)

    archive = pd.concat((pd.read_csv(f, usecols=["latitude", "longitude", "type"])
                         for f in FIRMS_DIR.glob("VIIRS_*_SP_*.csv")), ignore_index=True)
    factory_squares(archive).sort_values().to_frame(name="square").to_csv(FACTORIES_FILE, index=False)

    for file in sorted(LIVE_DIR.glob("*.csv")):
        print(f"{file.name}: {file.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
