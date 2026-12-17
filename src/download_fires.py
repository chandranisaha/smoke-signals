"""Download satellite fire detections over Punjab, Haryana and Delhi from NASA FIRMS.

Two satellites carry the VIIRS fire sensor: S-NPP and NOAA-20. Each passes over
India around 1:30 pm and 1:30 am and flags pixels that are much hotter than
their surroundings. A "detection" is one hot 375 m pixel, not one farm.

FIRMS has two versions of the data:
  SP  (standard processing): cleaned archive, a few months behind.
  NRT (near real time): available within hours, slightly less accurate.

S-NPP's real-time feed stops on 2 Nov 2026, so the 2026 season comes from
NOAA-20 only. We download both satellites so we can compare them where they
overlap before mixing them (Stage 2).

Output: data/raw/firms/<source>_<year>.csv. Years already on disk are skipped,
so the script can be stopped and re-run safely.
"""

from pathlib import Path
import io
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "raw" / "firms"

# west, south, east, north. Covers Punjab, Haryana, Delhi and nearby farmland.
AREA = "73.5,27.5,78.5,32.6"

# (source, first day, last day)
SOURCES = [
    ("VIIRS_SNPP_SP", "2018-01-01", "2026-09-30"),
    ("VIIRS_NOAA20_SP", "2018-04-01", "2026-09-30"),
    ("VIIRS_NOAA20_NRT", "2026-10-01", "2026-11-30"),
]

CHUNK_DAYS = 5               # the API allows at most 5 days per request
TRANSACTION_SOFT_LIMIT = 4000  # pause before hitting the 5000 per 10 min cap

API = "https://firms.modaps.eosdis.nasa.gov"


def transactions_used(key: str) -> int:
    r = requests.get(f"{API}/mapserver/mapkey_status/", params={"MAP_KEY": key}, timeout=30)
    r.raise_for_status()
    return int(r.json()["current_transactions"])


def wait_for_quota(key: str) -> None:
    used = transactions_used(key)
    while used > TRANSACTION_SOFT_LIMIT:
        print(f"  {used} transactions used in the last 10 min, waiting 60 s...")
        time.sleep(60)
        used = transactions_used(key)


def fetch_chunk(key: str, source: str, start: pd.Timestamp, days: int) -> pd.DataFrame:
    url = f"{API}/api/area/csv/{key}/{source}/{AREA}/{days}/{start:%Y-%m-%d}"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            text = r.text
            # Errors come back as plain text with status 200, so check the header.
            if not text.startswith("latitude"):
                raise RuntimeError(f"FIRMS said: {text.strip()[:200]}")
            return pd.read_csv(io.StringIO(text))
        except (requests.RequestException, RuntimeError) as err:
            # The key is part of the URL, so hide it before printing any error.
            message = str(err).replace(key, "<MAP_KEY>")
            if attempt == 2:
                raise RuntimeError(message) from None
            print(f"  retrying {start:%Y-%m-%d} after error: {message}")
            time.sleep(10 * (attempt + 1))


def download_year(key: str, source: str, year: int, first: pd.Timestamp, last: pd.Timestamp) -> None:
    out = OUT_DIR / f"{source}_{year}.csv"
    if out.exists():
        print(f"{out.name} already downloaded, skipping")
        return

    start = max(first, pd.Timestamp(f"{year}-01-01"))
    end = min(last, pd.Timestamp(f"{year}-12-31"))
    frames = []
    requests_made = 0
    while start <= end:
        days = min(CHUNK_DAYS, (end - start).days + 1)
        if requests_made % 20 == 0:
            wait_for_quota(key)
        frames.append(fetch_chunk(key, source, start, days))
        requests_made += 1
        start += pd.Timedelta(days=days)

    df = pd.concat(frames, ignore_index=True)
    # Write to a temp name first, so a crash never leaves a half-written year.
    tmp = out.with_suffix(".part")
    df.to_csv(tmp, index=False)
    tmp.replace(out)
    print(f"{out.name}: {len(df):,} detections")


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("FIRMS_MAP_KEY")
    if not key:
        raise SystemExit("FIRMS_MAP_KEY is missing from .env")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for source, first, last in SOURCES:
        first, last = pd.Timestamp(first), pd.Timestamp(last)
        for year in range(first.year, last.year + 1):
            download_year(key, source, year, first, last)


if __name__ == "__main__":
    main()
