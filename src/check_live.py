"""Check the live forecast by pretending it is an earlier day.

The live code builds its inputs from live feeds. For past days we can compare
them with the training table: PM2.5 and fires must be identical, and the
corrected weather must not move the forecasts much.

Without API keys the past days are skipped and the rest still runs.
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from backtest import HORIZONS, feature_names, usable
import live
from live import FACTORIES_FILE, INDIA, ROOT, both_weathers, correct, fetch_fires, fetch_pm25, fetch_weather, \
    in_season, latest_forecast_day, learn_correction, live_features, load_table
from models import linear_regression


def check_clock() -> None:
    for clock, day in [("2026-12-25 17:59", "2026-12-24"), ("2026-12-25 18:00", "2026-12-25"),
                       ("2026-12-25 00:10", "2026-12-24")]:
        assert latest_forecast_day(pd.Timestamp(clock, tz=INDIA).to_pydatetime()) == pd.Timestamp(day)
    print("Clock: a new forecast starts at 6 pm in India")


def check_season() -> None:
    for as_of, forecasting in [("2026-09-29", False), ("2026-09-30", True), ("2027-01-30", True), ("2027-01-31", False)]:
        assert in_season(pd.Timestamp(as_of)) == forecasting, as_of
    print("Season: the first forecast is for 1 October, the last for 31 January")


def check_factories() -> None:
    """One made-up detection in a known factory square and one in a field: only the field stays."""
    square = int(pd.read_csv(FACTORIES_FILE)["square"].iloc[0])
    factory = (square // 100_000 / 100, square % 100_000 / 100)
    field = (30.5, 75.5)
    made_up = pd.DataFrame([factory, field], columns=["latitude", "longitude"])
    made_up = made_up.assign(acq_date="2026-11-10", acq_time=800)
    real, live.fetch_chunk = live.fetch_chunk, lambda *_: made_up.copy()
    try:
        left = fetch_fires("", pd.Timestamp("2026-11-10"))
    finally:
        live.fetch_chunk = real
    assert list(zip(left["latitude"], left["longitude"])) == [field]
    print("Fires: a detection at a known factory is dropped, one in a field is kept")


def check_past_days(table: pd.DataFrame, dates: list[str]) -> None:
    exact = [n for n in feature_names(table) if n.startswith("pm25") or n in
             ("fires_3d", "season_sin", "season_cos", "days_to_diwali")]
    for date in dates:
        day = pd.Timestamp(date)
        weather = fetch_weather(f"{day - pd.Timedelta(days=9):%Y-%m-%d}", f"{day:%Y-%m-%d}")
        row = live_features(day, fetch_pm25(os.environ["OPENAQ_API_KEY"], day),
                            fetch_fires(os.environ["FIRMS_MAP_KEY"], day), weather)
        assert list(row) == feature_names(table)
        assert np.allclose(row.loc[day, exact], table.loc[day, exact], atol=0.01, equal_nan=True), \
            pd.DataFrame({"live": row.loc[day, exact], "table": table.loc[day, exact]})
        print(f"{date}: live PM2.5 and fires match the training table")


def check_correction(table: pd.DataFrame) -> None:
    """Learn from the winter of 2024-25 only, then try it on the next one."""
    ifs, era5 = both_weathers()
    days = table.loc["2025-10-01":"2026-01-31"].dropna(subset=["pm25_last_24h", "temperature_2m_24h"]).index
    raw, fixed = table.loc[days].copy(), table.loc[days].copy()
    first_winter = ifs[ifs.index < "2025-07-01"]
    for day in days:
        columns = [c for c in ifs if c in table and ifs[c].notna().any() and not c.startswith(("fires", "season", "days"))]
        raw.loc[day, columns] = ifs.loc[day, columns]
        fixed.loc[day, columns] = correct(ifs.loc[[day]], learn_correction(day, first_winter, era5)).loc[day, columns]
    names = feature_names(table)
    print(f"Forecasts with live weather against ERA5, {len(days)} days in the winter of 2025-26:")
    for ahead in HORIZONS:
        rows = usable(table, ahead)
        rows = rows[rows.index < pd.Timestamp("2025-06-25")]
        with_era5, with_raw, with_fixed = (linear_regression(rows[names], rows[f"target_{ahead}d"], x[names])
                                           for x in (table.loc[days], raw, fixed))
        shift = [100 * (x / with_era5 - 1) for x in (with_raw, with_fixed)]
        print(f"  {ahead} days ahead: average shift {shift[0].mean():+.1f}% before the correction, "
              f"{shift[1].mean():+.1f}% after (typical size {np.abs(shift[1]).mean():.1f}%)")
        assert abs(shift[1].mean()) < 3


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    features = load_table()
    check_clock()
    check_season()
    check_factories()
    if os.getenv("OPENAQ_API_KEY") and os.getenv("FIRMS_MAP_KEY"):
        check_past_days(features, ["2026-10-20", "2026-11-05", "2026-11-29"])
    else:
        print("Past days: SKIPPED, no API keys")
    check_correction(features)
