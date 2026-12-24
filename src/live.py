"""Make today's forecast from live data.

The forecast is made as of the latest 6 pm, from the same features the models
were trained on. PM2.5 and fires come from the same feeds as the training data.
The weather can't: ERA5 is published about 5 days late. So recent weather comes
from the ECMWF IFS model, which reads drier and calmer over Delhi. Used as it
is, it would push forecasts up by 6 to 10%, so it is first corrected to match ERA5.

Needs the whole pipeline to have been run once. Output: data/processed/live.json
"""

import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

import build_features
from backtest import HORIZONS, feature_names, load, usable
from build_features import FORECAST_HOUR, MIN_HOURS
from clean_fires import FIRMS_DIR, find_not_farm_fires
from clean_pm25 import find_bad
from download_fires import ROOT, fetch_chunk
from download_pm25 import PAGE_SIZE, fetch_page, to_rows
from download_weather import LATITUDE, LONGITUDE, OUT_FILE as ERA5_FILE, URL as WEATHER_URL, VARIABLES
from models import linear_regression, usual_for_the_date
from ranges import chance_of_reaching, limits, past_misses

INDIA = ZoneInfo("Asia/Kolkata")
OUT_FILE = ROOT / "data" / "processed" / "live.json"
IFS_FILE = ROOT / "data" / "raw" / "weather_delhi_ifs.csv"
IFS_START, IFS_END = "2024-10-01", "2026-11-30"   # to learn the correction from

DAYS_BACK = 9       # the longest feature looks back 7 days
SEVERE = 250
CORRECTED = ["temperature_2m_24h", "relative_humidity_2m_24h", "wind_speed_10m_24h",
             "boundary_layer_height_24h", "surface_pressure_24h", "wind_from_east", "wind_from_north"]
ON_LOG_SCALE = ["wind_speed_10m_24h", "boundary_layer_height_24h"]


def latest_forecast_day(now: datetime) -> pd.Timestamp:
    """The most recent day whose 6 pm has passed, in India."""
    now = pd.Timestamp(now.astimezone(INDIA)).tz_localize(None)
    return (now - pd.Timedelta(hours=FORECAST_HOUR)).normalize()


def fetch_weather(first: str, last: str) -> pd.DataFrame:
    r = requests.get(WEATHER_URL, timeout=120, params={
        "latitude": LATITUDE, "longitude": LONGITUDE, "start_date": first, "end_date": last,
        "hourly": ",".join(VARIABLES), "timezone": "Asia/Kolkata", "models": "ecmwf_ifs",
    })
    r.raise_for_status()
    hourly = pd.DataFrame(r.json()["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    return hourly.set_index("time").astype(float)


def fetch_pm25(key: str, day: pd.Timestamp) -> pd.Series:
    """Hourly PM2.5 up to 6 pm, cleaned like the training data."""
    first, last = day - pd.Timedelta(days=DAYS_BACK), day + pd.Timedelta(hours=FORECAST_HOUR)
    results = fetch_page(key, {"datetime_from": first.tz_localize(INDIA).isoformat(),
                               "datetime_to": last.tz_localize(INDIA).isoformat(),
                               "limit": PAGE_SIZE, "page": 1})
    hours = pd.date_range(first, last, freq="h", inclusive="left", name="time")
    if not results:
        return pd.Series(np.nan, index=hours, name="pm25")
    raw = pd.DataFrame(to_rows(results))
    pm25 = raw.groupby(raw["time"].dt.floor("h"))["pm25"].mean().astype(float).reindex(hours)
    for hours_to_drop in find_bad(pm25).values():
        pm25 = pm25.mask(hours_to_drop)
    return pm25.rename("pm25")


def fetch_fires(key: str, day: pd.Timestamp) -> pd.DataFrame:
    """NOAA-20 detections of the last few days, without factories."""
    live = fetch_chunk(key, "VIIRS_NOAA20_NRT", day - pd.Timedelta(days=4), 5)
    if live.empty:
        # Even in the monsoon, 5 days with nothing hot at all means a broken feed.
        raise SystemExit("No forecast: the satellite feed is empty.")
    live["time"] = pd.to_datetime(live["acq_date"] + live["acq_time"].astype(str).str.zfill(4),
                                  format="%Y-%m-%d%H%M") + pd.Timedelta(hours=5, minutes=30)
    # The archive knows where the factories are.
    archive = pd.concat(pd.read_csv(f, usecols=["latitude", "longitude", "type"])
                        for f in FIRMS_DIR.glob("VIIRS_*_SP_*.csv"))
    both = pd.concat([live.assign(type=np.nan), archive[archive["type"] == 2]], ignore_index=True)
    farm = ~find_not_farm_fires(both).to_numpy()[:len(live)]
    live = live[farm & (live["time"] < day + pd.Timedelta(hours=FORECAST_HOUR)).to_numpy()]
    return live[["time", "latitude", "longitude"]].assign(weight=1.0)


def weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """The weather columns of the feature table, with no PM2.5 or fires."""
    nothing = pd.DataFrame({"time": weather.index[:1], "latitude": 30.0, "longitude": 75.0, "weight": 0.0})
    return build_features.build(weather.assign(pm25=np.nan), nothing)


def learn_correction(day: pd.Timestamp, ifs: pd.DataFrame, era5: pd.DataFrame) -> dict[str, np.ndarray]:
    """A straight line per feature from IFS to ERA5, from earlier days at this time of year."""
    apart = np.abs(ifs.index.day_of_year - day.day_of_year)
    near = (np.minimum(apart, 365 - apart) <= 45) & (ifs.index < day)
    lines = {}
    for name in CORRECTED:
        pair = pd.DataFrame({"ifs": ifs.loc[near, name], "era5": era5[name]}).dropna()
        if name in ON_LOG_SCALE:
            pair = np.log(pair)
        lines[name] = np.polyfit(pair["ifs"], pair["era5"], 1)
    return lines


def correct(features: pd.DataFrame, lines: dict[str, np.ndarray]) -> pd.DataFrame:
    features = features.copy()
    for name, line in lines.items():
        if name in ON_LOG_SCALE:
            features[name] = np.exp(np.polyval(line, np.log(features[name])))
        else:
            features[name] = np.polyval(line, features[name])
    return features


def both_weathers() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily weather features from IFS and from ERA5, for the same past days."""
    if not IFS_FILE.exists():
        fetch_weather(IFS_START, IFS_END).to_csv(IFS_FILE)
    ifs, era5 = (pd.read_csv(f, parse_dates=["time"], index_col="time") for f in (IFS_FILE, ERA5_FILE))
    return weather_features(ifs), weather_features(era5.loc[IFS_START:IFS_END])


def live_features(day: pd.Timestamp, pm25: pd.Series, fires: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """One row, in the same shape as the training table."""
    hourly = weather.reindex(pm25.index).join(pm25)
    # The table needs every hour of the last day, even though 6 pm is the last one used.
    row = build_features.build(hourly, fires).loc[[day]]
    return correct(row[feature_names(row)], learn_correction(day, *both_weathers()))


def forecast(features: pd.DataFrame) -> list[dict]:
    table = load()
    names, days = feature_names(table), []
    for ahead in HORIZONS:
        rows, target = usable(table, ahead), f"target_{ahead}d"
        value = linear_regression(rows[names], rows[target], features[names])
        misses = past_misses(linear_regression, rows[names], rows[target], ahead)
        low, high = value[0] * np.exp(limits(misses))
        date = features.index[0] + pd.Timedelta(days=ahead)
        usual = usual_for_the_date(rows[names], rows[target], features[names])
        days.append({"date": f"{date:%Y-%m-%d}", "forecast": round(float(value[0])), "low": round(float(low)),
                     "high": round(float(high)), "usual": round(float(usual[0])),
                     "chance_severe": round(float(chance_of_reaching(SEVERE, value, misses)[0]), 3)})
    return days


def main() -> None:
    load_dotenv(ROOT / ".env")
    now = datetime.now(INDIA)
    day = latest_forecast_day(now)
    pm25 = fetch_pm25(os.environ["OPENAQ_API_KEY"], day)
    fires = fetch_fires(os.environ["FIRMS_MAP_KEY"], day)
    weather = fetch_weather(f"{day - pd.Timedelta(days=DAYS_BACK):%Y-%m-%d}", f"{day:%Y-%m-%d}")

    features = live_features(day, pm25, fires, weather)
    can_be_missing = ["pm25_last_6h", "pm25_day_before", "pm25_last_7d"]   # the model copes without these
    if features.loc[day].drop(can_be_missing).isna().any():
        raise SystemExit(f"No forecast: too little recent data.\n{features.loc[day].to_string()}")

    by_day = pm25.resample("D")
    daily = by_day.mean().where(by_day.count() >= MIN_HOURS)
    f = features.loc[day]
    result = {
        "made_at": now.isoformat(timespec="minutes"),
        "as_of": f"{day:%Y-%m-%d}T{FORECAST_HOUR}:00",
        "days": forecast(features),
        "past": [{"date": f"{d:%Y-%m-%d}", "pm25": None if np.isnan(v) else round(v)}
                 for d, v in daily.items() if d < day][-7:],
        "last_24h": round(f["pm25_last_24h"]),
        "inputs": {"temperature": round(f["temperature_2m_24h"]), "humidity": round(f["relative_humidity_2m_24h"]),
                   "wind": round(f["wind_speed_10m_24h"]),
                   "wind_from": round(float(np.rad2deg(np.arctan2(f["wind_from_east"], f["wind_from_north"])) % 360)),
                   "fires_3d": round(f["fires_3d"])},
    }
    OUT_FILE.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
