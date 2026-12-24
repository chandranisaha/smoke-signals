# Smoke Signals: build and learn roadmap

Question: can satellite fire data and weather tell us, 1 to 3 days ahead, how bad Delhi's air will be?

Each stage builds one piece of the project and teaches one idea. We finish a stage, check it works, and only then move on.

| Stage | Build | Learn | Status |
|---|---|---|---|
| 1 | Download weather, fire and pollution data | APIs, time zones, checking raw data | done |
| 2 | Clean and merge into one hourly table | Missing values, resampling, joins | done |
| 3 | Explore: seasons, Diwali, fire season, wind | Exploratory data analysis (EDA) | done |
| 4 | Build features, including "fires upwind of Delhi" | Feature engineering | done |
| 5 | Set up honest testing | Data leakage, time-based train/test splits, backtesting | done |
| 6 | "Tomorrow = today" baseline, then linear regression | Baselines, regression, error metrics | done |
| 7 | Boosted trees and SHAP, written in numpy | Gradient-boosted trees, explaining predictions | done |
| 8 | LSTM | Neural networks for sequences | |
| 9 | Time-series Transformer | Attention, and when it is worth the cost | |
| 10 | Conformal prediction and smog alerts | Prediction ranges with a coverage guarantee | |
| 11 | "What if there were no fires?" | What-if analysis and its limits | |
| 12 | Live dashboard and write-up | Deployment, presenting results | |

## Data sources

| Data | Source | Key needed |
|---|---|---|
| Hourly weather (wind, temperature, humidity, boundary layer height) | Open-Meteo archive (ERA5) | No |
| Past weather forecasts, for honest testing (2024 on only) | Open-Meteo previous runs API | No |
| Farm fires seen from satellites | NASA FIRMS (VIIRS) | Yes, free |
| Hourly PM2.5 at the US Embassy, New Delhi | OpenAQ (AirNow feed) | Yes, free |

Why the embassy monitor and not the government (CPCB) network: OpenAQ's copy of the CPCB stations has data up to early 2018 and again from February 2025, with nothing in between, so the 2023 and 2024 smog seasons are missing. The embassy monitor has data on 330 or more days in every year since 2017.

## What the charts show (Stage 3)

- November is the worst month (median 185) and August the cleanest (26). In winter, the air is worst around 1 am and best around 4 pm.
- On the five Diwali nights with enough readings, PM2.5 averaged 210 to 457, against 126 to 267 the night before.
- From 2018-21 to 2024-26, detected fires fell by 84% between 15 October and 15 November, while average PM2.5 fell by 18%. This does not prove fires matter little: farmers may be burning when no satellite is overhead, and other sources and the weather also change.
- In 1 to 20 November, days after many fires had a median of 262 against 186 when the wind came from the north-west, but 188 against 171 for other winds. Resampling the years puts the north-west gap at 33 to 104. The gap for other winds could be zero. The groups are small (21 to 59 days), so treat this as a lead for Stage 4, not proof.

## Decisions about the features (Stage 4)

- A forecast is made at 6 pm each day for the average PM2.5 of the next 1, 2 and 3 days. Features may only use what was measured before 6 pm. `check_features.py` tests this.
- `fires_upwind_3d` counts the last 3 days of fires, weighted by how directly the last 12 hours of wind blows from them.
- Several versions were compared on 2018 to 2023 only, so that later years stay unseen for testing. The simplest good one was kept.
- In October and November, adding upwind fires to a basic model (current PM2.5 and time of year) cuts the error by 2.1% one day ahead, 1.6% two days ahead and 0.1% three days ahead. The plain fire count does not help beyond one day. The gains are small and come from about 200 days, so Stage 7 has to confirm them.
- The features use ERA5 weather, which is published about 5 days late. A live version (Stage 12) will need another source for the last few days.
- Weather forecasts for the days ahead are not in the table. Stage 5 explains why.

## How models are tested (Stage 5)

- A model trains on everything before a season, forecasts that season, then moves on a year. Seasons run from July to June so a winter is never split.
- Practice seasons: 2021-22, 2022-23 and 2023-24. All choices are made on these.
- Final test: 2024-25, 2025-26 and July to November 2026. To be looked at once, at the end.
- Scores cover October to January, when it matters. Every model is scored on the same days.
- Why not random test days: the same simple model looks 7 to 9% better when tested on random days than on whole unseen seasons (`check_backtest.py`).
- Weather forecasts for the days ahead are left out of the main models. Real archived forecasts that include wind only start in 2024. Open-Meteo's historical forecast API goes back further, but it joins the first hours of each new forecast run, so for a forecast made the evening before it would leak the future. The previous runs API has true 1 to 3 day old forecasts. Trying them is a possible extra for the 2024 to 2026 seasons.

## First model results (Stage 6)

Average miss (MAE, in µg/m³), October to January of the three practice seasons:

| Days ahead | Same as today | Usual for the date | Linear regression |
|---|---|---|---|
| 1 | 45.3 | 47.7 | 36.8 |
| 2 | 58.9 | 48.0 | 45.3 |
| 3 | 59.9 | 48.1 | 46.9 |

- There are two baselines because "same as today" gets weak after one day. "Usual for the date" is the average of past years within 10 days of the same date, and it is the one to beat at 2 and 3 days.
- One day ahead, regression cuts the miss of the better baseline by 8.5 (4.5 to 12.9 when whole weeks are redrawn). At 2 and 3 days the gain over "usual for the date" is 2.7 and 1.2, and could be zero. In 2023-24 that baseline won at both.
- The model fits the log of PM2.5, then scales the forecast up so it is not too low on average. About ten versions were tried on the practice seasons. The top few were within about 1 point of each other.
- It misses the worst days. When PM2.5 reached 250 or more, forecasts were too low by 65 on average one day ahead and about 100 at two and three days. Stage 10 has to deal with this before any alerts.
- Taking the two fire features out changes the average miss by 0.6 or less, which could be luck. So there is no proof yet that fires help this model.
- The weights can't be read as causes. Temperature gets the largest one partly because it stands in for the time of year.

## Boosted trees and SHAP (Stage 7)

- XGBoost and scikit-learn can't run on this machine: Windows blocks their compiled files. `trees.py` uses XGBoost's method for squared error, in numpy. `check_trees.py` checks the splits against a brute-force search and the SHAP values against the textbook formula. It has not been compared with XGBoost itself.
- Trees do not beat linear regression. Average miss 1, 2 and 3 days ahead: 36.7, 43.9 and 48.4, against 36.8, 45.3 and 46.9. Each gap could be luck.
- Forty-eight settings were tried on the practice seasons (tree depth, number of trees, log or plain PM2.5, trees on top of regression). The best of each kind were within about 1 point, so more tuning won't help much. The limit is more likely the inputs: only 765 to 1,250 training days, and nothing about tomorrow's weather.
- Days of 250 or more are still forecast too low, by 58, 91 and 101.
- SHAP: recent PM2.5 moves a one-day forecast the most (57% up or down), then the time of year (24%). Fires move it 4% on a typical day.
- With 2,000 or more fires in 3 days, fires push the one-day forecast up by 10% when the wind blows mostly from them (40 days) and 2% when it does not (22 days). So the model did learn the upwind idea.
- That does not make the forecasts clearly better. With the fire features, the one-day miss is 0.2 to 0.9 smaller in all six random restarts, but the range from redrawing weeks includes zero each time. At 2 and 3 days there is no steady gain. Stage 4 asked whether trees would confirm the fire features: they don't, so far.

## Known data problems

- Boundary layer height is empty from 1 January to 30 June 2024 (4,368 hours). Checked on 18 December 2026: the gap exists in Open-Meteo's ERA5, ERA5-Land, ECMWF IFS and historical forecast data, so re-downloading won't fix it. `build_hourly.py` estimates these hours from the season and the other weather, and marks them in `boundary_layer_filled`. Tested on six years with real values: correlation 0.93 to 0.95, typical miss about 150 m.
- Weather was first downloaded without naming a model, and Open-Meteo quietly mixed two: ERA5 and ECMWF IFS. Night wind fell from about 8 km/h to 5 km/h from late 2024 because the source changed, not the weather. Fixed on 24 December 2026 by asking for ERA5 only. Any archived forecasts used later need the same check for jumps.
- PM2.5, 2018 to 2024: most readings appear twice, at HH:00 and HH:30 with the same value. The HH:30 copy matches the same hour's HH:00 value 97% of the time (and the next hour's only 13%), so it belongs to hour HH. From 2025 only the HH:00 copy exists. After merging, 58,835 of 78,144 hours have a reading (75%). The 3% that differ are all in July to November 2023, and are averaged. Fixed in `clean_pm25.py`.
- Fires: S-NPP and NOAA-20 agree well (daily counts correlate at 0.91; NOAA-20 sees 3% more in total). Most zero-fire days are in July and August (monsoon), which is real. But 13 days are outages where one satellite saw nothing and the other saw 100 or more fires, including S-NPP on 3 to 5 November 2024, at the peak of burning season. Fixed in `clean_fires.py`: it averages the two satellites and drops one on days it saw under a tenth of what the other did (31 days, which also catches partial outages).
- Fires: NASA's acq_date and acq_time are in UTC. `clean_fires.py` converts them to India time (UTC+5:30). About 7% of detections, the night passes, move to the next day.
- Fires: about 1% of detections are factories and other fixed heat sources, not farm fires. NASA labels them in the archive but not in the real-time data used for October and November 2026. There, `clean_fires.py` drops detections in 1 km squares where the archive keeps finding a fixed source. Tested on October and November 2025, this caught all 473 fixed-source detections and wrongly dropped 99 of 26,769 others.
- Fires: from October 2026 only NOAA-20 is available, so an outage in that season can't be spotted by comparing satellites.
- Fires: satellites can't see through cloud. On October and November days with 90% or more midday cloud over Punjab, detections drop by about two thirds. On 14 November 2019 both satellites together saw almost nothing (5 each) under full cloud, while Delhi was at 400. This is why the fire features add up 3 days.
- Fires: detections fall from about 145,000 a year (2021) to about 59,000 (2025). Part of this may be less burning, and part may be farmers burning outside the satellites' overpass times. Keep this in mind before claiming fires "matter less" in later years.
- PM2.5: 6,805 empty values, 124 small negative values (down to -15) and 248 values of 1000 or more (mostly exactly 1990, an error code). `clean_pm25.py` removes 434 bad hours: 243 error codes, 2 readings that are part error, 124 negatives and one sensor stuck at 59 for 65 hours. It keeps one 1990, on the morning after Diwali 2018, because the hours on each side read 1680 and 1020.
- PM2.5, October 2019 to September 2021: about 26% of readings repeat the previous hour exactly, against 5% in other years. The feed seems to be reusing old values. We can't recover the real ones, so hour-to-hour changes in this period are less reliable. Daily averages should suffer much less.
- PM2.5 coverage is uneven within days. In 2023 only 199 days have 18 or more hours of good readings, even though most days have some. Any daily average needs a minimum number of hours.
- PM2.5 on Diwali night: there are no readings between midnight and 2 am in any year from 2021 to 2026. In 2021, 2023, 2025 and 2026 the monitor stopped late that evening. We don't know why. The true peaks are probably higher than our data shows, and the models can't learn from them.
