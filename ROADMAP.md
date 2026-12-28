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
| 8 | LSTM | Neural networks for sequences | done |
| 9 | Time-series Transformer | Attention, and when it is worth the cost | done |
| 10 | Conformal prediction and smog alerts | Prediction ranges with a coverage guarantee | done |
| 11 | "What if there were no fires?" | What-if analysis and its limits | done |
| 12 | Live dashboard and write-up | Deployment, presenting results | daily job ready, not online yet |

## Data sources

| Data | Source | Key needed |
|---|---|---|
| Hourly weather (wind, temperature, humidity, boundary layer height) | Open-Meteo archive (ERA5) | No |
| Past weather forecasts, for honest testing (2024 on only) | Open-Meteo previous runs API | No |
| Farm fires seen from satellites | NASA FIRMS (VIIRS) | Yes, free |
| Hourly PM2.5 at the US Embassy, New Delhi | OpenAQ (AirNow feed) | Yes, free |

Why the embassy monitor and not the government (CPCB) network: OpenAQ's copy of the CPCB stations has data up to early 2018 and again from February 2025, with nothing in between, so the 2023 and 2024 smog seasons are missing. The embassy monitor has data on 330 or more days in every year since 2017.

## What the charts show (Stage 3)

- December is the worst month (median 191), just ahead of November (183), and August is the cleanest (27). In winter, the air is worst around midnight and best around 4 pm.
- On the seven Diwali nights with enough readings, PM2.5 averaged 210 to 457, against 126 to 267 the night before.
- From 2018-21 to 2024-26, detected fires fell by 84% between 15 October and 15 November, while average PM2.5 fell by 17%. This does not prove fires matter little: farmers may be burning when no satellite is overhead, and other sources and the weather also change.
- In 1 to 20 November, days after many fires had a median of 262 against 186 when the wind came from the north-west, but 188 against 171 for other winds. Resampling the years puts the north-west gap at 33 to 104. The gap for other winds could be zero. The groups are small (21 to 59 days), so treat this as a lead for Stage 4, not proof.

## Decisions about the features (Stage 4)

- A forecast is made at 6 pm each day for the average PM2.5 of the next 1, 2 and 3 days. Features may only use what was measured before 6 pm. `check_features.py` tests this.
- `fires_upwind_3d` counts the last 3 days of fires, weighted by how directly the last 12 hours of wind blows from them.
- Several versions were compared on 2018 to 2023 only, so that later years stay unseen for testing. The simplest good one was kept.
- In October and November, adding upwind fires to a basic model (current PM2.5 and time of year) cuts the error by 1.4% one day ahead, changes nothing two days ahead and adds 1% three days ahead. The plain fire count is worse at all three. The one-day gain is small, so Stage 7 has to confirm it.
- The features use ERA5 weather, which is published about 5 days late. A live version (Stage 12) will need another source for the last few days.
- Weather forecasts for the days ahead are not in the table. Stage 5 explains why.

## How models are tested (Stage 5)

- A model trains on everything before a season, forecasts that season, then moves on a year. Seasons run from July to June so a winter is never split.
- Practice seasons: 2021-22, 2022-23 and 2023-24. All choices are made on these.
- Final test: 2024-25, 2025-26 and July to November 2026. To be looked at once, at the end.
- Scores cover October to January, when it matters. Every model is scored on the same days.
- Why not random test days: the same simple model looks 6 to 10% better when tested on random days than on whole unseen seasons (`check_backtest.py`).
- Weather forecasts for the days ahead are left out of the main models. Real archived forecasts that include wind only start in 2024. Open-Meteo's historical forecast API goes back further, but it joins the first hours of each new forecast run, so for a forecast made the evening before it would leak the future. The previous runs API has true 1 to 3 day old forecasts. Trying them is a possible extra for the 2024 to 2026 seasons.

## First model results (Stage 6)

Average miss (MAE, in µg/m³), October to January of the three practice seasons:

| Days ahead | Same as today | Usual for the date | Linear regression |
|---|---|---|---|
| 1 | 44.3 | 49.8 | 36.4 |
| 2 | 54.0 | 49.9 | 43.1 |
| 3 | 57.0 | 50.1 | 45.5 |

- There are two baselines because "same as today" gets weak after one day. "Usual for the date" is the average of past years within 10 days of the same date, and it is the one to beat at 2 and 3 days.
- One day ahead, regression cuts the miss of the better baseline by 7.9 (4.0 to 11.7 when whole weeks are redrawn). At 2 days it beats "usual for the date" by 6.7 (1.0 to 12.3). At 3 days the gain is 4.6, but it could be zero. In 2023-24 that baseline won at 3 days.
- The model fits the log of PM2.5, then scales the forecast up so it is not too low on average. About ten versions were tried on the practice seasons. The top few were within about 2 points of each other.
- It misses the worst days. When PM2.5 reached 250 or more, forecasts were too low by 60 on average one day ahead, 83 at two days and 90 at three. Stage 10 has to deal with this before any alerts.
- Taking the two fire features out changes the average miss by less than 1, which could be luck. So there is no proof yet that fires help this model.
- The weights can't be read as causes. Temperature gets the largest one partly because it stands in for the time of year.

## Boosted trees and SHAP (Stage 7)

- XGBoost and scikit-learn can't run on this machine: Windows blocks their compiled files. `trees.py` uses XGBoost's method for squared error, in numpy. `check_trees.py` checks the splits against a brute-force search and the SHAP values against the textbook formula. It has not been compared with XGBoost itself.
- Trees do not beat linear regression. Average miss 1, 2 and 3 days ahead: 36.0, 42.7 and 47.0, against 36.4, 43.1 and 45.5. Each gap could be luck.
- Forty-eight settings were tried on the practice seasons (tree depth, number of trees, log or plain PM2.5, trees on top of regression). The best of each kind were within about 1 point, so more tuning won't help much. The limit is more likely the inputs: only 923 to 1,505 training days, and nothing about tomorrow's weather.
- Days of 250 or more are still forecast too low, by 59, 81 and 93.
- SHAP: recent PM2.5 moves a one-day forecast the most (71% up or down), then the time of year (18%). Fires move it 4% on a typical day.
- With 2,000 or more fires in 3 days, fires push the one-day forecast up by 11% when the wind blows mostly from them (53 days) and 2% when it does not (29 days). So the model did learn the upwind idea.
- That does not make the forecasts clearly better. Over six random restarts, adding the fire features changes the one-day miss by anything from 0.3 worse to 1.1 better. There is no steady gain at 2 or 3 days either. Stage 4 asked whether trees would confirm the fire features: they don't, so far.

## Neural networks (Stages 8 and 9)

- `networks.py` has a small LSTM and a small Transformer. Both read the last 7 or 14 days of the feature table in order, where the other models see one row. They run on GitHub (`networks.yml`), because Windows has started blocking Python on this machine.
- `check_networks.py` proves three things: a forecast does not change when later days are scrambled, two runs give the same answer, and the networks do use the order of days. On made-up smog that depends only on the temperature three days ago, they miss by 2 to 3 where regression on one row misses by 25.
- Four settings of each were tried on the practice seasons (7 or 14 days, size 16 or 32). Average miss of the best one:

| Days ahead | Linear regression | LSTM (14 days, size 16) | Transformer (14 days, size 32) |
|---|---|---|---|
| 1 | 36.4 | 36.7 | 36.1 |
| 2 | 43.1 | 44.3 | 42.5 |
| 3 | 45.5 | 46.1 | 45.5 |

- Neither can be told apart from linear regression: every gap could be luck. All eight settings were between 0.7 better and 3.3 worse. Picking the best of four also flatters these numbers a little.
- So the forecast stays on linear regression. With only 923 to 1,505 training days, the data gives a network little to learn that a straight line misses, and boosted trees said the same in Stage 7.
- These networks read daily values. Hourly ones were not tried.
- They were built after the final test, so they were not scored on those seasons.

## Ranges and smog alerts (Stage 10)

- Each forecast gets a range meant to hold the real value 90% of the time (`ranges.py`). The method is conformal prediction: forecast each past season without having trained on it, record the misses, and use those as the range. It is built on linear regression, which does as well as the trees and is simpler.
- On the practice seasons the ranges held 87%, 91% and 91% of the time, 1, 2 and 3 days ahead. By season it runs from 83% to 95%. The method promises 90% only if new seasons behave like old ones, and they don't exactly.
- The ranges are wide: 164, 201 and 211 µg/m³ on average. That is how uncertain these forecasts are. For forecasts under 150 they held 84% of the time.
- A version that widens or narrows itself after each miss was also tried. It gave wider ranges for little or no gain, so the simple one was kept.
- Alerts (`alerts.py`) warn when the chance of a severe day (250 or more) is at least 30%. That suits someone who thinks a missed severe day is a bit over twice as bad as a false alarm.
- Out of 61 severe days, the alerts caught 37, 33 and 33, with 45, 50 and 50 false alarms. Waiting for the forecast itself to reach 250 catches 26, 10 and 10. So more severe days are caught, but over half the alerts are false.
- Chances up to 50% are about right. Above that they are too confident: we said 61% on average and it happened 42% of the time.

## What if there were no fires? (Stage 11)

- Setting the fire features to zero lowers the next day's forecast for 15 October to 30 November by 26% with linear regression and 11% with boosted trees. If the models can't see recent PM2.5, it is 62% and 29%. Four reasonable setups, four very different answers (`what_if.py`).
- Fake fires: give each autumn another year's fires, which can't have caused its smog. The models still blame them for 18%, 6%, 44% and 14%. Fires and smog arrive in the same weeks every year, so a model mixes up fires with the time of year.
- The real fires score above 95% of the fake ones in all four setups. So the timing of the real fires does carry some information, but the size of the effect can't be read off. Taking the fake number away from the real one doesn't give the answer either.
- `check_what_if.py` shows why, using made-up smog. When fires truly do nothing, linear regression still blames them for 32%, and the fake-fire test catches it. When the true effect is 41%, it says 60%.
- Two more limits. From 25 October to 15 November there was never a 3-day stretch with fewer than 266 fires, so "no fires" is a situation the models have never seen. And recent PM2.5 already contains smoke from earlier fires, so models that know it understate the total.
- Better evidence comes from models that track smoke through the air. For October and November 2021, [one such study](https://doi.org/10.1016/j.heliyon.2023.e16939) puts the highest daily share of fires in Delhi's pollution at about 30 to 35%. For the same months of 2025, [CSE](https://www.cseindia.org/Year-end-Post-stubble-pollution-Dec2025.pdf), using SAFAR's estimates, gives 4.2% on average and just over 22% on the worst day.
- What this project can say: it forecasts smog, but it can't say how much of the smog comes from fires.

## Final test: the plan

Written and committed before any final season was scored. `final_test.py` runs it.

- Seasons: 2024-25, 2025-26 and October to November 2026. Scores cover October to January.
- Nothing is changed after seeing the results. If they are bad, they are reported as bad.
- The neural networks (Stages 8 and 9) are not part of it. If they are built later, these seasons will no longer be a fair test for them.

Questions, all judged by average miss (MAE) with the range from redrawing weeks:

1. Does linear regression beat the better baseline? That is "same as today" at 1 day and "usual for the date" at 2 and 3 days. On the practice seasons it was better by 7.9, 6.7 and 4.6.
2. Do boosted trees beat linear regression? Expected: no clear difference.
3. Does linear regression do better with the fire features than without them? Expected: no clear difference.
4. Do the 90% ranges hold about 90% of the time?
5. How many severe days do the 30% alerts catch, and with how many false alarms?

## Final test: the results

Run once on 25 December 2026, straight after the plan was committed. Nothing was changed afterwards. Average miss (MAE, in µg/m³):

| Days ahead | Same as today | Usual for the date | Linear regression | Boosted trees |
|---|---|---|---|---|
| 1 | 41.5 | 47.4 | 35.8 | 35.1 |
| 2 | 52.5 | 47.8 | 45.5 | 44.7 |
| 3 | 58.7 | 47.1 | 47.9 | 47.6 |

1. One day ahead, regression beats the better baseline by 5.7 (1.8 to 10.2), or 14%. At 2 days the gain is 2.3 and could be zero. At 3 days it is no better than the average for the date. The practice seasons were kinder: 7.9, 6.7 and 4.6.
2. Trees and regression can't be told apart, as expected.
3. With the fire features the miss is 0.5, 0.4 and 0.8 smaller. All three could be zero, as expected.
4. The 90% ranges held 91%, 92% and 91% of the time. This is the strongest result. When they failed, it was mostly because the air was worse than the top of the range.
5. The alerts did worse than on the practice seasons. One day ahead they caught 20 of 45 severe days with 14 false alarms. Simply saying "today was severe, so tomorrow will be" caught 25 with 16. At 2 days the alerts caught 19 of 44, and at 3 days 12 of 43, about the same as that simple rule but with 4 to 5 fewer false alarms.

What went wrong with the worst days: regression forecasts were 11 to 16 too low on average, and mid-November 2024 went far beyond the range (one day averaged over 600). The alerts are not good enough to rely on.

## Live forecast and dashboard (Stage 12)

- `live.py` makes the forecast from what was known at the latest 6 pm. PM2.5 and fires come from the same feeds as the training data. `check_live.py` replays three past days and gets exactly the training table's values.
- ERA5 weather is about 5 days late, so the last days come from ECMWF IFS, which reads drier and calmer over Delhi. Used as it is, it pushes forecasts up by 8 to 10% in winter. A straight line per feature, learned from days at the same time of year when both exist, brings that down to about 1%. Single forecasts still move by about 4%.
- The correction was learned on the winter of 2024-25 and checked on 2025-26.
- If the monitor or a satellite feed is silent, no forecast is made. The page says so when its forecast is out of date.
- The ranges are built from October to January misses, so don't rely on them in other months.
- Models are not retrained automatically. The training data ends on 30 November 2026.
- `data/live/` holds the few files the live forecast needs (2.6 MB instead of 137 MB of fire data): the training table, two years of both weathers, and the 1 km squares with factories.
- GitHub jobs: `check.yml` runs the checks on every push. `publish.yml` makes the forecast after 6 pm India time and publishes the page. GitHub started it 4 to 5.5 hours late on its first three evenings, so it is scheduled early, three times. The page may appear around midnight. It is switched off until the repository variable PUBLISH is set to yes.
- After 31 January the page says it is paused until October.

## Known data problems

- PM2.5, found in Stage 10 and fixed on 24 December 2026: the download asked OpenAQ for 1,000 rows a month. Until 2024 most hours are listed twice, so a month can have 1,488 rows, and 57 of 108 months lost their last days (often everything after the 21st). It showed up as a gap at the same dates each month in the range chart. The fix added 8,166 good hours and changed no earlier reading. Everything from Stage 2 on was run again and the numbers in this file are the new ones. The main choices all held.
- Boundary layer height is empty from 1 January to 30 June 2024 (4,368 hours). Checked on 18 December 2026: the gap exists in Open-Meteo's ERA5, ERA5-Land, ECMWF IFS and historical forecast data, so re-downloading won't fix it. `build_hourly.py` estimates these hours from the season and the other weather, and marks them in `boundary_layer_filled`. Tested on six years with real values: correlation 0.93 to 0.95, typical miss about 150 m.
- Weather was first downloaded without naming a model, and Open-Meteo quietly mixed two: ERA5 and ECMWF IFS. Night wind fell from about 8 km/h to 5 km/h from late 2024 because the source changed, not the weather. Fixed on 24 December 2026 by asking for ERA5 only. Any archived forecasts used later need the same check for jumps.
- PM2.5, 2018 to 2024: most readings appear twice, at HH:00 and HH:30 with the same value. The HH:30 copy matches the same hour's HH:00 value 96% of the time (and the next hour's only 12%), so it belongs to hour HH. From 2025 only the HH:00 copy exists. After merging, 67,004 of 78,144 hours have a reading (86%). The 4% that differ are all in July to November 2023, and are averaged. Fixed in `clean_pm25.py`.
- Fires: S-NPP and NOAA-20 agree well (daily counts correlate at 0.91; NOAA-20 sees 3% more in total). Most zero-fire days are in July and August (monsoon), which is real. But 13 days are outages where one satellite saw nothing and the other saw 100 or more fires, including S-NPP on 3 to 5 November 2024, at the peak of burning season. Fixed in `clean_fires.py`: it averages the two satellites and drops one on days it saw under a tenth of what the other did (31 days, which also catches partial outages).
- Fires: NASA's acq_date and acq_time are in UTC. `clean_fires.py` converts them to India time (UTC+5:30). About 7% of detections, the night passes, move to the next day.
- Fires: about 1% of detections are factories and other fixed heat sources, not farm fires. NASA labels them in the archive but not in the real-time data used for October and November 2026. There, `clean_fires.py` drops detections in 1 km squares where the archive keeps finding a fixed source. Tested on October and November 2025, this caught all 473 fixed-source detections and wrongly dropped 99 of 26,769 others.
- Fires: from October 2026 only NOAA-20 is available, so an outage in that season can't be spotted by comparing satellites.
- Fires: satellites can't see through cloud. On October and November days with 90% or more midday cloud over Punjab, detections drop by about two thirds. On 14 November 2019 both satellites together saw almost nothing (5 each) under full cloud, while Delhi was at 400. This is why the fire features add up 3 days.
- Fires: detections fall from about 145,000 a year (2021) to about 59,000 (2025). Part of this may be less burning, and part may be farmers burning outside the satellites' overpass times. Keep this in mind before claiming fires "matter less" in later years.
- PM2.5: 8,735 empty values, 126 small negative values (down to -15) and 249 values of 1000 or more (mostly exactly 1990, an error code). `clean_pm25.py` removes 437 bad hours: 244 error codes, 2 readings that are part error, 126 negatives and one sensor stuck at 59 for 65 hours. It keeps one 1990, on the morning after Diwali 2018, because the hours on each side read 1680 and 1020.
- PM2.5, October 2019 to September 2021: about 26% of readings repeat the previous hour exactly, against 5% in other years. The feed seems to be reusing old values. We can't recover the real ones, so hour-to-hour changes in this period are less reliable. Daily averages should suffer much less.
- PM2.5 coverage is uneven within days. The number of days with 18 or more hours of good readings runs from 264 (2018) to 348 (2025). Any daily average needs a minimum number of hours.
- PM2.5 on Diwali night: there are no readings between midnight and 2 am in any year from 2021 to 2026. In 2021 and from 2023 to 2026 the monitor stopped late that evening. We don't know why. The true peaks are probably higher than our data shows, and the models can't learn from them.
