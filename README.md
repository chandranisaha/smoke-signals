# Smoke Signals

Forecasting Delhi's winter smog 1 to 3 days ahead from air readings, weather and satellite fire detections, with ranges that say how sure each forecast is.

![The dashboard on 25 December 2026](figures/dashboard.png)

## What I found

I kept three smog seasons aside (October 2024 to November 2026), wrote down what I would test, and scored them once.

- **Tomorrow can be forecast, modestly.** Linear regression misses the daily average by 36 µg/m³. Assuming tomorrow will be like today misses by 42, so that is 14% better.
- **Three days ahead can't, at least not this way.** The average for that date in past years does just as well.
- **The ranges are honest.** The 90% ranges held the real value 91 to 92% of the time.
- **It is not a smog alarm.** On the days that reached 250 or more, the forecasts were usually too low. My alert rule caught 20 of 45 of them, fewer than simply assuming a severe day follows a severe day (25).
- **More complex models did not help.** Boosted trees, which I wrote in numpy, tied with linear regression. So did an LSTM and a small Transformer on the practice seasons. I built those two after the final test, so they have no final score.

![90% ranges on the three final seasons](figures/8_final_test.png)

## Do farm fires cause the smog?

I can't say how much, and working out why was the most useful part of the project.

Set the fires to zero and linear regression lowers its forecast by 26%, which sounds like an answer. But when I gave each autumn the fires of a different year, which can't have caused its smog, the model still blamed them for 18%. Fires and smog arrive in the same weeks every year, and the model mixes them up.

![Real fires against another year's fires](figures/7_no_fires.png)

## Two mistakes worth knowing about

- The weather service quietly switched models in late 2024, and night wind seemed to drop by a third. I now ask for one model by name.
- My PM2.5 download stopped at 1,000 rows a month while many months had more, so the last days of 57 months were missing. I only noticed when the range chart had gaps on the same dates every month. Everything was run again after the fix.

[ROADMAP.md](ROADMAP.md) has the full story: every decision, test and known data problem.

## Setup

```
uv venv --python 3.12
.venv\Scripts\activate
uv pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your free NASA FIRMS and OpenAQ keys.

## Get the data

```
python src/download_weather.py
python src/download_fires.py   # about 30 min, paced to stay under NASA's rate limit
python src/check_fires.py
```

## Clean and merge it

```
python src/clean_pm25.py
python src/clean_fires.py
python src/build_hourly.py
```

## Build the features

```
python src/build_features.py
python src/check_features.py   # proves no feature uses the future
```

## Check the testing setup

```
python src/backtest.py         # lists the time-based splits
python src/check_backtest.py   # checks them, and shows why random splits mislead
```

## Compare the models

```
python src/compare_models.py   # scores on the practice seasons
python src/check_models.py     # checks the maths and prints the regression weights
python src/check_trees.py      # checks the boosted trees and SHAP values
python src/explain.py          # shows what drives the forecasts, saves a chart
```

## Neural networks

```
pip install -r requirements.txt -r requirements-networks.txt
python src/check_networks.py     # no peeking at the future, and they do use the order of days
python src/compare_networks.py   # scores them, about 4 minutes
```

## Ranges and smog alerts

```
python src/ranges.py         # 90% ranges, and how often they held
python src/check_ranges.py
python src/alerts.py         # scores the alerts, saves a chart
```

## What if there were no fires?

```
python src/what_if.py         # asks the models, then tests the answer with fake fires
python src/check_what_if.py   # tests the method on made-up smog
```

## Final test

```
python src/final_test.py --rehearse   # the report on the practice seasons
python src/final_test.py              # the seasons kept aside until the end
```

## Today's forecast

```
python src/live.py              # fetches the last few days and makes the forecast
python src/build_dashboard.py   # writes site/index.html, open it in a browser
python src/check_live.py        # replays past days to check the live inputs
python src/check_dashboard.py   # builds both versions of the page
```

A new forecast starts at 6 pm in India. Forecasts run from October to January, the months the ranges were tested on. The training data ends on 30 November 2026.

The past data it needs is in `data/live/`, so these commands work without the big downloads. `python src/pack_live_data.py` rebuilds that folder after new training data.

## Data credits

- PM2.5: US Embassy monitor in New Delhi, through EPA AirNow and OpenAQ. The readings are preliminary and not fully verified. `data/live/` holds averages worked out from them.
- Fires: NASA FIRMS, part of NASA LANCE and ESDIS.
- Weather: [Weather data by Open-Meteo.com](https://open-meteo.com/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adjusted as ROADMAP.md explains.

## Explore it

```
python src/explore.py   # saves the charts in figures/
```
