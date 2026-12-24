# Smoke Signals

Forecasting Delhi's winter smog 1 to 3 days ahead from satellite fire detections and weather, with prediction ranges you can trust.

Work in progress. See [ROADMAP.md](ROADMAP.md) for the plan.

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

## Explore it

```
python src/explore.py   # saves the charts in figures/
```
