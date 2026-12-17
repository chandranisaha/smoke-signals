# Smoke Signals: build and learn roadmap

Question: can satellite fire data and weather tell us, 1 to 3 days ahead, how bad Delhi's air will be?

Each stage builds one piece of the project and teaches one idea. We finish a stage, check it works, and only then move on.

| Stage | Build | Learn | Status |
|---|---|---|---|
| 1 | Download weather, fire and pollution data | APIs, time zones, checking raw data | in progress |
| 2 | Clean and merge into one hourly table | Missing values, resampling, joins | |
| 3 | Explore: seasons, Diwali, fire season, wind | Exploratory data analysis (EDA) | |
| 4 | Build features, including "fires upwind of Delhi" | Feature engineering | |
| 5 | Set up honest testing | Data leakage, time-based train/test splits, backtesting | |
| 6 | "Tomorrow = today" baseline, then linear regression | Baselines, regression, error metrics | |
| 7 | XGBoost and SHAP | Gradient-boosted trees, explaining predictions | |
| 8 | LSTM | Neural networks for sequences | |
| 9 | Time-series Transformer | Attention, and when it is worth the cost | |
| 10 | Conformal prediction and smog alerts | Prediction ranges with a coverage guarantee | |
| 11 | "What if there were no fires?" | What-if analysis and its limits | |
| 12 | Live dashboard and write-up | Deployment, presenting results | |

## Data sources

| Data | Source | Key needed |
|---|---|---|
| Hourly weather (wind, temperature, humidity, boundary layer height) | Open-Meteo archive (ERA5) | No |
| Past weather forecasts, for honest testing | Open-Meteo historical forecast API | No |
| Farm fires seen from satellites | NASA FIRMS (VIIRS) | Yes, free |
| PM2.5 from Delhi monitoring stations | OpenAQ (CPCB stations) | Yes, free |

## Known data problems

- Boundary layer height is empty from 1 January to 30 June 2024 (4,368 hours). Checked on 18 December 2026: the gap exists in Open-Meteo's ERA5, ERA5-Land, ECMWF IFS and historical forecast data, so re-downloading won't fix it. To handle in Stage 2.
