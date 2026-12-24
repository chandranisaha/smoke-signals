"""Score every model on the practice seasons, on exactly the same days."""

import pandas as pd

from backtest import load, run, score
from models import same_as_today, usual_for_the_date

MODELS = {
    "same as today": same_as_today,
    "usual for the date": usual_for_the_date,
}


def main() -> None:
    table = load()
    results = pd.concat([run(model, table).assign(model=name) for name, model in MODELS.items()])
    print("Practice seasons, October to January:")
    print(score(results, by=["ahead", "model"]).to_string())
    print("\nAverage miss (MAE) by season:")
    print(score(results, by=["ahead", "season", "model"])["mae"].unstack("model").to_string())


if __name__ == "__main__":
    main()
