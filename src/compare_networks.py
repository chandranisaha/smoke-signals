"""Score the neural networks against linear regression, on the practice seasons only.

The final seasons are used up: their results are known, so they can't be a
fair test for a model built afterwards.

python src/compare_networks.py                 # the chosen settings
python src/compare_networks.py LSTM 7 16       # one other setting
"""

import sys

import pandas as pd

from backtest import load, run, score
from compare_models import gap_range
from models import linear_regression, usual_for_the_date
from networks import LSTM, Transformer, network

KINDS = {"LSTM": LSTM, "Transformer": Transformer}
CHOSEN = {"LSTM": (14, 16), "Transformer": (14, 32)}   # days, size


def main() -> None:
    table = load()
    wanted = {sys.argv[1]: (int(sys.argv[2]), int(sys.argv[3]))} if len(sys.argv) > 1 else CHOSEN
    models = {"usual for the date": usual_for_the_date, "linear regression": linear_regression}
    models |= {name: network(KINDS[name], table, days, size) for name, (days, size) in wanted.items()}
    results = pd.concat([run(model, table).assign(model=name) for name, model in models.items()],
                        ignore_index=True)
    print(f"Practice seasons, October to January. Days read and size: {wanted}")
    print(score(results, by=["ahead", "model"]).to_string())
    print("\nAverage miss (MAE) by season:")
    print(score(results, by=["ahead", "season", "model"])["mae"].unstack("model").to_string())
    for name in wanted:
        print(f"\nHow much smaller the average miss is with '{name}' than with 'linear regression':")
        print(gap_range(results, name, "linear regression").to_string())


if __name__ == "__main__":
    main()
