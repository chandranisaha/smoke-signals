"""The final test: score everything on seasons that no choice was based on.

The questions were written down in ROADMAP.md before this was run. Looking at
the answers and then changing the models would make the test worthless.

    python src/final_test.py              # the final seasons
    python src/final_test.py --rehearse   # the same report on practice seasons

Output: figures/8_final_test.png
"""

import sys

import numpy as np
import pandas as pd

from alerts import SEVERE, chart, check_chances, score_alerts
from backtest import load, run, score
from compare_models import MODELS, gap_range
from models import linear_regression
from ranges import run_ranges, score_ranges

FIRES = ["fires_3d", "fires_upwind_3d"]


def without_fires(train_x: pd.DataFrame, train_y: pd.Series, test_x: pd.DataFrame) -> np.ndarray:
    # A column that never changes gets no weight, so this removes the fires.
    blank = dict.fromkeys(FIRES, 0.0)
    return linear_regression(train_x.assign(**blank), train_y, test_x.assign(**blank))


def main() -> None:
    final = "--rehearse" not in sys.argv
    print("FINAL TEST\n" if final else "REHEARSAL on practice seasons\n")
    table = load()
    models = MODELS | {"regression, no fires": without_fires}
    results = pd.concat([run(model, table, final).assign(model=name) for name, model in models.items()],
                        ignore_index=True)

    print("Average miss, October to January:")
    print(score(results, by=["ahead", "model"]).to_string())
    print("\nBy season (MAE):")
    print(score(results, by=["ahead", "season", "model"])["mae"].unstack("model").to_string())

    questions = [
        ("1. regression against 'same as today'", "linear regression", "same as today"),
        ("1. regression against 'usual for the date'", "linear regression", "usual for the date"),
        ("2. trees against regression", "boosted trees", "linear regression"),
        ("3. regression with fires against without", "linear regression", "regression, no fires"),
    ]
    for title, model, other in questions:
        print(f"\n{title}, how much smaller the miss is:")
        print(gap_range(results, model, other).to_string())

    ranges = run_ranges(table, final=final, alert_limit=SEVERE)
    print("\n4. How often the 90% ranges held, in %:")
    print(score_ranges(ranges).to_string())
    print(score_ranges(ranges, ["ahead", "season"]).to_string())

    print("\n5. Alerts for severe days:")
    print(score_alerts(ranges).to_string())
    print(check_chances(ranges).to_string())
    if final:
        chart(ranges, "8_final_test.png")


if __name__ == "__main__":
    main()
