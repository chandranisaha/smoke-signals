"""Check that both pages get built, using a forecast from the packed data. Needs no API keys."""

import json
import tempfile
from pathlib import Path

import build_dashboard
from backtest import feature_names
from live import forecast, load_table


def build(data: dict) -> str:
    """Build the page in a temporary folder, so the real one is left alone."""
    with tempfile.TemporaryDirectory() as folder:
        build_dashboard.OUT_FILE = Path(folder) / "live.json"
        build_dashboard.PAGE = Path(folder) / "index.html"
        build_dashboard.OUT_FILE.write_text(json.dumps(data), encoding="utf-8")
        build_dashboard.main()
        return build_dashboard.PAGE.read_text(encoding="utf-8")


def main() -> None:
    table = load_table()
    row = table.loc[["2026-11-20"], feature_names(table)]
    days = forecast(row)
    assert [d["date"] for d in days] == ["2026-11-21", "2026-11-22", "2026-11-23"]
    for d in days:
        assert 0 < d["low"] < d["forecast"] < d["high"] and 0 <= d["chance_severe"] <= 1, d
        print(f"{d['date']}: {d['forecast']} ({d['low']} to {d['high']}), severe {d['chance_severe']:.0%}")

    page = build({"as_of": "2026-11-20T18:00", "days": days})
    assert build_dashboard.MARK not in page and json.dumps(days) in page
    paused = build({"paused": True, "as_of": "2027-01-31T18:00"})
    assert "Back in October" in paused and "const D" not in paused
    print("Both pages are built from the right data")


if __name__ == "__main__":
    main()
