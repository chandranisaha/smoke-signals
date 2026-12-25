"""Put the latest forecast into the dashboard page.

Run live.py first. The page is one file with nothing to install or load, so it
opens from disk and could be put on any web host.

Output: site/index.html
"""

import json

from live import OUT_FILE, ROOT

TEMPLATE = ROOT / "site" / "template.html"
PAUSED = ROOT / "site" / "paused.html"
PAGE = ROOT / "site" / "index.html"
MARK = "/*DATA*/null"


def main() -> None:
    data = json.loads(OUT_FILE.read_text(encoding="utf-8"))
    if data.get("paused"):
        PAGE.write_bytes(PAUSED.read_bytes())
        print(f"Saved {PAGE}, paused until October")
        return
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count(MARK) == 1
    PAGE.write_text(template.replace(MARK, json.dumps(data)), encoding="utf-8")
    print(f"Saved {PAGE}, forecast as of {data['as_of']}")


if __name__ == "__main__":
    main()
