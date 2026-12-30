"""The table of doc/scores.md has the numbers of doc/scores.json, in the same order and with the same rounding."""
import json
import re
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "doc"


def table_rows() -> list:
    """Each row of the table: the set, the level, the score, the 2 ends of the interval and the items."""
    rows = []
    for line in (DOC / "scores.md").read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[1].isdigit():
            low, high = (float(end) for end in cells[3].split(" to "))
            rows.append((cells[0], int(cells[1]), float(cells[2]), (low, high), int(cells[5])))
    return rows


def json_rows() -> list:
    """Each level of doc/scores.json, rounded as the table: one decimal for the score and the interval."""
    scores = json.loads((DOC / "scores.json").read_text(encoding="utf-8"))
    rows = []
    for panel in scores["panels"]:
        set_name = re.match(r"Set (\w+):", panel["name"]).group(1)
        for level in panel["levels"]:
            rows.append((set_name, int(level["level"].split()[0]), round(level["score"], 1),
                         tuple(round(end, 1) for end in level["interval_95"]), level["items"]))
    return rows


def test_the_table_has_the_numbers_of_the_json_file():
    assert len(table_rows()) == 8
    assert table_rows() == json_rows()
