"""Check the shopping-list rules without starting a model.

    .venv\\Scripts\\python.exe scripts\\try_shortlist.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from state import add_shortlist_items  # noqa: E402


def main() -> None:
    bolt = {"id": "P-0001", "name": "Hex Bolt M12 x 50mm", "quantity": 2}
    again = {"id": "P-0001", "name": "Hex Bolt M12 x 50mm", "quantity": 3}
    tape = {"id": "P-0041", "name": "Measuring Tape 5m", "quantity": 1}

    first = add_shortlist_items(None, [bolt])
    assert first == [bolt], first
    print("PASS  new item is appended")

    second = add_shortlist_items(first, [again])
    assert len(second) == 1, second
    assert second[0]["quantity"] == 5, second
    assert first[0]["quantity"] == 2, first
    print("PASS  same id adds quantities, old list is left alone")

    third = add_shortlist_items(second, [tape])
    assert [row["id"] for row in third] == ["P-0001", "P-0041"], third
    assert third[0]["quantity"] == 5
    print("PASS  a different id is appended at the end")

    replaced = add_shortlist_items(
        third,
        {"replace": True, "items": [{"id": "P-0002", "name": "Hex Bolt HD", "quantity": 4}]},
    )
    assert [row["id"] for row in replaced] == ["P-0002"], replaced
    assert replaced[0]["quantity"] == 4
    print("PASS  replace clears the old list")

    folded = add_shortlist_items(
        None,
        {
            "replace": True,
            "items": [
                {"id": "P-0002", "quantity": 4},
                {"id": "P-0002", "quantity": 1},
            ],
        },
    )
    assert len(folded) == 1 and folded[0]["quantity"] == 5, folded
    print("PASS  duplicates inside a replacement are summed")

    print("5 passed")


if __name__ == "__main__":
    main()
