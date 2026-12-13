"""Try one search from the command line.

    .venv\\Scripts\\python.exe scripts\\try_search.py "hex bolt"
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.search import HybridSearch  # noqa: E402


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "1400 watt"
    result = HybridSearch().search(query)
    print("status:", result["status"])
    print(result["message"])
    for row in result["results"]:
        print(f"  {row['id']}  {row['score']}  {row['name']}  ({row['code']})")


if __name__ == "__main__":
    main()
