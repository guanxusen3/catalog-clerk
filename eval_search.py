"""Score search_products against eval/queries.json.

Runs the starting weights, then one change (semantic 0.45 -> 0.65),
and writes both result files. Does not modify eval/queries.json.

    .venv\\Scripts\\python.exe eval_search.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.search import AFTER, BEFORE, HybridSearch  # noqa: E402

QUERIES_PATH = ROOT / "eval" / "queries.json"
OUT_DIR = ROOT / "eval_results"


def run_once(weights, cases: list[dict], label: str) -> dict:
    engine = HybridSearch(weights=weights)
    hits = 0
    rows = []
    failures = []
    for case in cases:
        payload = engine.search(case["query"])
        top = payload["results"][0] if payload["results"] else None
        top_id = top["id"] if top else None
        matched = top_id == case["expected_id"]
        if matched:
            hits += 1
        record = {
            "query": case["query"],
            "expected_id": case["expected_id"],
            "top_id": top_id,
            "top_name": top["name"] if top else None,
            "top_score": top["score"] if top else None,
            "status": payload["status"],
            "hit": matched,
        }
        rows.append(record)
        if not matched:
            failures.append(record)
    return {
        "label": label,
        "change": (
            None
            if label == "before"
            else "semantic weight 0.45 -> 0.65; keyword weight 0.55 -> 0.35"
        ),
        "weights": {
            "semantic": weights.semantic,
            "keyword": weights.keyword,
            "exact_bonus": weights.exact_bonus,
            "both_bonus": weights.both_bonus,
            "auto_threshold": weights.auto_threshold,
            "auto_margin": weights.auto_margin,
            "min_score": weights.min_score,
        },
        "hits": hits,
        "total": len(cases),
        "failing_queries": [row["query"] for row in failures],
        "failures": failures,
        "rows": rows,
    }


def main() -> None:
    cases = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    before = run_once(BEFORE, cases, "before")
    after = run_once(AFTER, cases, "after")
    after["top1_same_as_before"] = [row["top_id"] for row in before["rows"]] == [
        row["top_id"] for row in after["rows"]
    ]
    after["top1_changes"] = [
        {
            "query": before_row["query"],
            "before_top_id": before_row["top_id"],
            "after_top_id": after_row["top_id"],
        }
        for before_row, after_row in zip(before["rows"], after["rows"])
        if before_row["top_id"] != after_row["top_id"]
    ]
    after["note"] = (
        "min_score is 0.35 on both runs. The weight change does not reorder "
        "the other queries. wd40 scores about 0.47 on the first formula and "
        "about 0.30 on the second, so only the second run drops that correct "
        "hit. disposable hand protection scores about 0.27 and 0.24, both "
        "under 0.35, so neither run asks about the surge protector."
    )
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "before.json").write_text(
        json.dumps(before, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "after.json").write_text(
        json.dumps(after, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"before {before['hits']}/{before['total']}")
    print("  misses:", "; ".join(before["failing_queries"]) or "none")
    print(f"after  {after['hits']}/{after['total']}")
    print("  misses:", "; ".join(after["failing_queries"]) or "none")
    gained = set(before["failing_queries"]) - set(after["failing_queries"])
    lost = set(after["failing_queries"]) - set(before["failing_queries"])
    if gained:
        print("  newly correct:", "; ".join(sorted(gained)))
    if lost:
        print("  newly wrong:", "; ".join(sorted(lost)))


if __name__ == "__main__":
    main()
