"""Compare weights and thresholds on the 20 eval queries.

The required single before/after run stays in eval_search.py.
This script only records the extra comparisons cited in the write-up.
It does not change the weights the agent uses.

    .venv\\Scripts\\python.exe scripts\\compare_scoring.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.search import BEFORE, AFTER, HybridSearch  # noqa: E402

QUERIES_PATH = ROOT / "eval" / "queries.json"
OUT_PATH = ROOT / "eval_results" / "scoring_comparison.json"

WEIGHT_PAIRS = (
    (0.35, 0.65),
    (0.45, 0.55),
    (0.55, 0.45),
    (0.65, 0.35),
)
MIN_SCORES = (0.0, 0.15, 0.25, 0.35, 0.45, 0.50)
AUTO_THRESHOLDS = (0.50, 0.60, 0.72, 0.80, 0.90)
AUTO_MARGINS = (0.0, 0.05, 0.12, 0.20)
EXAMPLE_QUERIES = (
    "hex bolt",
    "hex bolt m12 50",
    "wd40",
    "disposable hand protection",
)


def summarize(weights, cases: list[dict]) -> dict:
    engine = HybridSearch(weights=weights)
    auto_right: list[str] = []
    auto_wrong: list[dict] = []
    ask_right: list[str] = []
    ask_wrong: list[dict] = []
    missing: list[str] = []
    hits = 0
    failing: list[str] = []
    for case in cases:
        payload = engine.search(case["query"])
        top = payload["results"][0] if payload["results"] else None
        top_id = top["id"] if top else None
        hit = top_id == case["expected_id"]
        if hit:
            hits += 1
        else:
            failing.append(case["query"])
        if payload["status"] == "no_results":
            missing.append(case["query"])
        elif payload["status"] == "selected" and hit:
            auto_right.append(case["query"])
        elif payload["status"] == "selected":
            auto_wrong.append(_top_detail(case, top))
        elif hit:
            ask_right.append(case["query"])
        else:
            ask_wrong.append(_top_detail(case, top))
    return {
        "weights": asdict(weights),
        "top1_hits": hits,
        "total": len(cases),
        "failing_queries": failing,
        "auto_right": len(auto_right),
        "auto_right_queries": auto_right,
        "auto_wrong": len(auto_wrong),
        "auto_wrong_details": auto_wrong,
        "ask_right": len(ask_right),
        "ask_right_queries": ask_right,
        "ask_wrong": len(ask_wrong),
        "ask_wrong_details": ask_wrong,
        "no_results": len(missing),
        "no_results_queries": missing,
    }


def _top_detail(case: dict, top: dict | None) -> dict:
    return {
        "query": case["query"],
        "expected_id": case["expected_id"],
        "top_id": top["id"] if top else None,
        "top_name": top["name"] if top else None,
        "top_score": top["score"] if top else None,
    }


def examples(weights) -> list[dict]:
    engine = HybridSearch(weights=weights)
    rows = []
    for query in EXAMPLE_QUERIES:
        ranked = engine._rank(query, None)[:3]
        payload = engine.search(query)
        rows.append(
            {
                "query": query,
                "status": payload["status"],
                "message": payload["message"],
                "top3_before_min_score": [
                    {"id": row["id"], "name": row["name"], "score": row["score"]}
                    for row in ranked
                ],
            }
        )
    return rows


def main() -> None:
    cases = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    report = {
        "purpose": (
            "Extra comparisons for the write-up. The agent still uses the "
            "live weights in services/search.py. The required one-change "
            "eval is eval_results/before.json and after.json."
        ),
        "live_formula": "semantic 0.45, keyword 0.55, min_score 0.35, "
        "auto_threshold 0.72, auto_margin 0.12",
        "weight_pairs": [
            summarize(replace(BEFORE, semantic=sem, keyword=kw), cases)
            for sem, kw in WEIGHT_PAIRS
        ],
        "min_score_on_live_formula": [
            summarize(replace(BEFORE, min_score=floor), cases) for floor in MIN_SCORES
        ],
        "min_score_on_second_formula": [
            summarize(replace(AFTER, min_score=floor), cases)
            for floor in (0.15, 0.35)
        ],
        "auto_threshold_with_margin_0_12": [
            summarize(replace(BEFORE, auto_threshold=gate), cases)
            for gate in AUTO_THRESHOLDS
        ],
        "auto_margin_with_threshold_0_72": [
            summarize(replace(BEFORE, auto_margin=gap), cases) for gap in AUTO_MARGINS
        ],
        "examples_live_formula": examples(BEFORE),
        "examples_second_formula": examples(AFTER),
    }
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _print(report)
    print(f"wrote {OUT_PATH}")


def _print(report: dict) -> None:
    print("weight pairs")
    for row in report["weight_pairs"]:
        w = row["weights"]
        print(
            f"  sem {w['semantic']} kw {w['keyword']}: "
            f"top1 {row['top1_hits']}/{row['total']} | "
            f"auto right {row['auto_right']} wrong {row['auto_wrong']} | "
            f"ask right {row['ask_right']} wrong {row['ask_wrong']} | "
            f"no result {row['no_results']}"
        )
    print("min_score on live formula")
    for row in report["min_score_on_live_formula"]:
        print(
            f"  {row['weights']['min_score']}: "
            f"top1 {row['top1_hits']}/{row['total']} | "
            f"ask wrong {row['ask_wrong']} | no result {row['no_results']}"
        )
    print("min_score on second formula")
    for row in report["min_score_on_second_formula"]:
        print(
            f"  {row['weights']['min_score']}: "
            f"top1 {row['top1_hits']}/{row['total']} | "
            f"failing: {'; '.join(row['failing_queries'])}"
        )
    print("auto_threshold, margin 0.12")
    for row in report["auto_threshold_with_margin_0_12"]:
        print(
            f"  {row['weights']['auto_threshold']}: "
            f"auto right {row['auto_right']} wrong {row['auto_wrong']}"
        )
    print("auto_margin, threshold 0.72")
    for row in report["auto_margin_with_threshold_0_72"]:
        print(
            f"  {row['weights']['auto_margin']}: "
            f"auto right {row['auto_right']} wrong {row['auto_wrong']}"
        )
    bolt = report["examples_live_formula"][0]
    print("hex bolt top3:", bolt["top3_before_min_score"][:2], "status", bolt["status"])


if __name__ == "__main__":
    main()
