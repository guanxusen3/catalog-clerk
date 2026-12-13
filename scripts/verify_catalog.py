"""Check CatalogService against the contract in its docstring.

Run from the repo root:

    python scripts/verify_catalog.py

This only reads the bundled catalog. It does not modify data/ or catalog/.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catalog import CatalogService, ProductNotFound  # noqa: E402

DATA_PATH = ROOT / "data" / "products.json"
QUERIES_PATH = ROOT / "eval" / "queries.json"
EXPECTED_FIELDS = {
    "id",
    "code",
    "name",
    "category",
    "description",
    "price",
    "currency",
    "uom",
    "stock",
}


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.notes: list[str] = []

    def ok(self, name: str, detail: str = "") -> None:
        self.passed += 1
        suffix = f" — {detail}" if detail else ""
        print(f"  PASS  {name}{suffix}")

    def fail(self, name: str, detail: str) -> None:
        self.failed += 1
        print(f"  FAIL  {name} — {detail}")

    def note(self, text: str) -> None:
        self.notes.append(text)
        print(f"  NOTE  {text}")


def load_file_rows() -> list[dict]:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def check_load_and_shape(report: Report, svc: CatalogService, file_rows: list[dict]) -> None:
    print("\n[load and shape]")
    rows = svc.all_products()
    if len(rows) == 63 and len(rows) == len(file_rows):
        report.ok("all_products count", "63 rows")
    else:
        report.fail("all_products count", f"service={len(rows)} file={len(file_rows)}")

    if [r["id"] for r in rows] == [r["id"] for r in file_rows]:
        report.ok("all_products order", "matches products.json")
    else:
        report.fail("all_products order", "differs from products.json")

    ids = [r["id"] for r in file_rows]
    if len(ids) == len(set(ids)):
        report.ok("unique ids", f"{len(ids)} distinct")
    else:
        report.fail("unique ids", f"{len(ids) - len(set(ids))} duplicates")

    odd_ids = [row_id for row_id in ids if not str(row_id).startswith("P-")]
    if odd_ids:
        report.note(f"ids outside the P- pattern: {odd_ids}")

    bad = [r["id"] for r in rows if set(r) != EXPECTED_FIELDS]
    if not bad:
        report.ok("schema", "every row has the nine documented fields")
    else:
        report.fail("schema", f"unexpected fields on {bad[:5]}")

    null_price = [r["id"] for r in rows if r["price"] is None]
    null_stock = [r["id"] for r in rows if r["stock"] is None]
    report.note(f"null price: {null_price or 'none'}; null stock: {null_stock or 'none'}")

    long = [(r["id"], len(json.dumps(r))) for r in rows if len(json.dumps(r)) > 2000]
    if long:
        shown = ", ".join(f"{pid} ({n} chars)" for pid, n in long[:8])
        report.note(f"{len(long)} full rows exceed 2000 characters: {shown}")
    else:
        report.note("no full row exceeds 2000 characters as compact JSON")


def check_categories(report: Report, svc: CatalogService, file_rows: list[dict]) -> None:
    print("\n[categories]")
    categories = svc.list_categories()
    expected = sorted({r["category"] for r in file_rows})
    if categories == expected:
        report.ok("list_categories", f"{len(categories)} categories, sorted")
    else:
        report.fail("list_categories", f"got {categories}")
    for name in categories:
        print(f"        {name}")

    folded: dict[str, list[str]] = {}
    for name in categories:
        folded.setdefault(name.lower().rstrip("s"), []).append(name)
    twins = [pair for pair in folded.values() if len(pair) > 1]
    if twins:
        report.note(
            "near-duplicate category names: "
            + "; ".join(" / ".join(pair) for pair in twins)
        )


def check_get_product(report: Report, svc: CatalogService) -> None:
    print("\n[get_product]")
    row = svc.get_product("P-0001")
    if row["id"] == "P-0001" and row["code"] == "FST-HB-M12X50":
        report.ok("get_product P-0001", row["name"])
    else:
        report.fail("get_product P-0001", repr(row))

    try:
        svc.get_product("P-DOES-NOT-EXIST")
    except ProductNotFound as exc:
        report.ok("missing id raises ProductNotFound", repr(str(exc)))
    except Exception as exc:  # noqa: BLE001
        report.fail("missing id raises ProductNotFound", f"{type(exc).__name__}: {exc}")
    else:
        report.fail("missing id raises ProductNotFound", "no exception")

    sentinel = object()
    row["_probe"] = sentinel
    aliased = svc.get_product("P-0001").get("_probe") is sentinel
    del row["_probe"]
    if aliased:
        report.note("get_product returns the live row, not a copy")
    else:
        report.ok("get_product isolation", "returned row is a copy")


def check_search(report: Report, svc: CatalogService) -> None:
    print("\n[search]")
    empty = svc.search("   ")
    if empty == []:
        report.ok("blank query", "returns []")
    else:
        report.fail("blank query", f"{len(empty)} rows")

    sku = svc.search("FST-HB-M12X50")
    if sku and sku[0]["id"] == "P-0001":
        report.ok("code lookup", f"top-1 {sku[0]['id']} {sku[0]['code']}")
    else:
        top = sku[0]["id"] if sku else "none"
        report.fail("code lookup", f"top-1 was {top}")

    # "hex bolt" matches fasteners. Plumbing should exclude all of them.
    filtered = svc.search("hex bolt", category="Plumbing", limit=20)
    leaked = [r for r in filtered if r["category"] != "Plumbing"]
    if filtered and not leaked:
        report.ok("category filter", f"{len(filtered)} Plumbing rows")
    elif not filtered:
        report.ok("category filter", "no Plumbing rows for this query")
    else:
        shown = ", ".join(f"{r['id']} ({r['category']})" for r in leaked[:5])
        report.fail(
            "category filter",
            f"{len(leaked)}/{len(filtered)} rows are outside Plumbing: {shown}",
        )

    page_a = svc.search("cable", limit=2, offset=0)
    page_b = svc.search("cable", limit=2, offset=2)
    if len(page_a) == 2 and len(page_b) == 2 and page_a[0]["id"] != page_b[0]["id"]:
        report.ok(
            "strict pagination",
            f"offset 0 -> {page_a[0]['id']}, offset 2 -> {page_b[0]['id']}",
        )
    else:
        report.fail("strict pagination", f"page_a={len(page_a)} page_b={len(page_b)}")

    if svc.search("cable", limit=0) == []:
        report.ok("limit 0", "returns []")
    else:
        report.fail("limit 0", "returned rows")

    legacy = CatalogService(page_mode="legacy")
    strict_slice = svc.search("cable", limit=2, offset=1)
    legacy_slice = legacy.search("cable", limit=2, offset=1)
    if [r["id"] for r in strict_slice] != [r["id"] for r in legacy_slice]:
        report.note(
            "page_mode='legacy' does not use offset as a raw slice "
            f"(strict {[r['id'] for r in strict_slice]} vs "
            f"legacy {[r['id'] for r in legacy_slice]}). Default mode is strict."
        )
    else:
        report.ok("legacy pagination", "matched strict for offset=1 limit=2")


def check_async(report: Report, svc: CatalogService) -> None:
    print("\n[search_async]")

    async def run() -> None:
        sync_rows = svc.search("cable", category="Cables & Wiring", limit=5, offset=0)
        async_rows = await svc.search_async(
            "cable", category="Cables & Wiring", limit=5, offset=0
        )
        if [r["id"] for r in sync_rows] == [r["id"] for r in async_rows]:
            report.ok("search_async matches search", f"{len(async_rows)} ids")
        else:
            report.fail(
                "search_async matches search",
                f"sync={[r['id'] for r in sync_rows]} async={[r['id'] for r in async_rows]}",
            )

    asyncio.run(run())


def check_keyword_baseline(report: Report, svc: CatalogService) -> None:
    print("\n[bundled keyword ranking on eval/queries.json]")
    cases = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    hits = 0
    misses: list[str] = []
    for case in cases:
        rows = svc.search(case["query"], limit=1)
        top = rows[0]["id"] if rows else None
        if top == case["expected_id"]:
            hits += 1
            print(f"        hit   {case['query']!r} -> {top}")
        else:
            misses.append(case["query"])
            print(
                f"        miss  {case['query']!r} -> {top}, expected {case['expected_id']}"
            )
    report.note(f"CatalogService.search top-1: {hits}/{len(cases)}")
    if misses:
        report.note("misses: " + "; ".join(misses))


def main() -> int:
    print(f"data: {DATA_PATH}")
    svc = CatalogService()
    file_rows = load_file_rows()
    report = Report()

    check_load_and_shape(report, svc, file_rows)
    check_categories(report, svc, file_rows)
    check_get_product(report, svc)
    check_search(report, svc)
    check_async(report, svc)
    check_keyword_baseline(report, svc)

    print(f"\n{report.passed} passed, {report.failed} failed, {len(report.notes)} notes")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
