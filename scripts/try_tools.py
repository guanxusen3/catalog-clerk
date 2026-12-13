"""Exercise the four tools without a model.

    .venv\\Scripts\\python.exe scripts\\try_tools.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode  # noqa: E402

from catalog import CatalogService  # noqa: E402
from middleware import _shorten  # noqa: E402
from state import AgentState  # noqa: E402
from tools import TOOLS, _fit, _text, catalog_summary  # noqa: E402

GRAPH = StateGraph(AgentState)
GRAPH.add_node("tools", ToolNode(TOOLS))
GRAPH.add_edge(START, "tools")
GRAPH.add_edge("tools", END)
APP = GRAPH.compile()


def call(name: str, args: dict, state: dict | None = None) -> dict:
    return calls([(name, args)], state)


def calls(batch: list[tuple[str, dict]], state: dict | None = None) -> dict:
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call-{index}", "type": "tool_call"}
            for index, (name, args) in enumerate(batch, start=1)
        ],
    )
    payload = {**(state or {}), "messages": [message]}

    async def run() -> dict:
        return await APP.ainvoke(payload)

    return asyncio.run(run())


def tool_text(result: dict) -> str:
    message = result["messages"][-1]
    return message.content


def main() -> None:
    hidden = {"state", "tool_call_id"}
    for item in TOOLS:
        props = set(item.args.keys())
        assert not props & hidden, (item.name, props)
    print("PASS  state is hidden from the model schema")

    selected = call("search_products", {"query": "FST-HB-M12X50"})
    body = json.loads(tool_text(selected))
    assert body["status"] == "selected"
    assert selected["selected_product"]["id"] == "P-0001"
    assert selected["offered_ids"] == ["P-0001"]
    print("PASS  exact code selects P-0001 and records the id")

    ambiguous = call("search_products", {"query": "hex bolt"})
    body = json.loads(tool_text(ambiguous))
    assert body["status"] == "needs_clarification"
    assert "Which product do you mean?" in body["message"]
    assert "selected_product" not in ambiguous
    assert "P-0001" in ambiguous["offered_ids"]
    print("PASS  ambiguous search asks the tool's own question")

    missing = call("search_products", {"query": "elcb"})
    body = json.loads(tool_text(missing))
    assert body["status"] == "no_results"
    assert missing["offered_ids"] == []
    print("PASS  unknown wording returns no results")

    for weak in ("rust loosener can", "hard hat with vents", "spike arrestor for switchboard"):
        weak_body = json.loads(tool_text(call("search_products", {"query": weak})))
        assert weak_body["status"] == "no_results", (weak, weak_body["status"])
        assert weak_body["results"] == []
    print("PASS  scores under 0.35 are no results, not a clarification")

    plumbing = call("search_products", {"query": "hex bolt", "category": "Plumbing"})
    body = json.loads(tool_text(plumbing))
    assert body["status"] == "no_results"
    print("PASS  category filter is applied in our search")

    bad_qty = call("add_to_shortlist", {"product_id": "P-0001", "quantity": -1}, ambiguous)
    assert json.loads(tool_text(bad_qty))["status"] == "invalid_quantity"
    assert "shortlist" not in bad_qty
    print("PASS  negative quantity is refused")

    fraction = call("add_to_shortlist", {"product_id": "P-0001", "quantity": 1.5}, ambiguous)
    assert json.loads(tool_text(fraction))["status"] == "invalid_quantity"
    print("PASS  fractional quantity is refused")

    whole = call("add_to_shortlist", {"product_id": "P-0001", "quantity": 2.0}, ambiguous)
    assert json.loads(tool_text(whole))["status"] == "added"
    print("PASS  2.0 counts as quantity 2")

    invented = call(
        "add_to_shortlist",
        {"product_id": "P-9999", "quantity": 1},
        ambiguous,
    )
    assert json.loads(tool_text(invented))["status"] == "rejected"
    print("PASS  an id the search did not return is refused")

    added = call(
        "add_to_shortlist",
        {"product_id": "P-0001", "quantity": 2},
        ambiguous,
    )
    again = call(
        "add_to_shortlist",
        {"product_id": "P-0001", "quantity": 3},
        {**ambiguous, "shortlist": added["shortlist"]},
    )
    merged = again["shortlist"]
    assert len(merged) == 1 and merged[0]["quantity"] == 5, merged
    print("PASS  two adds of P-0001 merge to quantity 5")

    shown = call("view_shortlist", {}, {"shortlist": merged})
    seen = json.loads(tool_text(shown))
    assert seen["items"] == [
        {"id": "P-0001", "name": "Hex Bolt M12 x 50mm", "quantity": 5}
    ]
    print("PASS  view shows the merged quantity")

    absent = call("get_product_details", {"product_id": "P-DOES-NOT-EXIST"})
    assert json.loads(tool_text(absent))["status"] == "not_found"
    print("PASS  missing product id is a message, not a crash")

    long = call("get_product_details", {"product_id": "P-0061"})
    long_body = json.loads(tool_text(long))
    assert len(tool_text(long)) <= 2000
    assert long_body["status"] == "ok"
    assert long_body["truncated"] is True
    assert "truncated" not in long_body["product"]
    print("PASS  the long product still fits in 2000 characters")

    single = json.loads(tool_text(call("search_products", {"query": "disposable hand protection"})))
    assert single["status"] == "no_results"
    assert single["results"] == []
    print("PASS  the surge-protector leftover stays under the floor")

    huge = _fit({"product": {"id": "X", "description": "a" * 5000, "note": "b" * 5000}})
    assert len(_text(huge)) <= 2000
    assert huge["truncated"] is True
    print("PASS  an oversized payload is marked and kept inside 2000 characters")

    plain = _shorten([HumanMessage(content="x" * 2500)])[0].content
    assert isinstance(plain, str) and plain.endswith("…[truncated]") and len(plain) <= 2000
    raw_json = "{" + ("x" * 2500)
    assert _shorten([HumanMessage(content=raw_json)])[0].content == raw_json
    print("PASS  middleware marks long text and leaves JSON intact")

    found = calls(
        [
            ("search_products", {"query": "FST-HB-M12X50"}),
            ("search_products", {"query": "tape measure 5m"}),
        ]
    )
    assert "P-0001" in found["offered_ids"], found["offered_ids"]
    assert "P-0041" in found["offered_ids"], found["offered_ids"]
    print("PASS  two searches in one turn keep both ids")

    batch = calls(
        [
            ("add_to_shortlist", {"product_id": "P-0001", "quantity": 5}),
            ("add_to_shortlist", {"product_id": "P-0041", "quantity": 3}),
        ],
        found,
    )
    quantities = {row["id"]: row["quantity"] for row in batch["shortlist"]}
    assert quantities == {"P-0001": 5, "P-0041": 3}, quantities
    print("PASS  one turn adds 5 of A and 3 of B")

    doubled = calls(
        [
            ("add_to_shortlist", {"product_id": "P-0001", "quantity": 5}),
            ("add_to_shortlist", {"product_id": "P-0001", "quantity": 3}),
        ],
        found,
    )
    assert len(doubled["shortlist"]) == 1
    assert doubled["shortlist"][0]["quantity"] == 8, doubled["shortlist"]
    print("PASS  two adds of the same id in one turn merge to 8")

    summary = catalog_summary()
    assert "63 products" in summary
    assert "Electrical (" in summary and "Electricals (" in summary
    print("PASS  the opening summary names categories and counts")

    listed = call("load_category_info", {"category": "fasteners"})
    listing = json.loads(tool_text(listed))
    assert listing["status"] == "ok"
    assert listing["category"] == "Fasteners"
    assert listing["count"] == 9
    assert listing["truncated"] is False
    assert "dropped_fields" not in listing
    assert all("description" not in row for row in listing["products"])
    assert listed["offered_ids"] == [row["id"] for row in listing["products"]]
    print("PASS  fasteners lists nine products and records their ids")

    from_category = call(
        "add_to_shortlist",
        {"product_id": "P-0001", "quantity": 1},
        listed,
    )
    assert json.loads(tool_text(from_category))["status"] == "added"
    print("PASS  a category listing is enough to allow an add")

    electrical = json.loads(tool_text(call("load_category_info", {"category": "Electrical"})))
    electricals = json.loads(tool_text(call("load_category_info", {"category": "Electricals"})))
    assert electrical["products"] and electricals["products"]
    assert {row["id"] for row in electrical["products"]}.isdisjoint(
        {row["id"] for row in electricals["products"]}
    )
    print("PASS  Electrical and Electricals stay separate")

    unknown = call("load_category_info", {"category": "Office"})
    assert json.loads(tool_text(unknown))["status"] == "unknown_category"
    assert unknown.get("offered_ids") == []
    print("PASS  an unknown category does not invent products")

    for name in CatalogService().list_categories():
        page = tool_text(call("load_category_info", {"category": name}))
        assert len(page) <= 2000, (name, len(page))
    print("PASS  every category listing fits in 2000 characters")

    print("25 passed")


if __name__ == "__main__":
    main()
