"""Tools the agent is allowed to call.

Search ranks products. A category listing loads one category when the user
asks for it. Details load one row. The shortlist tools read and update the
shopping list. Adding an id that no search or category listing returned is
refused. One user message may call add_to_shortlist once per product; the
shortlist reducer merges quantities.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from langchain.tools import InjectedState, InjectedToolCallId, tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from typing_extensions import Annotated

from catalog import CatalogService, ProductNotFound
from services.search import HybridSearch

_RESULT_LIMIT = 2000
_CATEGORY_FIELDS = ("id", "code", "name", "price", "currency", "uom", "stock")
_catalog = CatalogService()
_search = HybridSearch(_catalog)


def catalog_summary() -> str:
    """Category names and counts, without any product rows."""
    counts: dict[str, int] = {}
    for row in _catalog.all_products():
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    categories = _catalog.list_categories()
    listed = ", ".join(f"{name} ({counts[name]})" for name in categories)
    return (
        f"The catalog has {sum(counts.values())} products in {len(categories)} "
        f"categories: {listed}. Ask for a category to see the products in it."
    )


def _match_category(name: str) -> Optional[str]:
    """Match a category exactly. Electrical does not match Electricals."""
    wanted = " ".join(name.strip().casefold().split())
    if not wanted:
        return None
    for category in _catalog.list_categories():
        if " ".join(category.casefold().split()) == wanted:
            return category
    return None


def _text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _longest_string(node: Any) -> tuple[dict[str, Any], str] | None:
    """Find the dict entry holding the longest string, so a cut has a target."""
    best: tuple[dict[str, Any], str] | None = None
    best_length = 0

    def walk(value: Any) -> None:
        nonlocal best, best_length
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, str) and len(item) > best_length:
                    best = (value, key)
                    best_length = len(item)
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(node)
    return best


def _fit(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep a tool payload inside the 2,000 character limit.

    The long field is usually the product description. It is shortened until
    the JSON itself fits, because a quote in the text takes more than one
    character once encoded. If anything is cut, the payload says so.
    """
    fitted = json.loads(_text(payload))
    if len(_text(fitted)) <= _RESULT_LIMIT:
        return fitted
    while len(_text(fitted)) > _RESULT_LIMIT:
        found = _longest_string(fitted)
        if found is None:
            break
        parent, key = found
        parent[key] = parent[key][: max(0, len(parent[key]) - 200)]
    fitted["truncated"] = True
    while len(_text(fitted)) > _RESULT_LIMIT:
        found = _longest_string(fitted)
        if found is None:
            break
        parent, key = found
        if not parent[key]:
            parent.pop(key)
            continue
        parent[key] = parent[key][: max(0, len(parent[key]) - 200)]
    return fitted


def _command(tool_call_id: str, payload: dict[str, Any], **updates: Any) -> Command:
    return Command(
        update={
            **updates,
            "messages": [
                ToolMessage(
                    content=_text(_fit(payload)),
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


def _positive_int(quantity: Any) -> Optional[int]:
    """Accept 2, 2.0, and "2". Reject fractions, zero, and words."""
    if isinstance(quantity, bool):
        return None
    if isinstance(quantity, str):
        quantity = quantity.strip()
        if not quantity.isdigit():
            return None
        quantity = int(quantity)
    elif isinstance(quantity, float):
        if not quantity.is_integer():
            return None
        quantity = int(quantity)
    elif not isinstance(quantity, int):
        return None
    if quantity < 1:
        return None
    return quantity


@tool
async def search_products(
    query: str,
    category: Optional[str] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """Search the catalog by name, code, or words from the description.

    Pass category only when the user named one of the catalog categories.
    When the status is needs_clarification, read the message to the user
    and do not ask an extra question of your own.
    """
    found = await _search.search_async(query, category or None)
    offered = [row["id"] for row in found["results"]]
    updates: dict[str, Any] = {"offered_ids": offered}
    if found["status"] == "selected":
        updates["selected_product"] = found["selected"]
    return _command(tool_call_id, found, **updates)


@tool
def load_category_info(
    category: str,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command | dict[str, Any]:
    """List the products in one category.

    Pass the category name exactly as it appears in the catalog summary.
    Electrical and Electricals are different categories. The list has no
    descriptions; call get_product_details for one product to read that.
    """
    matched = _match_category(category)
    if matched is None:
        return {
            "status": "unknown_category",
            "message": f"No category named {category.strip()!r}. {catalog_summary()}",
        }

    rows = [row for row in _catalog.all_products() if row["category"] == matched]
    fields = list(_CATEGORY_FIELDS)
    products = [{field: row[field] for field in fields} for row in rows]
    payload: dict[str, Any] = {
        "status": "ok",
        "category": matched,
        "count": len(products),
        "products": products,
    }
    dropped: list[str] = []
    while len(_text(payload)) > _RESULT_LIMIT and len(fields) > 3:
        dropped.append(fields.pop())
        payload["products"] = [{field: row[field] for field in fields} for row in rows]
    payload["truncated"] = bool(dropped)
    if dropped:
        payload["dropped_fields"] = dropped
    return _command(
        tool_call_id,
        payload,
        offered_ids=[row["id"] for row in rows],
    )


@tool
def get_product_details(
    product_id: str,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command | dict[str, Any]:
    """Load one product after the user has chosen it from the search results."""
    try:
        row = _catalog.get_product(product_id)
    except ProductNotFound:
        return {
            "status": "not_found",
            "message": f"No product with id {product_id}. Use a product id from the latest search.",
        }
    slim = {
        "id": row["id"],
        "code": row["code"],
        "name": row["name"],
        "category": row["category"],
        "price": row["price"],
        "currency": row["currency"],
        "uom": row["uom"],
    }
    return _command(
        tool_call_id,
        {"status": "ok", "product": dict(row)},
        selected_product=slim,
    )


@tool
def add_to_shortlist(
    product_id: str,
    quantity: int | float | str,
    state: Annotated[dict, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command | dict[str, Any]:
    """Add one searched product to the shopping list.

    quantity must be a positive whole number. product_id must be an id that
    search_products or load_category_info already returned in this
    conversation. To add several products from one user message, call this
    tool once per product.
    """
    count = _positive_int(quantity)
    if count is None:
        return {
            "status": "invalid_quantity",
            "message": "Quantity has to be a whole number of 1 or more, such as 2.",
        }

    offered = set((state or {}).get("offered_ids") or [])
    if product_id not in offered:
        return {
            "status": "rejected",
            "message": (
                f"{product_id} was not returned by a search or a category listing "
                "in this conversation. Search or open a category first, then add "
                "an id that tool returned."
            ),
        }

    try:
        row = _catalog.get_product(product_id)
    except ProductNotFound:
        return {
            "status": "not_found",
            "message": f"No product with id {product_id}.",
        }

    item = {
        "id": row["id"],
        "name": row["name"],
        "code": row["code"],
        "quantity": count,
    }
    return _command(
        tool_call_id,
        {"status": "added", "item": item},
        shortlist=[item],
    )


@tool
def view_shortlist(
    state: Annotated[dict, InjectedState] = None,
) -> dict[str, Any]:
    """Show the shopping list. Quantities for the same product are already merged."""
    rows = (state or {}).get("shortlist") or []
    items = [
        {"id": row["id"], "name": row.get("name"), "quantity": row.get("quantity", 1)}
        for row in rows
    ]
    if not items:
        return {"status": "empty", "items": [], "message": "The shopping list is empty."}
    return {"status": "ok", "items": items}


TOOLS = [
    search_products,
    load_category_info,
    get_product_details,
    add_to_shortlist,
    view_shortlist,
]
