"""Conversation memory: the chosen product and the shopping list.

The shortlist reducer appends new rows, adds quantities when the same
product id is already there, and replaces the whole list when told to.
"""

from __future__ import annotations

from typing import Any, Optional

from langchain.agents import AgentState as LangchainAgentState
from typing_extensions import Annotated, NotRequired


def add_shortlist_items(
    existing: Optional[list[dict[str, Any]]],
    new: Any,
) -> list[dict[str, Any]]:
    """Merge a shortlist update into the list already in state.

    ``new`` is a list of items for a normal add. A single item dict is
    treated the same as a one-element list. ``{"replace": True, "items": [...]}``
    throws away the old list and writes the new one.
    """
    if isinstance(new, dict) and new.get("replace"):
        return _merge([], new.get("items") or [])
    if isinstance(new, dict):
        incoming = [new]
    elif isinstance(new, list):
        incoming = new
    else:
        return _merge(existing, [])
    return _merge(existing, incoming)


def _merge(
    existing: Optional[list[dict[str, Any]]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    position: dict[Any, int] = {}
    for source in existing or []:
        _put(merged, position, source)
    for source in incoming:
        _put(merged, position, source)
    return merged


def _put(
    merged: list[dict[str, Any]],
    position: dict[Any, int],
    source: dict[str, Any],
) -> None:
    item = dict(source)
    item["quantity"] = int(item.get("quantity", 1))
    product_id = item.get("id")
    if product_id in position:
        merged[position[product_id]]["quantity"] += item["quantity"]
        return
    position[product_id] = len(merged)
    merged.append(item)


def keep_selected(
    existing: Optional[dict[str, Any]],
    new: Any,
) -> Optional[dict[str, Any]]:
    """Keep the newest selected product when two searches finish together."""
    if not isinstance(new, dict):
        return existing
    return new


def remember_offered_ids(
    existing: Optional[list[str]],
    new: Any,
) -> list[str]:
    """Keep every id a search has returned in this conversation.

    A later search adds its ids. It does not wipe the earlier ones, so one
    message can add a product from each search. An empty update leaves the
    list as it is.
    """
    kept = list(existing or [])
    if not isinstance(new, list):
        return kept
    for product_id in new:
        if product_id not in kept:
            kept.append(product_id)
    return kept


class AgentState(LangchainAgentState):
    """Agent memory. ``messages`` comes from the LangChain base state."""

    selected_product: NotRequired[Annotated[Optional[dict[str, Any]], keep_selected]]
    shortlist: NotRequired[Annotated[Optional[list[dict[str, Any]]], add_shortlist_items]]
    offered_ids: NotRequired[Annotated[list[str], remember_offered_ids]]
