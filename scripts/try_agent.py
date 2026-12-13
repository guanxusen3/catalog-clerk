"""Walk one scripted conversation without calling a real model.

    .venv\\Scripts\\python.exe scripts\\try_agent.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from agent import build_agent  # noqa: E402
from middleware import CountModelCalls  # noqa: E402


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # noqa: ANN001
        return self


def main() -> None:
    model = ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_products",
                            "args": {"query": "hex bolt"},
                            "id": "call-search",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Which product do you mean?\n1. Hex Bolt M16 x 80mm"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_product_details",
                            "args": {"product_id": "P-0001"},
                            "id": "call-details",
                            "type": "tool_call",
                        },
                        {
                            "name": "add_to_shortlist",
                            "args": {"product_id": "P-0001", "quantity": 2},
                            "id": "call-add",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="Added 2 of Hex Bolt M12 x 50mm."),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "view_shortlist",
                            "args": {},
                            "id": "call-view",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="You have Hex Bolt M12 x 50mm, quantity 2."),
            ]
        )
    )
    counter = CountModelCalls()
    agent = build_agent(model, counter)
    config = {"configurable": {"thread_id": "scripted"}}

    first = asyncio.run(
        agent.ainvoke({"messages": [HumanMessage(content="hex bolt")]}, config)
    )
    assert "Which product do you mean?" in first["messages"][-1].content
    assert "P-0001" in first["offered_ids"]
    print("PASS  ambiguous search ends on the tool's question")

    second = asyncio.run(
        agent.ainvoke({"messages": [HumanMessage(content="P-0001, add 2")]}, config)
    )
    assert second["shortlist"][0]["id"] == "P-0001"
    assert second["shortlist"][0]["quantity"] == 2
    print("PASS  the picked id is stored with quantity 2")

    third = asyncio.run(
        agent.ainvoke({"messages": [HumanMessage(content="what did I add?")]}, config)
    )
    assert third["shortlist"][0]["quantity"] == 2
    assert "quantity 2" in third["messages"][-1].content
    print("PASS  the list is still there on the next turn")

    assert counter.calls == 6, counter.calls
    print("PASS  the middleware saw 6 model calls")

    batch_model = ScriptedModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_products",
                            "args": {"query": "FST-HB-M12X50"},
                            "id": "call-bolt",
                            "type": "tool_call",
                        },
                        {
                            "name": "search_products",
                            "args": {"query": "tape measure 5m"},
                            "id": "call-tape",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "add_to_shortlist",
                            "args": {"product_id": "P-0001", "quantity": 5},
                            "id": "call-add-bolt",
                            "type": "tool_call",
                        },
                        {
                            "name": "add_to_shortlist",
                            "args": {"product_id": "P-0041", "quantity": 3},
                            "id": "call-add-tape",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="Added 5 of the bolt and 3 of the tape measure."),
            ]
        )
    )
    batch_agent = build_agent(batch_model, CountModelCalls())
    batch = asyncio.run(
        batch_agent.ainvoke(
            {"messages": [HumanMessage(content="add 5 of the bolt and 3 of the tape")]},
            {"configurable": {"thread_id": "batch"}},
        )
    )
    quantities = {row["id"]: row["quantity"] for row in batch["shortlist"]}
    assert quantities == {"P-0001": 5, "P-0041": 3}, quantities
    print("PASS  one message adds 5 of A and 3 of B")
    print("5 passed")


if __name__ == "__main__":
    main()
