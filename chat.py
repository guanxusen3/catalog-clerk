"""Talk to the catalog agent in the terminal.

Create a .env file in this folder:

    MODEL=google_genai:gemini-3.5-flash
    GOOGLE_API_KEY=your-key

The key is free from https://aistudio.google.com/apikey

Then:

    .venv\\Scripts\\python.exe chat.py
"""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent import build_agent
from middleware import CountModelCalls
from tools import catalog_summary


def _text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    pieces: list[str] = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            pieces.append(str(part.get("text") or ""))
    return "".join(pieces)


def _reply(result: dict) -> str:
    for message in reversed(result["messages"]):
        if getattr(message, "type", "") != "ai":
            continue
        text = _text_of(getattr(message, "content", ""))
        if text.strip():
            return text
    return "(no reply)"


def main() -> None:
    load_dotenv()
    model_name = os.environ.get("MODEL", "google_genai:gemini-3.5-flash")
    if model_name.startswith("google_genai:") and not (
        os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    ):
        print("Add GOOGLE_API_KEY to a .env file in this folder, then run this again.")
        print("A free key is at https://aistudio.google.com/apikey")
        print("The default model is google_genai:gemini-3.5-flash.")
        return

    counter = CountModelCalls()
    try:
        agent = build_agent(model_name, counter)
    except ImportError as exc:
        print(f"Could not load the model package for {model_name}.")
        print(exc)
        return

    config = {"configurable": {"thread_id": "clerk"}}
    print("Catalog clerk. Type a request, or 'quit' to stop.")
    print(catalog_summary())
    while True:
        text = input("you> ").strip()
        if not text:
            continue
        if text.lower() in {"quit", "exit"}:
            break
        result = asyncio.run(
            agent.ainvoke({"messages": [HumanMessage(content=text)]}, config)
        )
        print(f"clerk> {_reply(result)}")


if __name__ == "__main__":
    main()
