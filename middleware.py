"""Wrap every model call so it can be counted.

Plain text longer than 2,000 characters is cut and marked. JSON is left
intact: cutting it would leave the model half an object. Tool results are
already kept inside the limit before they get here.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage

_CONTENT_LIMIT = 2000
_MARKER = "…[truncated]"


def _shorten(messages: list[BaseMessage]) -> list[BaseMessage]:
    shortened: list[BaseMessage] = []
    for message in messages:
        content = message.content
        if not isinstance(content, str) or len(content) <= _CONTENT_LIMIT:
            shortened.append(message)
            continue
        if content.lstrip()[:1] in "{[":
            shortened.append(message)
            continue
        keep = _CONTENT_LIMIT - len(_MARKER)
        shortened.append(message.model_copy(update={"content": content[:keep] + _MARKER}))
    return shortened


class CountModelCalls(AgentMiddleware):
    """Count model calls. Plain text that is too long is marked, not sliced into JSON.

    Both the sync and async hooks call the handler. Skipping that call
    would stop the model from answering.
    """

    def __init__(self) -> None:
        self.calls = 0

    def _before(self, request: ModelRequest) -> ModelRequest:
        self.calls += 1
        print(f"model call {self.calls}")
        return request.override(messages=_shorten(request.messages))

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | AIMessage:
        return handler(self._before(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        return await handler(self._before(request))
