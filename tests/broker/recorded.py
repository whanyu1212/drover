"""A scripted stand-in for the moomoo MCP transport."""

from collections.abc import Mapping
from typing import Any


class RecordedCaller:
    """Replays queued replies per tool and records every call that reaches it.

    A queued `BaseException` is raised instead of returned.
    """

    def __init__(self, replies: Mapping[str, list[dict[str, Any] | BaseException]]) -> None:
        self._replies = {tool: list(queue) for tool, queue in replies.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append((tool, dict(args)))
        queue = self._replies.get(tool)
        if not queue:
            raise AssertionError(f"unexpected call to {tool}")
        reply = queue.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def tools_called(self) -> list[str]:
        return [tool for tool, _ in self.calls]
