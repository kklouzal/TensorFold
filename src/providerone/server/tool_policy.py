from typing import Any

from providerone.server.errors import RequestError
from providerone.engine.grammar import SPECS


def visible_tool_prose(text: str, *, calls: bool | None = None) -> str:
    """Withhold ambiguous whitespace; known no-call output remains exact data."""
    return '' if calls is not False and text.isspace() else text


class ToolCallPolicy:
    def __init__(self, body: dict[str, Any]):
        parallel = body.get("parallel_tool_calls")
        parallel = True if parallel is None else parallel
        if type(parallel) is not bool:
            raise RequestError("parallel_tool_calls must be a boolean")
        self.single = not parallel
        self._literal_data = any(body.get(key) is not None for key in SPECS)

    @property
    def max_calls(self) -> int | None:
        return 1 if self.single else None

    def content(self, text: str, *, finished: bool = True) -> str:
        """Hide single-call markup while preserving text already visible during streaming."""

        if not self.single or self._literal_data:
            return text
        from providerone.server.text import hide_tool_calls

        shown = hide_tool_calls(text, finished=False)
        if not finished:
            return shown
        visible = hide_tool_calls(text, finished=True)
        if not visible.startswith(shown):
            raise ValueError('final tool presentation regressed after committed output')
        return visible
