"""Request stop strings remain active when model EOS stopping is disabled."""

from typing import Any

from providerone.server.errors import RequestError


def stop_options(fields: dict[str, Any]) -> tuple[bool, tuple[str, ...]]:
    ignore = fields.get("ignore_eos", False)
    if not isinstance(ignore, bool):
        raise RequestError("ignore_eos must be a boolean")
    stops = fields.get("stop")
    if stops is None:
        return ignore, ()
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or any(not isinstance(stop, str) or not stop for stop in stops):
        raise RequestError("stop must be a nonempty string, a list of nonempty strings, or null")
    return ignore, tuple(stops)


def visible_before_stop(text: str, strings: tuple[str, ...], *, partial: bool = False) -> str:
    """Return the text before the first stop string, holding a possible trailing match while streaming."""

    ends = [at for stop in strings if (at := text.find(stop)) >= 0]
    if ends:
        return text[:min(ends)]
    return text[:len(text) - held_stop(text, strings)] if partial else text


def held_stop(text: str, strings: tuple[str, ...]) -> int:
    """How many trailing characters of ``text`` could begin a stop string (held back while streaming)."""

    return max((size for stop in strings for size in range(1, min(len(stop), len(text) + 1))
                if text.endswith(stop[:size])), default=0)


def matched_stop(text: str, strings: tuple[str, ...]) -> str | None:
    """The first matched stop, breaking ties in request order."""
    matches = [(text.find(stop), at, stop) for at, stop in enumerate(strings) if stop in text]
    return min(matches)[2] if matches else None
