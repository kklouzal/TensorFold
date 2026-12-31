"""Token route input validation and prompt counts for translated APIs."""

from __future__ import annotations

from typing import Any

from providerone.cleanup import rollback
from providerone.server.errors import RequestError

ROUTES = ("/tokenize", "/v1/tokenize", "/detokenize", "/v1/detokenize")


def flag(body: dict[str, Any], name: str, default: bool) -> bool:
    """A boolean request field; RequestError when it is there and not a boolean."""

    value = body.get(name, default)
    if not isinstance(value, bool):
        raise RequestError(f"{name} must be a boolean")
    return value


def _vocab(tokenizer: Any) -> int | None:
    """The vocabulary's size, added tokens included, through the wrappers families put around a tokenizer (GLM's and
    DeepSeek's ``_inner``); None when none of them tells."""

    for _ in range(4):
        if hasattr(type(tokenizer), "__len__"):
            return len(tokenizer)
        if hasattr(type(tokenizer), "get_vocab_size"):              # a tokenizers.Tokenizer
            from providerone.token_metadata import tokenizer_vocab_size

            return tokenizer_vocab_size(tokenizer)
        attributes = getattr(tokenizer, "__dict__", {})
        tokenizer = next((attributes[k] for k in ("_inner", "inner", "_tokenizer") if k in attributes), None)
        if tokenizer is None:
            return None
    return None


def token_ids(value: Any, vocab: int | None, field: str = "tokens") -> list[int]:
    """Token ids as a request gives them (a list, or a list holding one list); RequestError outside the vocabulary."""

    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(type(t) is not int for t in value):
        raise RequestError(f"{field} must be a list of integer token ids (one prompt a request)")
    if any(t < 0 or (vocab is not None and t >= vocab) for t in value):
        top = "" if vocab is None else f" to {vocab - 1}"
        raise RequestError(f"{field} token ids must be in the vocabulary's range 0{top}")
    return list(value)


def count_chat(app: Any, chat: dict[str, Any]) -> int:
    """Count the request's rendered prompt without running generation."""

    def retire():
        close = getattr(prepared, "close", None)
        if close is not None:
            close()

    prepare = getattr(app, "prepare_for_count", app.prepare)
    prepared = prepare(chat, True)
    try:
        count = len(prepared.prompt)
    except BaseException as primary:
        rollback(prepared, primary, retire)
    retire()
    return count
