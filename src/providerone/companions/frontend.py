"""``/v1/embeddings`` and ``/v1/rerank``: request bodies to replies. On HTTP threads."""

from __future__ import annotations

import base64
import uuid
from typing import Any, Callable

import numpy as np

from providerone.server.errors import ModelNotFound, RequestError

from .prepare import EmbeddingInputs, RerankInputs, refusal
from .worker import EMBED, RERANK, Work

DIMENSIONS = (768, 512, 256, 128)               # the sizes EmbeddingGemma 2's vectors may be cut to
FIRST = np.frombuffer(b"".join(b"%d.%02d" % divmod(i, 100) for i in range(1000)), np.uint32)     # "0.00" to "9.99"
FOUR = np.frombuffer(b"".join(b"%04d" % i for i in range(10000)), np.uint32)
NUMBER = np.dtype([("sign", "S2"), ("first", np.uint32), ("middle", np.uint32), ("last", np.uint32)])   # ",-0.0123456789"
TICK_S = 0.25                                   # how often a waiting request looks whether its client left


def json_vectors(vectors) -> list[bytes]:
    """Vectors of values between -10 and 10 as JSON arrays of ten decimals (a normalized FP32 vector's rounding is
    coarser for all but its values near 0). ``json.dumps`` takes 0.4 ms a vector and keeps the GIL, which the main
    model's rounds need; this takes 0.02 ms, most of it without."""
    out = []
    for first in range(0, len(vectors), 256):
        values = np.asarray(vectors[first:first + 256], np.float64)
        left = np.rint(np.abs(values) * 1e10)
        if not (left < 1e11).all():                                 # nor NaN, which has no integer
            raise ValueError("an embedding's values must lie between -10 and 10")
        left = left.astype(np.int64)
        text = np.empty(values.shape, NUMBER)
        text["sign"] = np.where(values < 0, b",-", b", ")
        text["sign"][:, 0] = np.where(values[:, 0] < 0, b"[-", b"[ ")
        upper = left // 10 ** 4                                     # NumPy divides by a constant faster than ``divmod``
        first = upper // 10 ** 4
        text["first"], text["middle"], text["last"] = FIRST[first], FOUR[upper - 10 ** 4 * first], FOUR[left - 10 ** 4 * upper]
        out += [row.tobytes() + b"]" for row in text]
    return out


class Cancelled(Exception):
    """The client left before its reply."""


class Frontend:
    def __init__(self, config, work: Work):
        self.config, self.work = config, work
        self.embedding = (None if config.embedding is None else
                          EmbeddingInputs(config.embedding, image_tokens=config.image_tokens, allow_urls=config.allow_urls))
        self.rerank_inputs = None if config.rerank is None else RerankInputs(config.rerank)

    def models(self) -> dict[str, int]:
        """Served id -> the longest input in tokens."""
        out = {}
        if self.embedding is not None:
            out[self.config.embedding_name] = self.embedding.context
        if self.rerank_inputs is not None:
            out[self.config.rerank_name] = self.rerank_inputs.context
        return out

    def _model(self, body: Any, name: str, served, what: str) -> str:
        if not isinstance(body, dict):
            raise RequestError("the request body must be a JSON object")
        asked = body.get("model")
        if served is None:
            raise ModelNotFound(f"this server runs no {what} model")
        if asked is not None and asked != name:
            raise ModelNotFound(f"The model `{str(asked)[:256]}` does not serve this endpoint; its {what} model is {name}")
        return name

    def _wait(self, part: int, sequences, cancelled: Callable[[], bool]):
        request = self.work.submit(part, sequences)
        while not request.done.wait(TICK_S):
            if cancelled():
                request.cancelled = True
                raise Cancelled
        if request.error is not None:
            raise RuntimeError(str(request.error)) from request.error
        return request.results

    def embeddings(self, body: Any, cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
        """OpenAI's embeddings, for text, token ids and (``content`` parts) images, sounds, videos and mixtures. Vectors
        asked for as numbers stay arrays (``json_vectors``)."""
        name = self._model(body, self.config.embedding_name, self.embedding, "embedding")
        form = body.get("encoding_format") or "float"
        if form not in ("float", "base64"):
            raise refusal("encoding_format must be float or base64", "encoding_format")
        size = body.get("dimensions")
        size = DIMENSIONS[0] if size is None else size
        if type(size) is not int or size not in DIMENSIONS:
            raise refusal(f"dimensions must be one of {', '.join(map(str, DIMENSIONS))}", "dimensions")
        sequences = self.embedding.many(body.get("input"))
        data = []
        for i, vector in enumerate(self._wait(EMBED, sequences, cancelled)):
            if size < len(vector):
                vector = vector[:size] / np.linalg.norm(vector[:size])
            vector = vector.astype("<f4")
            data.append({"object": "embedding", "index": i,
                         "embedding": vector if form == "float" else base64.b64encode(vector.tobytes()).decode()})
        tokens = sum(map(len, sequences))
        return {"object": "list", "data": data, "model": name, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    def rerank(self, body: Any, cancelled: Callable[[], bool] = lambda: False) -> dict[str, Any]:
        """The rerank API of Cohere, Jina, vLLM and llama.cpp: documents by falling relevance, each P(yes)."""
        name = self._model(body, self.config.rerank_name, self.rerank_inputs, "rerank")
        documents = body.get("documents")
        top = body.get("top_n")
        if top is not None and (type(top) is not int or top < 1):
            raise refusal("top_n must be a positive integer", "top_n")
        returned = body.get("return_documents", False)
        if type(returned) is not bool:
            raise refusal("return_documents must be true or false", "return_documents")
        sequences = self.rerank_inputs.pairs(body.get("query"), documents, body.get("instruction"))
        scores = [float(score) for score in self._wait(RERANK, sequences, cancelled)]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:top]
        results = [{"index": i, "relevance_score": scores[i]} for i in order]
        if returned:
            for result in results:
                document = documents[result["index"]]
                result["document"] = document if isinstance(document, dict) else {"text": document}
        tokens = sum(map(len, sequences))
        return {"id": f"rerank-{uuid.uuid4().hex[:24]}", "object": "list", "model": name, "results": results,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}
