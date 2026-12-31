"""HTTP routes of the models served beside the main one: embeddings and reranking."""

from __future__ import annotations

import json

from providerone.server import json_output
from providerone.server.cancellation import socket_cancellation
from providerone.server.errors import RequestError, invalid_request, server_error, unknown_route
from providerone.server.request_body import loads, read_body

ROUTES = {"/v1/embeddings": "embeddings", "/embeddings": "embeddings", "/v1/rerank": "rerank", "/rerank": "rerank",
          "/v1/reranking": "rerank", "/reranking": "rerank"}


def _encoded(handler, reply) -> bytes:
    """``reply`` as JSON. An encoder call keeps the GIL to its end, which the main model's rounds wait for: 0.9 s for
    2,048 vectors. ``json_vectors`` writes those."""
    rows = reply.pop("data", None)
    head = json_output.dumps(handler, reply, as_bytes=True)
    if rows is None:
        return head
    from providerone.companions.frontend import json_vectors

    vectors = [row["embedding"] for row in rows]
    texts = [b'"%b"' % v.encode() for v in vectors] if isinstance(vectors[0], str) else json_vectors(vectors)
    data = [b'{"object": "embedding", "index": %d, "embedding": %b}' % (row["index"], text) for row, text in zip(rows, texts)]
    return head[:-1] + b', "data": [' + b", ".join(data) + b"]}"


def post(handler, app, path: str, *, limit: int, failed) -> None:
    """Answer one request; ``failed(error)`` logs a failure of the server's."""
    frontend = getattr(app, "companions", None)
    if frontend is None:
        if handler._discard_body():
            handler._json(404, {"error": unknown_route("POST", handler.path)})
        return None
    from providerone.companions.frontend import Cancelled

    try:
        body = loads(read_body(handler, limit=limit) or b"{}")
        gone = socket_cancellation(handler.connection, stopping=getattr(handler.server, "stopping", None))
        abort = getattr(handler.server, "drain_abort", None)
        cancelled = lambda: gone.cancelled or (abort is not None and abort.is_set())
        reply = (frontend.embeddings if ROUTES[path] == "embeddings" else frontend.rerank)(body, cancelled)
    except RequestError as error:
        return handler._refuse(error)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return handler._json(400, {"error": invalid_request("the request body is not JSON")})
    except Cancelled:
        handler.close_connection = True
        return None
    except Exception as error:
        failed(error)
        return handler._json(500, {"error": server_error(str(error) or type(error).__name__)})
    return handler._json(200, reply, encoded=_encoded(handler, reply))
