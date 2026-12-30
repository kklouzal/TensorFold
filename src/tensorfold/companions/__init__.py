"""Companion models: an embedding model and a reranker served beside the main model, by its own rank processes.

``arith``: the tensor-parallel arithmetic they share. ``embedding_gemma2`` and ``qwen3_reranker``: the models, one part
per rank, advanced layer by layer so that the main model's rounds run in between."""
