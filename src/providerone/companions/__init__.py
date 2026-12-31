"""Companion models: an embedding model and a reranker served beside the main model, by its own rank processes.

``prepare``: requests as token rows and encoder inputs. ``worker``: the queue and its time slices. ``embedding_gemma2`` and
``qwen3_reranker``: the models, one tensor-parallel part per rank, advanced layer by layer so that the main model's rounds
run in between. ``arith``: the arithmetic they share. ``frontend``: what the HTTP routes call."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SHARE = 0.33                                    # --companion-share: of the GPUs' time while replies are being decoded
IMAGE_TOKENS = (70, 140, 280, 560, 1120)        # the image sizes EmbeddingGemma 2 was trained with
FRAME_TOKENS = 140                              # and a video frame's (the checkpoint's video processor)
# What --embedding-model and --rerank-model serve when they name no directory: the Hugging Face repository, the commit whose
# speed and accuracy were measured (docs/recipes/embedding-and-reranking.md), the model id and the files the loader reads.
MODELS = {
    "embedding": ("google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e", "embeddinggemma-2",
                  ("config.json", "tokenizer.json", "model.safetensors", "1_Pooling/config.json", "processor_config.json",
                   "tokenizer_config.json", "chat_template.jinja")),
    "rerank": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473", "qwen3-reranker-0.6b",
               ("config.json", "tokenizer.json", "model.safetensors", "1_LogitScore/config.json")),
}


@dataclass(frozen=True)
class CompanionConfig:
    """What to serve beside the main model. Every rank gets the same one."""

    embedding: Path | None = None
    rerank: Path | None = None
    embedding_name: str = ""
    rerank_name: str = ""
    share: float = SHARE
    image_tokens: int = 1120
    allow_urls: bool = False

    def __post_init__(self):
        for field, kind in (("embedding", "embedding_gemma2"), ("rerank", "qwen3")):
            root = getattr(self, field)
            if root is None:
                continue
            root = Path(root).expanduser().resolve(strict=True)
            found = json.loads((root / "config.json").read_text()).get("model_type")
            if found != kind:
                raise ValueError(f"--{field}-model needs a {kind} checkpoint; {root} is {found}")
            object.__setattr__(self, field, root)
            if not getattr(self, field + "_name"):
                object.__setattr__(self, field + "_name", root.name)
        if self.embedding is None and self.rerank is None:
            raise ValueError("a companion configuration needs an embedding model or a reranker")
        if self.embedding is not None and self.embedding_name == self.rerank_name:
            raise ValueError("the embedding model and the reranker need different names")
        if not 0 < self.share < 1:
            raise ValueError("--companion-share must be between 0 and 1")
        if self.image_tokens not in IMAGE_TOKENS:
            raise ValueError(f"--embedding-image-tokens must be one of {', '.join(map(str, IMAGE_TOKENS))}")

    @property
    def encoder_rows(self) -> int:
        """The most tokens of one image encoder input: an image's or a video frame's."""
        return max(self.image_tokens, FRAME_TOKENS)
