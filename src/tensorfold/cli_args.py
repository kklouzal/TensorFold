"""Argument parser for the tensorfold command."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from tensorfold import __version__
from tensorfold.cuda.prompt_precision import FP8_BY_DEFAULT
from tensorfold.families.deepseek_v4 import NATIVE_KV_DTYPE as DEEPSEEK_NATIVE_KV_DTYPE
from tensorfold.families.qwen4_exp.kv_formats import DTYPES as FLASH_NEXT_KV_DTYPES


class _KVFormat(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace._kv_dtype_explicit = True


def _vram_experts(value: str) -> float | str:
    """Parse an explicit packed-weight budget or startup-sized expert caching."""

    if value == "auto":
        return value
    import math

    try:
        budget = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("--vram-experts: use auto or a finite positive GiB count") from None
    if not math.isfinite(budget) or budget <= 0:
        raise argparse.ArgumentTypeError("--vram-experts: use auto or a finite positive GiB count")
    return budget


def _full_windows(value: str) -> int | str:
    """Keep automatic full-context capacity distinct from a numeric ceiling."""

    if value == "auto":
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("--kv-full-windows: use auto or a positive whole number") from None


def _short_window(value: str) -> int | str:
    """The mixed-window short slots' token count, or auto for the largest the memory solver retains."""

    if value == "auto":
        return value
    try:
        tokens = int(value)
    except ValueError:
        tokens = 0
    if tokens < 1:
        raise argparse.ArgumentTypeError("--kv-short-window: use auto or a positive token count")
    return tokens


def _prefill_rows(value: str) -> int:
    """A Flash Next prompt-piece row count, validated by the engine's own resolver."""

    from tensorfold.cuda.geometry import prefill_rows_value

    try:
        return prefill_rows_value(value, "--prefill-rows")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def add_fifo_arguments(parser) -> None:
    """Shared explicit deployment inputs for serving and profile preparation."""
    parser.add_argument("--max-waiting-input-bytes", type=int, default=None,
                          help="explicit positive byte budget for queued and reserved live input/readmission credit in adaptive unique-history Flash Next FIFO admission")
    parser.add_argument("--max-waiting-input-bytes-per-principal", type=int, default=None,
                          help="optional positive FIFO queued/reserved live input byte cap per authenticated principal; requires configured API keys")
    parser.add_argument("--output-queue-tokens", type=int, default=None,
                          help="optional positive FIFO output credit per request, including callback delivery in flight; omitted preserves the full-reply mailbox bound")
    parser.add_argument("--queue-timeout-s", type=float, default=None,
                          help="optional positive queue deadline in seconds (Flash Next FIFO admission, or Gemma 4 on "
                               "eight V100s: a request no --parallel lane took by then gets HTTP 503); no timeout is "
                               "imposed when omitted")


def add_retention_arguments(parser: argparse.ArgumentParser) -> None:
    """Keep the seven explicit retention inputs identical in both admin CLIs."""
    retention = parser.add_argument_group("explicit retained inference state")
    retention.add_argument("--retention-tier", choices=("gpu", "ram"), default=None,
                           help="retain complete inference state in the selected tier; omitted with all bounds means request-scoped execution")
    retention.add_argument("--retained-sessions", type=int, default=None,
                           help="explicit maximum retained logical sessions; independent of concurrent GPU slots")
    retention.add_argument("--retention-lifetime-s", type=float, default=None,
                           help="explicit absolute retention lifetime in seconds; not an inactivity grace period")
    retention.add_argument("--retention-ram-bytes", type=int, default=None,
                           help="RAM tier: explicit global host backing budget")
    retention.add_argument("--retention-chunk-bytes", type=int, default=None,
                           help="RAM tier: explicit bounded transfer chunk bytes")
    retention.add_argument("--retention-progress-bytes", type=int, default=None,
                           help="RAM tier: explicit global host progress budget for pinned and ordinary chunks on every rank")
    retention.add_argument("--retention-overlap-bytes", type=int, default=None,
                           help="RAM tier: explicit additional GPU overlap budget per rank; zero selects serialized direct copies")


def build_parser(handlers: dict[str, Callable[[argparse.Namespace], int]]) -> argparse.ArgumentParser:
    """The ``tensorfold`` parser, each subcommand bound to ``handlers[name]``."""

    parser = argparse.ArgumentParser(
        prog="tensorfold",
        description="Fast, exact LLM decoding on Apple Silicon and NVIDIA GPUs behind an OpenAI-compatible endpoint.",
    )
    parser.add_argument("--version", action="version", version=f"tensorfold {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="serve a model at an OpenAI-compatible endpoint",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    serve.add_argument("model", help="a Hugging Face repo id (downloaded on first use), model directory or Flash Next GGUF shard")
    serve.add_argument("--trust-model-code", action="store_true",
                       help="MLX provider recipes: explicitly permit checkpoint model_file Python to execute "
                            "with server privileges; custom code uses per-process disk cache identity")
    endpoint = serve.add_argument_group("endpoint")
    endpoint.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0: every interface)")
    endpoint.add_argument("--port", type=int, default=8080)
    endpoint.add_argument("--max-http-connections", type=int, default=None,
                          help="optional positive cap on simultaneous HTTP connections; excess connections wait in the "
                               "listen backlog until an owner retires (required for adaptive V100 serving; "
                               "otherwise default: no worker cap)")
    endpoint.add_argument("--shutdown-drain-s", type=float, default=45.0,
                          help="CUDA: on the first SIGTERM refuse new generation (503) and let in-flight requests "
                               "finish for up to this many seconds before aborting them; a second signal closes at "
                               "once (default: 45; give docker stop -t at least this plus 15)")
    endpoint.add_argument("--max-pending-requests", type=int, default=None,
                          help="optional positive cap on unfinished generation requests, including waiting, "
                               "running and canceled engine work; excess requests receive HTTP 503 "
                               "(required for adaptive V100 serving; otherwise default: uncapped)")
    endpoint.add_argument("--max-pending-requests-per-principal", type=int, default=None,
                          help="CUDA only: optional positive unfinished-request cap per authenticated principal; "
                               "requires --max-pending-requests (default: no separate principal cap)")
    add_fifo_arguments(endpoint)
    endpoint.add_argument("--api-record-store", type=Path, default=None,
                          help="explicit private local database for durable Responses/Conversations logical records; requires --api-record-limits and finite --max-http-connections")
    endpoint.add_argument("--api-record-limits", type=Path, default=None,
                          help="explicit API record quota/retention JSON; requires --api-record-store; does not reserve inference state")
    add_retention_arguments(serve)
    endpoint.add_argument("--max-engine-calls", type=int, default=None,
                          help="MLX only: optional positive cap on queued and running engine RPC callbacks, "
                               "including timed-out callers (default: uncapped; unsupported on CUDA)")
    endpoint.add_argument("--serving-profile-root", type=Path, default=None,
                          help="local prepared serving-profile directory for in-process resident Flash Next SM70 model/context/KV/method transitions; requires finite request/socket limits")
    endpoint.add_argument("--name", default="", help="model id clients ask for (default: the model's name)")
    endpoint.add_argument("--alias", action="append", default=[], help="another model id to answer to")
    endpoint.add_argument("--name-priority", action="append", default=[], metavar="ID=background",
                          help="a request naming ID (--name or --alias) with no priority of its own is treated as "
                               "priority: background; CUDA only, repeatable")
    endpoint.add_argument("--api-key", action="append", default=[], help="require this API key; repeat for more keys")
    endpoint.add_argument("--api-key-file", help="restricted key file, one key or label: key per line; # comments")
    endpoint.add_argument("--metrics-open", action="store_true", help="allow /metrics and /stats without an API key")
    endpoint.add_argument("--vision", action="store_true",
                          help="enable supported multimodal inputs, including Gemma E2B/E4B image/video/audio; "
                               "Flash Next legacy vision requires one GPU and --parallel 2 or more; "
                               "the explicit SM70 media profile uses TP8")
    endpoint.add_argument("--media-profile-manifest", type=Path, default=None,
                          help="with --vision, select explicit bounded SM70 TP8 media resources, processor and mmproj; "
                               "requires --no-graphs; V100 qualification remains separate")
    endpoint.add_argument("--no-graphs", action="store_true",
                          help="Flash Next CUDA, or Gemma 4 and DeepSeek-V4.1 at --tp 8: execute whole forwards eagerly; "
                               "required by the initial SM70 media profile")
    endpoint.add_argument("--vision-urls", action="store_true",
                          help="with --vision, accept public HTTP(S) image URLs (default: data URLs only)")
    endpoint.add_argument("--vision-offload", action="store_true",
                          help="with --vision on CUDA, keep the image tower in host RAM and copy it to the GPU only "
                               "while an image is encoded (frees about 5 GiB of the startup budget on a small card; "
                               "each image pays the copy)")
    endpoint.add_argument("--vision-max-images", type=int, default=None,
                          help="with --vision, maximum images across the full request history for models with a count cap (default: 4). "
                               "DeepSeek-V4.1 CUDA uses the context window")
    endpoint.add_argument("--vision-image-tokens", type=int, default=None,
                          help="visual tokens a CUDA request's images share (default: 4096 where supported, "
                               "at most 65536). DeepSeek-V4.1 CUDA uses the context window")

    generation = serve.add_argument_group("model defaults and generation")
    generation.add_argument("--context", type=int, default=None,
                            help="prompt plus reply window (default: model config; CUDA default/0: "
                                 "affordable native capacity; Metal 0: remove metadata cap)")
    generation.add_argument("--yarn-factor", type=float, default=None,
                            help="Flash Next, Qwen3.8 dense, Qwen3.6 and DeepSeek-V4.1 on CUDA use static YaRN. "
                                 "Override the checkpoint factor with a value of at least 1. DeepSeek scales only "
                                 "compressed layers. --context still controls admission")
    generation.add_argument("--position-profile-manifest", type=Path, default=None, metavar="PATH",
                            help="Flash Next SM70 unique TP8 GPU histories: immutable target/MTP/draft positions; positive "
                                 "--context must match, default/0 uses its declared rows. Source candidates need "
                                 "independent device/model qualification")
    generation.add_argument("--max-tokens", type=int, default=None,
                            help="reply tokens when a request does not say (default: generation_config.json "
                                 "max_new_tokens, else 4096)")
    generation.add_argument("--eos-token-id", dest="eos_token_ids", type=int, action="append", default=None,
                            help="replace metadata EOS IDs (repeat for multiple IDs); defaults reconcile model, "
                                 "generation and tokenizer EOS declarations")
    templates = generation.add_mutually_exclusive_group()
    templates.add_argument("--chat-template", dest="chat_template_file", type=Path, default=None,
                           help="use this UTF-8 Jinja template instead of checkpoint templates")
    templates.add_argument("--chat-template-name", default=None,
                           help="select a named checkpoint template; otherwise default/tool_use are selected automatically")
    generation.add_argument("--tokenizer", dest="tokenizer_file", type=Path, default=None,
                            help="CUDA: encode and decode with this tokenizer.json instead of the checkpoint's; its "
                                 "vocabulary, merges and added tokens must equal the checkpoint's (only text handling "
                                 "such as the pre-tokenizer may differ), e.g. the base model's when a fine-tune ships "
                                 "an altered one; one rank, not with --vision")
    generation.add_argument("--temperature", type=float, default=None,
                            help="0 decodes greedily (default: the model's generation_config.json, else 0)")
    generation.add_argument("--top-p", type=float, default=None,
                            help="0 to 1; 0 keeps only the likeliest token (greedy) (default: the model's generation "
                                 "config, else 1: off)")
    generation.add_argument("--top-k", type=int, default=None,
                            help="0: off (default: the model's generation config, else 0)")
    generation.add_argument("--min-p", type=float, default=None,
                            help="keep tokens at least this share of the likeliest one's probability (default: the "
                                 "model's generation config, else 0: off)")
    generation.add_argument("--presence-penalty", type=float, default=None,
                            help="-2 to 2: subtract this from every token the reply already holds (OpenAI; default 0: "
                                 "off; only the engines named in docs/api.md#penalties)")
    generation.add_argument("--frequency-penalty", type=float, default=None,
                            help="-2 to 2: subtract this times a token's count in the reply (OpenAI; default 0: off; "
                                 "only the engines named in docs/api.md#penalties)")
    generation.add_argument("--repetition-penalty", type=float, default=None,
                            help="above 0: divide positive (multiply other) scores of tokens in the prompt or reply by "
                                 "this (Hugging Face/vLLM; default: the model's generation config, else 1: off; the "
                                 "engines named in docs/api.md#penalties)")
    generation.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                            help="open a think block when the chat template supports it")
    generation.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"), default=None,
                            help="default effort when a request omits one. An unnamed level maps to the nearest "
                                 "level the template names, and a tie takes the higher one. This flag uses that "
                                 "rule. xhigh stays xhigh, so GLM-5.3 renders it as Max")
    generation.add_argument("--thinking-budget", type=int, default=0,
                            help="most thinking tokens before the server closes the think block (0: no limit)")

    speed = serve.add_argument_group("drafting and caches")
    speed.add_argument("--no-drafts", action="store_true",
                       help="one token a round: the serial reference. CUDA DFlash sampled replies may differ; "
                            "greedy replies match")
    speed.add_argument("--drafter", default="auto",
                       help="a draft model (repo id or directory); auto: the family's draft model when it has been "
                            "pulled; none: no draft model")
    speed.add_argument("--draft-method", choices=("auto", "none", "mtp", "dspark", "dflash2"), default="auto",
                       help="proposal method; none selects serial execution without loading a draft model; "
                            "auto detects the drafter architecture. Flash Next CUDA supports MTP, DSpark and "
                            "DFlash2; DFlash2 requires TP8 GGUF and an exact execution-profile pairing manifest. "
                            "DeepSeek-V4.1 CUDA supports explicit DSpark on the full-window RotorQuant profile. "
                            "--drafter selects the checkpoint")
    speed.add_argument("--dspark-fixed-depth", type=int, metavar="N",
                       help="experimental DeepSeek-V4.1 CUDA DSpark: verify 1 to 5 proposals per stream; "
                            "omit for the stream-count schedule. Incompatible with --mtp-drafts")
    speed.add_argument("--drafter-bits", type=int, default=None,
                       help="draft precision, proposals only (0: bf16). MLX: affine bits, default 4. "
                            "CUDA Qwen MoE DFlash: 0 or 16 (default), 8 (FP8), 4 (NVFP4); requantized drafts "
                            "copy a floating target head or borrow a stored quantized head. CUDA Gemma4 DFlash: "
                            "16 (default), or experimental 8 (FP8) with an original BF16 or lossless Sym8/Delta4 tied head; "
                            "FP8 adds a private proposal-head copy; on eight V100s (--tp 8) 8 (private per-row INT8 "
                            "W8A16 copies, default) or 16 (BF16). "
                            "Gemma E4B native assistant/EAGLE3 require BF16 (16). The target verifies every draft")
    speed.add_argument("--draft-rows", type=int, default=None,
                       help="maximum target tokens verified per draft block. CUDA Gemma4 MoE DFlash: 2-128 "
                            "(default 16; eight V100s with --tp 8: 2-16, default 3), restricted to 2-16 with --lossless-head; Gemma4 E2B DFlash2: 2-8 (default 8); "
                            "E4B native assistant: 2-8 (default 7), EAGLE3: 2-4 (default 4); "
                            "CUDA Qwen MoE NVFP4: default is the draft model's block size")
    speed.add_argument("--mtp-drafts", type=int, default=None,
                       help="most proposals a round (MTP, or the selected DSpark block on Flash Next CUDA; Qwen3.8 Flash Next: 3 on Mac; on CUDA 4, stopping under 70%% "
                            "confidence; Nemotron on CUDA: 3, stopping under 20%% confidence); on Qwen3.6 MoE Mac, "
                            "an explicit value selects included MTP instead of default DFlash; 0 with auto: "
                            "disable startup drafting. Explicit --draft-method mtp requires positive maximum depth; "
                            "runtime proposal_limit 0 retains an already enabled MTP method")
    speed.add_argument("--mtp-confidence", type=float, default=None,
                       help="on CUDA, stop an MTP chain before a later draft under this probability "
                            "(Flash Next default 0.70; Nemotron default 0.20)")
    speed.add_argument("--lane-kernels", choices=("auto", "on", "off"), default="auto",
                       help="lane kernels for Qwen3.8 dense (auto: on GPUs with tensor units)")
    speed.add_argument("--prompt-cache-gib", type=float, default=None,
                       help="memory for cached conversation prefixes (0: off; default on a Mac: what the weights, a "
                            "whole-window request and a shared round leave idle, at least an eighth of RAM up to 16)")
    speed.add_argument("--checkpoint-slots", type=int, default=None,
                       help="cached conversation prefixes kept in memory (default: 3 per parallel lane, at least 8); "
                            "with long conversations this, not --prompt-cache-gib, is usually the limit. Qwen3.8-27B "
                            "on CUDA with --parallel 2 or more: the prompt states its concurrent decoder keeps "
                            "(default 3; one GPU keeps them while memory lasts, two ranks reserve a window each)")
    speed.add_argument("--spill-gib", type=float, default=0.0,
                       help="write evicted conversation prefixes to disk, up to this many GiB, and read them back on "
                            "demand instead of prefilling again (0: off; needs --snapshot-dir)")
    speed.add_argument("--snapshot-dir", default=str(Path.home() / ".cache" / "tensorfold" / "prefix-snapshots"),
                       help="where system-block and conversation snapshots are kept ('none': in memory only)")
    speed.add_argument("--max-snapshots", type=int, default=3, help="system-block snapshots loaded at start")
    speed.add_argument("--parallel", default="auto",
                       help="requests decoded together, their windows sharing each round's forward: a number, or "
                            "auto (Mac: up to 8, each started only while the projected memory fits the budget; "
                            "Flash Next GGUF GPU-history CUDA auto: computed equal full-context capacity; a number is its "
                            "session ceiling. Other CUDA auto: one at a time; explicit shared rounds depend "
                            "on the family; Gemma 4 --tp 8: 1-32)")
    speed.add_argument("--decode-share", type=float, default=None, help="Mac: while prompts prefill, running replies "
                       "keep moving for this share of each chunk's time, and a new prompt starts at the next chunk "
                       "(default 0.25; 0: whole prompts first, in order, as 0.3.6.2). CUDA Flash Next --parallel: "
                       "replies decode inside each prompt pass; a share sizes the passes so a round's decoding takes "
                       "it (default 0: whole passes; tensor-parallel GGUF-expert targets without DFlash, DSpark, a RAM "
                       "indexer or EXL3 ignore it and run passes in automatic layer groups while replies decode)")
    speed.add_argument("--prefill-rows", type=_prefill_rows, default=None, metavar="N",
                       help="CUDA Flash Next: rows of one prompt piece (256 to 16,384; overrides "
                            "TENSORFOLD_PREFILL_ROWS; default 1,024 on V100, otherwise the engine's own plan). "
                            "Larger pieces prefill faster and start replies sooner (SC117 on 8x V100, 2,048 vs "
                            "1,024, measured before layer groups: prefill +10%%, time to first token 10-25%% "
                            "lower, per-reply decode about 5%% slower at 8 or more concurrent requests). "
                            "Gemma 4 --tp 8: rows of one prompt chunk (a multiple of 256 up to 4,096; default "
                            "1,024); chunk boundaries and prefix-cache points are its multiples")
    speed.add_argument("--prefill-pass", type=int, default=8, help="Mac: prompt chunks one forward takes while a "
                       "prompt fills alone, for models with a prompt pass (1: one chunk a forward, as 0.5.0)")
    speed.add_argument("--pass-cache-gib", type=float, default=16.0, help="Mac: MLX's cache of freed buffers during "
                       "such a pass, where the memory budget has room (at most --mlx-cache-gib: no change)")
    speed.add_argument("--mlx-cache-gib", type=float, default=8.0, help="MLX's cache of freed buffers")
    speed.add_argument("--ssd-experts", type=float, default=None, metavar="GIB",
                       help="stream routed experts from the checkpoint into a GPU pool of this many GiB, for models "
                            "past the memory budget (the rest stays resident; output is the resident model's)")
    speed.add_argument("--vram-experts", type=_vram_experts, default=None, metavar="GIB|auto",
                       help="Flash Next affine 4-bit, EXL3 or NVFP4, or Qwen3.6 MoE CT NVFP4, on CUDA: keep experts in "
                            "system RAM; use this many GiB for a shared GPU expert cache, or auto to use the room left "
                            "after weights, slot state and workspace (routing and precision preserved; affine/NVFP4 "
                            "also support expert ranks)")
    speed.add_argument("--ple-on-ssd", action="store_true",
                       help="Flash Next: read supported n-gram (PLE) table rows from SSD at lookup; CUDA supports "
                            "affine, BF16, FP8 and NVFP4 tables; EXL3 retains its native mapped table. "
                            "Memory and latency depend on checkpoint format and storage")
    speed.add_argument("--kv-full-windows", type=_full_windows, default=None, metavar="N|auto",
                       help="Flash Next GGUF GPU histories: auto computes equal full-context capacity; N caps it "
                            "(with --parallel P above N: N full windows plus P-N shorter resident windows). "
                            "Other Flash Next resident GGUF/RAM-expert modes reserve N full KV windows across slots. "
                            "DeepSeek-V4.1 TP8 RotorQuant Q4 at native context: auto selects only full-window lanes "
                            "up to --parallel (default ceiling 32), after loading any enabled vision tower; N keeps "
                            "--parallel lanes and guarantees N concurrent full windows, the rest sharing the KV pool "
                            "(each request reserves prompt + max_tokens when admitted)")
    speed.add_argument("--kv-short-window", type=_short_window, default=None, metavar="TOKENS|auto",
                       help="Flash Next GGUF GPU histories with --parallel P above --kv-full-windows N: the "
                            "prompt-plus-reply window of the other P-N resident slots (auto: the largest that fits); "
                            "requests longer than it wait for a full window")
    speed.add_argument("--prefix-value-halflife", type=float, default=None, metavar="SECONDS",
                       help="Gemma 4 or DeepSeek-V4.1 on eight V100s (--tp 8): half-life of a kept prompt point's "
                            "retention value (tokens saved x decayed reuse count x recency; default 120; host-tier "
                            "entries' recency halves every 1800)")
    speed.add_argument("--prefix-pin-ttl", type=float, default=None, metavar="SECONDS",
                       help="Gemma 4 or DeepSeek-V4.1 on eight V100s (--tp 8): seconds a finished request's kept "
                            "prefix chain is evicted last (refreshed by each turn of the same session: the OpenAI "
                            "user field or X-Session-Id header, else the same chain); pins only reorder eviction and "
                            "never refuse room (default 30; 0 disables)")
    speed.add_argument("--prefix-pin-slots", type=int, default=None, metavar="N",
                       help="Gemma 4 or DeepSeek-V4.1 --tp 8: most kept slots pinned at once, the oldest pin dropped "
                            "past it (default: half the keep slots)")
    speed.add_argument("--prefix-pin-fraction", type=float, default=None, metavar="F",
                       help="Gemma 4 or DeepSeek-V4.1 --tp 8: pinned chains' KV pages and snapshots stay within this "
                            "share of the KV budget, the oldest pin dropped past it (default 0.25)")
    speed.add_argument("--prefix-host-bytes", type=int, default=None, metavar="BYTES",
                       help="Flash Next concurrent SM70 unique TP8 GPU histories, or Gemma 4 on eight V100s (--tp 8): "
                            "pinned host RAM (all ranks together) "
                            "that keeps prompt points the GPU prefix cache evicts, restored on a hit instead of "
                            "prefilled again; written to disk only with --kv-persist-dir (DeepSeek-V4.1); DeepSeek-V4.1 "
                            "pins it on demand in 256 MiB+ power-of-two chunks up to this size, each rank's share rounded down to whole 2 MiB blocks (startup warns when the agreed size falls short of the share); Gemma 4 and Flash Next round each rank's share down to a power of two (the pinned allocator's granularity: one fixed slab). Gemma 4 --tp 8: on by default (64 GiB, at most a quarter of MemAvailable; 0 disables). Flash Next (MTP drafting, no retention policy, no vision): on by default where supported (64 GiB, at most a quarter of MemAvailable; 0 disables; under unique-prompt load its spills cost about 1-2%% of throughput)")
    speed.add_argument("--kv-persist-dir", type=Path, default=None, metavar="DIR",
                       help="DeepSeek-V4.1 --tp 8 serving: on a graceful shutdown write the host prefix tier (every "
                            "retained conversation prefix, spilled from VRAM first) to DIR and restore it at the next "
                            "startup when the checkpoint, KV format, geometry and expert placement match; off by "
                            "default. DIR is created 0700 and must be owned by this user; the image is deleted once "
                            "a startup that restored it succeeds. Allow the shutdown time to write it (docker stop -t 160 "
                            "with the default drain)")
    speed.add_argument("--kv-persist-max-bytes", type=int, default=None, metavar="BYTES",
                       help="With --kv-persist-dir: at most BYTES per rank written (whole conversations first, most "
                            "valuable first; default: the host prefix tier's capacity)")
    speed.add_argument("--execution-profile-manifest", type=Path, default=None, metavar="PATH",
                       help="Flash Next GGUF GPU-history SM70: load measured execution profiles only after their "
                            "checkpoint, codec, runtime, kernel and hardware identities match this deployment")
    speed.add_argument("--family-manifest", type=Path, default=None, metavar="PATH",
                       help="Flash Next SM70: explicit source/numerical manifest for retained software NVFP4; "
                            "requires --precision full and separately pending model/device qualification")
    speed.add_argument("--indexer-history", choices=("gpu", "ram"), default="gpu",
                       help="Flash Next GGUF/SM70: full GPU raw indexer history (default), or a bounded GPU "
                            "working ring with asynchronous NUMA-local RAM archive; pooled history stays on GPU")
    speed.add_argument("--vram-experts-pin", choices=("off", "auto", "on"), default="off",
                       help="RAM expert authority: off keeps pageable bytes; auto admits host page registration, "
                            "on requires it; allocation and full host capacity are checked before loading")

    speed.add_argument("--no-update-check", action="store_true",
                       help="don't ask GitHub whether a newer release exists (also TENSORFOLD_NO_UPDATE_CHECK=1)")

    cuda = serve.add_argument_group("NVIDIA GPUs")
    cuda.add_argument("--backend", choices=("auto", "mlx", "cuda"), default="auto",
                      help="auto: MLX on macOS, CUDA elsewhere")
    cuda.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=1,
                      help="tensor-parallel GPUs (one visible GPU per rank process); run the same model/settings on each")
    cuda.add_argument("--expert-tensor-parallel-size", type=int, choices=(1, 2, 4, 8), default=None,
                      help="routed-expert tensor parallel degree on TP8 CUDA: Flash Next GGUF (2, 4, 8; PP1), "
                           "DeepSeek-V4.1 GGUF (1, 2 or 4; default 4). Shared experts stay TP8. Gemma 4 TP8 uses 4.")
    cuda.add_argument("--expert-placement", type=Path, metavar="PLAN",
                      help="load a checkpoint-bound DeepSeek-V4.1 routed expert placement before CUDA graph capture "
                           "(skips the startup rebalance from saved history)")
    cuda.add_argument("--expert-balance-state", type=Path, metavar="FILE",
                      help="override the DeepSeek-V4.1 rolling history and per-ETP placement JSON sidecar "
                           "(default expert-balance.json in the model directory, shared by every ETP degree)")
    cuda.add_argument("--no-expert-balance", action="store_true",
                      help="disable live DeepSeek-V4.1 expert balancing and its persistent history")
    cuda.add_argument("--expert-balance-sample-every", type=int, metavar="N",
                      help="sample one in N expert-routing forwards on average (default 64)")
    cuda.add_argument("--expert-balance-half-life", type=int, metavar="ROUTES",
                      help="observed routes per phase and layer per load half-life (default 262144)")
    cuda.add_argument("--expert-ranks", type=int, choices=(1, 2, 3, 4), default=1,
                      help="Flash Next expert-only NCCL ranks; rank zero owns backbone/state, separate from --tp")
    cuda.add_argument("--expert-shards", default=None, metavar="COUNTS",
                      help="comma-separated routed-expert counts per expert rank, covering every expert exactly")
    cuda.add_argument("--rank", type=int, choices=tuple(range(8)), default=0,
                      help="tensor/expert rank index; rank 0 serves HTTP, others follow it")
    cuda.add_argument("--master", default="", help="rank 0 rendezvous address; expert ranks require same-host loopback")
    cuda.add_argument("--master-port", type=int, default=29551,
                      help="rank 0 rendezvous port (1 to 65535, the same on every tensor/expert rank)")
    cuda.add_argument("--kv-dtype", choices=(*FLASH_NEXT_KV_DTYPES, DEEPSEEK_NATIVE_KV_DTYPE),
                      default="bf16", action=_KVFormat,
                      help="KV cache: bf16 (default; fp16 for Flash Next GGUF/SM70), fp16, int8, int4, or a RotorQuant format. "
                           "INT8/INT4 use one fp16 scale per 32 values. RotorQuant uses packed Lloyd-Max codes and "
                           "fp32 scale per 128 values (all quantized formats change output; Flash Next CUDA). "
                           "Gemma 4 on eight V100s (--tp 8): bf16 (FP16 caches), rotorquant8-norm or "
                           "rotorquant-iso64-norm4-h64 for its target full-attention caches; its sliding rings stay FP16. "
                           "DeepSeek-V4.1 on eight V100s supports fp8-window+fp4-compressed (the native format, "
                           "also selected by bf16) and rotorquant-iso64-norm4-h64. "
                           "GGUF/SM70 supports fp16, int8, rotorquant-signed128-4, rotorquant-signed64-norm4, "
                           "rotorquant8(-norm), rotorquant-planar4/iso4/iso64-norm4(-h64) and the compact "
                           "rotorquant-planar4-sm70-v1/iso4-sm70-v1 (the eight-bit and Planar/Iso formats on "
                           "unique-history owned paths only)")
    cuda.add_argument("--kv-key-dtype", choices=FLASH_NEXT_KV_DTYPES, default=None,
                      help="Flash Next CUDA: key-cache format; overrides the key side of --kv-dtype")
    cuda.add_argument("--kv-value-dtype", choices=FLASH_NEXT_KV_DTYPES, default=None,
                      help="Flash Next CUDA: value-cache format; overrides the value side of --kv-dtype")
    cuda.add_argument("--prefix-cache-bytes", type=int, default=None,
                      help="Gemma 4 MoE on one GPU (refused with --tp 8): shared prefix-cache byte allowance (0 disables); "
                           "default uses the context-derived allowance. Explicit bytes keep the requested "
                           "or native context and must fit full memory admission; no entry ceiling")
    cuda.add_argument("--spark-global-gqa", action="store_true", default=False,
                      help="experimental Gemma 4 ModelOpt Sparkulator global grouped-query attention on CUDA; requires explicit --context <= 131072")
    cuda.add_argument("--spark-sampled-q", action="store_true", default=False,
                      help="experimental Gemma 4 ModelOpt Sparkulator sampled proposals on CUDA; target sampling is unchanged")
    cuda.add_argument("--lossless-head", action="store_true", default=False,
                      help="Gemma 4 ModelOpt MoE on CUDA: losslessly pack the tied BF16 embedding/output head")
    cuda.add_argument("--delta4-head", action="store_true", default=False,
                      help="Gemma 4 CT NVFP4 MoE on CUDA: lossless Delta4 tied BF16 head with fixed reuse16; "
                           "cannot combine with --lossless-head")
    cuda.add_argument("--clip-sampled-verification", action="store_true", default=False,
                      help="Gemma 4 MoE on CUDA with DFlash: clip sampled target verification to remaining output room; "
                           "retain the full proposal sampling packet (explicit opt-in)")
    cuda.add_argument("--dflash-head-w4a16", action="store_true", default=False,
                      help="Gemma 4 CT NVFP4 or ModelOpt MoE on CUDA: original-BF16 private W4A16 proposal head; "
                           "requires enabled DFlash and --drafter-bits 8, default off; sampled coupling may change")
    cuda.add_argument("--prepare-global-prompt", action="store_true", default=False,
                      help="Gemma 4 CT NVFP4 or ModelOpt MoE on CUDA: share one context-sized full-attention "
                           "prompt scratch pair across layers; charged by admission, default off")
    cuda.add_argument("--prefill-fp8", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS,
                      help="prompt matmuls take FP8 (e4m3) activations, one scale a row, where the checkpoint has an "
                           "FP8 prompt kernel (Qwen3.8 27B and Qwen3.6 MLX 4-bit, NVFP4 checkpoints' FP8 and MXFP8 "
                           "layers): faster prompts, lower precision (e4m3 keeps 3 mantissa bits, bf16 keeps 7; "
                           "docs/recipes/cuda.md#prompt-precision has the measured cost). Default: "
                           f"{'FP8' if FP8_BY_DEFAULT else 'bf16'} activations. Greedy replies equal this server's own serial "
                           "decoding either way")
    cuda.add_argument("--precision", choices=("checkpoint", "full"), default=argparse.SUPPRESS,
                      help="the math for checkpoints that name their activations' formats (NVFP4): checkpoint, the "
                           "default, runs their own math as their runtimes do (FP4 x FP4 in NVFP4 layers on SM 12.x "
                           "GPUs, FP8 x FP8 in FP8 layers from SM 8.9; rows under the checkpoint's static input scales, "
                           "or each row's own scale for per-channel FP8 with dynamic per-token inputs; "
                           "layers a GPU has no mma for run W4A16, and the startup line says which); full runs bf16 "
                           "activations against the stored weights exactly. The weights never change, only the math; "
                           "MLX checkpoints have one math. Greedy replies equal this server's own serial decoding either way")
    serve.set_defaults(func=handlers["serve"])

    pull = commands.add_parser("pull", help="download models (or draft models) from Hugging Face")
    pull.add_argument("repos", nargs="+", help="repo ids, e.g. TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP")
    pull.set_defaults(func=handlers["pull"])

    models = commands.add_parser("models", help="list the model families and the checkpoints they are tested with")
    models.set_defaults(func=handlers["models"])

    update = commands.add_parser("update", help="install the newest TensorFold release from GitHub")
    update.add_argument("--check", action="store_true", help="only say whether a newer release exists")
    update.add_argument("--force", action="store_true", help="reinstall the newest release even when it is current")
    update.set_defaults(func=handlers["update"])

    info = commands.add_parser("info", help="show which family serves a model (reads its config.json only)")
    info.add_argument("model", help="a Hugging Face repo id or a model directory")
    info.set_defaults(func=handlers["info"])
    from tensorfold.control.cli import register

    register(commands)

    plan = commands.add_parser("plan",
                               help="estimate local checkpoint weights against MLX budgets without loading a model")
    plan.add_argument("model", help="a local model directory or already cached Hugging Face repo id")
    plan.add_argument("--memory-gb", type=float, default=None, metavar="GIB",
                      help="also check this explicit budget, as TENSORFOLD_MEMORY_LIMIT_GB would set it")
    plan.add_argument("--ram", type=int, action="append", default=[], metavar="GIB",
                      help="also estimate this RAM class under the current GPU ceiling (repeatable)")
    plan.set_defaults(func=handlers["plan"])

    quantize = commands.add_parser("quantize", help="prepare explicit offline quantization plans")
    quantization = quantize.add_subparsers(dest="quantization_command", required=True)
    quantization_plan = quantization.add_parser(
        "plan", help="inspect local BF16 E4B/assistant metadata; no conversion or model loading")
    quantization_plan.add_argument("model", type=Path, help="local original BF16 E4B or Google assistant directory")
    quantization_plan.add_argument("--recipe", default=None,
                                   help="explicit offline recipe ID; omitted selects the versioned NVFP4 Local-Hessian candidate")
    quantization_plan.set_defaults(func=handlers["quantize_plan"])
    return parser
