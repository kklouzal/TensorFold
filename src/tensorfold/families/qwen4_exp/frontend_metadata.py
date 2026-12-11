"""Pinned target semantic completion shared by container and text preparation.

This layer reads no files and constructs no tokenizer. An exact ordered source
inventory binds missing fields; family names alone never supply generation EOS
or a normalization program.
"""

import hashlib
import json


# (tokenizer.ggml.pre, sha256 of the ordered tokens/token_type/merges) -> binding.
# Qwen4 reuses Flash Next's token strings and merges exactly; its GGUF marks the
# six reasoning/tool literals CONTROL where Flash Next marks them USER_DEFINED,
# as each reference tokenizer does (Qwen4 special: true; Flash Next special: false).
_BINDINGS = {
    ("qwen35", "9ffc48f421092228fa8431da41bd0760384094c39cbf5a1be27160470d4b10ac"): {
        "source": {"repository": "Qwen/Qwen3.8-Flash-Next",
                   "revision": "de4b8e4d43b917e7706784d8bb445c9af86a3540",
                   "file": "tokenizer.json",
                   "sha256": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"},
        "nfc": True,
        "generation_sha256": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"},
    # Qwen4Tokenizer is tiktoken over tiktoken.model with the qwen35 split
    # pattern: no Unicode normalizer, and whole pre-tokens present in the
    # vocabulary bypass merges (llama.cpp "qwen4": QWEN35 + ignore_merges).
    ("qwen4", "2906b0801d81bf9bda23e4541583eb1411915e9a56dff8479babdc86e964cc05"): {
        "source": {"repository": "Qwen/Qwen4-35B-A3B", "revision": "c93e56b8",
                   "file": "tiktoken.model",
                   "sha256": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"},
        "nfc": False,
        "generation_sha256": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
        # The family's text reasoning/tool parsers read these CONTROL literals:
        # presentation keeps them in reply text, as for Flash Next's USER_DEFINED ones.
        "presented_controls": ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                               "<think>", "</think>"),
        # The reference (tiktoken, encoding_qwen4.py) encodes each request data
        # segment with allow_special=False: control spellings there are text,
        # tokenized together with their neighbours (" <" + "think" + ">").
        "request_literals": "in_context"},
}


def _binding(metadata):
    pre = metadata.get("tokenizer.ggml.pre")
    if metadata.get("tokenizer.ggml.model") != "gpt2" or pre not in ("qwen35", "qwen4"):
        return None
    inventory = [metadata.get("tokenizer.ggml." + key) for key in ("tokens", "token_type", "merges")]
    identity = hashlib.sha256(json.dumps(inventory, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return _BINDINGS.get((pre, identity))


def semantic_source(metadata):
    """Return the validated supplementary source, or leave an unknown inventory unresolved."""
    binding = _binding(metadata)
    return None if binding is None else dict(binding["source"])


def normalization(metadata):
    """The bound inventory's NFC policy, or None when the inventory is unknown."""
    binding = _binding(metadata)
    return None if binding is None else binding["nfc"]


def presented_controls(metadata):
    """Bound CONTROL token strings that presentation keeps as protocol literals."""
    binding = _binding(metadata)
    return frozenset(() if binding is None else binding.get("presented_controls", ()))


def request_literals(metadata):
    """How request-origin CONTROL spellings encode as text (token_metadata.REQUEST_LITERALS)."""
    binding = _binding(metadata)
    return "spliced" if binding is None else binding.get("request_literals", "spliced")


def generation_defaults(metadata):
    """Complete only the inspected target's independent generation-stop role.

    Geometry-only imports need no tokenizer construction. Unknown inventories
    acquire no invented EOS defaults from a family name, PLE or padding role.
    Both bound sources declare generation EOS [<|im_end|>, <|endoftext|>].
    """
    binding = _binding(metadata)
    if binding is None:
        return {}
    expected = {"eos": 248046, "bos": 248044, "padding": 248044}
    if any(metadata.get(f"tokenizer.ggml.{role}_token_id") != value for role, value in expected.items()):
        raise ValueError("bound target tokenizer has conflicting BOS/EOS/padding roles")
    source = binding["source"]
    return {"eos_token_id": [248046, 248044],
            "tensorfold_source": {"repository": source["repository"], "revision": source["revision"],
                                  "file": "generation_config.json", "sha256": binding["generation_sha256"]}}
