"""Generated native tables remain bound to the adopted RotorQuant format."""
import importlib.util
from pathlib import Path
import re

import numpy as np
import pytest

from providerone.cuda.sm70 import rotorquant_q4_tables as tables
from providerone.families.qwen4_exp.cuda import rotorquant_ref as ref


def test_native_tables_are_exact_authority_materialization():
    tables.verify()
    header = Path(tables.__file__).with_suffix(".cuh").read_text()
    assert ref.descriptor(4, "signed-iso128").codec_id in header
    assert tables._bits(ref.CENTROIDS_4) in header
    assert tables._bits(ref.THRESHOLDS_4) in header
    assert f"0x{ref.SIGN_PAIR_NEGATIVE_MASK:016x}ull" in header


def test_changed_compiler_table_is_rejected(tmp_path):
    path = tmp_path / "tables.cuh"
    path.write_text(tables.render().replace("0xc02ee2bfu", "0xc02ee2beu"))
    with pytest.raises(ValueError, match="canonical format authority"):
        tables.verify(path)


def test_materialization_is_deterministic_and_preserves_q4_descriptor():
    assert tables.render() == tables.render()
    descriptor = ref.descriptor(4, "signed-iso128")
    assert (descriptor.group, descriptor.bits, descriptor.group_bytes, descriptor.scale_dtype,
            descriptor.norm_policy) == (128, 4, 64, "float32", "original-rms")


def test_table_module_does_not_import_accelerator_or_build_at_import(monkeypatch):
    import builtins

    original = builtins.__import__

    def checked(name, *args, **kwargs):
        assert name.split(".")[0] not in ("torch", "triton"), "table generation must remain CPU/stdlib-only"
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked)
    spec = importlib.util.spec_from_file_location("isolated_q4_tables", tables.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.render() == tables.render()


def test_split_attention_magnitudes_are_the_scaled_centroids():
    # The decode attention's `fragments` holds FP16(kSpread * centroid) of codes 8 to 15 as bytes, a code below 8 being
    # the negative of its mirror.
    source = Path(tables.__file__).with_name("ds41_sparse_attention.cu").read_text()
    spread = np.float32(re.search(r"kSpread = ([0-9.]+)f;", source)[1])
    words = re.search(r"constexpr Magnitudes m = \{\{(\w+)u, (\w+)u\}, \{(\w+)u, (\w+)u\}\};", source).groups()
    low, high = np.array([int(w, 16) for w in words], dtype="<u4").view(np.uint8).reshape(2, 8).astype(np.uint16)
    centroids = np.array(ref.CENTROIDS_4, dtype=np.float32)
    assert np.array_equal(centroids[:8], -centroids[:7:-1])
    assert np.array_equal((low | high << 8).view(np.float16), (spread * centroids[8:]).astype(np.float16))
