"""CPU geometry adapter for the sampled Gemma and DSpark integration tests."""

import pytest


@pytest.fixture(name="cpu_effective_rows")
def effective_rows_on_cpu(monkeypatch):
    from providerone.cuda import sampling

    def cpu_metadata(logits, positions, policy):
        assert not logits.is_cuda and logits.ndim == 2 and logits.shape[0] == len(positions)
        sampling.validate_policy(positions, policy)

    # Keep the real sampler and policy validation, replacing only its CUDA geometry check.
    monkeypatch.setattr(sampling, "validate_rows", cpu_metadata)
