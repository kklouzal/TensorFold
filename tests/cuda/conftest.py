"""The CUDA engines' tests: collected only where PyTorch sees an NVIDIA GPU (DGX Spark, in NVIDIA's container; the
SM70 tests on the V100 host). A test that reaches the build's refusal of a GPU below an extension's requirement is
reported skipped on that GPU (``pytest_runtest_makereport``)."""

import gc
import importlib.util
import os
import re
import sys

import pytest

# GLM's engines keep the MTP head beside DFlash2 here (TF_GLM_MTP=1), so both drafters stay under test
os.environ.setdefault("TF_GLM_MTP", "1")


def _cuda() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return torch.cuda.is_available()


collect_ignore_glob = [] if _cuda() else ["test_*.py"]

# tensorfold.cuda.build.arch_flags's refusal of a GPU below an extension's requirement (MIN_CAPABILITY, CLUSTERS);
# a child process's stderr shown through a repr escapes its apostrophe
_REFUSAL = re.compile(r"TensorFold\\?'s CUDA kernels need compute capability (\d+)\.(\d+) or newer")


def device_refusal(error: BaseException, capability: tuple[int, int]) -> str | None:
    """The build's refusal of a device at ``capability`` anywhere in ``error``'s chain (raised here, re-raised as
    startup's ValueError, behind a pytest.raises mismatch or reported by a child process), when that device is
    below the refused requirement; else None."""

    seen, stack = set(), [error]
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        found = _REFUSAL.search(str(item))
        if found is not None and tuple(capability) < (int(found[1]), int(found[2])):
            return found[0]
        stack += [item.__cause__, item.__context__, *getattr(item, "exceptions", ())]
    return None


# bound before any test patches it; called only once a failure names the build's refusal
_device_capability = None
if _cuda():
    import torch

    _device_capability = torch.cuda.get_device_capability


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A test whose kernels the build refuses on this GPU (tests/cuda also runs on GPUs below some extensions'
    requirement, such as V100s) is skipped, not failed. Only that refusal, verified against the actual device:
    every other failure, and any failure on a GPU the build accepts, stays a failure."""

    outcome = yield
    report = outcome.get_result()
    if (report.when in ("setup", "call") and report.failed and call.excinfo is not None
            and _device_capability is not None and _REFUSAL.search(str(report.longrepr)) is not None):
        try:
            capability = _device_capability()
        except Exception:  # noqa: BLE001 - no verified device capability: the failure stands
            return
        reason = device_refusal(call.excinfo.value, capability)
        if reason is not None:
            report.outcome = "skipped"
            report.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: the build refuses this GPU: {reason}")


@pytest.fixture(autouse=True, scope="module")
def _give_back_gpu_memory():
    """After each module: free its tensors and torch's cached blocks, so the next engine admits as a fresh process."""

    yield
    if not _cuda():
        return
    import torch

    if torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _pdl_policy():
    """Each test leaves the process-wide PDL launch policy (``tensorfold.cuda.pdl.ON``) as it found it: a concurrent
    Flash Next decoder sets it at construction and each round, and every later launch of a shared kernel follows it."""

    module = sys.modules.get("tensorfold.cuda.pdl")
    before = module.ON if module is not None else False
    yield
    module = sys.modules.get("tensorfold.cuda.pdl")
    if module is not None:
        module.ON = before


@pytest.fixture(params=[False, True], ids=["bf16", "fp8"])
def fp8(request):
    """Each test that takes it once with bf16 prompts (the default) and once with --prefill-fp8."""

    from tensorfold.cuda import prompt_precision

    with prompt_precision.using(request.param):
        yield request.param
