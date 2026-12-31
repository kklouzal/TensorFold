"""The CUDA engines' tests: collected only where PyTorch sees an NVIDIA GPU (DGX Spark, in NVIDIA's container; the
SM70 tests on the V100 host). A test that reaches the build's refusal of a GPU below an extension's requirement is
reported skipped on that GPU (``pytest_runtest_makereport``)."""

import gc
import importlib.util
import os
import re
import sys

import pytest

# GLM's engines keep the MTP head beside DFlash2 here (P1_GLM_MTP=1), so both drafters stay under test
os.environ.setdefault("P1_GLM_MTP", "1")


def _cuda() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return torch.cuda.is_available()


collect_ignore_glob = [] if _cuda() else ["test_*.py"]

# providerone.cuda.build.arch_flags's refusal of a GPU below an extension's requirement (MIN_CAPABILITY, CLUSTERS),
# naming the device's capability; a child process's stderr shown through a repr escapes its apostrophe
_REFUSAL = re.compile(r"ProviderOne\\?'s CUDA kernels need compute capability (\d+)\.(\d+) or newer \([^)]*\); "
                      r"this GPU \(.*\) is (\d+)\.(\d+)")
# a traceback's exception line, in a child process's report (newlines possibly repr-escaped)
_RAISED = re.compile(r"^\s*(?:RuntimeError|ValueError): (.*?)\s*$")
_EXCEPTION_LINE = re.compile(r"^\s*[A-Za-z_][\w.]*(?:Error|Exception|Group|Interrupt|Exit): ")
# tests of the SM70 (V100) lanes: the build must accept a 7.0 GPU for them, so its refusal there is a defect
_SM70_TARGET = re.compile(r"sm70|v100|ds41|deepseek_v41")


def device_refusal(error: BaseException, capability: tuple[int, int]) -> str | None:
    """The build's refusal of this device (at ``capability``, below the refused requirement) when it is what
    ``error`` reports: raised directly or as startup's ValueError, the exception behind a pytest.raises regex
    mismatch, or the final exception of a child process's traceback in an assertion. Else None: a refusal merely
    mentioned, handled before another failure or naming another device is not this failure."""

    def refused(text):
        found = _REFUSAL.fullmatch(text)
        return (found[0] if found is not None and (int(found[3]), int(found[4])) == tuple(capability)
                and tuple(capability) < (int(found[1]), int(found[2])) else None)

    if type(error) in (RuntimeError, ValueError):
        return refused(str(error))
    if not isinstance(error, AssertionError):
        return None
    if str(error).startswith("Regex pattern did not match."):  # pytest.raises: the exception the code raised
        context = error.__context__
        return refused(str(context)) if type(context) in (RuntimeError, ValueError) else None
    raised = [line for line in re.split(r"\n|\\n", str(error)) if _EXCEPTION_LINE.match(line)]
    final = _RAISED.match(raised[-1]) if raised else None
    return refused(final[1]) if final is not None else None


# bound before any test patches it; called only once a failure names the build's refusal
_device_capability = None
if _cuda():
    import torch

    _device_capability = torch.cuda.get_device_capability


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A test whose kernels the build refuses on this GPU (tests/cuda also runs on GPUs below some extensions'
    requirement, such as V100s) is skipped, not failed. Only that refusal as the failure itself, verified against
    the actual device, outside the SM70 lanes' tests: every other failure, any failure on a GPU the build accepts and
    any refusal in an SM70 test stay failures."""

    outcome = yield
    report = outcome.get_result()
    if (report.when in ("setup", "call") and report.failed and call.excinfo is not None
            and _device_capability is not None and not _SM70_TARGET.search(item.nodeid.split("::", 1)[0])
            and _REFUSAL.search(str(report.longrepr)) is not None):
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
    """Each test leaves the process-wide PDL launch policy (``providerone.cuda.pdl.ON``) as it found it: a concurrent
    Flash Next decoder sets it at construction and each round, and every later launch of a shared kernel follows it."""

    module = sys.modules.get("providerone.cuda.pdl")
    before = module.ON if module is not None else False
    yield
    module = sys.modules.get("providerone.cuda.pdl")
    if module is not None:
        module.ON = before


@pytest.fixture(params=[False, True], ids=["bf16", "fp8"])
def fp8(request):
    """Each test that takes it once with bf16 prompts (the default) and once with --prefill-fp8."""

    from providerone.cuda import prompt_precision

    with prompt_precision.using(request.param):
        yield request.param
