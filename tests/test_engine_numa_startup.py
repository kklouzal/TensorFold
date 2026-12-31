"""Worker placement is verified during startup, outside inference hot paths."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from providerone.families.qwen4_exp.cuda.engine import FlashNextEngine


@pytest.fixture
def env(monkeypatch):
    for name in ('PROVIDERONE_NUMA_PLAN', 'PROVIDERONE_NUMA_PLAN_SHA256', 'PROVIDERONE_NUMA_RANK',
                 'PROVIDERONE_RANK_NUMA_NODE'):
        monkeypatch.delenv(name, raising=False)


def test_legacy_launch_without_numa_authority_does_not_touch_cuda(env):
    obj = object.__new__(FlashNextEngine)
    obj._verify_numa_placement('post-cuda', NS(), expected_rank=0)
    assert not hasattr(obj, '_numa_placement')


@pytest.mark.parametrize('stage', ['post-cuda', 'ready'])
def test_enforced_worker_proof_is_recorded_only_for_the_actual_engine_rank(env, monkeypatch, stage):
    from providerone.cuda import rank_placement
    monkeypatch.setenv('PROVIDERONE_NUMA_PLAN', '/operator/numa/plan.json')
    calls = []
    record = {'rank': 3, 'stage': stage}
    monkeypatch.setattr(rank_placement, 'verify_worker_from_env',
        lambda module, device, **kw: calls.append((module, device, kw)) or record)
    runtime = NS(device=lambda kind, index: (kind, index), cuda=NS(current_device=lambda: 0))
    obj = object.__new__(FlashNextEngine)
    obj._verify_numa_placement(stage, runtime, expected_rank=3)
    assert calls == [(runtime, ('cuda', 0), {'stage': stage})]
    assert obj._numa_placement[stage] is record
    with pytest.raises(ValueError, match='actual Engine rank'):
        obj._verify_numa_placement(stage, runtime, expected_rank=4)
    assert obj._numa_placement == {stage: record}


def test_policy_failures_propagate_without_publishing_success(env, monkeypatch):
    from providerone.cuda import rank_placement
    monkeypatch.setenv('PROVIDERONE_NUMA_RANK', '0')
    error = PermissionError('NUMA policy unavailable')
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(rank_placement, 'verify_worker_from_env', fail)
    obj = object.__new__(FlashNextEngine)
    runtime = NS(device=lambda *a: 'cuda:0', cuda=NS(current_device=lambda: 0))
    with pytest.raises(PermissionError) as caught:
        obj._verify_numa_placement('post-cuda', runtime, expected_rank=0)
    assert caught.value is error and not hasattr(obj, '_numa_placement')


def test_real_startup_places_post_cuda_check_before_native_preparation_and_ready_before_return():
    source = Path(__file__).resolve().parents[1]/'src/providerone/families/qwen4_exp/cuda/engine.py'
    text = source.read_text()
    assert text.index('torch.cuda.set_device(0)') < text.index('self._verify_numa_placement("post-cuda"') < text.index('self._triton_driver_preparation = prepare_driver')
    tree = ast.parse(text)
    constructor = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '__init__')
    calls = [node for node in ast.walk(constructor) if isinstance(node, ast.Call)]
    initialize = next(node for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == '_initialize')
    ready = next(node for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == '_verify_numa_placement')
    assert initialize.lineno < ready.lineno


def _bind_calls(monkeypatch, discovered):
    from providerone.cuda import numa_memory
    calls = []
    def configure(device):
        calls.append(('configure', device))
        if isinstance(discovered, BaseException):
            raise discovered
        return discovered
    monkeypatch.setattr(numa_memory, 'configure_gpu_numa', configure)
    monkeypatch.setattr(numa_memory, 'bind_process_to_placement', lambda placement: calls.append(('bind', placement)))
    return calls


@pytest.mark.parametrize('name', ['PROVIDERONE_NUMA_PLAN', 'PROVIDERONE_NUMA_PLAN_SHA256', 'PROVIDERONE_NUMA_RANK',
                                  'PROVIDERONE_RANK_NUMA_NODE'])
def test_rank_binding_defers_to_a_sealed_plan_or_pre_exec_bind_and_skips_single_rank(env, monkeypatch, name):
    from providerone.cuda.numa_memory import bind_rank_to_gpu_node
    calls = _bind_calls(monkeypatch, NS(cpus=(0,), pci_bus_id='0000:1a:00.0', node=0))
    assert bind_rank_to_gpu_node(1) is None
    monkeypatch.setenv(name, 'x')
    assert bind_rank_to_gpu_node(8) is None
    assert calls == []


def test_rank_binding_binds_observed_node_and_logs_unobservable_topology(env, monkeypatch, capsys):
    from providerone.cuda.numa_memory import bind_rank_to_gpu_node
    placement = NS(cpus=(0, 1), pci_bus_id='0000:1a:00.0', node=0)
    calls = _bind_calls(monkeypatch, placement)
    assert bind_rank_to_gpu_node(8) is placement
    assert calls == [('configure', 0), ('bind', placement)]
    assert 'NUMA node 0 (2 CPUs)' in capsys.readouterr().out
    calls = _bind_calls(monkeypatch, RuntimeError('GPU has no observable online host NUMA node'))
    assert bind_rank_to_gpu_node(8) is None
    assert calls == [('configure', 0)]
    assert 'left unbound' in capsys.readouterr().out


def test_rank_binding_affinity_faults_propagate(env, monkeypatch):
    from providerone.cuda import numa_memory
    monkeypatch.setattr(numa_memory, 'configure_gpu_numa', lambda device: NS(cpus=(0,), pci_bus_id='b', node=0))
    def refuse(placement):
        raise OSError(22, 'Invalid argument')
    monkeypatch.setattr(numa_memory, 'bind_process_to_placement', refuse)
    from providerone.cuda.numa_memory import bind_rank_to_gpu_node
    with pytest.raises(OSError):
        bind_rank_to_gpu_node(8)


@pytest.mark.parametrize('family, before, after', [
    ('qwen4_exp', 'torch.cuda.set_device(0)', 'if sm70 and self._owned_expert_requested'),
    ('deepseek_v4', 'torch.cuda.set_device(0)', 'prebuild = Prebuild(clock)'),
])
def test_engines_bind_rank_threads_after_selecting_the_device_and_before_helper_threads(family, before, after):
    text = (Path(__file__).resolve().parents[1]/f'src/providerone/families/{family}/cuda/engine.py').read_text()
    assert text.count('bind_rank_to_gpu_node(tp)') == 1
    assert text.index(before) < text.index('bind_rank_to_gpu_node(tp)') < text.index(after)


class _Exec(Exception):
    pass


def _exec_calls(monkeypatch, discovered):
    from providerone.cuda import numa_memory
    calls = []

    def discover(gpu_uuid):
        calls.append(('discover', gpu_uuid))
        if isinstance(discovered, Exception):
            raise discovered
        return discovered

    def execvp(path, argv):
        calls.append(('exec', path, argv, numa_memory.os.environ.get(numa_memory.RANK_NODE_ENV)))
        raise _Exec

    # exec_rank_on_gpu_node sets RANK_NODE_ENV in os.environ; record its absence so the test process gets it back.
    monkeypatch.setenv(numa_memory.RANK_NODE_ENV, '')
    monkeypatch.delenv(numa_memory.RANK_NODE_ENV)
    monkeypatch.setattr(numa_memory, '_driver_gpu_uuid', lambda: 'uuid-of-device-0')
    monkeypatch.setattr(numa_memory, 'discover_gpu_uuid', discover)
    monkeypatch.setattr(numa_memory.os, 'sched_setaffinity', lambda pid, cpus: calls.append(('affinity', pid, cpus)))
    monkeypatch.setattr(numa_memory.os, 'execvp', execvp)
    return numa_memory, calls


def test_pre_exec_rank_bind_sets_the_mask_before_exec_and_marks_the_rank(env, monkeypatch, capsys):
    placement = NS(cpus=(16, 17), pci_bus_id='0000:88:00.0', node=1)
    numa_memory, calls = _exec_calls(monkeypatch, placement)
    with pytest.raises(_Exec):
        numa_memory.exec_rank_on_gpu_node(['/py', '-m', 'providerone', 'serve'])
    assert calls == [('discover', 'uuid-of-device-0'), ('affinity', 0, (16, 17)),
                     ('exec', '/py', ['/py', '-m', 'providerone', 'serve'], '1')]
    assert 'NUMA node 1 (2 CPUs) before start' in capsys.readouterr().out


def test_pre_exec_rank_bind_runs_the_rank_unbound_when_topology_is_unobservable(env, monkeypatch, capsys):
    numa_memory, calls = _exec_calls(monkeypatch, OSError('libcuda.so.1: cannot open shared object file'))
    with pytest.raises(_Exec):
        numa_memory.exec_rank_on_gpu_node(['/py', 'rank'])
    assert calls == [('discover', 'uuid-of-device-0'), ('exec', '/py', ['/py', 'rank'], None)]
    assert 'left unbound' in capsys.readouterr().out


def test_pre_exec_rank_bind_really_execs_the_command(tmp_path):
    import os
    import subprocess
    import sys
    src = Path(__file__).parents[1] / 'src'
    env = {k: v for k, v in os.environ.items() if k != 'PROVIDERONE_RANK_NUMA_NODE'}
    env['PYTHONPATH'] = str(src) + os.pathsep + env.get('PYTHONPATH', '')
    probe = 'import os,sys; print("exec", sys.argv[1], os.environ.get("PROVIDERONE_RANK_NUMA_NODE") is not None)'
    done = subprocess.run([sys.executable, '-m', 'providerone.cuda.numa_memory', '--', sys.executable, '-c', probe, 'ok'],
                          env=env, capture_output=True, text=True, timeout=60, check=True)
    lines = done.stdout.splitlines()
    assert lines[-1] in ('exec ok True', 'exec ok False')
    assert ('before start' in done.stdout) == (lines[-1] == 'exec ok True')
    usage = subprocess.run([sys.executable, '-m', 'providerone.cuda.numa_memory', sys.executable], env=env,
                           capture_output=True, text=True, timeout=60, check=False)
    assert usage.returncode != 0 and 'usage' in usage.stderr


def test_launcher_starts_every_rank_through_the_pre_exec_bind(monkeypatch):
    from tools import launch_cuda_tp
    calls = []
    monkeypatch.setattr(launch_cuda_tp, 'supervise', lambda commands, environments, **kw: calls.append(commands) or 0)
    assert launch_cuda_tp.main(['--gpus', '0,1,2,3', '--', 'MODEL'], _command_prefix=['python', 'worker.py']) == 0
    assert len(calls[0]) == 4
    for command in calls[0]:
        assert tuple(command[:4]) == launch_cuda_tp.RANK_NUMA_EXEC == (
            launch_cuda_tp.sys.executable, '-m', 'providerone.cuda.numa_memory', '--')
        assert command[4:7] == ['python', 'worker.py', 'MODEL']


def test_ds41_profile_places_every_rank_as_the_production_launcher(monkeypatch):
    import sys

    from tools import ds41_profile, launch_cuda_tp
    seen = []
    monkeypatch.setattr(launch_cuda_tp, 'supervise', lambda commands, environments, **kw: seen.append(environments) or 0)
    devices = [str(rank) for rank in range(8)]
    assert launch_cuda_tp.main(['--gpus', ','.join(devices), '--', 'MODEL'], _command_prefix=['worker']) == 0
    production = {int(env['CUDA_VISIBLE_DEVICES']): env for env in seen[0]}
    for rank in range(8):
        command, env = ds41_profile.rank_launch(rank, ['MODEL', 'OUT'])
        assert tuple(command[:4]) == launch_cuda_tp.RANK_NUMA_EXEC
        assert command[4:] == [sys.executable, ds41_profile.__file__, '--rank', str(rank), 'MODEL', 'OUT']
        assert env['CUDA_VISIBLE_DEVICES'] == production[rank]['CUDA_VISIBLE_DEVICES'] == devices[rank]


def test_ds41_profile_script_imports_the_launcher_prefix():
    import os
    import subprocess
    import sys
    root = Path(__file__).parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
    done = subprocess.run([sys.executable, str(root / 'tools' / 'ds41_profile.py'), '--help'], env=env,
                          capture_output=True, text=True, timeout=60, check=True)
    assert '--corpus' in done.stdout
