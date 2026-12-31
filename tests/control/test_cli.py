import subprocess
import sys

import pytest

from providerone.control.cli import main, parser


def test_root_parser_registration():
    args = parser().parse_args(["tui", "--demo", "--interval", "1"])
    assert args.command == "tui" and args.demo and args.interval == 1


@pytest.mark.parametrize("options", [["service", "list"], ["tui", "--profile", "default"]])
def test_removed_local_service_options_are_rejected(options):
    with pytest.raises(SystemExit, match="2"):
        parser().parse_args(options)


@pytest.mark.parametrize("suffix", ["svg", "html", "txt"])
def test_real_snapshot_cli(tmp_path, suffix):
    pytest.importorskip("prompt_toolkit", reason="real snapshot rendering needs the declared [tui] extra")
    pytest.importorskip("rich", reason="real snapshot rendering needs the declared [tui] extra")
    path = tmp_path / f"snapshot.{suffix}"
    assert main(["tui", "--demo", "--snapshot", str(path)]) == 0
    data = path.read_text()
    assert "PROVIDERONE" in data and "DEMO" in data
    assert "cdnjs.cloudflare" not in data


def test_monitor_import_does_not_import_tui_or_gpu():
    code = "before=set(__import__('sys').modules); import providerone.control.cli; " \
           "loaded=set(__import__('sys').modules)-before; " \
           "assert not any(n.split('.')[0] in {'rich','prompt_toolkit','torch','mlx','tokenizers'} for n in loaded)"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_tui_names_the_venv_install_for_prompt_toolkit(capsys, monkeypatch):
    import builtins

    from providerone.control import cli
    real = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        # from .app import ControlApp arrives as name "app" at level 1.
        relative_app = name == "app" and level and fromlist and "ControlApp" in fromlist
        if relative_app or name == "providerone.control.app":
            raise ImportError("No module named prompt_toolkit", name="prompt_toolkit")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert cli.main(["tui", "--demo"]) == 1
    err = capsys.readouterr().err
    assert "prompt_toolkit" in err
    assert f"{sys.executable} -m pip install 'prompt-toolkit>=3.0.51,<4'" in err


def test_missing_token_does_not_launch(capsys, monkeypatch):
    import builtins

    real = builtins.__import__

    def preflight_only(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in ("rich", "prompt_toolkit") or name in ("app", "view") and level:
            pytest.fail("optional UI imported before missing-token refusal")
        return real(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", preflight_only)
    monkeypatch.delenv("P1_TEST_NO_TOKEN", raising=False)
    assert main(["tui", "--token-env", "P1_TEST_NO_TOKEN"]) == 1
    assert "unset or empty" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["", "not-a-variable", "TOKEN NAME"])
def test_invalid_token_env_name_refuses_before_optional_ui_import(capsys, monkeypatch, name):
    import builtins

    real = builtins.__import__

    def preflight_only(module, globals=None, locals=None, fromlist=(), level=0):
        if module.split(".")[0] in ("rich", "prompt_toolkit") or module in ("app", "view") and level:
            pytest.fail("optional UI imported before invalid-token-name refusal")
        return real(module, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", preflight_only)
    assert main(["tui", "--token-env", name]) == 1
    assert "must name an environment variable" in capsys.readouterr().err
