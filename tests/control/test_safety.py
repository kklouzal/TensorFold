import pytest

from providerone.control.safety import ControlError, atomic_write, clean, redact


def test_snapshots_reject_symlinks(tmp_path):
    original = tmp_path / "real"
    atomic_write(original, b"x")
    target = tmp_path / "link"
    target.symlink_to(original)
    with pytest.raises(ControlError):
        atomic_write(target, b"y")
    assert original.read_bytes() == b"x"


def test_controls_and_secrets_do_not_render():
    text = 'before\x1b]52;c;c2VjcmV0\x07 after\x1b[2J\x00\u202eevil'
    assert clean(text) == "before afterevil"
    assert "[red]" in clean("[red]literal markup")
    for value in ["Authorization: Bearer sensitive", "HF_TOKEN=hf_abcdefghijklmno", 'api_key="abc xyz"']:
        assert "[REDACTED]" in redact(value)
        assert "sensitive" not in redact(value)
