"""Register the monitoring CLI without importing optional terminal dependencies."""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from . import __version__
from .safety import ControlError, absolute, redact


def register(commands) -> None:
    tui = commands.add_parser("tui", help="ProviderOne terminal control room (install the tui extra)")
    tui.add_argument("--url", action="append", default=[], help="read-only HTTP(S) endpoint; repeat for more")
    tui.add_argument("--token-env", help="environment variable with API token, never saved or put in URLs")
    tui.add_argument("--interval", type=float, default=1, help="poll interval in seconds, 0.5–30")
    tui.add_argument("--color", choices=("auto", "truecolor", "256", "mono"), default="auto")
    tui.add_argument("--demo", action="store_true", help="simulated preview without network requests")
    tui.add_argument("--snapshot", type=Path, help="write one .svg/.html/.txt frame instead of opening a terminal")
    tui.add_argument("--width", type=int, default=144, help="snapshot width")
    tui.add_argument("--height", type=int, default=42, help="snapshot height")
    tui.set_defaults(func=cmd_tui)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="providerone-control",
        description="ProviderOne terminal monitoring")
    result.add_argument("--version", action="version", version=__version__)
    register(result.add_subparsers(dest="command", required=True))
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return int(args.func(args) or 0)


def _tui_install(missing: str) -> str:
    spec = {"prompt_toolkit": "prompt-toolkit>=3.0.51,<4", "rich": "rich>=14,<16"}.get(
        missing, "prompt-toolkit>=3.0.51,<4")
    return f"{sys.executable} -m pip install '{spec}'"


def cmd_tui(args) -> int:
    try:
        token = None
        if args.token_env is not None:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.token_env):
                raise ControlError("--token-env must name an environment variable")
            token = os.environ.get(args.token_env)
            if not token:
                raise ControlError("the requested token environment variable is unset or empty")
    except ControlError as exc:
        print("providerone tui: " + redact(str(exc)), file=sys.stderr)
        return 1
    try:
        from .app import ControlApp
        from .view import console_frame, use_truecolor
    except ImportError as exc:
        missing = (exc.name or "prompt_toolkit").split(".", 1)[0]
        print(f"providerone tui needs {missing}.", file=sys.stderr)
        print(_tui_install(missing), file=sys.stderr)
        return 1
    try:
        terminal_options = {}
        if args.snapshot:
            from prompt_toolkit.input import DummyInput
            from prompt_toolkit.output import DummyOutput
            terminal_options = {"input": DummyInput(), "output": DummyOutput()}
        app = ControlApp(urls=args.url, demo=args.demo, interval=args.interval,
                         token=token, color=args.color, **terminal_options)
        if args.snapshot:
            if not 72 <= args.width <= 240 or not 23 <= args.height <= 100:
                raise ControlError("snapshot dimensions must be 72–240 by 23–100")
            if not args.demo:
                import asyncio
                asyncio.run(app.refresh())
            _, console = console_frame(app.view, args.width, args.height, record=True,
                                       color=args.color != "mono", truecolor=use_truecolor(args.color))
            suffix = args.snapshot.suffix.lower()
            if suffix == ".svg":
                from rich.terminal_theme import TerminalTheme
                theme = TerminalTheme((10, 13, 23), (228, 236, 250), [(10, 13, 23)] * 8)
                data = console.export_svg(
                    title="ProviderOne / Control Room" + (" · DEMO" if args.demo else ""),
                    theme=theme)
                # No network fonts/assets: previews should open entirely offline.
                data = re.sub(r"@font-face\s*\{.*?\}", "", data, flags=re.DOTALL)
                data = data.replace("Fira Code, monospace", "DejaVu Sans Mono, monospace")
            elif suffix == ".html":
                data = console.export_html()
            elif suffix == ".txt":
                data = console.export_text()
            else:
                raise ControlError("snapshot must end in .svg, .html or .txt")
            from .safety import atomic_write
            atomic_write(absolute(args.snapshot), data.encode())
            print(f"Saved {args.snapshot}")
            return 0
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise ControlError(
                "interactive TUI needs a terminal; "
                "use --demo --snapshot preview.svg for an offline preview")
        app.run()
        return 0
    except (ControlError, OSError, ValueError) as exc:
        print("providerone tui: " + redact(str(exc)), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
