"""Keyboard-driven monitor, with HTTP polling off the terminal event loop."""
from __future__ import annotations

import asyncio
import os

from prompt_toolkit.application import Application
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout as TerminalLayout
from prompt_toolkit.layout import Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.output import ColorDepth

from .demo import demo_view
from .safety import ControlError, redact
from .telemetry import Client, Rates
from .view import Node, View, console_frame, use_truecolor


class ControlApp:
    def __init__(self, *, urls: list[str] | None = None, demo: bool = False, interval: float = 1,
                 token: str | None = None, color: str = "auto", input=None, output=None):
        if not 0.5 <= interval <= 30:
            raise ControlError("poll interval must be 0.5 through 30 seconds")
        self.interval = interval
        self.color = color
        self.clients = [] if demo else [Client(url, token, timeout=min(2, interval)) for url in urls or ()]
        self.view = demo_view() if demo else View([
            Node(f"remote:{index}", client.endpoint) for index, client in enumerate(self.clients, 1)
        ])
        self.rates: dict[str, Rates] = {}
        self.tick = 0
        control = FormattedTextControl(self._text, focusable=True, show_cursor=False)
        depth = ColorDepth.DEPTH_24_BIT if use_truecolor(color) else {
            "256": ColorDepth.DEPTH_8_BIT, "mono": ColorDepth.DEPTH_1_BIT}.get(color)
        self.application: Application = Application(
            layout=TerminalLayout(Window(control, wrap_lines=False, always_hide_cursor=True)),
            full_screen=True, key_bindings=self._bindings(), color_depth=depth,
            input=input, output=output, min_redraw_interval=0.1,
            erase_when_done=True, mouse_support=False,
        )

    def _text(self):
        size = self.application.output.get_size()
        frame, _ = console_frame(self.view, size.columns, size.rows,
                                 color=self.color != "mono" and "NO_COLOR" not in os.environ,
                                 truecolor=use_truecolor(self.color))
        return ANSI(frame)

    async def refresh(self) -> None:
        if self.view.paused:
            return
        if self.view.demo:
            self.tick += 1
            self.view.nodes[0] = demo_view(self.tick).nodes[0]
            return
        node = self.view.node
        if node is None:
            return
        client = self.clients[self.view.selected]
        rates = self.rates.setdefault(node.name, Rates(max_gap=max(8, self.interval * 4)))
        sample = await asyncio.to_thread(client.sample)
        # Pausing drops the previous baselines, including any sample still in flight.
        if self.rates.get(node.name) is not rates:
            return
        node.sample = sample
        node.rates = rates.update(sample)
        live = sample.live.get("decode_tokens_per_second") if sample.online else None
        node.series = (node.series + [live if live is not None else node.rates.get("generation")])[-120:]

    async def _poll(self) -> None:
        while True:
            try:
                await self.refresh()
            except (ControlError, OSError, ValueError) as exc:
                self.view.notice = redact(str(exc), 400)
            self.application.invalidate()
            await asyncio.sleep(self.interval)

    async def run_async(self) -> None:
        def start() -> None:
            self.application.create_background_task(self._poll())
        await self.application.run_async(pre_run=start)

    def run(self) -> None:
        asyncio.run(self.run_async())

    def _bindings(self) -> KeyBindings:
        keys = KeyBindings()
        normal = Condition(lambda: not self.view.help)

        @keys.add("q")
        @keys.add("c-c")
        def quit_(event):
            self.application.exit()

        @keys.add("escape")
        def escape(event):
            self.view.help = False
            self.application.invalidate()

        def choose(step: int) -> None:
            if self.view.nodes:
                self.view.selected = (self.view.selected + step) % len(self.view.nodes)
                self.application.invalidate()

        @keys.add("down", filter=normal)
        @keys.add("j", filter=normal)
        def down(event):
            choose(1)

        @keys.add("up", filter=normal)
        @keys.add("k", filter=normal)
        def up(event):
            choose(-1)

        @keys.add("?")
        def help_(event):
            self.view.help = not self.view.help
            self.application.invalidate()

        @keys.add(" ", filter=normal)
        def pause(event):
            self.view.paused = not self.view.paused
            self.view.notice = "Monitoring paused." if self.view.paused else "Monitoring resumed."
            self.rates.clear()
            self.application.invalidate()

        return keys
