"""Render terminal telemetry as literal text."""
from __future__ import annotations

import io
import json
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.resources import files
from typing import Any

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .safety import clean, redact
from .telemetry import Sample

BG = "#0a0d17"
PANEL = "#101624"
EDGE = "#29324a"
FG = "#e4ecfa"
MUTED = "#8591ad"
CYAN = "#60e1ed"
PINK = "#f27dce"
VIOLET = "#ac9aff"
GREEN = "#78e6b0"
AMBER = "#f1c784"
# A narrower header turns the ribbon into blocks, so the wordmark replaces it.
MIN_LOGO_COLUMNS = 24
WORDMARK = "TensorFold"


@dataclass
class Node:
    name: str
    endpoint: str
    sample: Sample | None = None
    rates: dict[str, float | None] = field(default_factory=dict)
    series: list[float | None] = field(default_factory=list)


@dataclass
class View:
    nodes: list[Node] = field(default_factory=list)
    selected: int = 0
    paused: bool = False
    demo: bool = False
    notice: str = "Ready."
    help: bool = False

    @property
    def node(self) -> Node | None:
        return self.nodes[self.selected % len(self.nodes)] if self.nodes else None


def use_truecolor(mode: str = "auto") -> bool:
    """24-bit logo only when the terminal says it can show it, or the flag asks for it."""
    if "NO_COLOR" in os.environ or mode in {"mono", "256"}:
        return False
    if mode == "truecolor":
        return True
    return os.environ.get("COLORTERM", "") in {"truecolor", "24bit"}


def _wordmark() -> Text:
    return Text(WORDMARK, style=f"bold {FG}", no_wrap=True, justify="center")


@lru_cache(maxsize=1)
def _logo_table() -> dict:
    return json.loads(files("tensorfold.control.assets").joinpath("logo-pixels.json").read_text("utf-8"))


def _half_blocks(image: dict) -> Text:
    """One cell, two pixel rows: upper half block, foreground on top, background underneath."""
    text = Text(no_wrap=True, overflow="crop")
    rows = image["pixels"]

    def color(pixel: list[int]) -> str:
        return "#" + "".join(f"{int(v):02x}" for v in pixel)

    for row in range(0, image["height"], 2):
        if row:
            text.append("\n")
        below = rows[row + 1]
        for top, bottom in zip(rows[row], below):
            text.append("▀", f"{color(top)} on {color(bottom)}")
    return text


def logo(columns: int, *, truecolor: bool) -> Text:
    table = _logo_table()["versions"]
    if not truecolor or columns < MIN_LOGO_COLUMNS or str(columns) not in table:
        return _wordmark()
    return _half_blocks(table[str(columns)])


def number(value: float | None, suffix: str = "", places: int = 1) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:,.{places}f}{suffix}"


def panel(content, title: str, *, border: str = EDGE, subtitle: str | None = None) -> Panel:
    return Panel(content, title=Text(title, style=f"bold {FG}"), title_align="left",
                 subtitle=Text(subtitle, style=MUTED) if subtitle else None, subtitle_align="left",
                 padding=(0, 1), border_style=border, style=f"{FG} on {PANEL}", box=box.ROUNDED)


def card(title: str, value: str, detail: str, color: str):
    return panel(Group(Text(value, style=f"bold {color}"), Text(detail, style=MUTED, overflow="ellipsis")), title)


def sparkline(values: list[float | None], width: int) -> Text:
    values = values[-width:]
    finite = [v for v in values if v is not None and math.isfinite(v)]
    top = max(finite, default=1) or 1
    output = Text(" " * max(0, width - len(values)), no_wrap=True)
    levels = "▁▂▃▄▅▆▇█"
    for value in values:
        output.append("·" if value is None else levels[min(7, int(max(0, value) / top * 7))],
                      MUTED if value is None else CYAN)
    return output


def chart(node: Node | None, width: int):
    series = node.series if node else []
    columns = max(10, width - 7)
    values = series[-columns:]
    top = max((v for v in values if v is not None), default=1) or 1
    rows = []
    for level in (3, 2, 1, 0):
        text = Text(" " * max(0, columns - len(values)), no_wrap=True)
        for value in values:
            if value is None:
                text.append("·" if level == 0 else " ", MUTED)
            else:
                h = max(0, min(4, value / top * 4))
                coverage = max(0, min(1, h - level))
                ch = " " if coverage == 0 else "▁▂▃▄▅▆▇█"[min(7, max(0, math.ceil(coverage * 8) - 1))]
                text.append(ch, CYAN if level < 2 else VIOLET)
        rows.append(text)
    rows.append(Text(f"0  {'─' * max(1, columns - 19)}  peak {number(top if values else None)}", style=MUTED))
    return panel(
        Group(*rows), "OUTPUT HISTORY",
        subtitle="decode tokens/s · the server live rate when reported · gaps = unknown")


def sidebar(view: View, width: int, *, truecolor: bool):
    # Rounded border plus one column of padding on each side.
    columns = width - 4
    mark = logo(columns, truecolor=truecolor)
    brand = Text("T E N S O R F O L D", style=f"bold {FG}", justify="center")
    label = Text("CONTROL ROOM", style=f"bold {PINK}", justify="center")
    elements: list[Any] = [Align.center(mark)]
    if "▀" in mark.plain:
        elements.append(brand)
    elements += [label, Text(""), Text(" ENDPOINTS", style=MUTED)]
    if not view.nodes:
        elements += [Text(" No endpoints", style=MUTED), Text(" Add one with --url", style=CYAN)]
    else:
        start = max(0, view.selected - 4)
        for index, node in list(enumerate(view.nodes))[start:start + 7]:
            online = node.sample is not None and node.sample.online
            color = (
                AMBER if online and node.sample.phase == "warming"
                else GREEN if online
                else MUTED)
            line = Text(" ▸ " if index == view.selected else "   ", style=PINK)
            line.append("● ", color)
            line.append(clean(node.name, 28), f"bold {FG}" if index == view.selected else MUTED)
            elements.append(line)
    return Panel(Group(*elements), box=box.ROUNDED, border_style=EDGE, style=f"{FG} on {BG}", padding=(0, 1))


def session(node: Node | None, *, compact: bool = False):
    table = Table.grid(padding=(0, 1), expand=True)
    table.add_column(style=MUTED, width=13)
    table.add_column(style=FG, overflow="fold")
    if node:
        sample = node.sample
        rows = [
            ("name", node.name),
            ("HTTP", sample.phase if sample else "not sampled"),
            ("model", sample.model if sample and sample.model else "—"),
            ("endpoint", node.endpoint),
            ("context", number(sample.context, " tokens", 0) if sample and sample.online else "—"),
            ("KV peak pool", number(sample.kv_ratio * 100, "%")
             if sample and sample.online and sample.kv_ratio is not None else "—"),
            ("draft accept", number(sample.acceptance * 100, "%")
             if sample and sample.online and sample.acceptance is not None else "—"),
            ("TTFT mean", number(sample.ttft_mean, "s", 2) if sample and sample.online else "—")]
        if compact:
            rows = [item for item in rows if item[0] in {"name", "HTTP", "model", "endpoint"}]
        for label, value in rows:
            table.add_row(Text(label), Text(redact(value, 240)))
    else:
        table.add_row("setup", "Run with --url to monitor an endpoint.")
    return panel(table, "SESSION", subtitle="acceptance / TTFT: cumulative completed requests")


def help_panel() -> Panel:
    return panel(Group(Text("KEYBOARD", style=f"bold {PINK}"), Text(""),
                       Text("j / k / ↑ / ↓     select endpoint"),
                       Text("Space             pause or resume polling"),
                       Text("? / Esc           close help"),
                       Text("q / Ctrl+C        leave the dashboard"), Text(""),
                       Text("Unknown metrics are shown as —.", style=MUTED)), "CONTROL ROOM", border=PINK)


def render(view: View, width: int, height: int, *, truecolor: bool = False) -> Layout | Panel:
    if width < 72 or height < 23:
        return panel(Group(Text("TENSORFOLD", style=f"bold {CYAN}"),
                           Text("This dashboard needs at least 72 × 23 terminal cells."),
                           Text(f"Current size: {width} × {height}. Resize, or press q to leave.")), "TERMINAL SIZE")
    root = Layout()
    root.split_column(Layout(name="header", size=3), Layout(name="body"), Layout(name="notice", size=1),
                      Layout(name="keys", size=1))
    mode = "DEMO / SIMULATED" if view.demo else "PAUSED" if view.paused else "LIVE / READ-ONLY TELEMETRY"
    title = Text(" TENSORFOLD ", style=f"bold {FG}")
    title.append("/ CONTROL", VIOLET)
    header = Table.grid(expand=True)
    header.add_column(ratio=1)
    header.add_column(justify="right")
    header.add_row(title, Text(mode + "  ", style=AMBER if view.demo or view.paused else CYAN))
    root["header"].update(Panel(header, box=box.HORIZONTALS, border_style=EDGE, style=f"on {BG}"))
    side = 34 if width >= 112 else 28
    root["body"].split_row(Layout(sidebar(view, side, truecolor=truecolor), size=side), Layout(name="main"))
    if view.help:
        root["main"].update(Align.center(help_panel(), vertical="middle"))
    else:
        node = view.node
        sample = node.sample if node else None
        usable = sample is not None and sample.online
        rates = node.rates if node else {}
        cards = Layout(size=5)
        live = sample.live if usable else {}
        decode, prefill = live.get("decode_tokens_per_second"), live.get("prefill_tokens_per_second")
        generation = decode if decode is not None else (rates.get("generation") if usable else None)
        prompt = prefill if prefill is not None else (rates.get("prompt") if usable else None)
        rate_source = ("server, live" if decode is not None else sample.sources.get("generation", "no counter")) \
            if usable else "waiting for telemetry"
        if "connections" in live:
            queue = f"{number(live['connections'], places=0)} / {number(live.get('waiting'), places=0)}"
        else:
            queue = f"{number(sample.running, places=0)} / {number(sample.waiting, places=0)}" if usable else "— / —"
        cards.split_row(Layout(card("DECODE TOK/S", number(generation), rate_source, CYAN)),
                        Layout(card("PREFILL TOK/S", number(prompt),
                                    "server, live" if prefill is not None else "completed prompt tokens", VIOLET)),
                        Layout(card("CONNECTIONS / WAIT", queue, "open requests", PINK)))
        if width >= 126:
            memory = sample.memory / 1024**3 if usable and sample.memory is not None else None
            cards.add_split(Layout(card("ACTIVE MEMORY", number(memory, " GiB"), "reported by the server", GREEN)))
        history = (
            panel(sparkline(node.series if node else [], width - side - 6), "OUTPUT HISTORY") if height < 32
            else chart(node, width - side))
        root["main"].split_column(cards, Layout(history, size=4 if height < 32 else 8),
                                  Layout(session(node, compact=height < 32)))
    sample = view.node.sample if view.node else None
    failure = sample.error if sample else ""
    warning = sample.warning if sample else ""
    line = view.notice if view.paused else failure or warning or view.notice
    root["notice"].update(Text(" " + redact(line, width - 2), style=AMBER if failure or warning else MUTED,
                              no_wrap=True, overflow="ellipsis"))
    keys = " j/k select   Space pause/resume   ? help   q quit"
    root["keys"].update(Text(keys, style=f"{CYAN} on {BG}", no_wrap=True, overflow="ellipsis"))
    return root


def console_frame(view: View, width: int, height: int, *, color: bool = True,
                  truecolor: bool | None = None, record: bool = False) -> tuple[str, Console]:
    if truecolor is None:
        truecolor = bool(color) and use_truecolor("auto")
    output = io.StringIO()
    console = Console(file=output, width=width, height=height, force_terminal=True,
                      color_system="truecolor" if color else None, record=record,
                      style=f"{FG} on {BG}", markup=False, highlight=False, legacy_windows=False)
    console.print(render(view, width, height, truecolor=bool(truecolor)), end="")
    return output.getvalue(), console
