"""Draws a task's window tree as text, top-down, the way one would draw it on a whiteboard.

ACES turns the windows of a task config into a tree rooted at the trigger. Each node is a window boundary
(``gap.end``), reached from its parent by a time offset (``+24h``) or by the next or previous event of a
predicate (``→ next discharge``). Each edge is labeled with that step and, when the edge is a whole task
window, with the window's constraints and label. The index time is marked on its node.

The ``aces-tree`` command prints the tree of a task config:

    aces-tree path/to/task.yaml
"""

import argparse
import dataclasses
from datetime import timedelta
from pathlib import Path

from bigtree import Node

from .config import TaskExtractorConfig
from .types import END_OF_RECORD_KEY, START_OF_RECORD_KEY, TemporalWindowBounds, ToEventWindowBounds

TRIGGER = "trigger"


def format_timedelta(delta: timedelta) -> str:
    """Formats a window length compactly, with its sign: hours below two days, days from there.

    Examples:
        >>> format_timedelta(timedelta(hours=24))
        '+24h'
        >>> format_timedelta(timedelta(days=30))
        '+30d'
        >>> format_timedelta(-timedelta(days=365))
        '-365d'
        >>> format_timedelta(timedelta(days=2, hours=3, minutes=30))
        '+2d3h30m'
        >>> format_timedelta(timedelta(seconds=90))
        '+1m30s'
        >>> format_timedelta(timedelta(0))
        '+0s'
    """
    sign = "-" if delta < timedelta(0) else "+"
    seconds = int(abs(delta).total_seconds())
    days, seconds = divmod(seconds, 86400)
    if days < 2:
        days, seconds = 0, seconds + days * 86400
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    parts = [f"{v}{unit}" for v, unit in [(days, "d"), (hours, "h"), (minutes, "m"), (seconds, "s")] if v]
    return sign + ("".join(parts) or "0s")


def format_endpoint(endpoint_expr: TemporalWindowBounds | ToEventWindowBounds) -> str:
    """Describes how a node is reached from its parent.

    Examples:
        >>> format_endpoint(TemporalWindowBounds(False, timedelta(days=1), True))
        '+24h'
        >>> format_endpoint(ToEventWindowBounds(False, "discharge", True))
        '→ next discharge'
        >>> format_endpoint(ToEventWindowBounds(True, "-admission", True))
        '← previous admission'
        >>> format_endpoint(ToEventWindowBounds(True, "-_RECORD_START", True))
        '← record start'
        >>> format_endpoint(ToEventWindowBounds(True, "_RECORD_END", True))
        '→ record end'
        >>> format_endpoint(ToEventWindowBounds(True, "discharge", True, timedelta(hours=-2)))
        '→ next discharge -2h'
    """
    if isinstance(endpoint_expr, TemporalWindowBounds):
        return format_timedelta(endpoint_expr.window_size)

    event = endpoint_expr.end_event
    if event.lstrip("-") == START_OF_RECORD_KEY:
        text = "← record start"
    elif event == END_OF_RECORD_KEY:
        text = "→ record end"
    elif event.startswith("-"):
        text = f"← previous {event[1:]}"
    else:
        text = f"→ next {event}"
    if endpoint_expr.offset:
        text += f" {format_timedelta(endpoint_expr.offset)}"
    return text


def format_constraint(predicate: str, bounds: tuple[int | None, int | None]) -> str:
    """Describes a predicate count constraint. Counts are never negative, so no lower bound means 0.

    Examples:
        >>> format_constraint("_ANY_EVENT", (10, None))
        '_ANY_EVENT ≥ 10'
        >>> format_constraint("admission", (None, 0))
        'admission = 0'
        >>> format_constraint("lab", (None, 3))
        'lab ≤ 3'
        >>> format_constraint("lab", (2, 5))
        'lab 2-5'
        >>> format_constraint("lab", (1, 1))
        'lab = 1'
    """
    low, high = bounds
    low = low or 0
    if high is None:
        return f"{predicate} ≥ {low}"
    if low == high:
        return f"{predicate} = {high}"
    if low == 0:
        return f"{predicate} ≤ {high}"
    return f"{predicate} {low}-{high}"


def window_closing_node(cfg: TaskExtractorConfig, window: str) -> str:
    """The tree node whose edge from its parent spans the whole ``window``.

    A window hangs from the event it references by its ``root_node`` boundary; the other boundary is the
    node below it, and the edge between them is the window itself. The edge into the root boundary only
    connects the window to the rest of the tree.

    Examples:
        >>> from .config import PlainPredicateConfig, WindowConfig, EventConfig
        >>> cfg = TaskExtractorConfig(
        ...     predicates={"A": PlainPredicateConfig("A")},
        ...     trigger=EventConfig("A"),
        ...     windows={
        ...         "input": WindowConfig(None, "trigger + 1d", True, True),
        ...         "target": WindowConfig("trigger", "start + 1d", False, True, label="A"),
        ...     },
        ... )
        >>> window_closing_node(cfg, "input")
        'input.start'
        >>> window_closing_node(cfg, "target")
        'target.end'
    """
    return f"{window}.{'end' if cfg.windows[window].root_node == 'start' else 'start'}"


def boundary_node(cfg: TaskExtractorConfig, window: str, boundary: str) -> str:
    """The tree node at the ``start`` or ``end`` of ``window``.

    A boundary that coincides with the event its window references (``start: gap.end``) has no node of its
    own; it is the node of that event.

    Examples:
        >>> from .config import PlainPredicateConfig, WindowConfig, EventConfig
        >>> cfg = TaskExtractorConfig(
        ...     predicates={"A": PlainPredicateConfig("A")},
        ...     trigger=EventConfig("A"),
        ...     windows={
        ...         "gap": WindowConfig("trigger", "start + 1d", False, True),
        ...         "target": WindowConfig("gap.end", "start + 1d", False, True),
        ...     },
        ... )
        >>> boundary_node(cfg, "target", "start")
        'gap.end'
        >>> boundary_node(cfg, "gap", "start")
        'trigger'
        >>> boundary_node(cfg, "target", "end")
        'target.end'
    """
    node = f"{window}.{boundary}"
    while node not in cfg.window_nodes:
        window = node.split(".")[0]
        node = ".".join(cfg.windows[window].referenced_event)
    return node


@dataclasses.dataclass
class _Block:
    """A rendered subtree: its text lines, and the column its root's connector runs through."""

    lines: list[str]
    anchor: int

    @property
    def width(self) -> int:
        return max(len(line) for line in self.lines)


def _centered(texts: list[str], anchor: int) -> list[str]:
    return [" " * (anchor - len(t) // 2) + t for t in texts]


def _layout(label: list[str], children: list[_Block], gap: int = 3) -> _Block:
    """Draws ``label`` above its ``children`` blocks, which sit side by side and hang from one connector.

    Examples:
        >>> def show(block):
        ...     for line in block.lines:
        ...         print(line.rstrip())
        >>> leaf = _layout(["leaf"], [])
        >>> show(_layout(["root"], [leaf, leaf, leaf]))
                root
          ┌──────┼──────┐
         leaf   leaf   leaf
        >>> show(_layout(["a long root label"], [leaf, leaf]))
        a long root label
             ┌──┴───┐
            leaf   leaf
        >>> show(_layout(["root"], [_layout(["only"], [])]))
        root
        only
    """
    if not children:
        anchor = max(len(t) // 2 for t in label)
        return _Block(_centered(label, anchor), anchor)

    offsets, x = [], 0
    for child in children:
        offsets.append(x)
        x += child.width + gap
    anchors = [o + c.anchor for o, c in zip(offsets, children, strict=True)]
    height = max(len(c.lines) for c in children)
    body = [
        (" " * gap).join((c.lines[i] if i < len(c.lines) else "").ljust(c.width) for c in children)
        for i in range(height)
    ]

    connector = []
    anchor = (anchors[0] + anchors[-1]) // 2
    if len(children) > 1:
        row = [" "] * (anchors[-1] + 1)
        for i in range(anchors[0], anchors[-1] + 1):
            row[i] = "─"
        for a in anchors[1:-1]:
            row[a] = "┬"
        row[anchors[0]], row[anchors[-1]] = "┌", "┐"
        row[anchor] = "┼" if row[anchor] == "┬" else "┴"
        connector = ["".join(row)]

    shift = max(0, max(len(t) // 2 for t in label) - anchor)
    rows = [" " * shift + r for r in connector + body]
    return _Block(_centered(label, anchor + shift) + rows, anchor + shift)


def render_task_tree(cfg: TaskExtractorConfig) -> str:
    """Draws the window tree of a task config top-down, with what each edge checks written along it.

    The trigger is the root. Each node is a window boundary, and each edge is labeled with how its node is
    reached from its parent (an offset or the next or previous event of a predicate). When the edge is a
    whole task window, the window's name, constraints, and label follow on the edge. Edges with no window
    name only connect a window to the tree, and carry no constraints. The index time is marked on its node.

    Examples:
        >>> from .config import PlainPredicateConfig, WindowConfig, EventConfig
        >>> cfg = TaskExtractorConfig(
        ...     predicates={
        ...         "admission": PlainPredicateConfig("ADMISSION"),
        ...         "discharge": PlainPredicateConfig("DISCHARGE"),
        ...         "dx_xyz": PlainPredicateConfig("DX//XYZ"),
        ...     },
        ...     trigger=EventConfig("admission"),
        ...     windows={
        ...         "input": WindowConfig(
        ...             None, "trigger + 24h", True, True, has={"_ANY_EVENT": "(10, None)"}
        ...         ),
        ...         "gap": WindowConfig(
        ...             "trigger", "start + 24h", False, True,
        ...             has={"admission": "(None, 0)", "discharge": "(None, 0)"},
        ...         ),
        ...         "hosp_stay": WindowConfig(
        ...             "gap.end", "start -> discharge", False, True,
        ...             has={"dx_xyz": "(1, None)"}, index_timestamp="end",
        ...         ),
        ...         "target": WindowConfig("hosp_stay.end", "start + 30d", False, True, label="admission"),
        ...     },
        ...     index_timestamp_window="hosp_stay",
        ...     label_window="target",
        ... )
        >>> print(render_task_tree(cfg))
        trigger: admission
             ┌───────────────┴────────────────┐
             │ +24h                           │ +24h
         input.end                            │ gap: admission = 0
             │ ← record start                 │      discharge = 0
             │ input: _ANY_EVENT ≥ 10      gap.end
        input.start                           │ → next discharge
                                              │ hosp_stay: dx_xyz ≥ 1
                                        hosp_stay.end
                                        (index time)
                                              │ +30d
                                              │ target: label = admission
                                         target.end

        Triggers on a grid say so, and a window with nothing to check still names itself:

        >>> cfg = TaskExtractorConfig(
        ...     predicates={
        ...         "icu_in": PlainPredicateConfig("ICU_IN"), "icu_out": PlainPredicateConfig("ICU_OUT")
        ...     },
        ...     trigger=EventConfig("icu_in", every="2h", until="icu_out"),
        ...     windows={"stay": WindowConfig("end <- icu_in", "trigger", True, True, index_timestamp="end")},
        ...     index_timestamp_window="stay",
        ... )
        >>> print(render_task_tree(cfg))
        trigger: icu_in every 2h until icu_out
                     (index time)
                           │ ← previous icu_in
                           │ stay
                      stay.start
    """
    trigger = cfg.trigger.predicate
    if cfg.trigger.every:
        trigger += f" every {cfg.trigger.every}"
        if cfg.trigger.until:
            trigger += f" until {cfg.trigger.until}"

    closes = {window_closing_node(cfg, w): w for w in cfg.windows}
    index_node = None
    if cfg.index_timestamp_window:
        window = cfg.index_timestamp_window
        index_node = boundary_node(cfg, window, cfg.windows[window].index_timestamp)

    def node_label(node: Node, name: str) -> list[str]:
        return [name, "(index time)"] if node.node_name == index_node else [name]

    def edge_label(node: Node) -> list[str]:
        lines = [format_endpoint(node.endpoint_expr)]
        if node.node_name in closes:
            window = closes[node.node_name]
            checks = [format_constraint(p, b) for p, b in node.constraints.items()]
            if window == cfg.label_window:
                checks.append(f"label = {cfg.windows[window].label}")
            head = f"{window}: "
            lines += [head + c if i == 0 else " " * len(head) + c for i, c in enumerate(checks)] or [window]
        return lines

    def render(node: Node, name: str) -> _Block:
        children = []
        for child in node.children:
            block = render(child, child.node_name)
            edge = [" " * block.anchor + "│ " + line for line in edge_label(child)]
            children.append(_Block(edge + block.lines, block.anchor))
        return _layout(node_label(node, name), children)

    lines = render(cfg.window_tree, f"{TRIGGER}: {trigger}").lines
    return "\n".join(line.rstrip() for line in lines)


def main(argv: list[str] | None = None) -> None:
    """Prints the window tree of a task config (the ``aces-tree`` command).

    Examples:
        >>> import tempfile
        >>> with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        ...     _ = f.write('''
        ... predicates:
        ...   admission: {code: ADMISSION}
        ... trigger: admission
        ... windows:
        ...   target: {start: trigger, end: start + 30d, start_inclusive: False, end_inclusive: True,
        ...            label: admission}
        ... ''')
        ...     f.flush()
        ...     main([f.name])
        trigger: admission
                 │ +30d
                 │ target: label = admission
            target.end
    """
    parser = argparse.ArgumentParser(prog="aces-tree", description=main.__doc__.splitlines()[0])
    parser.add_argument("config_path", type=Path, help="Path to the task configuration file.")
    parser.add_argument(
        "--predicates_path", type=Path, default=None, help="Optional predicates-only file to override with."
    )
    args = parser.parse_args(argv)
    cfg = TaskExtractorConfig.load(config_path=args.config_path, predicates_path=args.predicates_path)
    print(render_task_tree(cfg))
