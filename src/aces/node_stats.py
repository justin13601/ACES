"""Writes the trigger events at every node of the window tree to disk while the query runs.

``query`` computes the window tree one branch at a time: for each node, it summarizes the window into it,
checks the window's constraints, and then finishes that node's whole subtree before it starts the next
sibling. ``NodeStatsWriter`` is the ``on_node`` callback that writes one parquet file per node as soon as the
node is checked, so a finished branch can be read while the rest of the tree is still running:

    <directory>/00_trigger.parquet        every trigger event
    <directory>/01_gap.end.parquet        every trigger event that reached ``gap.end``, and whether it passed
    <directory>/02_hosp_stay.end.parquet  ...

Files are numbered in the order they are computed and appear atomically, so a file that exists is complete.
``node_counts`` sums them per node (over any number of shard directories) for ``aces-tree --node_stats``.
"""

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from bigtree import Node

from .config import TaskExtractorConfig
from .constraints import violates_constraint
from .tree import TRIGGER, format_constraint, format_endpoint, window_closing_node
from .types import ToEventWindowBounds

NODE_FILE = re.compile(r"(?P<position>\d+)_(?P<node>\w+(\.(start|end))?)\.parquet")
ADDED_COLUMNS = ("subject_id", "trigger", "node", "window", "passed", "failed")


def node_file_name(position: int, node: str) -> str:
    """The file name of the ``position``-th node computed.

    Examples:
        >>> node_file_name(0, "trigger")
        '00_trigger.parquet'
        >>> node_file_name(3, "gap.end")
        '03_gap.end.parquet'
        >>> NODE_FILE.fullmatch("03_gap.end.parquet")["node"]
        'gap.end'
    """
    return f"{position:02d}_{node}.parquet"


def failure_reasons(node: Node) -> pl.Expr:
    """A list of why each row failed the window into ``node``: the constraints it broke, in config order, and
    ``no next <predicate>`` (or ``no previous ...``) when an event-bound window never closed.

    Examples:
        >>> from datetime import datetime, timedelta
        >>> from .types import TemporalWindowBounds
        >>> node = Node(
        ...     "hosp_stay.end",
        ...     endpoint_expr=ToEventWindowBounds(False, "discharge", True),
        ...     constraints={"dx": (1, None), "_ANY_EVENT": (None, 5)},
        ... )
        >>> df = pl.DataFrame({
        ...     "dx": [1, 0, 0],
        ...     "_ANY_EVENT": [2, 9, 2],
        ...     "child_anchor_timestamp": [datetime(2020, 1, 1), None, datetime(2020, 1, 1)],
        ... })
        >>> for reasons in df.select(failure_reasons(node))["failed"]:
        ...     print(reasons.to_list())
        []
        ['dx ≥ 1', '_ANY_EVENT ≤ 5', 'no next discharge']
        ['dx ≥ 1']
        >>> gap = Node("gap.end", endpoint_expr=TemporalWindowBounds(False, timedelta(1), True))
        >>> gap.constraints = {}
        >>> df.with_columns(failure_reasons(gap))["failed"].to_list()
        [[], [], []]
    """
    reasons = [
        pl.when(violates_constraint(predicate, bounds).fill_null(True)).then(
            pl.lit(format_constraint(predicate, bounds))
        )
        for predicate, bounds in node.constraints.items()
    ]
    if isinstance(node.endpoint_expr, ToEventWindowBounds):
        bound = format_endpoint(node.endpoint_expr).split(" ", 1)[1]
        reasons.append(pl.when(pl.col("child_anchor_timestamp").is_null()).then(pl.lit(f"no {bound}")))
    if not reasons:
        return pl.lit([], dtype=pl.List(pl.String)).alias("failed")
    return pl.concat_list(reasons).list.drop_nulls().alias("failed")


class NodeStatsWriter:
    """The ``on_node`` callback of ``query`` that writes each node's trigger events to ``directory``.

    Each node file has one row per trigger event that reached the node (it passed every window above it):

    - ``subject_id`` and ``trigger``: the trigger event.
    - ``node``: the tree node, e.g. ``gap.end``; ``window``: the task window when the edge into the node is
      that whole window, null for an edge that only places a window in the tree (see ``aces-tree``).
    - ``timestamp_at_start``, ``timestamp_at_end`` and one count per predicate: the edge into the node.
    - ``passed``: whether the window met its constraints and closed. A trigger event that passed may still
      be dropped by a node below it or by a sibling branch; the labels hold the final cohort.
    - ``failed``: the constraints it broke, and ``no next <predicate>`` if the window never closed.

    Nodes below a failed window are not evaluated for that trigger event, so it has no rows there. The
    trigger file (``00_trigger.parquet``) holds ``subject_id`` and ``trigger`` of every trigger event. Node
    files left in ``directory`` by an earlier run are removed first.

    Examples:
        >>> import tempfile
        >>> from .config import PlainPredicateConfig, WindowConfig, EventConfig
        >>> from .query import query
        >>> cfg = TaskExtractorConfig(
        ...     predicates={"adm": PlainPredicateConfig("ADM"), "dis": PlainPredicateConfig("DIS")},
        ...     trigger=EventConfig("adm"),
        ...     windows={
        ...         "input": WindowConfig(None, "trigger", True, False, has={"_ANY_EVENT": "(1, None)"}),
        ...         "stay": WindowConfig("trigger", "start -> dis", False, True, index_timestamp="end"),
        ...         "target": WindowConfig("stay.end", "start + 30d", False, True, label="adm"),
        ...     },
        ...     index_timestamp_window="stay",
        ...     label_window="target",
        ... )
        >>> predicates_df = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 1],
        ...     "timestamp": [datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 5),
        ...                   datetime(2020, 1, 20)],
        ...     "adm": [1, 1, 0, 1],
        ...     "dis": [0, 0, 1, 0],
        ...     "_ANY_EVENT": [1, 1, 1, 1],
        ... })
        >>> with tempfile.TemporaryDirectory() as d:
        ...     result = query(cfg, predicates_df, on_node=NodeStatsWriter(cfg, d))
        ...     files = sorted(p.name for p in Path(d).iterdir())
        ...     stay = pl.read_parquet(Path(d) / "02_stay.end.parquet")
        ...     counts = node_counts(cfg, [d])
        >>> files
        ['00_trigger.parquet', '01_input.start.parquet', '02_stay.end.parquet', '03_target.end.parquet']

        The first admission has no history, so it fails ``input``; ``stay`` is checked for all three, and
        the last admission is never discharged:

        >>> stay.select("trigger", "node", "window", "dis", "passed", "failed").with_columns(
        ...     pl.col("trigger").dt.date()
        ... )
        shape: (3, 6)
        ┌────────────┬──────────┬────────┬─────┬────────┬─────────────────┐
        │ trigger    ┆ node     ┆ window ┆ dis ┆ passed ┆ failed          │
        │ ---        ┆ ---      ┆ ---    ┆ --- ┆ ---    ┆ ---             │
        │ date       ┆ str      ┆ str    ┆ i64 ┆ bool   ┆ list[str]       │
        ╞════════════╪══════════╪════════╪═════╪════════╪═════════════════╡
        │ 2020-01-01 ┆ stay.end ┆ stay   ┆ 1   ┆ true   ┆ []              │
        │ 2020-01-02 ┆ stay.end ┆ stay   ┆ 1   ┆ true   ┆ []              │
        │ 2020-01-20 ┆ stay.end ┆ stay   ┆ 0   ┆ false  ┆ ["no next dis"] │
        └────────────┴──────────┴────────┴─────┴────────┴─────────────────┘

        Per node, the trigger events that reached it and passed it, and the trigger events that passed every
        node, which is the cohort:

        >>> for node in counts.reached:
        ...     print(node, counts.reached[node], counts.passed[node])
        trigger 3 3
        input.start 3 2
        stay.end 3 2
        target.end 2 2
        >>> counts.cohort, len(result)
        (1, 1)

        Predicates named like an added column are refused:

        >>> cfg = TaskExtractorConfig(
        ...     predicates={"passed": PlainPredicateConfig("P")},
        ...     trigger=EventConfig("passed"),
        ...     windows={"target": WindowConfig("trigger", "start + 1d", False, True)},
        ... )
        >>> NodeStatsWriter(cfg, "unused")
        Traceback (most recent call last):
            ...
        ValueError: Predicates ['passed'] clash with the columns of the node stats; rename them.
    """

    def __init__(self, cfg: TaskExtractorConfig, directory: str | Path):
        clashes = sorted(set(cfg.predicates) & set(ADDED_COLUMNS))
        if clashes:
            raise ValueError(f"Predicates {clashes} clash with the columns of the node stats; rename them.")
        self.directory = Path(directory)
        self.windows = {window_closing_node(cfg, w): w for w in cfg.windows}
        self.position = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in self.directory.iterdir():
            if NODE_FILE.fullmatch(path.name):
                path.unlink()

    def __call__(self, node: Node, df: pl.DataFrame) -> None:
        if node.is_root:
            out = df.select("subject_id", "trigger", pl.lit(TRIGGER).alias("node"))
        else:
            other = {*ADDED_COLUMNS, "timestamp_at_start", "timestamp_at_end", "child_anchor_timestamp"}
            counts = [c for c in df.columns if c not in other]
            out = df.select(
                "subject_id",
                "trigger",
                pl.lit(node.node_name).alias("node"),
                pl.lit(self.windows.get(node.node_name), dtype=pl.String).alias("window"),
                "timestamp_at_start",
                "timestamp_at_end",
                *counts,
                "passed",
                failure_reasons(node),
            )
        path = self.directory / node_file_name(self.position, node.node_name)
        tmp = path.with_name(path.name + ".tmp")
        out.write_parquet(tmp)
        os.replace(tmp, path)
        self.position += 1


@dataclass
class NodeCounts:
    """Trigger events per node of the window tree, summed over the node stats of one or more runs.

    ``reached[node]`` counts the trigger events that reached ``node`` and ``passed[node]`` those that passed
    its window; for ``trigger``, both count every trigger event. ``cohort`` counts the trigger events that
    passed every node, i.e. the rows of the labels, or is ``None`` while a node has no file yet.
    """

    reached: dict[str, int]
    passed: dict[str, int]
    cohort: int | None = None


def node_counts(cfg: TaskExtractorConfig, directories: Iterable[str | Path]) -> NodeCounts:
    """Counts the trigger events per node in the node stats written to ``directories`` (e.g. one per shard).

    Nodes without a file in any directory (still running, or never reached) are left out. See
    ``NodeStatsWriter`` for an example.
    """
    files: dict[str, list[Path]] = {}
    for directory in directories:
        for path in sorted(Path(directory).iterdir()):
            if match := NODE_FILE.fullmatch(path.name):
                files.setdefault(match["node"], []).append(path)

    reached, passed = {}, {}
    for node in [n for n in cfg.window_nodes if n in files]:
        frame = pl.scan_parquet(files[node])
        if node == TRIGGER:
            reached[node] = passed[node] = frame.select(pl.len()).collect().item()
        else:
            row = frame.select(pl.len(), pl.col("passed").sum()).collect().row(0)
            reached[node], passed[node] = row[0], row[1]

    nodes = [n for n in cfg.window_nodes if n != TRIGGER]
    cohort = None
    if all(n in files for n in nodes):
        frames = [pl.scan_parquet(files[n]).select("subject_id", "trigger", "passed") for n in nodes]
        cohort = (
            pl.concat(frames)
            .filter("passed")
            .group_by("subject_id", "trigger")
            .len()
            .filter(pl.col("len") == len(nodes))
            .select(pl.len())
            .collect()
            .item()
        )
    return NodeCounts(reached, passed, cohort)
