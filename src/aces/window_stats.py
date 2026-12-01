"""Reshapes the per-window summaries of a query result into one row per trigger event and window."""

import polars as pl

from .config import TaskExtractorConfig
from .tree import window_closing_node

SUMMARY_SUFFIX = "_summary"
NODE_COLUMN = "node"
WINDOW_COLUMN = "window"


def window_stats_long(result: pl.DataFrame, cfg: TaskExtractorConfig) -> pl.DataFrame:
    """One row per trigger event and tree node, with the node's window boundaries and predicate counts.

    ``query`` returns one struct column per node of the window tree (``{node}_summary``), each holding the
    start and end of the edge into that node and the predicate counts over it. This stacks them: the columns
    that are not summaries (``subject_id``, ``trigger``, and ``index_timestamp`` or ``label`` when present,
    under whatever names they have by then) identify the trigger event and repeat on each of its rows.

    ``node`` names the tree node (``gap.end``). ``window`` names the task window when the edge into the node
    is that whole window, and is null for the edges that only connect a window to the tree (see
    ``aces-tree``). Rows keep the order of ``result``, and within a trigger event the order of the tree.

    Args:
        result: The output of ``query``, optionally with its key columns renamed.
        cfg: The task config the result was extracted with.

    Returns:
        The stacked summaries. An empty ``result`` gives an empty frame.

    Raises:
        ValueError: If a predicate shares a name with the ``node`` or ``window`` column or a key column.

    Examples:
        >>> from .config import PlainPredicateConfig, WindowConfig, EventConfig
        >>> from .query import query
        >>> cfg = TaskExtractorConfig(
        ...     predicates={"adm": PlainPredicateConfig("ADM"), "dis": PlainPredicateConfig("DIS")},
        ...     trigger=EventConfig("adm"),
        ...     windows={
        ...         "input": WindowConfig(None, "trigger + 1d", True, True, has={"_ANY_EVENT": "(2, None)"}),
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
        ...     "adm": [0, 1, 0, 1],
        ...     "dis": [0, 0, 1, 0],
        ...     "_ANY_EVENT": [1, 1, 1, 1],
        ... })
        >>> result = query(cfg, predicates_df)
        >>> stats = window_stats_long(result, cfg)
        >>> stats.columns[:4]
        ['subject_id', 'index_timestamp', 'label', 'trigger']
        >>> stats.select(
        ...     "node", "window", pl.col("timestamp_at_start", "timestamp_at_end").dt.date(), "adm", "dis",
        ...     "_ANY_EVENT",
        ... )
        shape: (4, 7)
        ┌─────────────┬────────┬────────────────────┬──────────────────┬─────┬─────┬────────────┐
        │ node        ┆ window ┆ timestamp_at_start ┆ timestamp_at_end ┆ adm ┆ dis ┆ _ANY_EVENT │
        │ ---         ┆ ---    ┆ ---                ┆ ---              ┆ --- ┆ --- ┆ ---        │
        │ str         ┆ str    ┆ date               ┆ date             ┆ i64 ┆ i64 ┆ i64        │
        ╞═════════════╪════════╪════════════════════╪══════════════════╪═════╪═════╪════════════╡
        │ input.end   ┆ null   ┆ 2020-01-02         ┆ 2020-01-03       ┆ 0   ┆ 0   ┆ 0          │
        │ input.start ┆ input  ┆ 2020-01-01         ┆ 2020-01-03       ┆ 1   ┆ 0   ┆ 2          │
        │ stay.end    ┆ stay   ┆ 2020-01-02         ┆ 2020-01-05       ┆ 0   ┆ 1   ┆ 1          │
        │ target.end  ┆ target ┆ 2020-01-05         ┆ 2020-02-04       ┆ 1   ┆ 0   ┆ 1          │
        └─────────────┴────────┴────────────────────┴──────────────────┴─────┴─────┴────────────┘

        The ``input.end`` row is the edge from the trigger to 24h after it, which only places the ``input``
        window; ``input.start`` is the window itself, from the start of the record. The second admission has
        no discharge after it, so it has no trigger event. The key columns repeat on every row:

        >>> stats.select("subject_id", "index_timestamp", "label").unique().rows()
        [(1, datetime.datetime(2020, 1, 5, 0, 0), 1)]

        An empty result stays empty:

        >>> window_stats_long(pl.DataFrame(), cfg)
        shape: (0, 0)
        ┌┐
        ╞╡
        └┘

        A predicate named like an added column would be overwritten, so it is refused. Names that only the
        reshaping uses internally are free to use:

        >>> cfg = TaskExtractorConfig(
        ...     predicates={"__row": PlainPredicateConfig("R"), "__position": PlainPredicateConfig("P")},
        ...     trigger=EventConfig("__row"),
        ...     windows={"target": WindowConfig("trigger", "start + 1d", False, True)},
        ... )
        >>> preds = predicates_df.rename({"adm": "__row", "dis": "__position"})
        >>> window_stats_long(query(cfg, preds), cfg).select("node", "__row", "__position").rows()
        [('target.end', 0, 0), ('target.end', 0, 0)]


        >>> cfg = TaskExtractorConfig(
        ...     predicates={"window": PlainPredicateConfig("W")},
        ...     trigger=EventConfig("window"),
        ...     windows={"target": WindowConfig("trigger", "start + 1d", False, True)},
        ... )
        >>> window_stats_long(query(cfg, predicates_df.rename({"adm": "window"})), cfg)
        Traceback (most recent call last):
            ...
        ValueError: Predicates ['window'] clash with the columns of the long window stats; rename them.
    """
    summary_cols = [c for c in result.columns if c.endswith(SUMMARY_SUFFIX)]
    if not summary_cols:
        return result

    key_cols = [c for c in result.columns if c not in summary_cols]
    fields = [f.name for f in result.schema[summary_cols[0]].fields]
    clashes = sorted(set(fields) & {NODE_COLUMN, WINDOW_COLUMN, *key_cols})
    if clashes:
        raise ValueError(
            f"Predicates {clashes} clash with the columns of the long window stats; rename them."
        )

    windows = {window_closing_node(cfg, w): w for w in cfg.windows}
    # Predicate names are word characters only, so these internal names can never clash with one.
    row, position = "#row", "#position"
    result = result.with_row_index(row)

    stacked = pl.concat(
        [
            result.select(row, *key_cols, pl.col(c).struct.unnest(), pl.lit(i).alias(position))
            for i, c in enumerate(summary_cols)
        ]
    )
    return (
        stacked.sort(row, position)
        .rename({"window_name": NODE_COLUMN})
        .with_columns(pl.col(NODE_COLUMN).replace_strict(windows, default=None).alias(WINDOW_COLUMN))
        .select(
            *key_cols,
            NODE_COLUMN,
            WINDOW_COLUMN,
            pl.exclude(row, position, *key_cols, NODE_COLUMN, WINDOW_COLUMN),
        )
    )
