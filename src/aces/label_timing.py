"""When each label was settled, relative to its prediction time.

A task configuration says how long its label window may be; the data decides how long it was. For each
sample of a query's result this module gives three durations from the prediction time (``index_timestamp``),
matching the optional columns of the MEDS label schema:

- ``time_to_label_event``: to the event that determined the label, the first occurrence of the label
  predicate in the label window. Null for a negative label, which is settled by the predicate's absence.
- ``time_to_label_window_start`` and ``time_to_label_window_end``: to the bounds of the label window. For a
  negative label, the end is the last moment the predicate could still have made it positive; for a window
  that ends on an event (``start -> discharge``), that event.

All three are null when the task has no label window or no prediction time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from .config import TaskExtractorConfig

#: The column names, as the MEDS label schema has them.
TIME_TO_LABEL_EVENT = "time_to_label_event"
TIME_TO_LABEL_WINDOW_START = "time_to_label_window_start"
TIME_TO_LABEL_WINDOW_END = "time_to_label_window_end"
LABEL_TIMING_COLUMNS = (TIME_TO_LABEL_EVENT, TIME_TO_LABEL_WINDOW_START, TIME_TO_LABEL_WINDOW_END)


def label_window_summary_column(cfg: TaskExtractorConfig) -> str | None:
    """The column of a query's result that summarizes the label window, the one the label is read from.

    Examples:
        >>> from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig
        >>> cfg = TaskExtractorConfig(
        ...     predicates={"A": PlainPredicateConfig("A"), "B": PlainPredicateConfig("B")},
        ...     trigger=EventConfig("A"),
        ...     windows={
        ...         "input": WindowConfig(None, "trigger + 24h", True, True, index_timestamp="end"),
        ...         "target": WindowConfig("input.end", "start + 30d", False, True, label="B"),
        ...     },
        ... )
        >>> label_window_summary_column(cfg)
        'target.end_summary'
    """
    if not cfg.label_window:
        return None
    window = cfg.windows[cfg.label_window]
    side = "end" if window.root_node == "start" else "start"
    return f"{cfg.label_window}.{side}_summary"


def add_label_timing(
    result: pl.DataFrame, predicates_df: pl.DataFrame, cfg: TaskExtractorConfig
) -> pl.DataFrame:
    """Adds the three label timing columns to a query's result.

    Args:
        result: What :func:`aces.query.query` returned for ``cfg``: ``subject_id``, ``index_timestamp``,
            ``label`` and the window summaries.
        predicates_df: The predicate table the query ran on.
        cfg: The task configuration.

    Returns:
        ``result`` with ``time_to_label_event``, ``time_to_label_window_start`` and
        ``time_to_label_window_end`` added, as durations (null where they do not apply). Rows keep their
        order.

    Examples:
        A window from 24 hours after admission to discharge or death, labeled by death. Subject 1 dies three
        days after the prediction; subject 2 is discharged after five days; subject 3 has a death before its
        window opens, and another on the window's last instant:

        >>> from datetime import datetime as dt
        >>> from aces.config import (DerivedPredicateConfig, EventConfig, PlainPredicateConfig,
        ...                          TaskExtractorConfig, WindowConfig)
        >>> cfg = TaskExtractorConfig(
        ...     predicates={
        ...         "admission": PlainPredicateConfig("ADMISSION"),
        ...         "discharge": PlainPredicateConfig("DISCHARGE"),
        ...         "death": PlainPredicateConfig("DEATH"),
        ...         "discharge_or_death": DerivedPredicateConfig("or(discharge, death)"),
        ...     },
        ...     trigger=EventConfig("admission"),
        ...     windows={
        ...         "input": WindowConfig(None, "trigger + 24h", True, True, index_timestamp="end"),
        ...         "target": WindowConfig("input.end", "start -> discharge_or_death", False, True,
        ...                                label="death"),
        ...     },
        ... )
        >>> def summary(start, end):
        ...     return {"timestamp_at_start": start, "timestamp_at_end": end, "death": 0}
        >>> result = pl.DataFrame({
        ...     "subject_id": [1, 2, 3],
        ...     "index_timestamp": [dt(2020, 1, 2), dt(2020, 1, 2), dt(2020, 1, 10)],
        ...     "label": [1, 0, 1],
        ...     "target.end_summary": [
        ...         summary(dt(2020, 1, 2), dt(2020, 1, 5)),
        ...         summary(dt(2020, 1, 2), dt(2020, 1, 7)),
        ...         summary(dt(2020, 1, 10), dt(2020, 1, 12)),
        ...     ],
        ... })
        >>> predicates_df = pl.DataFrame({
        ...     "subject_id": [1, 1, 2, 3, 3],
        ...     "timestamp": [
        ...         dt(2020, 1, 1), dt(2020, 1, 5), dt(2020, 1, 7), dt(2020, 1, 9), dt(2020, 1, 12)
        ...     ],
        ...     "death": [0, 1, 0, 1, 1],
        ... })
        >>> add_label_timing(result, predicates_df, cfg).select("subject_id", *LABEL_TIMING_COLUMNS)
        shape: (3, 4)
        ┌────────────┬─────────────────────┬────────────────────────────┬──────────────────────────┐
        │ subject_id ┆ time_to_label_event ┆ time_to_label_window_start ┆ time_to_label_window_end │
        │ ---        ┆ ---                 ┆ ---                        ┆ ---                      │
        │ i64        ┆ duration[μs]        ┆ duration[μs]               ┆ duration[μs]             │
        ╞════════════╪═════════════════════╪════════════════════════════╪══════════════════════════╡
        │ 1          ┆ 3d                  ┆ 0µs                        ┆ 3d                       │
        │ 2          ┆ null                ┆ 0µs                        ┆ 5d                       │
        │ 3          ┆ 2d                  ┆ 0µs                        ┆ 2d                       │
        └────────────┴─────────────────────┴────────────────────────────┴──────────────────────────┘

        Without a label window, or a result without rows, the columns are added and null:

        >>> no_label = TaskExtractorConfig(
        ...     predicates={"admission": PlainPredicateConfig("ADMISSION")},
        ...     trigger=EventConfig("admission"),
        ...     windows={"input": WindowConfig(None, "trigger + 24h", True, True, index_timestamp="end")},
        ... )
        >>> add_label_timing(result.drop("label"), predicates_df, no_label)[TIME_TO_LABEL_EVENT].null_count()
        3
        >>> empty = add_label_timing(pl.DataFrame(), predicates_df, cfg)
        >>> empty.columns, empty.height
        (['time_to_label_event', 'time_to_label_window_start', 'time_to_label_window_end'], 0)
    """
    nulls = [pl.lit(None, dtype=pl.Duration("us")).alias(c) for c in LABEL_TIMING_COLUMNS]
    summary_column = label_window_summary_column(cfg)
    if (
        summary_column is None
        or summary_column not in result.columns
        or "index_timestamp" not in result.columns
        or result.is_empty()
    ):
        # head() keeps a result without columns at 0 rows: a literal alone would make it one null row.
        return result.with_columns(nulls).head(result.height)

    window = cfg.windows[cfg.label_window]
    summary = pl.col(summary_column).struct
    frame = result.with_row_index("__row").with_columns(
        summary.field("timestamp_at_start").alias("__start"),
        summary.field("timestamp_at_end").alias("__end"),
    )
    before_end = (
        pl.col("__event") <= pl.col("__end") if window.end_inclusive else pl.col("__event") < pl.col("__end")
    )
    # The first occurrence of the label predicate at or after each positive's window start (strictly after
    # it for an exclusive start): an as-of lookup per subject, so the work grows with the number of rows
    # rather than with positives times occurrences. It is in the window if it is not past the window's end.
    occurrences = (
        predicates_df.filter(pl.col(window.label) > 0)
        .select("subject_id", pl.col("timestamp").alias("__event"))
        .sort("__event")
    )
    first_in_window = (
        frame.filter((pl.col("label") > 0) & pl.col("__start").is_not_null())
        .select("__row", "subject_id", "__start", "__end")
        .sort("__start")
        .join_asof(
            occurrences,
            left_on="__start",
            right_on="__event",
            by="subject_id",
            strategy="forward",
            allow_exact_matches=window.start_inclusive,
            check_sortedness=False,  # both sides were just sorted by the as-of key
        )
        .filter(before_end)
        .select("__row", "__event")
    )
    index = pl.col("index_timestamp")
    return (
        frame.join(first_in_window, on="__row", how="left")
        .sort("__row")
        .with_columns(
            (pl.col("__event") - index).cast(pl.Duration("us")).alias(TIME_TO_LABEL_EVENT),
            (pl.col("__start") - index).cast(pl.Duration("us")).alias(TIME_TO_LABEL_WINDOW_START),
            (pl.col("__end") - index).cast(pl.Duration("us")).alias(TIME_TO_LABEL_WINDOW_END),
        )
        .drop("__row", "__start", "__end", "__event")
    )
