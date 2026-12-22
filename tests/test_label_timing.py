"""The label timing columns in MEDS label output, end to end.

They are written when the installed ``meds`` label schema has them (Medical-Event-Data-Standard/meds#115)
and left out otherwise, so both outcomes are checked depending on what is installed.
"""

import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aces.label_timing import LABEL_TIMING_COLUMNS
from aces.run import LABEL_TIMING_SUPPORTED, get_and_validate_label_schema

from .utils import needs_working_cli, run_command

TASK = """
predicates:
  admission: {code: ADMISSION}
  discharge: {code: DISCHARGE}
  death: {code: MEDS_DEATH}
  discharge_or_death: {expr: "or(discharge, death)"}
trigger: admission
windows:
  input:
    start: null
    end: trigger + 24h
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
  gap:
    start: input.end
    end: start + 24h
    start_inclusive: false
    end_inclusive: true
    has:
      discharge_or_death: (None, 0)
  target:
    start: gap.end
    end: start -> discharge_or_death
    start_inclusive: false
    end_inclusive: true
    label: death
"""

ADMITTED = datetime(2020, 1, 1)


def test_validation_keeps_or_drops_the_timing_columns():
    df = pl.DataFrame(
        {
            "subject_id": [1, 2],
            "prediction_time": [ADMITTED, ADMITTED],
            "boolean_value": [True, False],
            "time_to_label_event": [timedelta(days=3), None],
            "time_to_label_window_start": [timedelta(days=1), timedelta(days=1)],
            "time_to_label_window_end": [timedelta(days=3), timedelta(days=5)],
        }
    )
    out = get_and_validate_label_schema(df)
    if LABEL_TIMING_SUPPORTED:
        assert all(str(out.schema.field(c).type) == "duration[us]" for c in LABEL_TIMING_COLUMNS)
        assert out.column("time_to_label_event").null_count == 1
    else:
        assert not set(LABEL_TIMING_COLUMNS) & set(out.column_names)


def test_label_output_without_timing_columns_is_unchanged():
    df = pl.DataFrame({"subject_id": [1], "prediction_time": [ADMITTED], "boolean_value": [True]})
    assert not set(LABEL_TIMING_COLUMNS) & set(get_and_validate_label_schema(df).column_names)


@needs_working_cli
def test_cli_writes_label_timing():
    # Subject 1 dies 3 days after the prediction; subject 2 is discharged 5 days after it.
    rows = [
        (1, ADMITTED, "ADMISSION"),
        (1, ADMITTED + timedelta(days=4), "MEDS_DEATH"),
        (2, ADMITTED, "ADMISSION"),
        (2, ADMITTED + timedelta(days=6), "DISCHARGE"),
    ]
    data = pl.DataFrame(
        {
            "subject_id": [r[0] for r in rows],
            "time": [r[1] for r in rows],
            "code": [r[2] for r in rows],
            "numeric_value": pl.Series([None] * len(rows), dtype=pl.Float32),
        },
        schema_overrides={"time": pl.Datetime("us")},
    )
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        data.write_parquet(root / "data.parquet")
        (root / "task.yaml").write_text(TASK)
        run_command(
            "aces-cli",
            {
                "cohort_dir": str(root),
                "cohort_name": "task",
                "data.standard": "meds",
                "data.path": str(root / "data.parquet"),
            },
            "CLI should run with label timing",
        )
        out = pl.read_parquet(root / "task.parquet").sort("subject_id")

    if not LABEL_TIMING_SUPPORTED:
        assert not set(LABEL_TIMING_COLUMNS) & set(out.columns)
        pytest.skip("The installed meds label schema has no label timing columns.")
    assert out["boolean_value"].to_list() == [True, False]
    assert out["time_to_label_event"].to_list() == [timedelta(days=3), None]
    assert out["time_to_label_window_start"].to_list() == [timedelta(days=1)] * 2
    assert out["time_to_label_window_end"].to_list() == [timedelta(days=3), timedelta(days=5)]


@needs_working_cli
def test_cli_empty_result_has_the_same_columns():
    """A shard without any sample gets the timing columns too, so all shards of a cohort share one schema."""
    data = pl.DataFrame(
        {
            "subject_id": [1],
            "time": [ADMITTED],
            "code": ["DISCHARGE"],  # no admission, so no trigger and no sample
            "numeric_value": pl.Series([None], dtype=pl.Float32),
        },
        schema_overrides={"time": pl.Datetime("us")},
    )
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        data.write_parquet(root / "data.parquet")
        (root / "task.yaml").write_text(TASK)
        run_command(
            "aces-cli",
            {
                "cohort_dir": str(root),
                "cohort_name": "task",
                "data.standard": "meds",
                "data.path": str(root / "data.parquet"),
                "window_stats_dir": str(root / "stats"),
            },
            "CLI should run on data without any sample",
        )
        labels = pl.read_parquet(root / "task.parquet")
        stats = pl.read_parquet(next((root / "stats").glob("*.parquet")))

    assert labels.height == 0 and stats.height == 0
    # The window stats keep the timing with any meds; the label file only with a meds that has the columns.
    want = {c: pl.Duration("us") for c in LABEL_TIMING_COLUMNS}
    assert {c: stats.schema[c] for c in LABEL_TIMING_COLUMNS} == want
    if LABEL_TIMING_SUPPORTED:
        assert {c: labels.schema[c] for c in LABEL_TIMING_COLUMNS} == want
    else:
        assert not set(LABEL_TIMING_COLUMNS) & set(labels.columns)


@settings(max_examples=60, deadline=None)
@given(
    data=st.data(),
    start_inclusive=st.booleans(),
    end_inclusive=st.booleans(),
)
def test_label_event_matches_brute_force(data, start_inclusive, end_inclusive):
    """The as-of lookup finds the same first label event as checking every occurrence of every subject."""
    from aces.config import EventConfig, PlainPredicateConfig, TaskExtractorConfig, WindowConfig
    from aces.label_timing import add_label_timing

    cfg = TaskExtractorConfig(
        predicates={"A": PlainPredicateConfig("A"), "B": PlainPredicateConfig("B")},
        trigger=EventConfig("A"),
        windows={
            "input": WindowConfig(None, "trigger + 1h", True, True, index_timestamp="end"),
            "target": WindowConfig("input.end", "start + 5h", start_inclusive, end_inclusive, label="B"),
        },
    )
    hours = st.integers(0, 12)
    samples = data.draw(st.lists(st.tuples(st.integers(1, 3), hours, st.integers(0, 6)), max_size=12))
    events = data.draw(st.lists(st.tuples(st.integers(1, 3), hours), max_size=20))

    def at(h: int) -> datetime:
        return ADMITTED + timedelta(hours=h)

    def counts(subject: int, start: int, end: int) -> int:
        def inside(h: int) -> bool:
            after = h >= start if start_inclusive else h > start
            before = h <= end if end_inclusive else h < end
            return after and before

        return sum(1 for s, h in events if s == subject and inside(h))

    result = pl.DataFrame(
        {
            "subject_id": [s for s, _, _ in samples],
            "index_timestamp": [at(h) for _, h, _ in samples],
            "label": [counts(s, h, h + w) for s, h, w in samples],
            "target.end_summary": [
                {"timestamp_at_start": at(h), "timestamp_at_end": at(h + w)} for _, h, w in samples
            ],
        },
        schema_overrides={"subject_id": pl.Int64, "label": pl.Int64},
    )
    predicates_df = pl.DataFrame(
        {
            "subject_id": [s for s, _ in events],
            "timestamp": [at(h) for _, h in events],
            "B": [1] * len(events),
        },
        schema_overrides={"subject_id": pl.Int64, "timestamp": pl.Datetime("us"), "B": pl.Int64},
    )
    if result.is_empty():
        return
    got = add_label_timing(result, predicates_df, cfg)["time_to_label_event"].to_list()

    def first(subject: int, start: int, end: int) -> timedelta | None:
        inside = [
            h
            for s, h in events
            if s == subject
            and (h >= start if start_inclusive else h > start)
            and (h <= end if end_inclusive else h < end)
        ]
        return timedelta(hours=min(inside) - start) if inside else None

    want = [first(s, h, h + w) for s, h, w in samples]
    assert got == want
