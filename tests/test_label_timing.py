"""The label timing columns in MEDS label output, end to end.

They are written when the installed ``meds`` label schema has them (Medical-Event-Data-Standard/meds#115)
and left out otherwise, so both outcomes are checked depending on what is installed.
"""

import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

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
