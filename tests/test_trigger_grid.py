"""Tests for repeated prediction times via a trigger with ``every`` (and ``until``)."""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest import mock

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from aces.config import TaskExtractorConfig
from aces.query import add_trigger_grid, query

TASK_YAML = """
predicates:
  icu_admission:
    code: icu_admission
  icu_discharge:
    code: icu_discharge
  death:
    code: death
trigger:
  predicate: icu_admission
  every: 1h
  until: icu_discharge
windows:
  input:
    start: null
    end: trigger
    start_inclusive: True
    end_inclusive: True
    index_timestamp: end
  target:
    start: input.end
    end: start + 2h
    start_inclusive: False
    end_inclusive: True
    label: death
"""


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2020, 1, 1, hour, minute)


@pytest.fixture()
def predicates_df():
    """Subject 1 has two ICU stays; subject 2 dies in the ICU, which ends their record (no discharge).

    Subject 3's ICU admission is the last event in their record.
    """
    rows = [
        (1, at(0), "icu_admission"),
        (1, at(2, 30), "lab"),
        (1, at(3, 30), "icu_discharge"),
        (1, at(10), "icu_admission"),
        (1, at(11), "icu_discharge"),
        (1, at(20), "lab"),
        (2, at(0), "icu_admission"),
        (2, at(2, 30), "death"),
        (3, at(0), "lab"),
        (3, at(5), "icu_admission"),
    ]
    codes = ["icu_admission", "icu_discharge", "death"]
    return pl.DataFrame(
        {
            "subject_id": [s for s, _, _ in rows],
            "timestamp": [t for _, t, _ in rows],
            **{c: [int(code == c) for _, _, code in rows] for c in codes},
        }
    )


def test_trigger_every_hour_until_discharge(tmp_path, predicates_df):
    config_path = tmp_path / "decompensation.yaml"
    config_path.write_text(TASK_YAML)
    cfg = TaskExtractorConfig.load(config_path)

    result = query(cfg, predicates_df).sort("subject_id", "trigger")

    # Subject 1: hourly from each admission up to (excluding) the following discharge.
    # Subject 2: hourly from admission up to the end of their record at death.
    # Subject 3: only at the admission itself, as the record ends there.
    assert result.select("subject_id", "trigger").rows() == [
        (1, at(0)),
        (1, at(1)),
        (1, at(2)),
        (1, at(3)),
        (1, at(10)),
        (2, at(0)),
        (2, at(1)),
        (2, at(2)),
        (3, at(5)),
    ]
    assert result["index_timestamp"].to_list() == result["trigger"].to_list()
    # Death at 02:30 is within 2h of 01:00 and 02:00 only; the added grid rows count as no events.
    assert result["label"].to_list() == [0, 0, 0, 0, 0, 0, 1, 1, 0]


def test_trigger_every_without_until_runs_to_next_trigger_or_record_end(tmp_path, predicates_df):
    config_path = tmp_path / "every_6h.yaml"
    config_path.write_text(TASK_YAML.replace("  every: 1h\n  until: icu_discharge\n", "  every: 6h\n"))
    cfg = TaskExtractorConfig.load(config_path)

    result = query(cfg, predicates_df).sort("subject_id", "trigger")

    # Subject 1's grid from 00:00 runs up to the next admission at 10:00, whose grid runs to the last event.
    assert result.select("subject_id", "trigger").rows() == [
        (1, at(0)),
        (1, at(6)),
        (1, at(10)),
        (1, at(16)),
        (2, at(0)),
        (3, at(5)),
    ]


@pytest.mark.parametrize("name", ["stop", "record_end"])
def test_trigger_every_with_predicates_named_like_temporary_columns(tmp_path, predicates_df, name):
    config_path = tmp_path / "task.yaml"
    config_path.write_text(TASK_YAML.replace("icu_admission", name))
    cfg = TaskExtractorConfig.load(config_path)

    result = query(cfg, predicates_df.rename({"icu_admission": name})).sort("subject_id", "trigger")

    assert result.select("subject_id", "trigger").rows() == [
        (1, at(0)),
        (1, at(1)),
        (1, at(2)),
        (1, at(3)),
        (1, at(10)),
        (2, at(0)),
        (2, at(1)),
        (2, at(2)),
        (3, at(5)),
    ]


def test_trigger_every_summaries_hold_only_configured_predicates(tmp_path, predicates_df):
    """The grid marker is not summarized, and a predicate named like it keeps its own counts."""
    config_path = tmp_path / "task.yaml"
    config_path.write_text(TASK_YAML.replace("death", "_TRIGGER_GRID"))
    cfg = TaskExtractorConfig.load(config_path)

    result = query(cfg, predicates_df.rename({"death": "_TRIGGER_GRID"})).sort("subject_id", "trigger")

    for col in ("input.start_summary", "target.end_summary"):
        fields = [f.name for f in result.schema[col].fields]
        assert fields[3:] == ["icu_admission", "icu_discharge", "_TRIGGER_GRID"]
    # Only subject 2's death at 02:30 counts, as in test_trigger_every_hour_until_discharge.
    assert result["label"].to_list() == [0, 0, 0, 0, 0, 0, 1, 1, 0]


def test_trigger_until_cannot_be_static(tmp_path):
    config_path = tmp_path / "task.yaml"
    config_path.write_text(
        TASK_YAML.replace("until: icu_discharge", "until: enrolled")
        + "patient_demographics:\n  enrolled:\n    code: ENROLLED\n"
    )

    with pytest.raises(ValueError, match="'enrolled' is a static patient demographic"):
        TaskExtractorConfig.load(config_path)


SPARSE_TASK_YAML = """
predicates:
  lab:
    code: lab
  death:
    code: death
trigger:
  predicate: _RECORD_START
  every: 2h
windows:
  seen:
    start: end - {seen}h
    end: trigger
    start_inclusive: {incl[0]}
    end_inclusive: {incl[1]}
    has:
      {needed}: ({at_least}, None)
  gap:
    start: trigger
    end: start + {gap}h
    start_inclusive: {incl[2]}
    end_inclusive: {incl[3]}
    has:
      death: (None, 0)
  target:
    start: gap.end
    end: start + {target}h
    start_inclusive: {incl[4]}
    end_inclusive: {incl[5]}
    has:
      lab: ({at_least_target}, 3)
    label: death
  followup:
    start: target.end
    end: start + {followup}h
    start_inclusive: {incl[6]}
    end_inclusive: {incl[7]}
    has:
      _ANY_EVENT: ({at_least_followup}, None)
"""

EVENTS = st.lists(
    st.tuples(st.integers(1, 3), st.integers(0, 60), st.sampled_from(["lab", "death", "other"])),
    min_size=1,
    max_size=14,
)


@settings(max_examples=300, deadline=None)
@given(
    events=EVENTS,
    needed=st.sampled_from(["lab", "_ANY_EVENT"]),
    at_least=st.integers(0, 2),
    at_least_target=st.sampled_from(["None", 1, 2]),
    at_least_followup=st.integers(0, 1),
    hours=st.tuples(*[st.integers(1, 9)] * 4),
    incl=st.tuples(*[st.booleans()] * 8),
)
def test_skipping_hopeless_trigger_times_does_not_change_the_result(
    events, needed, at_least, at_least_target, at_least_followup, hours, incl
):
    seen, gap, target, followup = hours
    text = SPARSE_TASK_YAML.format(
        needed=needed,
        at_least=at_least,
        at_least_target=at_least_target,
        at_least_followup=at_least_followup,
        seen=seen,
        gap=gap,
        target=target,
        followup=followup,
        incl=incl,
    )
    with tempfile.TemporaryDirectory() as folder:
        config_path = Path(folder) / "task.yaml"
        config_path.write_text(text)
        cfg = TaskExtractorConfig.load(config_path)
    df = (
        pl.DataFrame(events, schema=["subject_id", "hour", "code"], orient="row")
        .select(
            "subject_id",
            (pl.lit(at(0)) + pl.duration(hours="hour")).alias("timestamp"),
            *[(pl.col("code") == c).cast(pl.Int64).alias(c) for c in ("lab", "death")],
            pl.lit(1, dtype=pl.Int64).alias("_ANY_EVENT"),
        )
        .group_by("subject_id", "timestamp")
        .agg(pl.all().sum())
        .sort("subject_id", "timestamp")
        .with_columns(
            (pl.col("timestamp") == pl.col("timestamp").min().over("subject_id"))
            .cast(pl.Int64)
            .alias("_RECORD_START")
        )
    )

    skipped = query(cfg, df)
    with mock.patch("aces.query._drop_hopeless_grid_times", lambda grid, *_: grid):
        full = query(cfg, df)

    assert skipped.height == full.height
    if full.height:
        assert_frame_equal(skipped, full, check_row_order=False)


def test_trigger_times_before_the_first_visit_are_skipped(tmp_path):
    """From a birth in 1950 to visits in 2020, only the times within the window after an event are kept."""
    config_path = tmp_path / "task.yaml"
    config_path.write_text(
        SPARSE_TASK_YAML.format(
            needed="lab",
            at_least=1,
            at_least_target="None",
            at_least_followup=0,
            seen=48,
            gap=1,
            target=1,
            followup=1,
            incl=(True,) * 8,
        )
    )
    cfg = TaskExtractorConfig.load(config_path)
    df = pl.DataFrame(
        {
            "subject_id": [1, 1, 1],
            "timestamp": [datetime(1950, 1, 1), at(0), datetime(2020, 2, 1)],
            "lab": [0, 1, 0],
            "death": [0, 0, 0],
            "_RECORD_START": [1, 0, 0],
        }
    )

    grid = add_trigger_grid(cfg.trigger, df, cfg.window_tree)
    everything = add_trigger_grid(cfg.trigger, df)

    assert everything.height > 300_000
    assert grid.filter(pl.col("trigger grid") > 0)["timestamp"].to_list() == [
        datetime(2020, 1, 1 + h // 24, h % 24) for h in range(0, 49, 2)
    ]
    # the events themselves stay, whether or not a trigger time falls on them
    assert set(df["timestamp"]) <= set(grid["timestamp"])
