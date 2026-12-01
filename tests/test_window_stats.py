"""End to end: ``aces-cli`` writes the window stats of every trigger event, wide or long, for any data
standard; ``aces-tree`` prints the window tree of a task config."""

import subprocess
import tempfile
from pathlib import Path

import polars as pl
import pytest

from .test_other_meds import MEDS_SHARDS
from .utils import needs_working_cli, run_command

# The whiteboard task: a 30-day readmission after a hospital stay, for patients with at least 4 events in
# their history before the admission (10 on the board; the test data is small).
TASK = """
predicates:
  admission:
    code: {regex: ADMISSION//.*}
  discharge:
    code: {regex: DISCHARGE//.*}
trigger: admission
windows:
  history:
    start: NULL
    end: trigger
    start_inclusive: True
    end_inclusive: False
    has:
      _ANY_EVENT: (4, None)
  gap:
    start: trigger
    end: start + 24h
    start_inclusive: False
    end_inclusive: True
    has:
      admission: (None, 0)
      discharge: (None, 0)
  hosp_stay:
    start: gap.end
    end: start -> discharge
    start_inclusive: False
    end_inclusive: True
    index_timestamp: end
  target:
    start: hosp_stay.end
    end: start + 30d
    start_inclusive: False
    end_inclusive: True
    label: admission
"""

NODES = ["history.start", "gap.end", "hosp_stay.end", "target.end"]
WINDOWS = ["history", "gap", "hosp_stay", "target"]

WANT_TREE = """\
         trigger: admission
      ┌───────────┴────────────┐
      │ ← record start         │ +24h
      │ history                │ gap
history.start               gap.end
                               │ → next discharge
                               │ hosp_stay
                         hosp_stay.end
                         (index time)
                               │ +30d
                               │ target
                          target.end

history  _ANY_EVENT ≥ 4
gap      admission = 0, discharge = 0
target   label: admission
"""


def write_meds(root: Path) -> Path:
    data_fp = root / "data" / "data.parquet"
    data_fp.parent.mkdir()
    pl.concat(MEDS_SHARDS.values()).write_parquet(data_fp)
    return data_fp


def run_cli(root: Path, data: dict[str, str], **extra: str) -> tuple[Path, Path]:
    cohort_dir, stats_dir = root / "cohort", root / "stats"
    cohort_dir.mkdir(exist_ok=True)
    (cohort_dir / "task.yaml").write_text(TASK)
    run_command(
        "aces-cli",
        {
            "cohort_dir": str(cohort_dir),
            "cohort_name": "task",
            "window_stats_dir": str(stats_dir),
            **data,
            **extra,
        },
        "aces-cli with window stats",
    )
    return cohort_dir / "task.parquet", stats_dir / "task.parquet"


@needs_working_cli
def test_long_window_stats_line_up_with_the_labels():
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        data = {"data.standard": "meds", "data.path": str(write_meds(root))}
        labels_fp, stats_fp = run_cli(root, data, window_stats_format="long")
        labels, stats = pl.read_parquet(labels_fp), pl.read_parquet(stats_fp)

    assert len(labels) > 0
    assert stats.columns[:6] == [
        "subject_id",
        "prediction_time",
        "boolean_value",
        "trigger",
        "node",
        "window",
    ]
    assert len(stats) == len(NODES) * len(labels)

    events = stats.group_by("subject_id", "trigger", maintain_order=True).agg("node", "window")
    assert events["node"].to_list() == [NODES] * len(labels)
    assert events["window"].to_list() == [WINDOWS] * len(labels)

    by_window = {w: stats.filter(pl.col("node") == n) for n, w in zip(NODES, WINDOWS, strict=True) if w}
    # Each window's row holds what the task checked on it and what the labels were read from.
    assert (by_window["history"]["_ANY_EVENT"] >= 4).all()
    assert (by_window["gap"]["admission"] == 0).all() and (by_window["gap"]["discharge"] == 0).all()
    hosp_stay = by_window["hosp_stay"]
    assert (hosp_stay["timestamp_at_end"] == hosp_stay["prediction_time"]).all()
    target = by_window["target"]
    assert (target["boolean_value"] == (target["admission"] > 0)).all()

    # The stats join back onto the labels file on its own key.
    key = ["subject_id", "prediction_time"]
    assert labels.select(key).join(stats.select(key).unique(), on=key, how="anti").is_empty()


@needs_working_cli
def test_window_stats_stay_wide_by_default_and_are_written_for_direct_predicates():
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        meds = {"data.standard": "meds", "data.path": str(write_meds(root))}
        _, wide_fp = run_cli(root, meds)
        wide = pl.read_parquet(wide_fp)

        predicates_fp = root / "predicates.parquet"
        (
            pl.concat(MEDS_SHARDS.values())
            .drop_nulls("time")
            .filter(pl.col("code") != "MEDS_BIRTH")
            .group_by("subject_id", pl.col("time").alias("timestamp"))
            .agg(
                admission=pl.col("code").str.starts_with("ADMISSION//").sum(),
                discharge=pl.col("code").str.starts_with("DISCHARGE//").sum(),
            )
            .sort("subject_id", "timestamp")
            .write_parquet(predicates_fp)
        )
        direct = {"data.standard": "direct", "data.path": str(predicates_fp), "data.ts_format": "'%Y'"}
        _, direct_fp = run_cli(root, direct, window_stats_format="long")
        direct_stats = pl.read_parquet(direct_fp)

    assert wide.columns == [
        "subject_id",
        "prediction_time",
        "boolean_value",
        "trigger",
        *[f"{n}_summary" for n in NODES],
    ]
    assert set(direct_stats["node"]) == set(NODES)


def test_aces_tree_prints_the_window_tree():
    with tempfile.TemporaryDirectory() as root:
        config_fp = Path(root) / "task.yaml"
        config_fp.write_text(TASK)
        out = subprocess.run(["aces-tree", str(config_fp)], capture_output=True, text=True, check=True)
    assert out.stdout == WANT_TREE


@pytest.mark.parametrize("args", [[], ["missing.yaml"]])
def test_aces_tree_fails_without_a_readable_config(args):
    assert subprocess.run(["aces-tree", *args], capture_output=True).returncode != 0
