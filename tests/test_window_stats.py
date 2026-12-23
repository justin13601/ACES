"""End to end: ``aces-cli`` writes the window stats of every trigger event, wide or long, for any data
standard, and the trigger events at every node of the window tree as it runs; ``aces-tree`` prints the
window tree of a task config, with the counts per node of a run."""

import subprocess
import tempfile
from pathlib import Path

import polars as pl
import pytest

from aces.label_timing import LABEL_TIMING_COLUMNS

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
    # The label timing columns describe the sample, so they repeat on each of its rows like the other keys.
    assert stats.columns[:9] == [
        "subject_id",
        "prediction_time",
        "boolean_value",
        "trigger",
        *LABEL_TIMING_COLUMNS,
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
        *LABEL_TIMING_COLUMNS,
    ]
    assert set(direct_stats["node"]) == set(NODES)


def test_aces_tree_prints_the_window_tree():
    with tempfile.TemporaryDirectory() as root:
        config_fp = Path(root) / "task.yaml"
        config_fp.write_text(TASK)
        out = subprocess.run(["aces-tree", str(config_fp)], capture_output=True, text=True, check=True)
    assert out.stdout == WANT_TREE


@needs_working_cli
def test_node_stats_hold_every_trigger_event_at_every_node_it_reached():
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        data = {"data.standard": "meds", "data.path": str(write_meds(root))}
        plain_fp, _ = run_cli(root, data)
        plain = pl.read_parquet(plain_fp)
        nodes_dir = root / "nodes"
        labels_fp, stats_fp = run_cli(root, data, window_stats_format="long", node_stats_dir=str(nodes_dir))
        labels, stats = pl.read_parquet(labels_fp), pl.read_parquet(stats_fp)
        files = sorted(p.name for p in (nodes_dir / "task").iterdir())
        frames = {
            f.split("_", 1)[1].removesuffix(".parquet"): pl.read_parquet(nodes_dir / "task" / f)
            for f in files
        }
        config_fp = root / "cohort" / "task.yaml"
        tree = subprocess.run(
            ["aces-tree", str(config_fp), "--node_stats", str(nodes_dir / "task")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    # Writing the node stats does not change the labels.
    assert labels.equals(plain)

    # One file per node, in the order the query computes them (the tree's preorder), the trigger first.
    assert files == [f"{i:02d}_{n}.parquet" for i, n in enumerate(["trigger", *NODES])]

    triggers = frames.pop("trigger")
    key = ["subject_id", "trigger"]
    assert triggers.columns == [*key, "node"]
    for node, window in zip(NODES, WINDOWS, strict=True):
        frame = frames[node]
        assert frame.columns[:4] == [*key, "node", "window"]
        assert frame.columns[-2:] == ["passed", "failed"]
        assert (frame["node"] == node).all() and (frame["window"] == window).all()
        assert frame.select(key).is_unique().all()
        # A trigger event passed exactly when nothing failed.
        assert frame["passed"].equals(frame["failed"].list.len() == 0, check_names=False)

    # Every trigger event reaches the trigger's children, and only those that passed a node reach its child.
    assert len(frames["history.start"]) == len(frames["gap.end"]) == len(triggers)
    for parent, child in [("gap.end", "hosp_stay.end"), ("hosp_stay.end", "target.end")]:
        passed = frames[parent].filter("passed").select(key)
        assert frames[child].select(key).sort(key).equals(passed.sort(key))

    # The trigger events that passed every node are exactly the labeled ones.
    passed_all = pl.concat([f.filter("passed").select(key) for f in frames.values()]).group_by(key).len()
    cohort = passed_all.filter(pl.col("len") == len(NODES)).select(key)
    assert cohort.sort(key).equals(stats.select(key).unique().sort(key))
    assert len(cohort) == len(labels) > 0

    # The reasons name the checks that failed.
    history = frames["history.start"].filter(~pl.col("passed"))
    assert len(history) > 0
    assert (history["failed"].list.first() == "_ANY_EVENT ≥ 4").all() and (history["_ANY_EVENT"] < 4).all()
    reasons = set(frames["gap.end"]["failed"].explode().drop_nulls())
    assert reasons <= {"admission = 0", "discharge = 0"}

    # aces-tree draws the same counts.
    assert f"{len(triggers):,} trigger events" in tree
    for node in NODES:
        frame = frames[node]
        assert f"{frame['passed'].sum():,} of {len(frame):,} pass" in tree
    assert tree.rstrip().endswith(
        f"cohort: {len(labels):,} of {len(triggers):,} trigger events pass every node"
    )


@pytest.mark.parametrize("args", [[], ["missing.yaml"]])
def test_aces_tree_fails_without_a_readable_config(args):
    assert subprocess.run(["aces-tree", *args], capture_output=True).returncode != 0
