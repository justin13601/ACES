"""Task variants built from a base task and partial configs with ``includes``.

A variant that includes a base task and a partial must extract the same cohort as the same task written out in
full, and must still take dataset predicates from ``predicates_path`` as the base task does.
"""

from datetime import datetime, timedelta

import polars as pl
import pytest

from aces.config import TaskExtractorConfig, load_config_dict
from aces.query import query

T0 = datetime(2020, 1, 1)
DAY = timedelta(days=1)

BASE_TASK = """
metadata:
  description: Outcome within 10 days of a diagnosis.
  supported_datasets: [A, B]
predicates:
  dx: ???
  outcome: ???
trigger: dx
windows:
  input:
    start: null
    end: trigger
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
  target:
    start: input.end
    end: start + 10d
    start_inclusive: false
    end_inclusive: true
    label: outcome
"""

DEATH_CENSORED_PARTIAL = """
predicates:
  death:
    code: DEATH
windows:
  target:
    has:
      death: (None, 0)
"""

FOLLOWED_PARTIAL = """
windows:
  followed:
    start: target.end
    end: null
    start_inclusive: false
    end_inclusive: true
    has:
      _ANY_EVENT: (1, None)
"""

VARIANT_TASK = """
includes:
  - base.yaml
  - ../partials/death_censored.yaml
  - ../partials/followed.yaml
metadata:
  description: Outcome within 10 days of a diagnosis, deaths censored, follow-up required.
  supported_datasets: [A]
"""

# What VARIANT_TASK should resolve to, written out by hand.
EXPECTED_VARIANT_TASK = """
metadata:
  description: Outcome within 10 days of a diagnosis, deaths censored, follow-up required.
  supported_datasets: [A]
predicates:
  dx: ???
  outcome: ???
  death:
    code: DEATH
trigger: dx
windows:
  input:
    start: null
    end: trigger
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
  target:
    start: input.end
    end: start + 10d
    start_inclusive: false
    end_inclusive: true
    label: outcome
    has:
      death: (None, 0)
  followed:
    start: target.end
    end: null
    start_inclusive: false
    end_inclusive: true
    has:
      _ANY_EVENT: (1, None)
"""

DATASET_PREDICATES = """
predicates:
  dx:
    code: DX
  outcome:
    code: OUTCOME
"""

# Subject 1: outcome, no death, later record. Subject 2: death in the target window. Subject 3: no record
# after the target window. Subject 4: no outcome, later record.
PREDICATES_DF = pl.DataFrame(
    {
        "subject_id": [1, 1, 1, 2, 2, 3, 3, 4, 4],
        "timestamp": [T0, T0 + 2 * DAY, T0 + 30 * DAY, T0, T0 + 3 * DAY, T0, T0 + 4 * DAY, T0, T0 + 30 * DAY],
        "dx": [1, 0, 0, 1, 0, 1, 0, 1, 0],
        "outcome": [0, 1, 0, 0, 0, 0, 1, 0, 0],
        "death": [0, 0, 0, 0, 1, 0, 0, 0, 0],
        "_ANY_EVENT": [1, 1, 1, 1, 1, 1, 1, 1, 1],
    }
)


@pytest.fixture
def task_dir(tmp_path):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "partials").mkdir()
    (tmp_path / "tasks" / "base.yaml").write_text(BASE_TASK)
    (tmp_path / "partials" / "death_censored.yaml").write_text(DEATH_CENSORED_PARTIAL)
    (tmp_path / "partials" / "followed.yaml").write_text(FOLLOWED_PARTIAL)
    (tmp_path / "tasks" / "variant.yaml").write_text(VARIANT_TASK)
    (tmp_path / "tasks" / "expected.yaml").write_text(EXPECTED_VARIANT_TASK)
    (tmp_path / "predicates.yaml").write_text(DATASET_PREDICATES)
    return tmp_path


def labels(task_path, predicates_path) -> dict[int, bool]:
    cfg = TaskExtractorConfig.load(task_path, predicates_path)
    result = query(cfg, PREDICATES_DF)
    return dict(zip(result["subject_id"].to_list(), result["label"].to_list(), strict=True))


def test_variant_resolves_to_the_task_written_in_full(task_dir):
    want = load_config_dict(task_dir / "tasks" / "expected.yaml")
    assert load_config_dict(task_dir / "tasks" / "variant.yaml") == want


def test_variant_extracts_the_same_cohort_as_the_task_written_in_full(task_dir):
    predicates_path = task_dir / "predicates.yaml"
    base = labels(task_dir / "tasks" / "base.yaml", predicates_path)
    variant = labels(task_dir / "tasks" / "variant.yaml", predicates_path)

    assert base == {1: True, 2: False, 3: True, 4: False}
    # Subject 2 died in the target window (censored); subject 3 has no record after it (not followed).
    assert variant == {1: True, 4: False}
    assert variant == labels(task_dir / "tasks" / "expected.yaml", predicates_path)


def test_including_file_overrides_its_includes(task_dir):
    (task_dir / "tasks" / "longer.yaml").write_text(
        "includes: base.yaml\nwindows:\n  target:\n    end: start + 5d\n"
    )
    cfg = load_config_dict(task_dir / "tasks" / "longer.yaml")
    assert cfg["windows"]["target"] == {
        "start": "input.end",
        "end": "start + 5d",
        "start_inclusive": False,
        "end_inclusive": True,
        "label": "outcome",
    }
    # Subject 1's outcome (day 2) stays inside the shorter window; subject 3's (day 4) does too.
    assert labels(task_dir / "tasks" / "longer.yaml", task_dir / "predicates.yaml") == {
        1: True,
        2: False,
        3: True,
        4: False,
    }


def test_diamond_includes_are_not_a_cycle(task_dir):
    (task_dir / "partials" / "both.yaml").write_text("includes: [death_censored.yaml, followed.yaml]\n")
    (task_dir / "tasks" / "diamond.yaml").write_text(
        "includes:\n  - base.yaml\n  - ../partials/both.yaml\n  - ../partials/followed.yaml\n"
    )
    got = load_config_dict(task_dir / "tasks" / "diamond.yaml")
    want = load_config_dict(task_dir / "tasks" / "expected.yaml")
    assert got["windows"] == want["windows"]
    assert got["predicates"] == want["predicates"]


def test_unknown_keys_in_a_partial_are_still_rejected(task_dir):
    (task_dir / "partials" / "typo.yaml").write_text("window:\n  target:\n    end: start + 5d\n")
    (task_dir / "tasks" / "typo.yaml").write_text("includes: [base.yaml, ../partials/typo.yaml]\n")
    with pytest.raises(ValueError, match="Unrecognized keys in configuration file: 'window'"):
        TaskExtractorConfig.load(task_dir / "tasks" / "typo.yaml", task_dir / "predicates.yaml")
