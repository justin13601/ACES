"""Tests for ``during`` predicates: whether each event lies inside an interval opened and closed by two
predicates.

They check the semantics against a brute-force reference on random data, the config validation, pruning (on
and off must agree) and an end-to-end task where the label is an event qualified by ``and(event, during)``.
"""

import random
from datetime import datetime, timedelta

import polars as pl
import pytest
from omegaconf import DictConfig

from aces.config import DuringPredicateConfig, TaskExtractorConfig
from aces.predicates import add_during_predicate, get_predicates_df
from aces.query import query

T0 = datetime(2020, 1, 1)


def _brute_force(data: pl.DataFrame, cfg: DuringPredicateConfig) -> list[int]:
    """The during predicate by its definition, one row at a time."""

    def floor(t: datetime) -> datetime:
        return t if cfg.truncate is None else pl.select(pl.lit(t).dt.truncate(cfg.truncate)).item()

    rows = data.to_dicts()
    out = []
    for row in rows:
        if row["timestamp"] is None:
            out.append(0)
            continue
        t = floor(row["timestamp"])
        same = [r for r in rows if r["subject_id"] == row["subject_id"] and r["timestamp"] is not None]
        opens = [floor(r["timestamp"]) for r in same if r["o"] > 0]
        closes = [floor(r["timestamp"]) for r in same if r["c"] > 0]
        o = max((u for u in opens if (u <= t if cfg.start_inclusive else u < t)), default=None)
        c = max((u for u in closes if (u < t if cfg.end_inclusive else u <= t)), default=None)
        out.append(int(o is not None and (c is None or c < o)))
    return out


def _random_data(rng: random.Random) -> pl.DataFrame:
    rows = []
    for subject_id in range(1, rng.randint(2, 4)):
        rows.append({"subject_id": subject_id, "timestamp": None, "o": 0, "c": 0})
        times = sorted({T0 + timedelta(hours=rng.randint(0, 60) * 8) for _ in range(rng.randint(1, 14))})
        for t in times:
            kind = rng.choice(["o", "c", "oc", "", "", ""])
            rows.append(
                {"subject_id": subject_id, "timestamp": t, "o": int("o" in kind), "c": int("c" in kind)}
            )
    return pl.DataFrame(
        rows, schema={"subject_id": pl.Int64, "timestamp": pl.Datetime("us"), "o": pl.Int64, "c": pl.Int64}
    )


OPTIONS = [
    {},
    {"start_inclusive": False},
    {"end_inclusive": False},
    {"start_inclusive": False, "end_inclusive": False},
    {"truncate": "1d"},
    {"truncate": "1d", "end_inclusive": False},
]


@pytest.mark.parametrize(
    "options", OPTIONS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default"
)
def test_matches_brute_force(options):
    cfg = DuringPredicateConfig(opens="o", closes="c", **options)
    rng = random.Random(0)
    for _ in range(25):
        data = _random_data(rng)
        got = add_during_predicate(data, "d", cfg)
        assert got.select("subject_id", "timestamp", "o", "c").equals(data), (
            "rows and their order are unchanged"
        )
        assert got["d"].to_list() == _brute_force(data, cfg)


def _load(tmp_path, text: str) -> TaskExtractorConfig:
    path = tmp_path / "task.yaml"
    path.write_text(text)
    return TaskExtractorConfig.load(path)


def test_config_errors(tmp_path):
    with pytest.raises(ValueError, match="static predicate 'male'"):
        _load(
            tmp_path,
            """
predicates:
  adm: {code: ADM}
  in_male: {during: {opens: male, closes: adm}}
  x: {expr: "and(adm, in_male)"}
patient_demographics:
  male: {code: GENDER//M}
trigger: x
windows: {}
""",
        )
    with pytest.raises(KeyError, match="'missing'"):
        _load(
            tmp_path,
            """
predicates:
  adm: {code: ADM}
  in_stay: {during: {opens: adm, closes: missing}}
trigger: in_stay
windows: {}
""",
        )
    with pytest.raises(ValueError, match="together with other keys: code"):
        _load(
            tmp_path,
            """
predicates:
  adm: {code: ADM}
  dis: {code: DIS}
  in_stay: {code: X, during: {opens: adm, closes: dis}}
trigger: in_stay
windows: {}
""",
        )


def _events(subject_id: int, rows: list[tuple[float | None, str]]) -> list[dict]:
    return [
        {"subject_id": subject_id, "time": None if d is None else T0 + timedelta(days=d), "code": c}
        for d, c in rows
    ]


EVENTS = [
    *_events(
        1,
        [
            (None, "GENDER//M"),
            (-9000, "MEDS_BIRTH"),
            (-1, "ADMISSION"),
            (0, "DISCHARGE"),
            (2, "DIAGNOSIS//DKA"),  # outpatient: not in a stay
            (2.5, "LAB//other"),
            (50, "ADMISSION"),
            (52, "LAB//other"),
            (53, "DIAGNOSIS//DKA"),  # in the stay: billed at the discharge time
            (53, "DISCHARGE"),
            (60, "LAB//other"),
        ],
    ),
    *_events(
        2,
        [
            (None, "GENDER//F"),
            (-5, "ADMISSION"),
            (0, "DISCHARGE"),
            (10, "ED_REGISTRATION"),
            (10.2, "DIAGNOSIS//DKA"),  # in the ED stay
            (10.3, "ED_OUT"),
            (11, "LAB//other"),
        ],
    ),
    *_events(3, [(None, "GENDER//F"), (-3, "ADMISSION"), (0, "DISCHARGE"), (30, "DIAGNOSIS//DKA")]),
]

TASK = """
predicates:
  admission: {code: ADMISSION}
  discharge: {code: DISCHARGE}
  ed_in: {code: ED_REGISTRATION}
  ed_out: {code: ED_OUT}
  dka: {code: DIAGNOSIS//DKA}
  in_hospital: {during: {opens: admission, closes: discharge}}
  in_ed: {during: {opens: ed_in, closes: ed_out}}
  in_stay: {expr: "or(in_hospital, in_ed)"}
  dka_in_stay: {expr: "and(dka, in_stay)"}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           label: dka_in_stay}
"""

# A during predicate used on its own (here a window constraint) sees rows that match no predicate.
BARE_TASK = """
predicates:
  admission: {code: ADMISSION}
  discharge: {code: DISCHARGE}
  dka: {code: DIAGNOSIS//DKA}
  in_hospital: {during: {opens: admission, closes: discharge}}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           has: {in_hospital: "(2, None)"}, label: dka}
"""


@pytest.fixture()
def shard(tmp_path):
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "0.parquet"
    events = list(EVENTS)
    random.Random(1).shuffle(events)  # unsorted input
    pl.DataFrame(
        events, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String}
    ).write_parquet(path)
    return path


def _run(tmp_path, shard, text: str, prune: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    cfg = _load(tmp_path, text)
    predicates_df = get_predicates_df(
        cfg, DictConfig({"path": str(shard), "standard": "meds", "prune": prune})
    )
    return predicates_df, query(_load(tmp_path, text), predicates_df).sort(["subject_id", "trigger"])


def test_end_to_end_labels_and_pruning(tmp_path, shard):
    full, expected = _run(tmp_path, shard, TASK, prune=False)
    pruned, got = _run(tmp_path, shard, TASK, prune=True)
    assert pruned.height < full.height, "the data has prunable rows"
    labels = {(r["subject_id"], r["trigger"]): r["label"] for r in got.to_dicts()}
    assert labels == {
        (1, T0): 1,  # day 53 DKA, inside the day 50-53 stay (the day 2 DKA is outpatient)
        (1, T0 + timedelta(days=53)): 0,
        (2, T0): 1,  # day 10 DKA in the ED stay
        (3, T0): 0,  # day 30 DKA outside any stay
    }
    keys = ["subject_id", "trigger", "index_timestamp", "label"]
    assert got.select(keys).equals(expected.select(keys))


def test_bare_during_predicate_is_not_pruned(tmp_path, shard):
    full, expected = _run(tmp_path, shard, BARE_TASK, prune=False)
    pruned, got = _run(tmp_path, shard, BARE_TASK, prune=True)
    assert pruned.height == full.height
    assert got.equals(expected)


@pytest.mark.parametrize("name", ["__during_row", "__during_t", "__during_e"])
def test_any_predicate_name_works(name):
    """The temporary row key cannot collide with a predicate name, as output or as input."""
    data = pl.DataFrame(
        {
            "subject_id": [1, 1, 1],
            "timestamp": [T0, T0 + timedelta(days=1), T0 + timedelta(days=2)],
            "adm": [1, 0, 0],
            "dis": [0, 0, 1],
        }
    )
    cfg = DuringPredicateConfig(opens="adm", closes="dis")
    assert add_during_predicate(data, name, cfg)[name].to_list() == [1, 1, 1]
    renamed = data.rename({"dis": name})
    cfg = DuringPredicateConfig(opens="adm", closes=name)
    assert add_during_predicate(renamed, "in_stay", cfg)["in_stay"].to_list() == [1, 1, 1]


@pytest.mark.parametrize(
    "truncate,reason",
    [
        ("0d", "a zero duration"),
        ("00h0m", "a zero duration"),
        ("\uff11d", "not a polars duration string"),
        ("1d\n", "not a polars duration string"),
        ("99999999999999999999d", "longer than polars can represent"),
        ("9223372036854775807d", "longer than polars can represent"),
    ],
)
def test_truncate_rejected_before_polars(truncate, reason):
    """Polars 1.30 panics on these (a BaseException); newer versions accept some and truncate wrongly."""
    with pytest.raises(ValueError, match=reason):
        DuringPredicateConfig(opens="adm", closes="dis", truncate=truncate)


def test_during_column_filter_stays_a_plain_predicate(tmp_path):
    """A filter on a MEDS column named ``during`` keeps working as it did before during predicates."""
    cfg = _load(
        tmp_path,
        """
predicates:
  night_hr: {code: HR, during: night}
  night_bp: {code: BP, during: {regex: "^ni"}}
  x: {expr: "or(night_hr, night_bp)"}
trigger: x
windows: {}
""",
    )
    assert cfg.predicates["night_hr"].other_cols == {"during": "night"}
    assert cfg.predicates["night_bp"].other_cols == {"during": {"regex": "^ni"}}
