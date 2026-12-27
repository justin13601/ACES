"""Tests for ``within`` predicates: a count of another predicate in a window relative to each event.

They check the semantics against a brute-force reference on random data, the config validation, pruning (on
and off must agree), the special predicates and an end-to-end task where the label is an event qualified by
``and(event, within)``.
"""

import random
from datetime import datetime, timedelta

import polars as pl
import pytest
from omegaconf import DictConfig

from aces.config import TaskExtractorConfig, WithinPredicateConfig
from aces.predicates import add_within_predicate, get_predicates_df
from aces.query import query

T0 = datetime(2020, 1, 1)


def _brute_force(data: pl.DataFrame, cfg: WithinPredicateConfig) -> list[int]:
    """The within predicate by its definition, one row at a time."""

    def floor(t: datetime) -> datetime:
        if cfg.truncate is None:
            return t
        return pl.select(pl.lit(t).dt.truncate(cfg.truncate)).item()

    out = []
    rows = data.to_dicts()
    for row in rows:
        if row["timestamp"] is None:
            out.append(0)
            continue
        t = floor(row["timestamp"])
        n = 0
        for other in rows:
            if other["subject_id"] != row["subject_id"] or other["timestamp"] is None:
                continue
            u = floor(other["timestamp"])
            if cfg.start_offset is not None:
                lo = t + cfg.start_offset
                if u < lo or (u == lo and not cfg.start_inclusive):
                    continue
            if cfg.end_offset is not None:
                hi = t + cfg.end_offset
                if u > hi or (u == hi and not cfg.end_inclusive):
                    continue
            n += other["x"]
        out.append(int(n >= cfg.min and (cfg.max is None or n <= cfg.max)))
    return out


def _random_data(rng: random.Random) -> pl.DataFrame:
    rows = []
    for subject_id in range(1, rng.randint(2, 4)):
        rows.append({"subject_id": subject_id, "timestamp": None, "x": 0})
        times = sorted({T0 + timedelta(hours=rng.randint(-200, 200) * 6) for _ in range(rng.randint(1, 12))})
        rows += [{"subject_id": subject_id, "timestamp": t, "x": rng.choice([0, 0, 1, 2])} for t in times]
    return pl.DataFrame(rows, schema={"subject_id": pl.Int64, "timestamp": pl.Datetime("us"), "x": pl.Int64})


WINDOWS = [
    {"start": "1d", "end": "30d"},
    {"start": "-30d", "end": "30d", "min": 2},
    {"start": None, "end": "0d", "max": 0},
    {"start": None, "end": "0d", "end_inclusive": False, "max": 0},
    {"start": "0d", "end": None, "start_inclusive": False},
    {"start": "-1d", "end": "1d", "truncate": "1d"},
    {"start": "0d", "end": "0d"},
    {"start": "0d", "end": "0d", "truncate": "1d", "min": 1, "max": 2},
    {"start": "-12h", "end": "-6h", "start_inclusive": False, "end_inclusive": False},
    {"start": None, "end": None, "min": 3},
    {"start": None, "end": "-1d", "truncate": "1w"},
]


@pytest.mark.parametrize("window", WINDOWS, ids=lambda w: ",".join(f"{k}={v}" for k, v in w.items()))
def test_matches_brute_force(window):
    cfg = WithinPredicateConfig(of="x", **window)
    rng = random.Random(0)
    for _ in range(25):
        data = _random_data(rng)
        got = add_within_predicate(data, "w", cfg)
        assert got.select("subject_id", "timestamp", "x").equals(data), "rows and their order are unchanged"
        assert got["w"].to_list() == _brute_force(data, cfg)


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"of": "x", "start": "2d", "end": "1d"}, "is after its end"),
        ({"of": "x", "start": "0d", "end": "0d", "start_inclusive": False}, "is empty"),
        ({"of": "x", "min": 0}, "always true"),
        ({"of": "x", "min": 3, "max": 2}, "must be >= min"),
        ({"of": "x", "start": "yesterday"}, "Could not parse"),
        ({"of": "x", "truncate": "daily"}, "polars duration"),
    ],
)
def test_invalid_configs(spec, message):
    with pytest.raises(ValueError, match=message):
        WithinPredicateConfig(**spec)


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
  near_male: {within: {of: male, start: -1d, end: 1d}}
  adm_near_male: {expr: "and(adm, near_male)"}
patient_demographics:
  male: {code: GENDER//M}
trigger: adm_near_male
windows: {}
""",
        )
    with pytest.raises(ValueError, match="not a directed acyclic graph"):
        _load(
            tmp_path,
            """
predicates:
  adm: {code: ADM}
  loop: {within: {of: loop, start: -1d, end: 0d}}
  adm_loop: {expr: "and(adm, loop)"}
trigger: adm_loop
windows: {}
""",
        )
    with pytest.raises(KeyError, match="'missing'"):
        _load(
            tmp_path,
            """
predicates:
  adm: {code: ADM}
  near: {within: {of: missing, start: -1d, end: 0d}}
trigger: near
windows: {}
""",
        )
    with pytest.raises(ValueError, match="together with other keys: code"):
        _load(
            tmp_path,
            """
predicates:
  near: {code: ADM, within: {of: adm, start: -1d, end: 0d}}
  adm: {code: ADM}
trigger: near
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
            (-400, "LAB//other"),
            (0, "DISCHARGE"),
            (3, "DIAGNOSIS//HF"),
            (3, "DIAGNOSIS//HF"),  # two HF rows at one timestamp: counted twice
            (3, "LAB//other"),
            (40, "DIAGNOSIS//HF"),
            (100, "DISCHARGE"),
            (200, "DIAGNOSIS//T1DM"),
            (210, "DIAGNOSIS//HF"),
            (500, "LAB//other"),
        ],
    ),
    *_events(
        2,
        [
            (None, "GENDER//F"),
            (-20, "MEDS_BIRTH"),  # born 20 days before the first discharge
            (0, "DISCHARGE"),
            (5, "LAB//other"),
            (10, "DIAGNOSIS//HF"),
            (300, "DIAGNOSIS//HF"),
        ],
    ),
    *_events(3, [(None, "GENDER//F"), (0, "DISCHARGE"), (2, "DIAGNOSIS//HF"), (2.5, "LAB//other")]),
]

# The label is a heart-failure event in the year after a discharge that is
# - confirmed by another HF event 1 to 365 days later (hf_confirmed),
# - not preceded by type 1 diabetes (no_t1dm_before, an absence: max 0),
# - at age >= 365 days (a within predicate on MEDS_BIRTH), and
# - observed for 30 days before it (_ANY_EVENT at least 30 days earlier).
TASK = """
predicates:
  discharge: {code: DISCHARGE}
  hf: {code: DIAGNOSIS//HF}
  t1dm: {code: DIAGNOSIS//T1DM}
  birth: {code: MEDS_BIRTH}
  hf_again: {within: {of: hf, start: 1d, end: 365d}}
  no_t1dm_before: {within: {of: t1dm, start: null, end: 0d, max: 0}}
  aged_1y: {within: {of: birth, start: null, end: -365d}}
  observed_30d: {within: {of: _ANY_EVENT, start: null, end: -30d, truncate: 1d}}
  hf_qualified: {expr: "and(hf, hf_again, no_t1dm_before, aged_1y, observed_30d)"}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           label: hf_qualified}
"""

# Without _ANY_EVENT (so pruning applies) and with _RECORD_START.
PRUNABLE_TASK = """
predicates:
  discharge: {code: DISCHARGE}
  hf: {code: DIAGNOSIS//HF}
  t1dm: {code: DIAGNOSIS//T1DM}
  hf_twice: {within: {of: hf, start: -365d, end: 365d, min: 2}}
  no_t1dm_before: {within: {of: t1dm, start: null, end: 0d, max: 0}}
  record_started_30d_before: {within: {of: _RECORD_START, start: null, end: -30d}}
  hf_qualified: {expr: "and(hf, hf_twice, no_t1dm_before, record_started_30d_before)"}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           label: hf_qualified}
"""

# A within predicate used on its own (here in a window constraint) sees rows that match no predicate.
BARE_TASK = """
predicates:
  discharge: {code: DISCHARGE}
  hf: {code: DIAGNOSIS//HF}
  no_hf_within_5d: {within: {of: hf, start: -5d, end: 5d, max: 0}}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           has: {no_hf_within_5d: "(2, None)"}, label: hf}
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
    result = query(_load(tmp_path, text), predicates_df)
    return predicates_df, result.sort(["subject_id", "trigger"])


def test_end_to_end_labels(tmp_path, shard):
    _, result = _run(tmp_path, shard, TASK, prune=True)
    labels = {(r["subject_id"], r["trigger"]): r["label"] for r in result.to_dicts()}
    assert labels == {
        # Day 3 HF (two rows) is confirmed by day 40, no T1DM before, aged ~25 y, observed since day -400.
        (1, T0): 2,
        # Day 210 HF has T1DM (day 200) before it and no later HF.
        (1, T0 + timedelta(days=100)): 0,
        # Day 10 HF is confirmed (day 300), but the subject is 30 days old: not aged 1 year.
        (2, T0): 0,
        # Day 2 HF: no confirmation, and only 2 days of record before it.
        (3, T0): 0,
    }


def test_any_event_disables_pruning(tmp_path, shard):
    full, expected = _run(tmp_path, shard, TASK, prune=False)
    pruned, got = _run(tmp_path, shard, TASK, prune=True)
    assert pruned.height == full.height
    assert got.equals(expected)


def _without_within_summaries(result: pl.DataFrame, names: set[str]) -> pl.DataFrame:
    """Drops within predicates from the window summaries: there they count rows, and pruning removes rows."""
    summaries = [c for c in result.columns if c.endswith("_summary")]
    return result.with_columns(
        pl.struct([pl.col(c).struct.field(f) for f in result[c].struct.fields if f not in names]).alias(c)
        for c in summaries
    )


def test_pruning_does_not_change_results(tmp_path, shard):
    full, expected = _run(tmp_path, shard, PRUNABLE_TASK, prune=False)
    pruned, got = _run(tmp_path, shard, PRUNABLE_TASK, prune=True)
    assert pruned.height < full.height, "the data has prunable rows"
    assert expected["label"].sum() > 0
    # Labels, cohort and every predicate the task uses (here: inside and(...)) are unchanged.
    assert got.select("subject_id", "trigger", "index_timestamp", "label").equals(
        expected.select("subject_id", "trigger", "index_timestamp", "label")
    )
    within = {"hf_twice", "no_t1dm_before", "record_started_30d_before"}
    assert _without_within_summaries(got, within).equals(_without_within_summaries(expected, within))


def test_bare_within_predicate_is_not_pruned(tmp_path, shard):
    full, expected = _run(tmp_path, shard, BARE_TASK, prune=False)
    pruned, got = _run(tmp_path, shard, BARE_TASK, prune=True)
    assert pruned.height == full.height
    assert got.equals(expected)


def test_within_of_derived_and_within(tmp_path, shard):
    text = """
predicates:
  discharge: {code: DISCHARGE}
  hf: {code: DIAGNOSIS//HF}
  t1dm: {code: DIAGNOSIS//T1DM}
  dx: {expr: "or(hf, t1dm)"}
  dx_again: {within: {of: dx, start: 1d, end: 365d}}
  confirmed_dx: {expr: "and(dx, dx_again)"}
  after_confirmed: {within: {of: confirmed_dx, start: null, end: 0d, end_inclusive: false}}
  hf_after_confirmed: {expr: "and(hf, after_confirmed)"}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           label: hf_after_confirmed}
"""
    _, result = _run(tmp_path, shard, text, prune=True)
    # Derived columns are 0/1 per timestamp: day 3 counts once for dx, then the days 40, 210 HF follow it.
    labels = {(r["subject_id"], r["trigger"]): r["label"] for r in result.to_dicts()}
    assert labels[(1, T0)] == 2  # days 40 and 210
    assert labels[(1, T0 + timedelta(days=100))] == 1  # day 210
    assert labels[(2, T0)] == 1  # day 300 (day 10 is confirmed by it)
    assert labels[(3, T0)] == 0
    _, expected = _run(tmp_path, shard, text, prune=False)
    assert result["label"].equals(expected["label"])


def test_age_in_calendar_years():
    """``truncate: 1y`` with ``end: -(365 * A)d`` is ``YEAR(event) - YEAR(birth) >= A`` (OMOP/Circe age)."""
    rng = random.Random(3)
    rows, want = [], []
    for subject_id in range(1, 200):
        birth = datetime(1950, 1, 1) + timedelta(days=rng.randint(0, 20000))
        event = birth + timedelta(days=rng.randint(17 * 365 - 400, 18 * 365 + 400))
        rows += [
            {"subject_id": subject_id, "timestamp": birth, "birth": 1},
            {"subject_id": subject_id, "timestamp": event, "birth": 0},
        ]
        want += [0, int(event.year - birth.year >= 18)]
    data = pl.DataFrame(
        rows, schema={"subject_id": pl.Int64, "timestamp": pl.Datetime("us"), "birth": pl.Int64}
    )
    cfg = WithinPredicateConfig(of="birth", start=None, end=f"-{18 * 365}d", truncate="1y")
    got = add_within_predicate(data, "adult", cfg)["adult"].to_list()
    # The birth row itself is 0 (born less than 18 years before itself); compare the event rows.
    assert got[1::2] == want[1::2]
    assert 0 < sum(want) < len(want) // 2


def test_or_of_within_inside_and_is_pruned(tmp_path, shard):
    """``or(within_1, within_2)`` is non-zero at unmatched rows, but inside ``and(hf, ...)`` it is still
    safe."""
    text = """
predicates:
  discharge: {code: DISCHARGE}
  hf: {code: DIAGNOSIS//HF}
  t1dm: {code: DIAGNOSIS//T1DM}
  hf_soon_after: {within: {of: hf, start: 1d, end: 60d}}
  no_t1dm_before: {within: {of: t1dm, start: null, end: 0d, max: 0}}
  either: {expr: "or(hf_soon_after, no_t1dm_before)"}
  hf_qualified: {expr: "and(hf, either)"}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           label: hf_qualified}
"""
    full, expected = _run(tmp_path, shard, text, prune=False)
    pruned, got = _run(tmp_path, shard, text, prune=True)
    assert pruned.height < full.height
    keys = ["subject_id", "trigger", "index_timestamp", "label"]
    assert got.select(keys).equals(expected.select(keys))


@pytest.mark.parametrize("name", ["__within_row", "__within_t", "__within_n", "__within_cum", "__within_q"])
def test_any_predicate_name_works(name):
    """The temporary row key cannot collide with a predicate name, as output or as input."""
    data = pl.DataFrame(
        {
            "subject_id": [1, 1, 1],
            "timestamp": [T0, T0 + timedelta(days=1), T0 + timedelta(days=2)],
            "hf": [1, 0, 0],
        }
    )
    cfg = WithinPredicateConfig(of="hf", start="0d", end="1d")
    want = add_within_predicate(data, "near_hf", cfg)["near_hf"].to_list()
    assert add_within_predicate(data, name, cfg)[name].to_list() == want
    renamed = data.rename({"hf": name})
    cfg = WithinPredicateConfig(of=name, start="0d", end="1d")
    assert add_within_predicate(renamed, "near_hf", cfg)["near_hf"].to_list() == want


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
        WithinPredicateConfig(of="hf", truncate=truncate)


def test_within_column_filter_stays_a_plain_predicate(tmp_path):
    """A filter on a MEDS column named ``within`` keeps working as it did before within predicates."""
    cfg = _load(
        tmp_path,
        """
predicates:
  a: {code: HR, within: night}
  b: {code: BP, within: {regex: "^ni"}}
  x: {expr: "or(a, b)"}
trigger: x
windows: {}
""",
    )
    assert cfg.predicates["a"].other_cols == {"within": "night"}
    assert cfg.predicates["b"].other_cols == {"within": {"regex": "^ni"}}


LOOK_AHEAD_TASK = """
predicates:
  hf: {{code: HF}}
  death: {{code: DEATH}}
  hf_again: {{within: {{of: hf, {window}}}}}
  confirmed: {{expr: "and(hf, hf_again)"}}
trigger: {trigger}
windows:
  input:
    start: null
    end: trigger
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
    has: {input_has}
  target:
    start: trigger
    end: start + 30d
    start_inclusive: false
    end_inclusive: true
    label: {label}
    has: {target_has}
"""


def _look_ahead_warnings(tmp_path, caplog, **kwargs) -> list[str]:
    fields = {
        "window": "start: 1d, end: 365d",
        "trigger": "hf",
        "input_has": "{}",
        "label": "death",
        "target_has": "{}",
    }
    caplog.clear()
    with caplog.at_level("WARNING", logger="aces.config"):
        _load(tmp_path, LOOK_AHEAD_TASK.format(**{**fields, **kwargs}))
    return [r.getMessage() for r in caplog.records if "can count events after" in r.getMessage()]


@pytest.mark.parametrize(
    "kwargs, used_by",
    [
        ({"trigger": "confirmed"}, "the trigger"),
        ({"trigger": "hf_again"}, "the trigger"),
        ({"input_has": '{confirmed: "(None, 0)"}'}, "window 'input'"),
        ({"window": "start: -30d", "trigger": "confirmed"}, "the trigger"),  # no end
        ({"window": "start: -1d, end: 0d, truncate: 1d", "trigger": "confirmed"}, "the trigger"),
    ],
)
def test_look_ahead_warning(tmp_path, caplog, kwargs, used_by):
    """A within predicate that can see after the event warns when it selects the trigger or is used by a
    window before the label: the cohort then depends on the future."""
    (message,) = _look_ahead_warnings(tmp_path, caplog, **kwargs)
    assert message.startswith(f"Predicate '{kwargs.get('trigger', 'confirmed')}' is used by {used_by}")
    assert "via the within predicate hf_again" in message


@pytest.mark.parametrize(
    "kwargs",
    [
        {"label": "confirmed"},  # the label looks ahead by design
        {"target_has": '{confirmed: "(None, 0)"}'},  # so does the label window
        {"window": "start: -365d, end: -1d", "trigger": "confirmed"},
        {"window": "start: null, end: 0d", "trigger": "confirmed"},  # the event's own timestamp is known
        {"window": "start: -1d, end: 0d, end_inclusive: false, truncate: 1d", "trigger": "confirmed"},
    ],
)
def test_no_look_ahead_warning(tmp_path, caplog, kwargs):
    assert _look_ahead_warnings(tmp_path, caplog, **kwargs) == []


def test_look_ahead_propagates_through_within(tmp_path, caplog):
    """A backward window over a predicate that looks ahead still looks ahead."""
    caplog.clear()
    with caplog.at_level("WARNING", logger="aces.config"):
        cfg = _load(
            tmp_path,
            """
predicates:
  hf: {code: HF}
  hf_again: {within: {of: hf, start: 1d, end: 365d}}
  confirmed: {expr: "and(hf, hf_again)"}
  confirmed_before: {within: {of: confirmed, end: -1d}}
  hf_after_confirmed: {expr: "and(hf, confirmed_before)"}
trigger: hf_after_confirmed
windows: {}
""",
        )
    assert cfg.look_ahead_sources()["hf_after_confirmed"] == ["hf_again"]
    assert "Predicate 'hf_after_confirmed' is used by the trigger" in caplog.text
