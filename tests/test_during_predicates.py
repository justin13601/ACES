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


def _floor(cfg: DuringPredicateConfig, t: datetime) -> datetime:
    return t if cfg.truncate is None else pl.select(pl.lit(t).dt.truncate(cfg.truncate)).item()


def _reference(data: pl.DataFrame, cfg: DuringPredicateConfig) -> list[int]:
    """The during predicate by replaying each subject's events into explicit intervals, one row at a time.

    At each timestamp the closes first end the interval open before it, each further close ends a zero-length
    interval with one open, and an open left over starts a new interval (opens while open change nothing).
    """
    rows = data.to_dicts()
    intervals = {}  # subject -> [(start, end or None)]
    for subject_id in {r["subject_id"] for r in rows}:
        counts = {}
        for r in rows:
            if r["subject_id"] == subject_id and r["timestamp"] is not None:
                u = _floor(cfg, r["timestamp"])
                a, b = counts.get(u, (0, 0))
                counts[u] = (a + r["o"], b + r["c"])
        found, start = [], None
        for u in sorted(counts):
            a, b = counts[u]
            if start is not None and b > 0:
                found.append((start, u))
                start, b = None, b - 1
            if start is None:
                found.extend([(u, u)] * min(a, b))
                if a > b:
                    start = u
        if start is not None:
            found.append((start, None))
        intervals[subject_id] = found

    def inside(t: datetime, start: datetime, end: datetime | None) -> bool:
        after_start = start < t or (start == t and cfg.start_inclusive)
        before_end = end is None or t < end or (t == end and cfg.end_inclusive)
        return after_start and before_end

    out = []
    for r in rows:
        t = None if r["timestamp"] is None else _floor(cfg, r["timestamp"])
        out.append(int(t is not None and any(inside(t, *i) for i in intervals[r["subject_id"]])))
    return out


def _v2_reference(data: pl.DataFrame, cfg: DuringPredicateConfig) -> list[int]:
    """The rule before ties were read from the state before them: the latest opens at or before ``t`` is later
    than the latest closes before ``t``. It must agree wherever opens and closes never share a timestamp."""
    rows = data.to_dicts()
    out = []
    for row in rows:
        if row["timestamp"] is None:
            out.append(0)
            continue
        t = _floor(cfg, row["timestamp"])
        same = [r for r in rows if r["subject_id"] == row["subject_id"] and r["timestamp"] is not None]
        opens = [_floor(cfg, r["timestamp"]) for r in same if r["o"] > 0]
        closes = [_floor(cfg, r["timestamp"]) for r in same if r["c"] > 0]
        o = max((u for u in opens if (u <= t if cfg.start_inclusive else u < t)), default=None)
        c = max((u for u in closes if (u < t if cfg.end_inclusive else u <= t)), default=None)
        out.append(int(o is not None and (c is None or c < o)))
    return out


def _has_ties(data: pl.DataFrame, cfg: DuringPredicateConfig) -> bool:
    t = pl.col("timestamp")
    floored = t.dt.truncate(cfg.truncate) if cfg.truncate else t
    days = (
        data.filter(t.is_not_null()).group_by("subject_id", floored).agg(pl.col("o").sum(), pl.col("c").sum())
    )
    return days.filter((pl.col("o") > 0) & (pl.col("c") > 0)).height > 0


def _random_data(rng: random.Random, ties: bool = True) -> pl.DataFrame:
    """Up to 3 subjects with events every 8 hours, so that ``truncate: 1d`` puts up to 3 on one day, and some
    timestamps on two rows; a row holds up to 2 opens and 2 closes events (with ``ties``), or opens or closes
    only.

    The null-time row of a subject may match ``opens`` or ``closes``: it must count nothing.
    """
    kinds = (
        ["o", "c", "oc", "oo", "cc", "ooc", "occ", "oocc", "", "", ""] if ties else ["o", "c", "oo", "cc", ""]
    )
    rows = []
    for subject_id in range(1, rng.randint(2, 4)):
        rows.append(
            {"subject_id": subject_id, "timestamp": None, "o": rng.randint(0, 1), "c": rng.randint(0, 1)}
        )
        times = sorted(T0 + timedelta(hours=rng.randint(0, 60) * 8) for _ in range(rng.randint(1, 14)))
        for t in times:
            kind = rng.choice(kinds)
            rows.append(
                {"subject_id": subject_id, "timestamp": t, "o": kind.count("o"), "c": kind.count("c")}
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
    {"truncate": "1d", "start_inclusive": False},
    {"truncate": "1d", "start_inclusive": False, "end_inclusive": False},
]
OPTION_IDS = lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default"  # noqa: E731


@pytest.mark.parametrize("options", OPTIONS, ids=OPTION_IDS)
def test_matches_reference(options):
    cfg = DuringPredicateConfig(opens="o", closes="c", **options)
    rng = random.Random(0)
    for _ in range(40):
        data = _random_data(rng)
        got = add_during_predicate(data, "d", cfg)
        assert got.select("subject_id", "timestamp", "o", "c").equals(data), (
            "rows and their order are unchanged"
        )
        assert got["d"].to_list() == _reference(data, cfg)


@pytest.mark.parametrize("options", OPTIONS, ids=OPTION_IDS)
def test_unchanged_without_ties(options):
    """Where opens and closes never share a (floored) timestamp, the rule is the latest-event rule."""
    cfg = DuringPredicateConfig(opens="o", closes="c", **options)
    rng = random.Random(1)
    checked = 0
    while checked < 25:
        data = _random_data(rng, ties=False)
        if _has_ties(data, cfg):
            continue
        assert add_during_predicate(data, "d", cfg)["d"].to_list() == _v2_reference(data, cfg)
        checked += 1


def _days(subject_id: int, days: list[tuple[int, int, int]]) -> pl.DataFrame:
    """Rows (day, opens, closes) of one subject at midnight, as date-only data."""
    return pl.DataFrame(
        {
            "subject_id": [subject_id] * len(days),
            "timestamp": [T0 + timedelta(days=d) for d, _, _ in days],
            "o": [o for _, o, _ in days],
            "c": [c for _, _, c in days],
        },
        schema={"subject_id": pl.Int64, "timestamp": pl.Datetime("us"), "o": pl.Int64, "c": pl.Int64},
    )


def _inside(data: pl.DataFrame, **options) -> list[int]:
    return add_during_predicate(data, "d", DuringPredicateConfig(opens="o", closes="c", **options))[
        "d"
    ].to_list()


@pytest.mark.parametrize(
    "days,expected",
    [
        # back-to-back stays: day 0-3 and day 3-6; day 4 and 5 are in the second stay
        ([(0, 1, 0), (3, 1, 1), (4, 0, 0), (5, 0, 0), (6, 0, 1), (7, 0, 0)], [1, 1, 1, 1, 1, 0]),
        # a one-day stay on day 2: inside on that day only
        ([(1, 0, 0), (2, 1, 1), (3, 0, 0)], [0, 1, 0]),
        # a day 0-3 stay, then a one-day stay on day 3: outside after day 3
        ([(0, 1, 0), (3, 1, 2), (4, 0, 0)], [1, 1, 0]),
        # a one-day visit and a day 2-5 stay both open on day 2: inside until day 5
        ([(2, 2, 1), (3, 0, 0), (5, 0, 1), (6, 0, 0)], [1, 1, 1, 0]),
        # back-to-back stays on days 0-3 and 3-6 and a one-day stay on day 3: still inside after day 3
        ([(0, 1, 0), (3, 2, 2), (4, 0, 0), (6, 0, 1)], [1, 1, 1, 1]),
        # a close with nothing open changes nothing; a second close too
        ([(0, 0, 1), (1, 1, 0), (2, 0, 1), (3, 0, 1), (4, 0, 0)], [0, 1, 1, 0, 0]),
    ],
    ids=[
        "back_to_back",
        "one_day",
        "one_day_after_close",
        "visit_and_stay_open",
        "three_stays",
        "extra_closes",
    ],
)
def test_day_resolution_stays(days, expected):
    data = _days(1, days)
    assert _inside(data) == expected
    # the same rows within each day at different hours, floored to the day
    hours = data.with_columns(pl.col("timestamp") + pl.duration(hours=pl.int_range(pl.len()) % 3 + 7))
    assert _inside(hours, truncate="1d") == expected


def test_repeated_opens():
    """Opens at one timestamp count, as each opens event does; between timestamps they change nothing."""
    # many opens at day 0 (e.g. drug administrations), more opens later, then one close: closed after it
    data = _days(1, [(0, 5, 0), (1, 3, 0), (2, 0, 1), (3, 0, 0)])
    assert _inside(data) == [1, 1, 1, 0]
    # opens tied with a close outnumber it: the interval is open after the tie, whatever it was before
    assert _inside(_days(1, [(0, 5, 1), (1, 0, 0)])) == [1, 1]
    assert _inside(_days(1, [(0, 1, 0), (1, 5, 1), (2, 0, 0)])) == [1, 1, 1]
    # one open tied with one close: the interval is as it was before the tie
    assert _inside(_days(1, [(0, 1, 1), (1, 0, 0)])) == [1, 0]
    assert _inside(_days(1, [(-1, 1, 0), (0, 1, 1), (1, 0, 0)])) == [1, 1, 1]


@pytest.mark.parametrize("before", [0, 1], ids=["closed_before", "open_before"])
@pytest.mark.parametrize("start_inclusive", [True, False])
@pytest.mark.parametrize("end_inclusive", [True, False])
def test_tie_at_the_evaluated_row(before, start_inclusive, end_inclusive):
    """Opens and closes at the evaluated row's timestamp, for every inclusivity setting."""
    opts = {"start_inclusive": start_inclusive, "end_inclusive": end_inclusive}
    prefix = [(-1, 1, 0)] if before else []
    n = len(prefix)
    # one open and one close: the interval ending there and the one starting there (if open before), or a
    # zero-length one (if closed before)
    row = _inside(_days(1, [*prefix, (0, 1, 1), (1, 0, 0)]), **opts)[n:]
    in_tie = (end_inclusive or start_inclusive) if before else (start_inclusive and end_inclusive)
    assert row == [int(in_tie), before]
    # two opens and one close: open after the tie; the row is in the interval starting there
    row = _inside(_days(1, [*prefix, (0, 2, 1), (1, 0, 0)]), **opts)[n:]
    assert row == [int(start_inclusive or (before and end_inclusive)), 1]
    # one open and two closes: closed after the tie; the row is in the interval ending there or in a
    # zero-length one
    row = _inside(_days(1, [*prefix, (0, 1, 2), (1, 0, 0)]), **opts)[n:]
    assert row == [int(end_inclusive and (before or start_inclusive)), 0]


def test_truncate_makes_a_day_one_timestamp():
    """With ``truncate``, events on one day are simultaneous: their order within the day is not used.

    (OMOP visit starts are often date-only, at midnight, while their ends have a time, so the order within a
    day is not reliable there.)
    """
    hours = [T0 + timedelta(hours=h) for h in (8, 9, 10, 30)]
    # two opens and then a close on one day count as two opens and one close at that day: open after it
    data = pl.DataFrame({"subject_id": [1] * 4, "timestamp": hours, "o": [1, 1, 0, 0], "c": [0, 0, 1, 0]})
    assert _inside(data) == [1, 1, 1, 0]
    assert _inside(data, truncate="1d") == [1, 1, 1, 1]
    # an open interval with an opens event and then a closes event on one day: one open and one close on that
    # day, so it stays open (as when a stay ends on the day the next one starts)
    data = pl.DataFrame({"subject_id": [1] * 4, "timestamp": hours, "o": [0, 1, 0, 0], "c": [0, 0, 1, 0]})
    data = pl.concat([_days(1, [(-2, 1, 0)]), data])
    assert _inside(data) == [1, 1, 1, 1, 0]
    assert _inside(data, truncate="1d") == [1, 1, 1, 1, 1]


def test_duplicate_rows_count():
    """Each opens or closes event counts, so a duplicated event changes a tie: a duplicated discharge on the
    day the next stay opens closes the interval; a duplicated admission of a one-day stay leaves it open."""
    assert _inside(_days(1, [(0, 1, 0), (3, 1, 2), (4, 0, 0)])) == [1, 1, 0]
    assert _inside(_days(1, [(0, 2, 1), (1, 0, 0)])) == [1, 1]


def test_subjects_are_independent():
    """An interval open at the end of one subject's record does not carry over to the next subject."""
    data = pl.concat([_days(1, [(0, 1, 0), (3, 1, 1)]), _days(2, [(3, 0, 0), (4, 1, 1), (5, 0, 0)])])
    assert _inside(data) == [1, 1, 0, 1, 0]
    assert _inside(data, truncate="1d") == [1, 1, 0, 1, 0]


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


# Date-only stays (OMOP visit dates), each subject indexed at its first discharge.
DAY_EVENTS = [
    # back-to-back stays on days 0-3 and 3-8: the day 5 DKA is in the second stay
    *_events(4, [(None, "GENDER//F"), (0, "ADMISSION"), (3, "DISCHARGE"), (3, "ADMISSION"), (5, "LAB//other"),
                 (5, "DIAGNOSIS//DKA"), (8, "DISCHARGE"), (9, "LAB//other")]),
    # a day 0-3 stay and a one-day stay on day 3: the day 5 DKA is outside any stay
    *_events(5, [(None, "GENDER//M"), (0, "ADMISSION"), (3, "DISCHARGE"), (3, "ADMISSION"), (3, "DISCHARGE"),
                 (5, "DIAGNOSIS//DKA"), (6, "LAB//other")]),
    # a day 0-2 stay, then a one-day stay on day 4 with the DKA: inside on that day
    *_events(6, [(None, "GENDER//M"), (0, "ADMISSION"), (2, "DISCHARGE"), (4, "ADMISSION"),
                 (4, "DIAGNOSIS//DKA"), (4, "DISCHARGE"), (7, "LAB//other")]),
    # a one-day stay on day 1 (the index), then the DKA on day 2, outside
    *_events(7, [(None, "GENDER//F"), (1, "ADMISSION"), (1, "DISCHARGE"), (2, "DIAGNOSIS//DKA")]),
]  # fmt: skip

DAY_TASK = """
predicates:
  admission: {code: ADMISSION}
  discharge: {code: DISCHARGE}
  dka: {code: DIAGNOSIS//DKA}
  in_hospital: {during: {opens: admission, closes: discharge, truncate: 1d}}
  dka_in_stay: {expr: "and(dka, in_hospital)"}
trigger: discharge
windows:
  input: {start: null, end: trigger, start_inclusive: True, end_inclusive: True, index_timestamp: end}
  target: {start: trigger, end: start + 365d, start_inclusive: False, end_inclusive: True,
           label: dka_in_stay}
"""


@pytest.mark.parametrize("seed", [1, 2])
def test_end_to_end_day_resolution_stays_and_pruning(tmp_path, seed):
    (tmp_path / "data").mkdir()
    path = tmp_path / "data" / "0.parquet"
    events = DAY_EVENTS + EVENTS
    random.Random(seed).shuffle(events)  # unsorted input
    pl.DataFrame(
        events, schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String}
    ).write_parquet(path)
    full, expected = _run(tmp_path, path, DAY_TASK, prune=False)
    pruned, got = _run(tmp_path, path, DAY_TASK, prune=True)
    assert pruned.height < full.height, "the data has prunable rows"
    keys = ["subject_id", "trigger", "index_timestamp", "label"]
    assert got.select(keys).equals(expected.select(keys))
    labels = {(r["subject_id"], (r["trigger"] - T0).days): r["label"] for r in got.to_dicts()}
    assert {k: v for k, v in labels.items() if k[0] >= 4} == {
        (4, 3): 1,  # the day 5 DKA is in the day 3-8 stay
        (4, 8): 0,
        (5, 3): 0,  # the day 3 one-day stay closed what was open
        (6, 2): 1,  # the day 4 DKA is in the day 4 one-day stay
        (6, 4): 0,
        (7, 1): 0,
    }
    # the original subjects: no ED predicate here, so the ED-stay DKA of subject 2 is outside
    assert {k: v for k, v in labels.items() if k[0] < 4} == {(1, 0): 1, (1, 53): 0, (2, 0): 0, (3, 0): 0}


@pytest.mark.parametrize("name", ["s", "t", "a", "b", "q", "step", "first", "last", "new_subject"])
def test_any_predicate_name_works(name):
    """The scan's own columns cannot collide with a predicate name, as output or as input."""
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
