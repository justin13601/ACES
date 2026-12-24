"""Tests for ``change`` predicates: a measurement compared with the same subject's earlier values.

The reference is written from the definition, on the raw MEDS rows, in exact arithmetic on the recorded
decimal values (the data stores them as 32-bit floats). It shares no code with the implementation.
"""

import random
from datetime import datetime, timedelta
from fractions import Fraction

import polars as pl
import pytest
from omegaconf import DictConfig

from aces.config import ChangePredicateConfig, TaskExtractorConfig
from aces.predicates import get_predicates_df
from aces.query import query

T0 = datetime(2020, 1, 1)
SCHEMA = {
    "subject_id": pl.Int64,
    "time": pl.Datetime("us"),
    "code": pl.String,
    "numeric_value": pl.Float32,
}


def _reference(rows: list[dict], cfg: ChangePredicateConfig, code: str = "CREAT") -> set[tuple]:
    """The (subject, time) pairs at which the change predicate is 1, one measurement at a time."""
    measured = [
        (r["subject_id"], r["time"], Fraction(r["numeric_value"]))
        for r in rows
        if r["code"] == code
        and r["time"] is not None
        and r["numeric_value"] not in (None, "nan", "inf", "-inf")
    ]
    hits = set()
    for subject, t, value in measured:
        earlier = [
            (u, v)
            for s, u, v in measured
            if s == subject
            and u < t
            and u <= t + cfg.end_offset
            and (cfg.start_offset is None or u >= t + cfg.start_offset)
            and (v > 0 or not cfg.is_ratio)
        ]
        if not earlier:
            continue
        if cfg.vs == "last":
            latest = max(u for u, _ in earlier)
            tied = [v for u, v in earlier if u == latest]
            baseline = sum(tied) / len(tied)
        else:
            baseline = {"min": min, "max": max}[cfg.vs](v for _, v in earlier)
        change = value / baseline if cfg.is_ratio else value - baseline
        lower, upper = (None if x is None else Fraction(str(x)) for x in cfg.limits)
        above = lower is None or change > lower or (cfg.min_inclusive and change == lower)
        below = upper is None or change < upper or (cfg.max_inclusive and change == upper)
        if above and below:
            hits.add((subject, t))
    return hits


def _write(path, rows: list[dict]):
    frame = pl.DataFrame(
        {
            "subject_id": [r["subject_id"] for r in rows],
            "time": [r["time"] for r in rows],
            "code": [r["code"] for r in rows],
            "numeric_value": [
                None if r["numeric_value"] is None else float(r["numeric_value"]) for r in rows
            ],
        },
        schema=SCHEMA,
    )
    frame.write_parquet(path)
    return path


def _task(spec: str, tmp_path) -> TaskExtractorConfig:
    path = tmp_path / "task.yaml"
    path.write_text(f"""
predicates:
  creatinine: {{code: CREAT}}
  rise: {{change: {spec}}}
trigger: rise
windows: {{}}
""")
    return TaskExtractorConfig.load(path)


def _predicates(cfg: TaskExtractorConfig, path, prune: bool = True) -> pl.DataFrame:
    return get_predicates_df(cfg, DictConfig({"path": str(path), "standard": "meds", "prune": prune}))


def _hits(frame: pl.DataFrame, name: str) -> set[tuple]:
    assert set(frame[name].unique()) <= {0, 1}
    return set(frame.filter(pl.col(name) > 0).select("subject_id", "timestamp").iter_rows())


def random_rows(rng: random.Random) -> list[dict]:
    """A few subjects with many ties, gaps on the look-back bounds, missing values and other codes."""
    step = rng.choice([1, 6, 12, 24])
    decimals, top = rng.choice([(1, 20), (1, 40), (2, 300), (0, 6)])
    lowest = rng.choice([0, 0, 1, -top])
    rows = []
    for subject in range(1, rng.randint(2, 5)):
        for _ in range(rng.randint(1, 14)):
            value = f"{rng.randint(lowest, top) / 10**decimals:.{decimals}f}"
            if rng.random() < 0.1:
                value = rng.choice([None, "nan", "inf", "-inf"])
            time = None if rng.random() < 0.04 else T0 + timedelta(hours=rng.randint(-10, 10) * step)
            code = rng.choices(["CREAT", "OTHER"], [5, 1])[0]
            rows.append({"subject_id": subject, "time": time, "code": code, "numeric_value": value})
    rng.shuffle(rows)
    return rows


def random_config(rng: random.Random) -> ChangePredicateConfig:
    start = rng.choice([None, 6, 12, 24, 48, 168, 1000])
    end = rng.choice([0, 0, 0, 6, 12, 24, 48])
    if start is not None and end > start:
        start, end = end, start
    ratio = rng.random() < 0.5
    grid = [0.5, 0.75, 0.9, 1, 1.1, 1.25, 1.5, 2, 3] if ratio else [-2, -1, -0.3, -0.2, 0, 0.1, 0.3, 0.5, 1]
    lower, upper = sorted(rng.sample(grid, 2))
    kind = "ratio" if ratio else "delta"
    limits = rng.choice(
        [{f"{kind}_min": lower}, {f"{kind}_max": upper}, {f"{kind}_min": lower, f"{kind}_max": upper}]
    )
    return ChangePredicateConfig(
        of="creatinine",
        vs=rng.choice(["min", "max", "last"]),
        start=None if start is None else f"-{start}h",
        end=f"-{end}h",
        min_inclusive=rng.random() < 0.6,
        max_inclusive=rng.random() < 0.6,
        **limits,
    )


def as_yaml(cfg: ChangePredicateConfig) -> str:
    fields = {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}
    return "{" + ", ".join(f"{k}: {'null' if v is None else v}" for k, v in fields.items()) + "}"


@pytest.mark.parametrize("seed", range(150))
def test_matches_reference(seed, tmp_path):
    rng = random.Random(seed)
    rows = random_rows(rng)
    path = _write(tmp_path / "0.parquet", rows)
    for _ in range(4):
        cfg = random_config(rng)
        task = _task(as_yaml(cfg), tmp_path)
        assert task.predicates["rise"] == cfg
        want = _reference(rows, cfg)
        for prune in (True, False):
            frame = _predicates(task, path, prune)
            assert _hits(frame, "rise") == want, (cfg, prune)
            assert frame.select("subject_id", "timestamp").is_duplicated().sum() == 0
            assert frame["rise"].null_count() == 0


def _series(*points: tuple[float, str | None], subject: int = 1, code: str = "CREAT") -> list[dict]:
    """Measurements at (hours, value)."""
    return [
        {"subject_id": subject, "time": T0 + timedelta(hours=h), "code": code, "numeric_value": v}
        for h, v in points
    ]


def _hit_hours(spec: str, rows: list[dict], tmp_path) -> list[float]:
    path = _write(tmp_path / "0.parquet", rows)
    cfg = _task(spec, tmp_path)
    hits = _hits(_predicates(cfg, path), "rise")
    assert hits == _reference(rows, cfg.predicates["rise"])
    return sorted((t - T0) / timedelta(hours=1) for _, t in hits)


UP_48H = "{of: creatinine, vs: min, start: -48h, delta_min: 0.3}"
RATIO_7D = "{of: creatinine, vs: min, start: -7d, ratio_min: 1.5}"


@pytest.mark.parametrize(
    "spec, points, want",
    [
        pytest.param(UP_48H, [(0, "0.9"), (24, "1.2")], [24], id="0.9 to 1.2 is a rise of 0.3"),
        pytest.param(UP_48H, [(0, "0.9"), (48, "1.2")], [48], id="exactly 48 h earlier counts"),
        pytest.param(UP_48H, [(0, "0.9"), (48.01, "1.2")], [], id="more than 48 h earlier does not"),
        pytest.param(UP_48H, [(0, "5.0")], [], id="no earlier value"),
        pytest.param(UP_48H, [(0, "0.9"), (0, "1.9")], [], id="same timestamp is not earlier"),
        pytest.param(UP_48H, [(0, "1.9"), (24, "0.9")], [], id="a later low value is not a baseline"),
        pytest.param(UP_48H, [(0, None), (24, "1.9"), (25, "nan")], [], id="missing values are ignored"),
        pytest.param(UP_48H, [(0, "1.0"), (24, "1.0"), (24, "1.4")], [24], id="any value at the timestamp"),
        pytest.param(RATIO_7D, [(0, "0.8"), (168, "1.2")], [168], id="1.5 times after exactly 7 days"),
        pytest.param(RATIO_7D, [(0, "0.0"), (24, "1.2")], [], id="no ratio to 0"),
        pytest.param(RATIO_7D, [(0, "1.0"), (1, "0.0"), (2, "2.5")], [2], id="a 0 does not hide a ratio"),
        pytest.param(
            "{of: creatinine, vs: max, start: null, ratio_max: 0.5}",
            [(0, "300000"), (1, "151000"), (2, "150000"), (3, "0")],
            [2, 3],
            id="platelets per uL, down to 0",
        ),
        pytest.param(
            "{of: creatinine, vs: min, start: -7d, ratio_min: 1.5, ratio_max: 2, max_inclusive: false}",
            [(0, "1.0"), (1, "1.5"), (2, "1.9"), (3, "2.0"), (4, "1.4")],
            [1, 2],
            id="band: KDIGO stage 1 ratio",
        ),
        pytest.param(
            "{of: creatinine, vs: last, start: -24h, delta_max: -0.2}",
            [(0, "0.6"), (4, "0.4"), (8, "0.4"), (12, "0.3"), (60, "0.1")],
            [4],
            id="fall against the last value",
        ),
        pytest.param(
            "{of: creatinine, vs: last, start: null, delta_min: 0.3}",
            [(0, "1.0"), (0, "2.0"), (1, "1.7"), (2, "2.0")],
            [2],
            id="tied last values are averaged",
        ),
        pytest.param(
            "{of: creatinine, vs: max, start: null, ratio_max: 0.5}",
            [(0, "90"), (5000, "60"), (90000, "45")],
            [90000],
            id="half of the highest value ever",
        ),
        pytest.param(
            "{of: creatinine, vs: min, start: -365d, end: -14d, ratio_min: 1.5}",
            [(0, "1.0"), (24 * 13, "2.0"), (24 * 14, "2.0"), (24 * 20, "2.0")],
            [24 * 14, 24 * 20],
            id="look-back that ends before the row",
        ),
        pytest.param(
            "{of: creatinine, vs: last, start: -24h, end: -24h, delta_min: 1}",
            [(0, "1.0"), (12, "0.0"), (24, "2.0"), (36, "2.0")],
            [24, 36],
            id="one instant",
        ),
    ],
)
def test_cases(spec, points, want, tmp_path):
    assert _hit_hours(spec, _series(*points), tmp_path) == want


def test_strict_limits_exclude_equal_changes(tmp_path):
    """Every decimal rise that is exactly 0.3 (or 1.25 times) meets the inclusive limit and not the strict
    one, whatever its 32-bit rounding."""
    pairs = [(f"{a / 10:.1f}", f"{(a + 3) / 10:.1f}") for a in range(1, 150)]
    rows = [r for i, (a, b) in enumerate(pairs) for r in _series((0, a), (1, b), subject=i)]
    path = _write(tmp_path / "0.parquet", rows)
    for flag, want in (("true", len(pairs)), ("false", 0)):
        spec = f"{{of: creatinine, vs: min, start: null, delta_min: 0.3, min_inclusive: {flag}}}"
        assert len(_hits(_predicates(_task(spec, tmp_path), path), "rise")) == want
    pairs = [(f"{a * 0.04:.2f}", f"{a * 0.05:.2f}") for a in range(1, 150)]
    rows = [r for i, (a, b) in enumerate(pairs) for r in _series((0, a), (1, b), subject=i)]
    _write(path, rows)
    for flag, want in (("true", len(pairs)), ("false", 0)):
        spec = f"{{of: creatinine, vs: min, start: null, ratio_min: 1.25, min_inclusive: {flag}}}"
        assert len(_hits(_predicates(_task(spec, tmp_path), path), "rise")) == want


TASK = """
predicates:
  admission: {code: ADM}
  creatinine: {code: {regex: "^CREAT"}}
  up_0_3: {change: {of: creatinine, vs: min, start: -48h, delta_min: 0.3}}
  up_1_5x: {change: {of: creatinine, vs: min, start: -7d, ratio_min: 1.5}}
  rise: {expr: "or(up_0_3, up_1_5x)"}
trigger: admission
windows:
  input: {start: null, end: trigger + 24h, start_inclusive: True, end_inclusive: True, index_timestamp: end,
          has: {rise: "(None, 0)"}}
  target: {start: input.end, end: start + 7d, start_inclusive: False, end_inclusive: True,
           label: LABEL}
"""


@pytest.mark.parametrize("label", ["rise", "up_0_3"])
def test_task_with_and_without_pruning(label, tmp_path):
    def stay(subject, *creatinine):
        other = _series(*[(h, "1.0") for h in range(-100, 300, 7)], subject=subject, code="HR")
        bounds = _series((0, None), subject=subject, code="ADM") + _series(
            (200, None), subject=subject, code="DIS"
        )
        return other + bounds + _series(*creatinine, subject=subject)

    rows = [
        *stay(1, (2, "1.0"), (30, "1.2"), (40, "1.3"), (60, "1.6")),  # rises at 40 h and 60 h
        *stay(2, (2, "1.0"), (20, "1.5"), (60, "2.0")),  # rises before the prediction time: excluded
        *stay(3, (2, "1.0"), (30, "1.2"), (90, "1.4")),  # no rise of 0.3 within 48 h, and below 1.5 times
        *stay(4, (-500, "0.5"), (30, "1.2")),  # the only earlier value is too old
    ]
    random.Random(0).shuffle(rows)
    path = _write(tmp_path / "0.parquet", rows)
    config = tmp_path / "task.yaml"
    config.write_text(TASK.replace("LABEL", label))
    keys = ["subject_id", "trigger", "index_timestamp", "label"]
    results, heights = [], []
    for prune in (False, True):
        cfg = TaskExtractorConfig.load(config)
        frame = _predicates(cfg, path, prune)
        heights.append(frame.height)
        results.append(query(cfg, frame).select(keys).sort(keys))
    assert heights[1] < heights[0], "rows that match no predicate are pruned"
    assert results[0].equals(results[1])
    assert dict(results[0].select("subject_id", "label").iter_rows()) == {
        1: 2,
        3: 0,
        4: 0,
    }


def test_value_filter_applies_to_both_sides(tmp_path):
    """Implausible values can be filtered out on ``of``, for the baseline too."""
    path = _write(tmp_path / "0.parquet", _series((0, "0.0"), (1, "1.0"), (2, "1.2"), (3, "9999.0")))
    config = tmp_path / "task.yaml"
    config.write_text("""
predicates:
  creatinine: {code: CREAT, value_min: 0.1, value_max: 30}
  rise: {change: {of: creatinine, vs: min, start: null, delta_min: 0.1}}
trigger: rise
windows: {}
""")
    frame = _predicates(TaskExtractorConfig.load(config), path)
    assert _hits(frame, "rise") == {(1, T0 + timedelta(hours=2))}


@pytest.mark.parametrize(
    "name", ["value", "baseline", "numeric_value", "time", "code", "until", "seen", "from"]
)
def test_any_predicate_name_works(name, tmp_path):
    path = _write(tmp_path / "0.parquet", _series((0, "1.0"), (1, "2.0")))
    for of, rise in ((name, "rise"), ("creatinine", name)):
        config = tmp_path / "task.yaml"
        config.write_text(f"""
predicates:
  {of}: {{code: CREAT}}
  {rise}: {{change: {{of: {of}, vs: last, start: -1d, ratio_min: 2}}}}
trigger: {rise}
windows: {{}}
""")
        frame = _predicates(TaskExtractorConfig.load(config), path)
        assert frame[rise].to_list() == [0, 1]


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"vs": "mean", "delta_min": 1}, "must be one of 'min', 'max', 'last'"),
        ({"vs": "min"}, "needs limits"),
        ({"vs": "min", "delta_min": 1, "ratio_min": 2}, "not on both"),
        ({"vs": "min", "delta_min": 1, "start": "0d"}, "is empty"),
        ({"vs": "min", "delta_min": 1, "start": "-1d", "end": "-2d"}, "is empty"),
        ({"vs": "min", "delta_min": 1, "end": None}, "'end' must be zero or negative"),
        ({"vs": "min", "delta_min": 1, "end": "1h"}, "'end' must be zero or negative"),
        ({"vs": "min", "delta_min": 1, "start": "-200000d"}, "about 292 years"),
        ({"vs": "min", "delta_min": 1, "start": -2}, "must be a duration string"),
        ({"vs": "min", "delta_min": 1, "start": "lately"}, "Could not parse change 'start'"),
        ({"vs": "min", "delta_min": "0.3"}, "delta_min must be a finite number"),
        ({"vs": "min", "delta_min": True}, "delta_min must be a finite number"),
        ({"vs": "min", "delta_max": float("nan")}, "delta_max must be a finite number"),
        ({"vs": "min", "ratio_max": 0}, "ratio_max must be above 0"),
        ({"vs": "min", "ratio_min": 2, "ratio_max": 1}, "contradictory"),
        ({"vs": "min", "ratio_min": 2, "ratio_max": 2, "max_inclusive": False}, "contradictory"),
        ({"vs": "min", "ratio_min": 2, "min_inclusive": 0}, "min_inclusive must be true or false"),
        ({"of": "_ANY_EVENT", "vs": "min", "ratio_min": 2}, "must name a plain predicate"),
    ],
)
def test_invalid_specs(spec, message):
    with pytest.raises(ValueError, match=message):
        ChangePredicateConfig(**{"of": "x", "start": None, **spec})


@pytest.mark.parametrize(
    "error, message, predicates",
    [
        (ValueError, "plain, non-static", "{a: {code: A}, b: {code: B}, d: {expr: 'or(a, b)'}, x: X}"),
        (ValueError, "plain, non-static", "{d: {code: A, static: true}, x: X}"),
        (KeyError, "'d'", "{x: X}"),
        (ValueError, "together with other keys: code", "{d: {code: A}, x: {code: A, change: SPEC}}"),
        (ValueError, "must be a mapping", "{x: {change: d}}"),
    ],
)
def test_invalid_configs(error, message, predicates, tmp_path):
    spec = "{of: d, vs: min, start: null, ratio_min: 2}"
    text = predicates.replace("x: X", "x: {change: SPEC}").replace("SPEC", spec)
    config = tmp_path / "task.yaml"
    config.write_text(f"predicates: {text}\ntrigger: x\nwindows: {{}}\n")
    with pytest.raises(error, match=message):
        TaskExtractorConfig.load(config)


def test_change_column_filter_stays_a_plain_predicate(tmp_path):
    """A filter on a MEDS column named ``change`` keeps working."""
    config = tmp_path / "task.yaml"
    config.write_text("""
predicates:
  a: {code: HR, change: up}
  b: {code: BP, change: {regex: "^u"}}
  x: {expr: "or(a, b)"}
trigger: x
windows: {}
""")
    cfg = TaskExtractorConfig.load(config)
    assert cfg.predicates["a"].other_cols == {"change": "up"}
    assert cfg.predicates["b"].other_cols == {"change": {"regex": "^u"}}


def test_needs_meds_data(tmp_path):
    csv = tmp_path / "direct.csv"
    pl.DataFrame({"subject_id": [1], "timestamp": ["01/01/2020 00:00"], "creatinine": [1]}).write_csv(csv)
    data = DictConfig({"path": str(csv), "standard": "direct", "ts_format": "%m/%d/%Y %H:%M"})
    with pytest.raises(ValueError, match="only MEDS data"):
        get_predicates_df(_task(UP_48H, tmp_path), data)


def test_needs_numeric_values_and_a_start(tmp_path):
    path = tmp_path / "0.parquet"
    pl.DataFrame({"subject_id": [1], "time": [T0], "code": ["CREAT"]}).write_parquet(path)
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="numeric_value"):
        _predicates(_task(UP_48H, tmp_path), path)
    with pytest.raises(TypeError, match="start"):
        _task("{of: creatinine, vs: min, delta_min: 0.3}", tmp_path)


def test_no_matching_measurement(tmp_path):
    path = _write(tmp_path / "0.parquet", _series((0, "1.0"), (1, None), code="OTHER"))
    for spec in (
        UP_48H,
        "{of: creatinine, vs: last, start: null, ratio_min: 2}",
        "{of: creatinine, vs: max, start: null, ratio_min: 2}",
    ):
        assert _predicates(_task(spec, tmp_path), path)["rise"].sum() == 0
