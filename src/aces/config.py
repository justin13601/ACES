"""This module contains functions for loading and parsing the configuration file and subsequently building a
tree structure from the configuration."""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import field
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import networkx as nx
import polars as pl
import ruamel.yaml
from bigtree import Node
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pytimeparse import parse

from . import __version__
from .types import (
    ANY_EVENT_COLUMN,
    END_OF_RECORD_KEY,
    START_OF_RECORD_KEY,
    TemporalWindowBounds,
    ToEventWindowBounds,
)
from .utils import parse_timedelta

if TYPE_CHECKING:
    from collections import OrderedDict

# A polars duration string such as "1d", "12h" or "1mo2w", parsed here and never handed to polars unchecked:
# polars 1.30 panics (pyo3 PanicException, not an Exception) on a malformed, zero or overflowing duration, and
# newer versions take a zero duration as no truncation and an overflowing one with wrong results.
_DURATION_PART = r"([0-9]+)(ns|us|ms|mo|s|m|h|d|w|q|y)"
_POLARS_DURATION = re.compile(f"(?:{_DURATION_PART})+")
# The longest each unit can be, in nanoseconds; polars keeps a duration in 64-bit nanoseconds.
_DURATION_UNIT_NS = {
    "ns": 1,
    "us": 10**3,
    "ms": 10**6,
    "s": 10**9,
    "m": 60 * 10**9,
    "h": 3600 * 10**9,
    "d": 86400 * 10**9,
    "w": 7 * 86400 * 10**9,
    "mo": 31 * 86400 * 10**9,
    "q": 92 * 86400 * 10**9,
    "y": 366 * 86400 * 10**9,
}


def polars_duration_error(value: Any) -> str | None:
    """Why ``value`` is not a usable polars truncation duration, or ``None`` if it is.

    It must be a string of ASCII-digit counts and polars units (``ns``, ``us``, ``ms``, ``s``, ``m``, ``h``,
    ``d``, ``w``, ``mo``, ``q``, ``y``), not zero, and at most about 292 years, which is what fits in polars'
    64-bit nanoseconds.

    Examples:
        >>> [polars_duration_error(v) for v in ["1d", "12h", "1mo2w", "0d1h", "290y"]]
        [None, None, None, None, None]
        >>> polars_duration_error("daily")
        'not a polars duration string'
        >>> polars_duration_error("1d\\n"), polars_duration_error("\\uff11d"), polars_duration_error(1)
        ('not a polars duration string', 'not a polars duration string', 'not a polars duration string')
        >>> polars_duration_error("0d"), polars_duration_error("00h0m")
        ('a zero duration', 'a zero duration')
        >>> polars_duration_error("99999999999999999999d")
        'longer than polars can represent (about 292 years)'
    """
    if not isinstance(value, str) or _POLARS_DURATION.fullmatch(value) is None:
        return "not a polars duration string"
    total_ns = sum(int(n) * _DURATION_UNIT_NS[unit] for n, unit in re.findall(_DURATION_PART, value))
    if total_ns == 0:
        return "a zero duration"
    if total_ns >= 2**63:
        return "longer than polars can represent (about 292 years)"
    return None


def _is_spec_key(definition: dict[str, Any], key: str) -> bool:
    """Whether ``key`` (``within``, ``during``) of a raw predicate definition is a predicate or a filter.

    A plain predicate's keys other than its fields filter MEDS columns of that name, so with ``code`` present
    the key is a column filter unless its value is a mapping no filter can be (filters are values,
    ``{regex: ...}`` or ``{any: [...]}``). Every definition that was a plain predicate before the key existed
    stays one.

    Examples:
        >>> _is_spec_key({"during": {"opens": "a", "closes": "b"}}, "during")
        True
        >>> _is_spec_key({"code": "X", "during": "night"}, "during")
        False
        >>> _is_spec_key({"code": "X", "during": {"regex": "^ni"}}, "during")
        False
        >>> _is_spec_key({"code": "X", "during": {"opens": "a", "closes": "b"}}, "during")
        True
        >>> _is_spec_key({"within": {"of": "a"}}, "within")
        True
        >>> _is_spec_key({"code": "X", "within": "night"}, "within")
        False
        >>> _is_spec_key({"code": "X", "within": {"regex": "^ni"}}, "within")
        False
        >>> _is_spec_key({"code": "X", "within": {"of": "a"}}, "within")
        True
        >>> _is_spec_key({"code": "X"}, "within")
        False
    """
    if key not in definition:
        return False
    if "code" not in definition:
        return True
    value = definition[key]
    return isinstance(value, dict) and not set(value) <= {"regex", "any"}


logger = logging.getLogger(__name__)


def check_aces_version(required: str, installed: str | None = None) -> None:
    """Checks that the installed ACES version is in the range a config declares with ``aces_version``.

    Args:
        required: A PEP 440 version range, e.g. ``">=0.8.2"`` or ``">=0.8.2, <0.9"``.
        installed: The installed ACES version (by default, ``aces.__version__``). Pre-release and development
            versions are allowed, so ``0.8.3.dev1`` satisfies ``>=0.8.2``. If it cannot be parsed (e.g.
            ``"unknown"`` when ACES is not installed as a package), the check is skipped with a warning.

    Raises:
        ValueError: If ``required`` is not a valid version range, or ``installed`` is not in it.

    Examples:
        >>> check_aces_version(">=0.8.2", "0.8.2")
        >>> check_aces_version(">=0.8.2, <0.9", "0.8.3.dev1+g0489867")
        >>> check_aces_version(">=0.8.2", "unknown")
        >>> check_aces_version(">=0.8.2", "0.8.1")
        Traceback (most recent call last):
            ...
        ValueError: This config requires ACES >=0.8.2, but 0.8.1 is installed.
        >>> check_aces_version("0.8.2", "0.8.2")
        Traceback (most recent call last):
            ...
        ValueError: Invalid 'aces_version': '0.8.2'. Expected a version range such as '>=0.8.2'.
    """
    try:
        spec = SpecifierSet(str(required))
    except InvalidSpecifier as e:
        raise ValueError(
            f"Invalid 'aces_version': '{required}'. Expected a version range such as '>=0.8.2'."
        ) from e

    if installed is None:
        installed = __version__
    try:
        version = Version(installed)
    except InvalidVersion:
        logger.warning(
            f"Could not determine the installed ACES version; not checking 'aces_version: {spec}'."
        )
        return

    if not spec.contains(version, prereleases=True):
        raise ValueError(f"This config requires ACES {required}, but {installed} is installed.")


@dataclasses.dataclass
class PlainPredicateConfig:
    code: str | dict[str, Any]
    value_min: float | None = None
    value_max: float | None = None
    value_min_inclusive: bool | None = None
    value_max_inclusive: bool | None = None
    static: bool = False
    other_cols: dict[str, str] = field(default_factory=dict)

    def MEDS_eval_expr(self) -> pl.Expr:
        """Returns a Polars expression that evaluates this predicate for a MEDS formatted dataset.

        Note: The output syntax for the following examples is dependent on the polars version used. The
        expected outputs may vary depending on the installed polars version.

        Examples:
            >>> print(PlainPredicateConfig("BP//systolic", 120, 140, True, False).MEDS_eval_expr())
            [(col("code")) == ("BP//systolic")].all_horizontal([[(col("numeric_value")) >=
               (dyn int: 120)], [(col("numeric_value")) < (dyn int: 140)]])
            >>> cfg = PlainPredicateConfig("BP//systolic", value_min=120, value_min_inclusive=False)
            >>> print(cfg.MEDS_eval_expr())
            [(col("code")) == ("BP//systolic")].all_horizontal([[(col("numeric_value")) >
               (dyn int: 120)]])
            >>> cfg = PlainPredicateConfig("BP//systolic", value_max=140, value_max_inclusive=True)
            >>> print(cfg.MEDS_eval_expr())
            [(col("code")) == ("BP//systolic")].all_horizontal([[(col("numeric_value")) <=
               (dyn int: 140)]])
            >>> print(PlainPredicateConfig("BP//diastolic").MEDS_eval_expr())
            [(col("code")) == ("BP//diastolic")]
            >>> cfg = PlainPredicateConfig("BP//diastolic", other_cols={"chamber": "atrial"})
            >>> print(cfg.MEDS_eval_expr())
            [(col("code")) == ("BP//diastolic")].all_horizontal([[(col("chamber")) ==
               ("atrial")]])

            >>> PlainPredicateConfig(code={'regex': None, 'any': None}).MEDS_eval_expr()
            Traceback (most recent call last):
                ...
            ValueError: Only one of 'regex' or 'any' can be specified in the code field!
            Got: ['regex', 'any'].
            >>> PlainPredicateConfig(code={'foo': None}).MEDS_eval_expr()
            Traceback (most recent call last):
                ...
            ValueError: Invalid specification in the code field! Got: {'foo': None}.
            Expected one of 'regex', 'any'.
            >>> PlainPredicateConfig(code={'regex': ''}).MEDS_eval_expr()
            Traceback (most recent call last):
                ...
            ValueError: Invalid specification in the code field! Got: {'regex': ''}.
            Expected a non-empty string for 'regex'.
            >>> PlainPredicateConfig(code={'any': []}).MEDS_eval_expr()
            Traceback (most recent call last):
                ...
            ValueError: Invalid specification in the code field! Got: {'any': []}.
            Expected a list of strings for 'any'.

            >>> print(PlainPredicateConfig(code={'regex': '^foo.*'}).MEDS_eval_expr())
            col("code").str.contains(["^foo.*"])
            >>> print(PlainPredicateConfig(code={'regex': '^foo.*'}, value_min=120).MEDS_eval_expr())
            col("code").str.contains(["^foo.*"]).all_horizontal([[(col("numeric_value")) >
            (dyn int: 120)]])
            >>> print(PlainPredicateConfig(code={'any': ['foo', 'bar']}).MEDS_eval_expr())
            col("code").is_in([["foo", "bar"]])

            Other columns accept the same 'regex' and 'any' forms as the code field:

            >>> data = pl.DataFrame({
            ...     "code": ["BP", "BP", "BP"],
            ...     "text_value": ["150/90", "120/80", None],
            ...     "unit": ["mmHg", "kPa", "mmHg"],
            ... })
            >>> cfg = PlainPredicateConfig("BP", other_cols={"text_value": {"regex": "^1[4-9][0-9]/"}})
            >>> data.select(cfg.MEDS_eval_expr())["code"].to_list()
            [True, False, None]
            >>> cfg = PlainPredicateConfig("BP", other_cols={"unit": {"any": ["mmHg", "mm[Hg]"]}})
            >>> data.select(cfg.MEDS_eval_expr())["code"].to_list()
            [True, False, True]
            >>> PlainPredicateConfig("BP", other_cols={"unit": {"any": "mmHg"}}).MEDS_eval_expr()
            Traceback (most recent call last):
                ...
            ValueError: Invalid specification in the unit field! Got: {'any': 'mmHg'}.
            Expected a list of strings for 'any'.
        """
        criteria = [self._match_expr("code", self.code)]

        if self.value_min is not None:
            if self.value_min_inclusive:
                criteria.append(pl.col("numeric_value") >= self.value_min)
            else:
                criteria.append(pl.col("numeric_value") > self.value_min)
        if self.value_max is not None:
            if self.value_max_inclusive:
                criteria.append(pl.col("numeric_value") <= self.value_max)
            else:
                criteria.append(pl.col("numeric_value") < self.value_max)

        if self.other_cols:
            criteria.extend([self._match_expr(col, value) for col, value in self.other_cols.items()])

        if len(criteria) == 1:
            return criteria[0]
        else:
            return pl.all_horizontal(criteria)

    @staticmethod
    def _match_expr(column: str, spec: str | dict[str, Any]) -> pl.Expr:
        """Returns an expression matching ``column`` to a value, a ``{regex: ...}`` or an ``{any: [...]}``."""
        if not isinstance(spec, dict):
            return pl.col(column) == spec

        if len(spec) > 1:
            raise ValueError(
                f"Only one of 'regex' or 'any' can be specified in the {column} field! "
                f"Got: {list(spec.keys())}."
            )

        if "regex" in spec:
            if not spec["regex"] or not isinstance(spec["regex"], str):
                raise ValueError(
                    f"Invalid specification in the {column} field! "
                    f"Got: {spec}. "
                    "Expected a non-empty string for 'regex'."
                )
            return pl.col(column).str.contains(spec["regex"])
        elif "any" in spec:
            if not spec["any"] or not isinstance(spec["any"], list):
                raise ValueError(
                    f"Invalid specification in the {column} field! "
                    f"Got: {spec}. "
                    f"Expected a list of strings for 'any'."
                )
            return pl.Expr.is_in(pl.col(column), spec["any"])
        else:
            raise ValueError(
                f"Invalid specification in the {column} field! Got: {spec}. Expected one of 'regex', 'any'."
            )

    def ESGPT_eval_expr(self, values_column: str | None = None) -> pl.Expr:
        """Returns a Polars expression that evaluates this predicate for a ESGPT formatted dataset.

        Note: The output syntax for the following examples is dependent on the polars version used. The
        expected outputs may vary depending on the installed polars version.

        Examples:
            >>> cfg = PlainPredicateConfig("HR", value_min=120, value_min_inclusive=False)
            >>> print(cfg.ESGPT_eval_expr("HR"))
            [(col("HR")) > (dyn int: 120)]
            >>> print(PlainPredicateConfig("BP//systolic", 120, 140, True, False).ESGPT_eval_expr("BP_value"))
            [(col("BP")) == ("systolic")].all_horizontal([[(col("BP_value")) >=
               (dyn int: 120)], [(col("BP_value")) < (dyn int: 140)]])
            >>> cfg = PlainPredicateConfig("BP//systolic", value_min=120, value_min_inclusive=False)
            >>> print(cfg.ESGPT_eval_expr("blood_pressure_value"))
            [(col("BP")) == ("systolic")].all_horizontal([[(col("blood_pressure_value")) >
               (dyn int: 120)]])
            >>> cfg = PlainPredicateConfig("BP//systolic", value_max=140, value_max_inclusive=True)
            >>> print(cfg.ESGPT_eval_expr("blood_pressure_value"))
            [(col("BP")) == ("systolic")].all_horizontal([[(col("blood_pressure_value")) <=
               (dyn int: 140)]])
            >>> print(PlainPredicateConfig("BP//diastolic").ESGPT_eval_expr())
            [(col("BP")) == ("diastolic")]
            >>> print(PlainPredicateConfig("event_type//ADMISSION").ESGPT_eval_expr())
            col("event_type").strict_cast(String).str.split(["&"]).list.contains(["ADMISSION"])
            >>> print(PlainPredicateConfig("BP//diastolic//atrial").ESGPT_eval_expr())
            [(col("BP")) == ("diastolic//atrial")]
            >>> print(PlainPredicateConfig("BP//diastolic", None, None).ESGPT_eval_expr())
            [(col("BP")) == ("diastolic")]
            >>> print(PlainPredicateConfig("BP").ESGPT_eval_expr())
            col("BP").is_not_null()
            >>> print(PlainPredicateConfig("BP//systole", other_cols={"chamber": "atrial"}).ESGPT_eval_expr())
            [(col("BP")) == ("systole")].all_horizontal([[(col("chamber")) == ("atrial")]])

            >>> PlainPredicateConfig("BP//systolic", value_min=120).ESGPT_eval_expr()
            Traceback (most recent call last):
                ...
            ValueError: Must specify a values column for ESGPT predicates with a value_min = 120
            >>> PlainPredicateConfig("BP//systolic", value_max=140).ESGPT_eval_expr()
            Traceback (most recent call last):
                ...
            ValueError: Must specify a values column for ESGPT predicates with a value_max = 140
        """
        code_is_in_parts = "//" in self.code

        if code_is_in_parts:
            codes = self.code.split("//")
            measurement_name = codes.pop(0)
            code = "//".join(codes) if len(codes) > 1 else codes[0]
            if measurement_name.lower() == "event_type":
                criteria = [pl.col("event_type").cast(pl.String).str.split("&").list.contains(code)]
            else:
                criteria = [pl.col(measurement_name) == code]
        elif (self.value_min is None) and (self.value_max is None):
            return pl.col(self.code).is_not_null()
        else:
            values_column = self.code
            criteria = []

        if self.value_min is not None:
            if values_column is None:
                raise ValueError(
                    f"Must specify a values column for ESGPT predicates with a value_min = {self.value_min}"
                )
            if self.value_min_inclusive:
                criteria.append(pl.col(values_column) >= self.value_min)
            else:
                criteria.append(pl.col(values_column) > self.value_min)
        if self.value_max is not None:
            if values_column is None:
                raise ValueError(
                    f"Must specify a values column for ESGPT predicates with a value_max = {self.value_max}"
                )
            if self.value_max_inclusive:
                criteria.append(pl.col(values_column) <= self.value_max)
            else:
                criteria.append(pl.col(values_column) < self.value_max)

        if self.other_cols:
            criteria.extend([pl.col(col) == value for col, value in self.other_cols.items()])

        if len(criteria) == 1:
            return criteria[0]
        else:
            return pl.all_horizontal(criteria)

    @property
    def is_plain(self) -> bool:
        return True


@dataclasses.dataclass
class DerivedPredicateConfig:
    """A configuration object for derived predicates, which are composed of multiple input predicates.

    Args:
        expr: The expression defining the derived predicate in terms of other predicates.

    Raises:
        ValueError: If the expression is empty, does not start with 'and(' or 'or(', or does not contain at
            least two input predicates.

    Examples:
        >>> pred = DerivedPredicateConfig("and(P1, P2, P3)")
        >>> pred = DerivedPredicateConfig("and()")
        Traceback (most recent call last):
            ...
        ValueError: Derived predicate expression must have at least two input predicates (comma separated).
        Got: 'and()'
        >>> pred = DerivedPredicateConfig("or(PA, PB)")
        >>> pred = DerivedPredicateConfig("PA + PB")
        Traceback (most recent call last):
            ...
        ValueError: Derived predicate expression must start with 'and(' or 'or('. Got: 'PA + PB'
        >>> pred = DerivedPredicateConfig("")
        Traceback (most recent call last):
            ...
        ValueError: Derived predicates must have a non-empty expression field.
    """

    expr: str
    static: bool = False

    def __post_init__(self) -> None:
        if not self.expr:
            raise ValueError("Derived predicates must have a non-empty expression field.")

        self.is_and = self.expr.startswith("and(") and self.expr.endswith(")")
        self.is_or = self.expr.startswith("or(") and self.expr.endswith(")")
        if not (self.is_and or self.is_or):
            raise ValueError(
                f"Derived predicate expression must start with 'and(' or 'or('. Got: '{self.expr}'"
            )

        if self.is_and:
            self.input_predicates = [x.strip() for x in self.expr[4:-1].split(",")]
        elif self.is_or:
            self.input_predicates = [x.strip() for x in self.expr[3:-1].split(",")]

        if len(self.input_predicates) < 2:
            raise ValueError(
                "Derived predicate expression must have at least two input predicates (comma separated). "
                f"Got: '{self.expr}'"
            )

    def eval_expr(self) -> pl.Expr:
        """Returns a Polars expression that evaluates this predicate against necessary dependent predicates.

        Note: The output syntax for the following examples is dependent on the polars version used. The
        expected outputs may vary depending on the installed polars version.

        Examples:
            >>> print(DerivedPredicateConfig("and(P1, P2, P3)").eval_expr())
            [(col("P1")) > (dyn int: 0)].all_horizontal([[(col("P2")) >
               (dyn int: 0)], [(col("P3")) > (dyn int: 0)]])
            >>> print(DerivedPredicateConfig("or(PA, PB)").eval_expr())
            [(col("PA")) > (dyn int: 0)].any_horizontal([[(col("PB")) > (dyn int: 0)]])
        """
        if self.is_and:
            return pl.all_horizontal([pl.col(pred) > 0 for pred in self.input_predicates])
        elif self.is_or:
            return pl.any_horizontal([pl.col(pred) > 0 for pred in self.input_predicates])

    @property
    def is_plain(self) -> bool:
        return False


SPECIAL_PREDICATES = (ANY_EVENT_COLUMN, START_OF_RECORD_KEY, END_OF_RECORD_KEY)


def _signed_timedelta(value: str | None, field_name: str) -> timedelta | None:
    """Parses an optionally negative duration string (``"-30d"``, ``"1d 12h"``, ``"0d"``); ``None`` stays
    ``None``.

    Examples:
        >>> _signed_timedelta("-30d", "start")
        datetime.timedelta(days=-30)
        >>> _signed_timedelta("1 day 12 hours", "end")
        datetime.timedelta(days=1, seconds=43200)
        >>> _signed_timedelta("0d", "end")
        datetime.timedelta(0)
        >>> _signed_timedelta(None, "start") is None
        True
        >>> _signed_timedelta("soon", "start")
        Traceback (most recent call last):
            ...
        ValueError: Could not parse within 'start' duration 'soon' (e.g. '-30d', '1d 12h', '0d').
        >>> _signed_timedelta(3, "start")
        Traceback (most recent call last):
            ...
        ValueError: Within 'start' must be a duration string or null (e.g. '-30d'); got 3.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Within '{field_name}' must be a duration string or null (e.g. '-30d'); got {value!r}."
        )
    text = value.strip()
    sign = -1 if text.startswith("-") else 1
    text = text.lstrip("+-").strip()
    seconds = parse(text) if text else None
    if seconds is None:
        raise ValueError(
            f"Could not parse within '{field_name}' duration '{value}' (e.g. '-30d', '1d 12h', '0d')."
        )
    return sign * timedelta(seconds=seconds)


@dataclasses.dataclass
class WithinPredicateConfig:
    """A predicate that is true at an event when another predicate occurs a given number of times in a window
    relative to that event's timestamp.

    At each ``(subject_id, timestamp)`` row ``t`` of the predicates dataframe, it counts the predicate ``of``
    over the subject's rows whose timestamp lies in ``[t + start, t + end]`` (each bound inclusive or not; a
    ``None`` bound is unbounded) and is ``1`` if that count is in ``[min, max]`` (``max=None``: no upper
    bound), else ``0``. With ``truncate`` (a polars duration such as ``"1d"`` or ``"1y"``), every timestamp,
    the row's and the counted events', is first floored to that unit, giving date (OMOP-style) or
    calendar-year windows.

    It is a derived predicate: it is evaluated after the plain predicates, in the topological order of the
    predicate graph, only at rows that already exist, and is ``0`` on null-time (static) rows. ``of`` may be
    a plain or derived predicate, another ``within`` predicate, or one of ``_ANY_EVENT``, ``_RECORD_START``,
    ``_RECORD_END``; not a static predicate. Combine it with an event in ``and(...)`` to qualify that event,
    e.g. ``and(heart_failure, heart_failure_again_within_1y)``.

    Args:
        of: The predicate counted in the window.
        start: The window start relative to the row's timestamp, as a duration string with an optional leading
            ``-`` (``"-30d"``), or ``None`` for no lower bound.
        end: The window end relative to the row's timestamp, or ``None`` for no upper bound.
        start_inclusive: Whether an ``of`` event exactly at ``t + start`` is counted.
        end_inclusive: Whether an ``of`` event exactly at ``t + end`` is counted.
        min: The smallest count for which the predicate is true. Defaults to 1, or to 0 when ``max`` is set
            (so ``max=0`` alone means "absent").
        max: The largest count for which the predicate is true, or ``None``.
        truncate: An optional polars duration string to floor every timestamp to before comparing.

    Raises:
        ValueError: If a field is invalid, the window is empty, or the count range is always true.

    Examples:
        >>> cfg = WithinPredicateConfig(of="hf", start="1d", end="365d")
        >>> cfg.start_offset, cfg.end_offset
        (datetime.timedelta(days=1), datetime.timedelta(days=365))
        >>> cfg.input_predicates
        ['hf']
        >>> cfg.static, cfg.is_plain
        (False, False)
        >>> absent = WithinPredicateConfig(of="t1dm", end="0d", max=0)
        >>> absent.start_offset is None, absent.min, absent.max
        (True, 0, 0)
        >>> WithinPredicateConfig(of="hf", start="1d", end="-1d")
        Traceback (most recent call last):
            ...
        ValueError: Within predicate window start (1 day, 0:00:00) is after its end (-1 day, 0:00:00).
        >>> WithinPredicateConfig(of="hf", start="0d", end="0d", end_inclusive=False)
        Traceback (most recent call last):
            ...
        ValueError: Within predicate window [0:00:00, 0:00:00] is empty unless both bounds are inclusive.
        >>> WithinPredicateConfig(of="hf", min=0)
        Traceback (most recent call last):
            ...
        ValueError: Within predicate with min=0 and no max is always true.
        >>> WithinPredicateConfig(of="hf", min=2, max=1)
        Traceback (most recent call last):
            ...
        ValueError: Within predicate max (1) must be >= min (2).
        >>> WithinPredicateConfig(of="hf", min=-1)
        Traceback (most recent call last):
            ...
        ValueError: Within predicate min must be a non-negative integer; got -1.
        >>> WithinPredicateConfig(of="hf", truncate="fortnight")
        Traceback (most recent call last):
            ...
        ValueError: Within predicate truncate must be a polars duration string such as '1d' or '1y'; got
        'fortnight', not a polars duration string.
        >>> WithinPredicateConfig(of="")
        Traceback (most recent call last):
            ...
        ValueError: Within predicate 'of' must name a predicate; got ''.
    """

    of: str
    start: str | None = None
    end: str | None = None
    start_inclusive: bool = True
    end_inclusive: bool = True
    min: int | None = None
    max: int | None = None
    truncate: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.of, str) or not self.of:
            raise ValueError(f"Within predicate 'of' must name a predicate; got {self.of!r}.")
        if self.min is None:
            self.min = 1 if self.max is None else 0
        self.start_offset = _signed_timedelta(self.start, "start")
        self.end_offset = _signed_timedelta(self.end, "end")
        if self.start_offset is not None and self.end_offset is not None:
            if self.start_offset > self.end_offset:
                raise ValueError(
                    f"Within predicate window start ({self.start_offset}) is after its end "
                    f"({self.end_offset})."
                )
            if self.start_offset == self.end_offset and not (self.start_inclusive and self.end_inclusive):
                raise ValueError(
                    f"Within predicate window [{self.start_offset}, {self.end_offset}] is empty unless both "
                    "bounds are inclusive."
                )
        for bound in ("min", "max"):
            value = getattr(self, bound)
            if bound == "max" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Within predicate {bound} must be a non-negative integer; got {value!r}.")
        if self.max is None and self.min == 0:
            raise ValueError("Within predicate with min=0 and no max is always true.")
        if self.max is not None and self.max < self.min:
            raise ValueError(f"Within predicate max ({self.max}) must be >= min ({self.min}).")
        if self.truncate is not None and (error := polars_duration_error(self.truncate)) is not None:
            raise ValueError(
                "Within predicate truncate must be a polars duration string such as '1d' or '1y'; got "
                f"{self.truncate!r}, {error}."
            )

    @property
    def looks_ahead(self) -> bool:
        """Whether an event later than the evaluated row's timestamp can be counted.

        That is the case when the window has no end, ends after the row, or, with ``truncate``, ends at the
        row's (floored) timestamp inclusively, which counts later events in the same truncated period.

        Examples:
            >>> WithinPredicateConfig(of="hf", start="1d", end="365d").looks_ahead
            True
            >>> WithinPredicateConfig(of="hf", start="-30d").looks_ahead  # no end
            True
            >>> WithinPredicateConfig(of="hf", end="0d").looks_ahead
            False
            >>> WithinPredicateConfig(of="hf", end="0d", truncate="1d").looks_ahead  # later that day
            True
            >>> WithinPredicateConfig(of="hf", end="0d", end_inclusive=False, truncate="1d").looks_ahead
            False
        """
        if self.end_offset is None or self.end_offset > timedelta(0):
            return True
        return self.end_offset == timedelta(0) and self.end_inclusive and self.truncate is not None

    @property
    def input_predicates(self) -> list[str]:
        return [self.of]

    @property
    def static(self) -> bool:
        return False

    @property
    def is_plain(self) -> bool:
        return False


def _derived_inputs(name: str, definition: Any) -> list[str] | None:
    """The predicates a raw (YAML) predicate definition reads, or ``None`` for a plain predicate.

    Examples:
        >>> _derived_inputs("a_or_b", {"expr": "or(a, b)"})
        ['a', 'b']
        >>> _derived_inputs("hf_again", {"within": {"of": "hf", "start": "1d", "end": "365d"}})
        ['hf']
        >>> _derived_inputs("in_stay", {"during": {"opens": "admission", "closes": "discharge"}})
        ['admission', 'discharge']
        >>> _derived_inputs("hf", {"code": "HF"}) is None
        True
        >>> _derived_inputs("bad", {"within": {"of": "hf"}, "code": "HF"})
        Traceback (most recent call last):
            ...
        ValueError: Predicate 'bad' defines 'within' together with other keys: code
        >>> _derived_inputs("bad", {"during": {"opens": "a", "closes": "b"}, "code": "HF"})
        Traceback (most recent call last):
            ...
        ValueError: Predicate 'bad' defines 'during' together with other keys: code
    """
    if not isinstance(definition, dict):
        return None
    if "expr" in definition:
        return DerivedPredicateConfig(**definition).input_predicates
    if _is_spec_key(definition, "within"):
        return _parse_within(name, definition).input_predicates
    if _is_spec_key(definition, "during"):
        return _parse_during(name, definition).input_predicates
    return None


def _parse_within(name: str, definition: dict[str, Any]) -> WithinPredicateConfig:
    extra = sorted(set(definition) - {"within"})
    if extra:
        raise ValueError(f"Predicate '{name}' defines 'within' together with other keys: {', '.join(extra)}")
    spec = definition["within"]
    if not isinstance(spec, dict):
        raise ValueError(f"Predicate '{name}': 'within' must be a mapping (of, start, end, min, max, ...).")
    return WithinPredicateConfig(**spec)


@dataclasses.dataclass
class DuringPredicateConfig:
    """A predicate that is true at an event that lies inside an interval opened by one predicate and closed by
    another, e.g. a diagnosis recorded during a hospital stay.

    The state is a forward scan over each subject's timestamps (floored to ``truncate`` first, if set, as with
    OMOP's visit dates). With ``a`` and ``b`` the numbers of ``opens`` and ``closes`` events at a timestamp
    (the sums of their columns), the interval is open after it if ``a > b``, closed if ``a < b``, and as it
    was before if ``a == b``. Without ties this is the last event: an ``opens`` opens the interval (a second
    one keeps it open) and a ``closes`` closes it. At a tie the closes first end the interval open before,
    each further close ends a zero-length interval with one of the opens, and an open left over starts an
    interval that stays open: a stay that closes on the day the next one opens leaves the interval open, a
    one-day stay leaves it closed.

    A row at ``t`` is ``1`` if the interval was open before ``t`` and nothing closes at ``t``, or it was open
    and something closes at ``t`` with ``end_inclusive``, or something opens at ``t`` with ``start_inclusive``
    and the interval is open after ``t`` (or with ``end_inclusive`` too, something also closes at ``t``: a
    zero-length interval); else ``0``. So a row at the opening timestamp is inside (``start_inclusive``) and a
    row at the closing timestamp is inside (``end_inclusive``); setting either to ``False`` excludes it.

    It is a derived predicate: it is evaluated after the plain predicates, in the topological order of the
    predicate graph, only at rows that already exist, and is ``0`` on null-time (static) rows. Combine it with
    an event in ``and(...)`` to qualify that event, e.g. ``and(diabetic_ketoacidosis, in_hospital)``.

    Args:
        opens: The predicate whose events open the interval.
        closes: The predicate whose events close the interval.
        start_inclusive: Whether a row at the opening timestamp is inside.
        end_inclusive: Whether a row at the closing timestamp is inside.
        truncate: An optional polars duration string to floor every timestamp to before comparing.

    Examples:
        >>> cfg = DuringPredicateConfig(opens="admission", closes="discharge")
        >>> cfg.input_predicates
        ['admission', 'discharge']
        >>> cfg.static, cfg.is_plain
        (False, False)
        >>> DuringPredicateConfig(opens="admission", closes="admission")
        Traceback (most recent call last):
            ...
        ValueError: During predicate 'opens' and 'closes' must differ; got 'admission' for both.
        >>> DuringPredicateConfig(opens="admission", closes="")
        Traceback (most recent call last):
            ...
        ValueError: During predicate 'closes' must name a predicate; got ''.
        >>> DuringPredicateConfig(opens="admission", closes="discharge", truncate="daily")
        Traceback (most recent call last):
            ...
        ValueError: During predicate truncate must be a polars duration string such as '1d'; got 'daily',
        not a polars duration string.
    """

    opens: str
    closes: str
    start_inclusive: bool = True
    end_inclusive: bool = True
    truncate: str | None = None

    def __post_init__(self) -> None:
        for key in ("opens", "closes"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"During predicate '{key}' must name a predicate; got {value!r}.")
        if self.opens == self.closes:
            raise ValueError(
                f"During predicate 'opens' and 'closes' must differ; got '{self.opens}' for both."
            )
        if self.truncate is not None and (error := polars_duration_error(self.truncate)) is not None:
            raise ValueError(
                f"During predicate truncate must be a polars duration string such as '1d'; got "
                f"{self.truncate!r}, {error}."
            )

    @property
    def input_predicates(self) -> list[str]:
        return [self.opens, self.closes]

    @property
    def static(self) -> bool:
        return False

    @property
    def is_plain(self) -> bool:
        return False


def _parse_during(name: str, definition: dict[str, Any]) -> DuringPredicateConfig:
    extra = sorted(set(definition) - {"during"})
    if extra:
        raise ValueError(f"Predicate '{name}' defines 'during' together with other keys: {', '.join(extra)}")
    spec = definition["during"]
    if not isinstance(spec, dict):
        raise ValueError(f"Predicate '{name}': 'during' must be a mapping (opens, closes, ...).")
    return DuringPredicateConfig(**spec)


@dataclasses.dataclass
class WindowConfig:
    """A configuration object for defining a window in the task extraction process.

    This defines the boundary points and constraints for a window in the patient record in the task extraction
    process.

    Args:
        start: The boundary conditions for the start of the window. This (like ``end``) can either be `None`,
            in which case the window starts at the beginning of the patient record, or is expressed through a
            string language that expresses a relative startpoint to this window either in reference to (a)
            another window's start or end event, (b) this window's `end` event. In case (a), this window's end
            event must either be `None` or reference this window's start event, and in case (b), this window's
            end event must reference a different window's start or end event.
            The string language is as follows:
              - ``None``: The window starts at the beginning of the patient record.
              - ``$REFERENCED <- $PREDICATE`` or ``$REFERENCED -> $PREDICATE``: The window starts at the
                closest event satisfying the predicate ``$PREDICATE`` relative to the ``$REFERENCED`` event.
                Form ``$REFERENCED <- $PREDICATE`` means that the window starts at the closest event _prior
                to_ the ``$REFERENCED`` event that satisfies the predicate ``$PREDICATE``, and the other form
                is analogous but with the closest event _after_ the ``$REFERENCED`` event.
              - ``$REFERENCED +- timedelta``: The window starts at the ``$REFERENCED`` event plus or minus the
                specified timedelta. The timedelta is expressed through the string language specified in the
                `utils.parse_timedelta` function.
              - ``$REFERENCED``: The window starts at the ``$REFERENCED`` event.
            In all cases, the ``$REFERENCED`` event must be either
              - The name of another window's start or end event, as specified by ``$WINDOW_NAME.start`` or
                ``$WINDOW_NAME.end``.
              - This window's end event, as specified by ``end``.
            In the case that ``$REFERENCED`` is this window's end event, the window must be defined such that
            ``start`` would precede ``end`` in the order of the patient record (e.g., ``$PREDICATE -> end`` is
            invalid, and ``end - timedelta`` is invalid).
        end: The name of the event that ends the window. See the documentation for ``start`` for more details
            on the specification language.
        start_inclusive: Whether or not the start event is included in the window. Note that this term can not
            only dictate whether an event's counts are included in the summarization of the window, but also
            whether or not an event satisfying ``$PREDICATE`` can be used as the boundary of an event. E.g.,
            if we have that `start_inclusive=False` and the `end` field is equal to `start -> $PREDICATE`, and
            it so happens that the `start` event itself satisfies `$PREDICATE`, the fact that
            `start_inclusive=False` will mean that we do not consider the `start` event itself to be a valid
            start to any window that ends at the same `start` event, as its timestamp when considered as the
            prospective "window start timestamp" occurs "after" the effective timestamp of itself when
            considered as the `$PREDICATE` event that marks the window end given that `start_inclusive=False`
            and thus we will think of the window as truly starting an iota after the timestamp of the `start`
            event itself.
        end_inclusive: Whether or not the end event is included in the window.
        has: A dictionary of predicates that must be present in the window, mapped to tuples of the form
            `(min_valid, max_valid)` that define the valid range the count of observations of the named
            predicate that must be found in a window for it to be considered valid. Either `min_valid` or
            `max_valid` constraints can be `None`, in which case those endpoints are left unconstrained.
            Likewise, unreferenced predicates are also left unconstrained. Note that as predicate counts are
            always integral, this specification does not need an additional inclusive/exclusive endpoint
            field, as one can simply increment the bound by one in the appropriate direction to achieve the
            result. Instead, this bound is always interpreted to be inclusive, so a window would satisfy the
            constraint for predicate `name` with constraint `name: (1, 2)` if the count of observations of
            predicate `name` in a window was either 1 or 2. All constraints in the dictionary must be
            satisfied on a window for it to be included.
        label: A string that specifies the name of a predicate to be used as the label for the task. The
            predicate count of the window this field is specified in will be extracted as a column in the
            final result. Hence, there can only be one 'label' per TaskExtractorConfig. If more than one
            'label' is specified, an error is raised. If the specified 'label' is not a defined predicate,
            an error is also raised. If no 'label' is specified, there will be not be a 'label' column.
        index_timestamp: A string that is either 'start' or 'end' and is used to index result rows. If it is
            defined, there will be an 'index_timestamp' column in the result with its values equal to the
            'start' or 'end' timestamp of the window in which it was specified. Usually, this will be
            specified to indicate the time of prediction for the task, which is often the 'end' of the input
            window. There can only be one 'index_timestamp' per TaskExtractorConfig. If more than one
            'index_timestamp' is specified, an error is raised. If the specified 'index_timestamp' is not
            'start' or 'end', an error is also raised. If no 'index_timestamp' is defined, there will be no
            'index_timestamp' column.

    Raises:
        ValueError: If the window is misconfigured in any of a variety of ways; see below for examples.

    Examples:
        >>> input_window = WindowConfig(
        ...     start=None,
        ...     end="trigger + 2 days",
        ...     start_inclusive=True,
        ...     end_inclusive=True,
        ...     has={"_ANY_EVENT": "(5, None)"},
        ...     index_timestamp="end",
        ... )
        >>> input_window.referenced_event
        ('trigger',)
        >>> # This window does not reference any "true" external predicates, only implicit predicates like
        >>> # start, end, and * events, so this list should be empty.
        >>> sorted(input_window.referenced_predicates)
        ['_ANY_EVENT']
        >>> input_window.start_endpoint_expr
        ToEventWindowBounds(left_inclusive=True,
                            end_event='-_RECORD_START',
                            right_inclusive=True,
                            offset=datetime.timedelta(0))
        >>> input_window.end_endpoint_expr
        TemporalWindowBounds(left_inclusive=False,
                             window_size=datetime.timedelta(days=2),
                             right_inclusive=False,
                             offset=datetime.timedelta(0))
        >>> input_window.root_node
        'end'
        >>> gap_window = WindowConfig(
        ...     start="input.end",
        ...     end="start + 24h",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        >>> gap_window.referenced_event
        ('input', 'end')
        >>> sorted(gap_window.referenced_predicates)
        ['death', 'discharge']
        >>> gap_window.start_endpoint_expr is None
        True
        >>> gap_window.end_endpoint_expr
        TemporalWindowBounds(left_inclusive=False,
                             window_size=datetime.timedelta(days=1),
                             right_inclusive=True,
                             offset=datetime.timedelta(0))
        >>> gap_window.root_node
        'start'
        >>> gap_window = WindowConfig(
        ...     start="input.end",
        ...     end="start + 0h",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        >>> gap_window.referenced_event
        ('input', 'end')
        >>> sorted(gap_window.referenced_predicates)
        ['death', 'discharge']
        >>> gap_window.start_endpoint_expr is None
        True
        >>> gap_window.end_endpoint_expr is None
        True
        >>> gap_window.root_node
        'start'
        >>> target_window = WindowConfig(
        ...     start="gap.end",
        ...     end="start -> discharge_or_death",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={}
        ... )
        >>> target_window.referenced_event
        ('gap', 'end')
        >>> sorted(target_window.referenced_predicates)
        ['discharge_or_death']
        >>> target_window.start_endpoint_expr is None
        True
        >>> target_window.end_endpoint_expr
        ToEventWindowBounds(left_inclusive=False,
                            end_event='discharge_or_death',
                            right_inclusive=True,
                            offset=datetime.timedelta(0))
        >>> target_window.root_node
        'start'
        >>> target_window = WindowConfig(
        ...     start="end",
        ...     end="gap.end <- discharge_or_death",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={}
        ... )
        >>> target_window.referenced_event
        ('gap', 'end')
        >>> sorted(target_window.referenced_predicates)
        ['discharge_or_death']
        >>> target_window.start_endpoint_expr is None
        True
        >>> target_window.end_endpoint_expr
        ToEventWindowBounds(left_inclusive=False,
                            end_event='-discharge_or_death',
                            right_inclusive=False,
                            offset=datetime.timedelta(0))
        >>> target_window.root_node
        'end'

        >>> invalid_window = WindowConfig(
        ...     start="gap.end gap.start",
        ...     end="start -> discharge_or_death",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window boundary reference must be either a valid alphanumeric/'_' string or a reference to
            another window's start or end event, formatted as a valid alphanumeric/'_' string, followed by
            '.start' or '.end'.
            Got: 'gap.end gap.start'
        >>> invalid_window = WindowConfig(
        ...     start="input",
        ...     end="start window -> discharge_or_death",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window boundary reference must be either a valid alphanumeric/'_' string or a reference
        to another window's start or end event, formatted as a valid alphanumeric/'_' string, followed by
        '.start' or '.end'. Got: 'start window'
        >>> invalid_window = WindowConfig(
        ...     start="input",
        ...     end="window.foo -> discharge_or_death",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window boundary reference must be either a valid alphanumeric/'_' string or a reference
        to another window's start or end event, formatted as a valid alphanumeric/'_' string, followed by
        '.start' or '.end'. Got: 'window.foo'
        >>> invalid_window = WindowConfig(
        ...     start=None, end=None, start_inclusive=True, end_inclusive=True, has={}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window cannot progress from the start of the record to the end of the record.
        >>> invalid_window = WindowConfig(
        ...     start="input.end",
        ...     end="start - 2d",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window start will not occur before window end! Got: input.end -> start - 2d
        >>> invalid_window = WindowConfig(
        ...     start="end -> predicate",
        ...     end="input.end",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window start will not occur before window end! Got: end -> predicate -> input.end
        >>> invalid_window = WindowConfig(
        ...     start="end - 24h", end="start + 1d", start_inclusive=True, end_inclusive=True, has={}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Exactly one of the start or end of the window must reference the other.
        Got: end - 24h -> start + 1d
        >>> invalid_window = WindowConfig(
        ...     start="input.end",
        ...     end="input.end + 2d",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Exactly one of the start or end of the window must reference the other.
        Got: input.end -> input.end + 2d
        >>> invalid_window = WindowConfig(
        ...     start="input.end",
        ...     end="start + -24h",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window boundary cannot contain both '+' and '-' operators.
        >>> invalid_window = WindowConfig(
        ...     start="input.end",
        ...     end="start + invalid time string.",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(None, 0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Failed to parse timedelta from window offset for 'invalid time string.'
        >>> target_window = WindowConfig(
        ...     start="gap.end",
        ...     end="start <-> discharge_or_death",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Window boundary cannot contain both '->' and '<-' operators.
        >>> invalid_window = WindowConfig(
        ...     start="input.end",
        ...     end="input.end + 2d",
        ...     start_inclusive=False,
        ...     end_inclusive=True,
        ...     has={"discharge": "(0)", "death": "(None, 0)"}
        ... )
        Traceback (most recent call last):
            ...
        ValueError: Invalid constraint format: discharge.
        Expected format: '(min, max)'. Got: '(0)'
    """

    start: str | None
    end: str | None
    start_inclusive: bool
    end_inclusive: bool
    has: dict[str, str] = field(default_factory=dict)
    label: str | None = None
    index_timestamp: str | None = None

    @classmethod
    def _check_reference(cls, reference: str) -> None:
        """Checks to ensure referenced events are valid."""
        err_str = (
            "Window boundary reference must be either a valid alphanumeric/'_' string "
            "or a reference to another window's start or end event, formatted as a valid "
            f"alphanumeric/'_' string, followed by '.start' or '.end'. Got: '{reference}'"
        )

        if "." in reference:
            if reference.count(".") > 1:
                raise ValueError(err_str)
            window, event = reference.split(".")
            if event not in {"start", "end"} or not re.match(r"^\w+$", window):
                raise ValueError(err_str)
        elif not re.match(r"^\w+$", reference):
            raise ValueError(err_str)

    @classmethod
    def _parse_boundary(cls, boundary: str) -> dict[str, str]:
        if "->" in boundary or "<-" in boundary:
            if "->" in boundary and "<-" in boundary:
                raise ValueError("Window boundary cannot contain both '->' and '<-' operators.")
            elif "->" in boundary:
                ref, predicate = (x.strip() for x in boundary.split("->"))
            else:
                ref, predicate = (x.strip() for x in boundary.split("<-"))
                predicate = "-" + predicate

            cls._check_reference(ref)

            return {
                "referenced": ref,
                "offset": None,
                "event_bound": predicate,
                "occurs_before": "-" in predicate,
            }
        elif "+" in boundary or "-" in boundary:
            if "+" in boundary and "-" in boundary:
                raise ValueError("Window boundary cannot contain both '+' and '-' operators.")
            elif "+" in boundary:
                ref, offset = (x.strip() for x in boundary.split("+"))
            else:
                ref, offset = (x.strip() for x in boundary.split("-"))
                offset = "-" + offset

            cls._check_reference(ref)

            try:
                parsed_offset = parse_timedelta(offset)
                if parsed_offset == timedelta(0):
                    logger.warning(f"Window offset for {boundary} is zero; this may not be intended.")
                    return {"referenced": ref, "offset": None, "event_bound": None, "occurs_before": None}
            except (ValueError, TypeError) as e:
                raise ValueError(f"Failed to parse timedelta from window offset for '{offset}'") from e

            return {"referenced": ref, "offset": offset, "event_bound": None, "occurs_before": "-" in offset}
        else:
            ref = boundary.strip()
            cls._check_reference(ref)
            return {"referenced": ref, "offset": None, "event_bound": None, "occurs_before": None}

    def __post_init__(self) -> None:
        # Parse the has constraints from the string representation to the tuple representation
        if self.has is not None:
            for each_constraint in self.has:
                elements = self.has[each_constraint].strip("()").split(",")
                elements = [element.strip() for element in elements]
                if len(elements) != 2:
                    raise ValueError(
                        f"Invalid constraint format: {each_constraint}. "
                        f"Expected format: '(min, max)'. Got: '{self.has[each_constraint]}'"
                    )
                self.has[each_constraint] = tuple(
                    int(element) if element not in ("None", "") else None for element in elements
                )

        if self.start is None and self.end is None:
            raise ValueError("Window cannot progress from the start of the record to the end of the record.")

        if self.start is None:
            self._parsed_start = {
                "referenced": "end",
                "offset": None,
                "event_bound": f"-{START_OF_RECORD_KEY}",
                "occurs_before": True,
            }
        else:
            self._parsed_start = self._parse_boundary(self.start)

        if self.end is None:
            self._parsed_end = {
                "referenced": "start",
                "offset": None,
                "event_bound": END_OF_RECORD_KEY,
                "occurs_before": False,
            }
        else:
            self._parsed_end = self._parse_boundary(self.end)

        if self._parsed_start["referenced"] == "end" and self._parsed_end["referenced"] == "start":
            raise ValueError(
                "Exactly one of the start or end of the window must reference the other. "
                f"Got: {self.start} -> {self.end}"
            )
        elif self._parsed_start["referenced"] == "end":
            self._start_references_end = True
            # We use `is False` because it may be None, which is distinct from True or False
            if self._parsed_start["occurs_before"] is False:
                raise ValueError(
                    f"Window start will not occur before window end! Got: {self.start} -> {self.end}"
                )
        elif self._parsed_end["referenced"] == "start":
            self._start_references_end = False
            # We use `is True` because it may be None, which is distinct from True or False
            if self._parsed_end["occurs_before"] is True:
                raise ValueError(
                    f"Window start will not occur before window end! Got: {self.start} -> {self.end}"
                )
        else:
            raise ValueError(
                "Exactly one of the start or end of the window must reference the other. "
                f"Got: {self.start} -> {self.end}"
            )

    @property
    def root_node(self) -> str:
        """Returns 'start' if the end of the window is defined relative to the start and 'end' otherwise."""
        return "end" if self._start_references_end else "start"

    @property
    def referenced_event(self) -> tuple[str]:
        if self._start_references_end:
            return tuple(self._parsed_end["referenced"].split("."))
        else:
            return tuple(self._parsed_start["referenced"].split("."))

    @property
    def constraint_predicates(self) -> set[str]:
        predicates = set(self.has.keys())
        return predicates

    @property
    def referenced_predicates(self) -> set[str]:
        predicates = set(self.has.keys())
        if self._parsed_start["event_bound"]:
            predicates.add(self._parsed_start["event_bound"].replace("-", ""))
        if self._parsed_end["event_bound"]:
            predicates.add(self._parsed_end["event_bound"].replace("-", ""))

        predicates -= {START_OF_RECORD_KEY, END_OF_RECORD_KEY}
        return predicates

    @property
    def start_endpoint_expr(self) -> None | ToEventWindowBounds | TemporalWindowBounds:
        if self._start_references_end:
            # If end references start, then end will occur after start, so `left_inclusive` corresponds to
            # `start_inclusive` and `right_inclusive` corresponds to `end_inclusive`.
            left_inclusive = self.start_inclusive
            right_inclusive = self.end_inclusive
        else:
            # If this window references end from start, then the end event window expression will not have
            # any constraints as it will reference an external event, and therefore the inclusive
            # parameters don't matter.
            left_inclusive = False
            right_inclusive = False

        if self._parsed_start["event_bound"]:
            return ToEventWindowBounds(
                end_event=self._parsed_start["event_bound"],
                left_inclusive=left_inclusive,
                right_inclusive=right_inclusive,
            )
        elif self._parsed_start["offset"]:
            return TemporalWindowBounds(
                window_size=parse_timedelta(self._parsed_start["offset"]),
                left_inclusive=left_inclusive,
                right_inclusive=right_inclusive,
            )
        else:
            return None

    @property
    def end_endpoint_expr(self) -> None | ToEventWindowBounds | TemporalWindowBounds:
        if self._start_references_end:
            # If this window references end from start, then the end event window expression will not have
            # any constraints as it will reference an external event, and therefore the inclusive
            # parameters don't matter.
            left_inclusive = False
            right_inclusive = False
        else:
            # If end references start, then end will occur after start, so `left_inclusive` corresponds to
            # `start_inclusive` and `right_inclusive` corresponds to `end_inclusive`.
            left_inclusive = self.start_inclusive
            right_inclusive = self.end_inclusive

        if self._parsed_end["event_bound"]:
            return ToEventWindowBounds(
                end_event=self._parsed_end["event_bound"],
                left_inclusive=left_inclusive,
                right_inclusive=right_inclusive,
            )
        elif self._parsed_end["offset"]:
            return TemporalWindowBounds(
                window_size=parse_timedelta(self._parsed_end["offset"]),
                left_inclusive=left_inclusive,
                right_inclusive=right_inclusive,
            )
        else:
            return None


@dataclasses.dataclass
class EventConfig:
    """A configuration object for defining the event that triggers the task extraction process.

    This is defined by all events that match a simple predicate. This event serves as the root of the window
    tree, and its form is dictated by the fact that we must be able to localize the tree to identify valid
    realizations of the tree.

    Args:
        predicate: The predicate that defines the trigger events.
        every: If set, the trigger instead fires every ``every`` (a timedelta string, e.g. ``1h``) from each
            ``predicate`` event, up to (but excluding) the next ``until`` or ``predicate`` event, or up to
            (and including) the end of the subject's record if neither follows.
        until: The predicate that ends the series of trigger times started by a ``predicate`` event. Can only
            be used together with ``every``.

    Examples:
        >>> event = EventConfig("event_type//ADMISSION")
        >>> event.predicate
        'event_type//ADMISSION'
        >>> EventConfig("icu_admission", until="icu_discharge")
        Traceback (most recent call last):
            ...
        ValueError: The trigger's 'until' can only be used together with 'every'.
        >>> EventConfig("icu_admission", every="-1h")
        Traceback (most recent call last):
            ...
        ValueError: The trigger's 'every' must be a positive duration. Got: '-1h'
    """

    predicate: str
    every: str | None = None
    until: str | None = None

    def __post_init__(self) -> None:
        if self.until and not self.every:
            raise ValueError("The trigger's 'until' can only be used together with 'every'.")
        if self.every and parse_timedelta(self.every) <= timedelta(0):
            raise ValueError(f"The trigger's 'every' must be a positive duration. Got: '{self.every}'")


INCLUDES_KEY = "includes"


def merge_config_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merges ``override`` into ``base`` and returns the result, leaving both arguments unchanged.

    Mappings are merged key by key, recursively. Any other value in ``override`` (a string, number, list
    or ``None``) replaces the value in ``base``, so a list such as ``supported_datasets`` is replaced, not
    extended. Keys cannot be removed.

    Examples:
        >>> base = {
        ...     "trigger": "admission",
        ...     "windows": {"target": {"start": "input.end", "end": "start + 1d", "has": {"A": "(1, None)"}}},
        ...     "metadata": {"supported_datasets": ["X", "Y"]},
        ... }
        >>> override = {
        ...     "windows": {"target": {"has": {"death": "(None, 0)"}}, "followed": {"start": "target.end"}},
        ...     "metadata": {"supported_datasets": ["X"]},
        ... }
        >>> merge_config_dicts(base, override)
        {'trigger': 'admission',
         'windows': {'target': {'start': 'input.end', 'end': 'start + 1d', 'has': {'A': '(1, None)',
                                                                                   'death': '(None, 0)'}},
                     'followed': {'start': 'target.end'}},
         'metadata': {'supported_datasets': ['X']}}
        >>> merge_config_dicts(
        ...     {"windows": {"target": {"start": "trigger"}}}, {"windows": {"target": {"start": None}}}
        ... )
        {'windows': {'target': {'start': None}}}
        >>> base["windows"]["target"]["has"]
        {'A': '(1, None)'}
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config_dict(config_path: str | Path, _included_from: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Reads a configuration YAML file into a dictionary, resolving the files it lists under ``includes``.

    ``includes`` takes one path or a list of paths to other YAML files, relative to the file that lists
    them. They are merged in order with {py:func}`merge_config_dicts`, then the file's own keys are merged on
    top, so the file overrides what it includes and a later include overrides an earlier one. Included files
    may list includes of their own. Nothing else is interpreted here, so an included file need not be a
    complete task.

    Args:
        config_path: The path to the YAML file.

    Returns:
        The merged configuration, without the ``includes`` key. An empty file gives an empty dictionary.

    Raises:
        FileNotFoundError: If the file, or a file it includes, does not exist.
        ValueError: If a file is not a ``.yaml`` file or does not hold a mapping, if ``includes`` is not a
            path or a list of paths, or if the includes form a cycle.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d)
        ...     (d / "partials").mkdir()
        ...     _ = (d / "base.yaml").write_text(
        ...         "metadata:\\n  description: base\\n"
        ...         "predicates:\\n  death:\\n    code: OLD_DEATH\\n"
        ...         "trigger: admission\\n"
        ...         "windows:\\n  target:\\n    start: trigger\\n    end: start + 1d\\n    label: death\\n"
        ...     )
        ...     _ = (d / "partials" / "censored.yaml").write_text(
        ...         "predicates:\\n  death:\\n    code: MEDS_DEATH\\n"
        ...         "windows:\\n  target:\\n    has:\\n      death: (None, 0)\\n"
        ...     )
        ...     _ = (d / "variant.yaml").write_text(
        ...         "includes:\\n  - base.yaml\\n  - partials/censored.yaml\\n"
        ...         "metadata:\\n  description: variant\\n"
        ...     )
        ...     load_config_dict(d / "variant.yaml")
        {'metadata': {'description': 'variant'},
         'predicates': {'death': {'code': 'MEDS_DEATH'}},
         'trigger': 'admission',
         'windows': {'target': {'start': 'trigger', 'end': 'start + 1d', 'label': 'death',
                                'has': {'death': '(None, 0)'}}}}

        A single path works too, and an empty file reads as an empty dictionary:

        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d)
        ...     _ = (d / "empty.yaml").write_text("")
        ...     _ = (d / "task.yaml").write_text("includes: empty.yaml\\ntrigger: admission\\n")
        ...     load_config_dict(d / "empty.yaml"), load_config_dict(d / "task.yaml")
        ({}, {'trigger': 'admission'})

        Errors name the file that lists the bad include:

        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d)
        ...     _ = (d / "task.yaml").write_text("includes: missing.yaml\\n")
        ...     load_config_dict(d / "task.yaml")
        Traceback (most recent call last):
            ...
        FileNotFoundError: Cannot load missing configuration file .../missing.yaml
            (included from .../task.yaml)!
        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d)
        ...     _ = (d / "a.yaml").write_text("includes: b.yaml\\n")
        ...     _ = (d / "b.yaml").write_text("includes: [a.yaml]\\n")
        ...     load_config_dict(d / "a.yaml")
        Traceback (most recent call last):
            ...
        ValueError: Configuration includes form a cycle: .../a.yaml -> .../b.yaml -> .../a.yaml
        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d)
        ...     _ = (d / "task.yaml").write_text("includes:\\n  file: base.yaml\\n")
        ...     load_config_dict(d / "task.yaml")
        Traceback (most recent call last):
            ...
        ValueError: 'includes' in .../task.yaml must be a path or a list of paths. Got: {'file': 'base.yaml'}
        >>> with tempfile.TemporaryDirectory() as d:
        ...     d = Path(d)
        ...     _ = (d / "task.yaml").write_text("- a\\n- b\\n")
        ...     load_config_dict(d / "task.yaml")
        Traceback (most recent call last):
            ...
        ValueError: Configuration file .../task.yaml must hold a mapping. Got: list
    """
    if isinstance(config_path, str):
        config_path = Path(config_path)

    source = f" (included from {_included_from[-1]!s})" if _included_from else ""
    if not config_path.is_file():
        raise FileNotFoundError(f"Cannot load missing configuration file {config_path.resolve()!s}{source}!")
    if config_path.suffix != ".yaml":
        raise ValueError(
            f"Only supports reading from '.yaml'. Got: '{config_path.suffix}' in "
            f"'{config_path.name}'{source}."
        )

    resolved_path = config_path.resolve()
    if resolved_path in _included_from:
        chain = " -> ".join(str(p) for p in (*_included_from, resolved_path))
        raise ValueError(f"Configuration includes form a cycle: {chain}")

    yaml = ruamel.yaml.YAML(typ="safe", pure=True)
    loaded = yaml.load(config_path.read_text())
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Configuration file {resolved_path!s} must hold a mapping. Got: {type(loaded).__name__}"
        )

    includes = loaded.pop(INCLUDES_KEY, None)
    if includes is None:
        return loaded
    if isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or not all(isinstance(p, str) for p in includes):
        raise ValueError(
            f"'{INCLUDES_KEY}' in {resolved_path!s} must be a path or a list of paths. Got: {includes!r}"
        )

    merged = {}
    for include in includes:
        include_path = resolved_path.parent / include
        merged = merge_config_dicts(merged, load_config_dict(include_path, (*_included_from, resolved_path)))
    return merge_config_dicts(merged, loaded)


@dataclasses.dataclass
class TaskExtractorConfig:
    """A configuration object for parsing the plain-data stored in a task extractor config.

    This class can be serialized to and deserialized from a YAML file, and is largely a collection of
    utilities to parse, validate, and leverage task extraction configuration data in practice. There is no
    state stored in this class that is not present or recoverable from the source YAML file on disk. It also
    can be read from a simplified, "user-friendly" language, which can also be stored on or read from disk,
    which is ultimately parsed into the expansive, full specification contained in the YAML file referenced
    above.

    Args:
        predicates: A dictionary of predicate configurations, stored as either plain or derived predicate
            configuration objects (which are simple dataclasses with utility functions over plain
            dictionaries).
        trigger: The event configuration that triggers the task extraction process. This is a simple
            dataclass with a single field, the name of the predicate that triggers the task extraction and
            serves as the root of the window tree.
        windows: A dictionary of window configurations. Each window configuration is a simple dataclass with
            that can be materialized to/from a simple, POD dictionary.

    Raises:
        ValueError: If any window or predicate names are not composed of alphanumeric or "_" characters.

    Examples:
        >>> from bigtree import print_tree
        >>> predicates = {
        ...     "admission": PlainPredicateConfig("admission"),
        ...     "discharge": PlainPredicateConfig("discharge"),
        ...     "death": PlainPredicateConfig("death"),
        ...     "death_or_discharge": DerivedPredicateConfig("or(death, discharge)"),
        ...     "diabetes_icd9": PlainPredicateConfig("ICD9CM//250.02"),
        ...     "diabetes_icd10": PlainPredicateConfig("ICD10CM//E11.65"),
        ...     "diabetes": DerivedPredicateConfig("or(diabetes_icd9, diabetes_icd10)"),
        ...     "diabetes_and_discharge": DerivedPredicateConfig("and(diabetes, discharge)"),
        ... }
        >>> trigger = EventConfig("admission")
        >>> windows = {
        ...     "input": WindowConfig(
        ...         start=None,
        ...         end="trigger + 24h",
        ...         start_inclusive=True,
        ...         end_inclusive=True,
        ...         has={"_ANY_EVENT": "(32, None)"},
        ...         index_timestamp="end",
        ...     ),
        ...     "gap": WindowConfig(
        ...         start="input.end",
        ...         end="start + 24h",
        ...         start_inclusive=False,
        ...         end_inclusive=True,
        ...         has={"death_or_discharge": "(None, 0)", "admission": "(None, 0)"},
        ...     ),
        ...     "target": WindowConfig(
        ...         start="gap.end",
        ...         end="start -> death_or_discharge",
        ...         start_inclusive=False,
        ...         end_inclusive=True,
        ...         has={},
        ...         label="death",
        ...     ),
        ... }
        >>> config = TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        >>> print(config.plain_predicates)
        {'admission': PlainPredicateConfig(code='admission',
                              value_min=None,
                              value_max=None,
                              value_min_inclusive=None,
                              value_max_inclusive=None,
                              static=False,
                              other_cols={}),
         'discharge': PlainPredicateConfig(code='discharge',
                              value_min=None,
                              value_max=None,
                              value_min_inclusive=None,
                              value_max_inclusive=None,
                              static=False,
                              other_cols={}),
         'death': PlainPredicateConfig(code='death',
                              value_min=None,
                              value_max=None,
                              value_min_inclusive=None,
                              value_max_inclusive=None,
                              static=False,
                              other_cols={}),
         'diabetes_icd9': PlainPredicateConfig(code='ICD9CM//250.02',
                              value_min=None,
                              value_max=None,
                              value_min_inclusive=None,
                              value_max_inclusive=None,
                              static=False,
                              other_cols={}),
         'diabetes_icd10': PlainPredicateConfig(code='ICD10CM//E11.65',
                              value_min=None,
                              value_max=None,
                              value_min_inclusive=None,
                              value_max_inclusive=None,
                              static=False,
                              other_cols={})}
        >>> print(config.label_window)
        target
        >>> print(config.index_timestamp_window)
        input
        >>> print(config.derived_predicates)
        {'death_or_discharge': DerivedPredicateConfig(expr='or(death, discharge)', static=False),
         'diabetes': DerivedPredicateConfig(expr='or(diabetes_icd9, diabetes_icd10)', static=False),
         'diabetes_and_discharge': DerivedPredicateConfig(expr='and(diabetes, discharge)', static=False)}
        >>> print(nx.write_network_text(config.predicates_DAG))
        ╟── death
        ╎   └─╼ death_or_discharge ╾ discharge
        ╟── discharge
        ╎   ├─╼ diabetes_and_discharge ╾ diabetes
        ╎   └─╼  ...
        ╟── diabetes_icd9
        ╎   └─╼ diabetes ╾ diabetes_icd10
        ╎       └─╼  ...
        ╙── diabetes_icd10
            └─╼  ...
        >>> print_tree(config.window_tree)
        trigger
        └── input.end
            ├── input.start
            └── gap.end
                └── target.end

    Configs will error out in various ways when passed inappropriate arguments:
        >>> config_path = "/foo/non_existent_file.yaml"
        >>> cfg = TaskExtractorConfig.load(config_path)
        Traceback (most recent call last):
            ...
        FileNotFoundError: Cannot load missing configuration file /foo/non_existent_file.yaml!
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".txt") as f:
        ...     config_path = Path(f.name)
        ...     cfg = TaskExtractorConfig.load(config_path)
        Traceback (most recent call last):
            ...
        ValueError: Only supports reading from '.yaml'. Got: '.txt' in ....txt'.
        >>> predicates_path = "/foo/non_existent_predicates.yaml"
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f:
        ...     config_path = Path(f.name)
        ...     cfg = TaskExtractorConfig.load(config_path, predicates_path)
        Traceback (most recent call last):
            ...
        FileNotFoundError: Cannot load missing predicates file /foo/non_existent_predicates.yaml!
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".txt") as f:
        ...     predicates_path = Path(f.name)
        ...     with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f2:
        ...         config_path = Path(f2.name)
        ...         cfg = TaskExtractorConfig.load(config_path, predicates_path)
        Traceback (most recent call last):
            ...
        ValueError: Only supports reading from '.yaml'. Got: '.txt' in ....txt'.
        >>> data = {
        ...     'predicates': {},
        ...     'trigger': {},
        ...     'foo': {}
        ... }
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f:
        ...     config_path = Path(f.name)
        ...     yaml.dump(data, f)
        ...     cfg = TaskExtractorConfig.load(config_path)
        Traceback (most recent call last):
            ...
        ValueError: Unrecognized keys in configuration file: 'foo'
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f:
        ...     predicates_path = Path(f.name)
        ...     yaml.dump(data, f)
        ...     with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f2:
        ...         config_path = Path(f2.name)
        ...         cfg = TaskExtractorConfig.load(config_path, predicates_path)
        Traceback (most recent call last):
            ...
        ValueError: Unrecognized keys in configuration file: 'foo, trigger'
        >>> predicates = {"foo bar": PlainPredicateConfig("foo")}
        >>> trigger = EventConfig("foo")
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows={})
        Traceback (most recent call last):
            ...
        ValueError: Predicate name 'foo bar' is invalid; must be composed of alphanumeric or '_' characters.
        >>> predicates = {"foo": str("foo")}
        >>> trigger = EventConfig("foo")
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows={})
        Traceback (most recent call last):
            ...
        ValueError: Invalid predicate configuration for 'foo': foo. Must be either a PlainPredicateConfig or
        DerivedPredicateConfig object. Got: <class 'str'>
        >>> predicates = {
        ...     "foo": PlainPredicateConfig("foo"),
        ...     "foobar": DerivedPredicateConfig("or(foo, bar)"),
        ... }
        >>> trigger = EventConfig("foo")
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows={})
        Traceback (most recent call last):
            ...
        KeyError: "Missing 1 relationships: Derived predicate 'foobar' references undefined predicate 'bar'"
        >>> predicates = {"foo": PlainPredicateConfig("foo")}
        >>> trigger = EventConfig("foo")
        >>> windows = {"foo bar": WindowConfig("gap.end", "start + 24h", True, True)}
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        Traceback (most recent call last):
            ...
        ValueError: Window name 'foo bar' is invalid; must be composed of alphanumeric or '_' characters.
        >>> windows = {"foo": WindowConfig("gap.end", "start + 24h", True, True, {}, "bar")}
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        Traceback (most recent call last):
            ...
        ValueError: Label must be one of the defined predicates. Got: bar for window 'foo'
        >>> windows = {"foo": WindowConfig("gap.end", "start + 24h", True, True, {}, "foo", "bar")}
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        Traceback (most recent call last):
            ...
        ValueError: Index timestamp must be either 'start' or 'end'. Got: bar for window 'foo'
        >>> windows = {
        ...     "foo": WindowConfig("gap.end", "start + 24h", True, True, {}, "foo"),
        ...     "bar": WindowConfig("gap.end", "start + 24h", True, True, {}, "foo")
        ... }
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        Traceback (most recent call last):
            ...
        ValueError: Only one window can be labeled, found 2 labeled windows: foo, bar
        >>> windows = {
        ...     "foo": WindowConfig("gap.end", "start + 24h", True, True, {}, "foo", "start"),
        ...     "bar": WindowConfig("gap.end", "start + 24h", True, True, {}, index_timestamp="start")
        ... }
        >>> TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        Traceback (most recent call last):
            ...
        ValueError: Only the 'start'/'end' of one window can be used as the index timestamp, found
        2 windows with index_timestamp: foo, bar
        >>> predicates = {"foo": PlainPredicateConfig("foo")}
        >>> TaskExtractorConfig(predicates=predicates, trigger=EventConfig("bar"), windows={})
        Traceback (most recent call last):
            ...
        KeyError: "Trigger event predicate 'bar' not found in predicates: foo"
    """

    predicates: dict[
        str, PlainPredicateConfig | DerivedPredicateConfig | WithinPredicateConfig | DuringPredicateConfig
    ]
    trigger: EventConfig
    windows: dict[str, WindowConfig] | None
    label_window: str | None = None
    index_timestamp_window: str | None = None

    @classmethod
    def load(
        cls: TaskExtractorConfig,
        config_path: str | Path,
        predicates_path: str | Path | None = None,
    ) -> TaskExtractorConfig:
        """Load a configuration file from the given path and return it as a dict.

        Args:
            cls: The TaskExtractorConfig class that is instantiated.
            config_path: The path to which a configuration object will be read from in YAML form.
            predicates_path: The path to which a predicates configuration object will be read from in
                YAML form. Used to override predicates in the original configuration file.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a ".yaml" file.

        Examples:
            >>> yaml = ruamel.yaml.YAML(typ="safe", pure=True)
            >>> config_dict = {
            ...     "metadata": {'description': 'A test configuration file'},
            ...     "description": 'this is a test',
            ...     "predicates": {"admission": {"code": "admission"}},
            ...     "trigger": "admission",
            ...     "windows": {
            ...         "start": {
            ...             "start": None, "end": "trigger + 24h", "start_inclusive": True,
            ...             "end_inclusive": True,
            ...         }
            ...     },
            ... }
            >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f:
            ...     config_path = Path(f.name)
            ...     yaml.dump(config_dict, f)
            ...     cfg = TaskExtractorConfig.load(config_path)
            >>> cfg
            TaskExtractorConfig(predicates={'admission': PlainPredicateConfig(code='admission',
                                                           value_min=None, value_max=None,
                                                           value_min_inclusive=None, value_max_inclusive=None,
                                                           static=False, other_cols={})},
                                trigger=EventConfig(predicate='admission', every=None, until=None),
                                windows={'start': WindowConfig(start=None, end='trigger + 24h',
                                                    start_inclusive=True, end_inclusive=True, has={},
                                                    label=None, index_timestamp=None)},
                                label_window=None, index_timestamp_window=None)

            >>> predicates_dict = {
            ...     "metadata": {'description': 'A test predicates file'},
            ...     "description": 'this is a test',
            ...     "patient_demographics": {"brown_eyes": {"code": "eye_color//BR"}},
            ...     "predicates": {"admission": {"code": "admission"}},
            ... }
            >>> no_predicates_config = {k: v for k, v in config_dict.items() if k != "predicates"}
            >>> with (tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as config_fp,
            ...      tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as pred_fp):
            ...     config_path = Path(config_fp.name)
            ...     pred_path = Path(pred_fp.name)
            ...     yaml.dump(no_predicates_config, config_fp)
            ...     yaml.dump(predicates_dict, pred_fp)
            ...     cfg = TaskExtractorConfig.load(config_path, pred_path)
            >>> cfg
            TaskExtractorConfig(predicates={'admission': PlainPredicateConfig(code='admission',
                                                           value_min=None, value_max=None,
                                                           value_min_inclusive=None, value_max_inclusive=None,
                                                           static=False, other_cols={}),
                                            'brown_eyes': PlainPredicateConfig(code='eye_color//BR',
                                                            value_min=None, value_max=None,
                                                            value_min_inclusive=None,
                                                            value_max_inclusive=None, static=True,
                                                            other_cols={})},
                                trigger=EventConfig(predicate='admission', every=None, until=None),
                                windows={'start': WindowConfig(start=None, end='trigger + 24h',
                                                    start_inclusive=True, end_inclusive=True, has={},
                                                    label=None, index_timestamp=None)},
                                label_window=None, index_timestamp_window=None)

            >>> config_dict = {
            ...     "metadata": {'description': 'A test configuration file'},
            ...     "description": 'this is a test for joining static and plain predicates',
            ...     "patient_demographics": {"male": {"code": "MALE"}, "female": {"code": "FEMALE"}},
            ...     "predicates": {"normal_male_lab_range": {"code": "LAB", "value_min": 0, "value_max": 100,
            ...                  "value_min_inclusive": True, "value_max_inclusive": True},
            ...                  "normal_female_lab_range": {"code": "LAB", "value_min": 0, "value_max": 90,
            ...                  "value_min_inclusive": True, "value_max_inclusive": True},
            ...                  "normal_lab_male": {"expr": "and(normal_male_lab_range, male)"},
            ...                  "normal_lab_female": {"expr": "and(normal_female_lab_range, female)"}},
            ...     "trigger": "_ANY_EVENT",
            ...     "windows": {
            ...         "start": {
            ...             "start": None, "end": "trigger + 24h", "start_inclusive": True,
            ...             "end_inclusive": True, "has": {"normal_lab_male": "(1, None)"},
            ...         }
            ...     },
            ... }
            >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f:
            ...     config_path = Path(f.name)
            ...     yaml.dump(config_dict, f)
            ...     cfg = TaskExtractorConfig.load(config_path)
            >>> cfg.predicates.keys()
            dict_keys(['normal_lab_male', 'normal_male_lab_range', 'female', 'male'])

            >>> config_dict = {
            ...     "metadata": {'description': 'A test configuration file'},
            ...     "description": 'this is a test for nested derived predicates',
            ...     "patient_demographics": {"male": {"code": "MALE"}, "female": {"code": "FEMALE"}},
            ...     "predicates": {"abnormally_low_male_lab_range": {"code": "LAB", "value_max": 90,
            ...                  "value_max_inclusive": False},
            ...                  "abnormally_low_female_lab_range": {"code": "LAB", "value_max": 80,
            ...                  "value_max_inclusive": False},
            ...                  "abnormally_high_lab_range": {"code": "LAB", "value_min": 120,
            ...                  "value_min_inclusive": False},
            ...                  "abnormal_lab_male_range": {"expr":
            ...                             "or(abnormally_low_male_lab_range, abnormally_high_lab_range)"},
            ...                  "abnormal_lab_female_range": {"expr":
            ...                             "or(abnormally_low_female_lab_range, abnormally_high_lab_range)"},
            ...                  "abnormal_lab_male": {"expr": "and(abnormal_lab_male_range, male)"},
            ...                  "abnormal_lab_female": {"expr": "and(abnormal_lab_female_range, female)"},
            ...                  "abnormal_labs": {"expr": "or(abnormal_lab_male, abnormal_lab_female)"}},
            ...     "trigger": "_ANY_EVENT",
            ...     "windows": {
            ...         "start": {
            ...             "start": None, "end": "trigger + 24h", "start_inclusive": True,
            ...             "end_inclusive": True, "label": "abnormal_labs",
            ...             "has": {"abnormal_labs": "(1, None)"},
            ...         }
            ...     },
            ... }
            >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f:
            ...     config_path = Path(f.name)
            ...     yaml.dump(config_dict, f)
            ...     cfg = TaskExtractorConfig.load(config_path)
            >>> cfg.predicates.keys()
            dict_keys(['abnormal_lab_female', 'abnormal_lab_female_range', 'abnormal_lab_male',
            'abnormal_lab_male_range', 'abnormal_labs', 'abnormally_high_lab_range',
            'abnormally_low_female_lab_range', 'abnormally_low_male_lab_range', 'female', 'male'])

            >>> predicates_dict = {
            ...     "metadata": {'description': 'A test predicates file'},
            ...     "description": 'this is a test',
            ...     "patient_demographics": {"brown_eyes": {"code": "eye_color//BR"}},
            ...     "predicates": {'admission': "invalid"},
            ... }
            >>> with (tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as config_fp,
            ...      tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as pred_fp):
            ...     config_path = Path(config_fp.name)
            ...     pred_path = Path(pred_fp.name)
            ...     yaml.dump(no_predicates_config, config_fp)
            ...     yaml.dump(predicates_dict, pred_fp)
            ...     cfg = TaskExtractorConfig.load(config_path, pred_path)
            Traceback (most recent call last):
                ...
            ValueError: Predicate 'admission' is not defined correctly in the configuration file. Currently
            defined as the string: invalid. Please refer to the documentation for the supported formats.
            >>> predicates_dict = {
            ...     "predicates": {'adm': {"code": "admission"}},
            ... }
            >>> with (tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as config_fp,
            ...      tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as pred_fp):
            ...     config_path = Path(config_fp.name)
            ...     pred_path = Path(pred_fp.name)
            ...     yaml.dump(no_predicates_config, config_fp)
            ...     yaml.dump(predicates_dict, pred_fp)
            ...     cfg = TaskExtractorConfig.load(config_path, pred_path)
            Traceback (most recent call last):
                ...
            KeyError: "Something referenced predicate 'admission' that wasn't defined in the configuration."
            >>> config_dict = {
            ...     "predicates": {"A": {"code": "A"}, "B": {"code": "B"}, "A_or_B": {"expr": "or(A, B)"},
            ...                  "A_or_B_and_C": {"expr": "and(A_or_B, C)"}},
            ...     "trigger": "_ANY_EVENT",
            ...     "windows": {"start": {"start": None, "end": "trigger + 24h", "start_inclusive": True,
            ...             "end_inclusive": True, "has": {"A_or_B_and_C": "(1, None)"}}},
            ... }
            >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml") as f:
            ...     config_path = Path(f.name)
            ...     yaml.dump(config_dict, f)
            ...     cfg = TaskExtractorConfig.load(config_path)
            Traceback (most recent call last):
                ...
            KeyError: "Predicate 'C' referenced in 'A_or_B_and_C' is not defined in the configuration."
        """
        if isinstance(config_path, str):
            config_path = Path(config_path)

        loaded_dict = load_config_dict(config_path)

        overriding_predicates = {}
        overriding_demographics = {}
        if predicates_path:
            if isinstance(predicates_path, str):
                predicates_path = Path(predicates_path)

            if not predicates_path.is_file():
                raise FileNotFoundError(f"Cannot load missing predicates file {predicates_path.resolve()!s}!")

            if predicates_path.suffix == ".yaml":
                yaml = ruamel.yaml.YAML(typ="safe", pure=True)
                predicates_dict = yaml.load(predicates_path.read_text())
            else:
                raise ValueError(
                    f"Only supports reading from '.yaml'. Got: '{predicates_path.suffix}' in "
                    f"'{predicates_path.name}'."
                )

            # Remove the description or metadata keys if they exist - currently unused except for readability
            # in the YAML
            _ = predicates_dict.pop("description", None)
            _ = predicates_dict.pop("metadata", None)
            overriding_predicates = predicates_dict.pop("predicates", {})
            overriding_demographics = predicates_dict.pop("patient_demographics", {})

            if predicates_dict:
                raise ValueError(
                    f"Unrecognized keys in configuration file: '{', '.join(predicates_dict.keys())}'"
                )

        # Remove the description or metadata keys if they exist - currently unused except for readability
        # in the YAML
        _ = loaded_dict.pop("description", None)
        _ = loaded_dict.pop("metadata", None)

        # Checked first, so a config written for another ACES version fails with this error rather than an
        # unrelated one from syntax this version does not support.
        aces_version = loaded_dict.pop("aces_version", None)
        if aces_version is not None:
            check_aces_version(aces_version)

        trigger = loaded_dict.pop("trigger")
        windows = loaded_dict.pop("windows", None)

        predicates = loaded_dict.pop("predicates", {})
        patient_demographics = loaded_dict.pop("patient_demographics", {})

        if loaded_dict:
            raise ValueError(f"Unrecognized keys in configuration file: '{', '.join(loaded_dict.keys())}'")

        final_predicates = {**predicates, **overriding_predicates}
        final_demographics = {**patient_demographics, **overriding_demographics}
        all_predicates = {**final_predicates, **final_demographics}

        logger.info("Parsing windows...")
        if windows is None:  # pragma: no cover
            windows = {}
            logger.warning(
                "No windows specified in configuration file. Extracting only matching trigger events."
            )
        else:
            windows = {n: WindowConfig(**w) for n, w in windows.items()}

        logger.info("Parsing trigger event...")
        trigger = EventConfig(**trigger) if isinstance(trigger, dict) else EventConfig(trigger)

        # add window referenced predicates
        referenced_predicates = {pred for w in windows.values() for pred in w.referenced_predicates}

        # add trigger predicate
        referenced_predicates.add(trigger.predicate)
        if trigger.until:
            referenced_predicates.add(trigger.until)

        # add label predicate if it exists and not already added
        label_reference = [w.label for w in windows.values() if w.label]
        if label_reference:
            referenced_predicates.update(set(label_reference))

        special_predicates = {ANY_EVENT_COLUMN, START_OF_RECORD_KEY, END_OF_RECORD_KEY}
        for pred in set(referenced_predicates) - special_predicates:
            if pred not in all_predicates:
                raise KeyError(
                    f"Something referenced predicate '{pred}' that wasn't defined in the configuration."
                )

            inputs = _derived_inputs(pred, all_predicates[pred])
            if inputs is not None:
                stack = list(inputs)
                expanded = set()  # so a cyclic definition reaches the DAG check instead of looping here

                while stack:
                    nested_pred = stack.pop()

                    if nested_pred in special_predicates:  # e.g. a within predicate counting _ANY_EVENT
                        continue

                    if nested_pred not in all_predicates:
                        raise KeyError(
                            f"Predicate '{nested_pred}' referenced in '{pred}' is not defined in the "
                            "configuration."
                        )

                    # if nested_pred is derived (expr, within, during), unpack its inputs and add to stack
                    nested_inputs = _derived_inputs(nested_pred, all_predicates[nested_pred])
                    if nested_inputs is not None:
                        if nested_pred not in expanded:
                            expanded.add(nested_pred)
                            stack.extend(nested_inputs)
                        referenced_predicates.add(nested_pred)  # also add itself to referenced_predicates
                    else:
                        # if nested_pred is a PlainPredicateConfig, only add it to referenced_predicates
                        referenced_predicates.add(nested_pred)

        logger.info("Parsing predicates...")
        predicates_to_parse = {k: v for k, v in final_predicates.items() if k in referenced_predicates}
        predicate_objs = {}
        for n, p in predicates_to_parse.items():
            if "expr" in p:
                predicate_objs[n] = DerivedPredicateConfig(**p)
            elif isinstance(p, dict) and _is_spec_key(p, "within"):
                predicate_objs[n] = _parse_within(n, p)
            elif isinstance(p, dict) and _is_spec_key(p, "during"):
                predicate_objs[n] = _parse_during(n, p)
            else:
                if isinstance(p, str):
                    raise ValueError(
                        f"Predicate '{n}' is not defined correctly in the configuration file. "
                        f"Currently defined as the string: {p}. "
                        "Please refer to the documentation for the supported formats."
                    )
                config_data = {k: v for k, v in p.items() if k in PlainPredicateConfig.__dataclass_fields__}
                other_cols = {k: v for k, v in p.items() if k not in config_data}
                predicate_objs[n] = PlainPredicateConfig(**config_data, other_cols=other_cols)

        if final_demographics:
            logger.info("Parsing patient demographics...")
            final_demographics = {
                n: PlainPredicateConfig(**p, static=True) for n, p in final_demographics.items()
            }
            predicate_objs.update(final_demographics)

        return cls(predicates=predicate_objs, trigger=trigger, windows=windows)

    def _initialize_predicates(self) -> None:
        """Initialize the predicates tree from the configuration object and check validity.

        Raises:
            ValueError: If the predicate name is not valid.

        Examples:
            >>> TaskExtractorConfig(
            ...     predicates={
            ...         "A": DerivedPredicateConfig("and(A, B)"),  # A depends on B
            ...         "B": DerivedPredicateConfig("and(B, C)"),  # B depends on C
            ...         "C": DerivedPredicateConfig("and(A, C)"),  # C depends on A (Cyclic dependency)
            ...     },
            ...     trigger=EventConfig("A"),
            ...     windows={},
            ... )
            Traceback (most recent call last):
                ...
            ValueError: Predicate graph is not a directed acyclic graph!
            Cycle found: [('A', 'A')]
            Graph: None
        """

        dag_relationships = []
        within_predicates = []

        for name, predicate in self.predicates.items():
            if re.match(r"^\w+$", name) is None:
                raise ValueError(
                    f"Predicate name '{name}' is invalid; must be composed of alphanumeric or '_' characters."
                )

            match predicate:
                case PlainPredicateConfig():
                    pass
                case DerivedPredicateConfig() | DuringPredicateConfig():
                    for pred in predicate.input_predicates:
                        dag_relationships.append((pred, name))
                case WithinPredicateConfig():
                    within_predicates.append(name)
                    if predicate.of not in SPECIAL_PREDICATES:
                        dag_relationships.append((predicate.of, name))
                case _:
                    raise ValueError(
                        f"Invalid predicate configuration for '{name}': {predicate}. "
                        "Must be either a PlainPredicateConfig or DerivedPredicateConfig object. "
                        f"Got: {type(predicate)}"
                    )

        missing_predicates = []
        for parent, child in dag_relationships:
            if parent not in self.predicates:
                missing_predicates.append(
                    f"Derived predicate '{child}' references undefined predicate '{parent}'"
                )
        if missing_predicates:
            raise KeyError(
                f"Missing {len(missing_predicates)} relationships: " + "; ".join(missing_predicates)
            )

        for name in within_predicates:
            of = self.predicates[name].of
            if of in self.predicates and self.predicates[of].static:
                raise ValueError(
                    f"Within predicate '{name}' counts the static predicate '{of}', which has no timestamp; "
                    f"combine it with and(...) instead."
                )
        for name, predicate in self.predicates.items():
            if isinstance(predicate, DuringPredicateConfig):
                for pred in predicate.input_predicates:
                    if self.predicates[pred].static:
                        raise ValueError(
                            f"During predicate '{name}' uses the static predicate '{pred}', which has no "
                            "timestamp."
                        )

        self._predicate_dag_graph = nx.DiGraph(dag_relationships)
        # A within predicate counting a special predicate (e.g. _ANY_EVENT) has no edge but is evaluated.
        self._predicate_dag_graph.add_nodes_from(within_predicates)
        if not nx.is_directed_acyclic_graph(self._predicate_dag_graph):
            raise ValueError(
                "Predicate graph is not a directed acyclic graph!\n"
                f"Cycle found: {nx.find_cycle(self._predicate_dag_graph)}\n"
                f"Graph: {nx.write_network_text(self._predicate_dag_graph)}"
            )

    def _initialize_windows(self) -> None:
        """Initialize the windows tree from the configuration object and check validity.

        Raises:
            ValueError: If the window name is not valid.

            Examples:
            >>> TaskExtractorConfig(
            ...     predicates={"A": PlainPredicateConfig("A")},
            ...     windows={
            ...         "win1": WindowConfig(None, "trigger", True, False, has={"B": "(1, 0)"}) # B undefined
            ...     },
            ...     trigger=EventConfig("_ANY_EVENT"),
            ... )
            Traceback (most recent call last):
                ...
            KeyError: "Window 'win1' references undefined predicate 'B'.
            Window predicates: B;
            Defined predicates: A"
            >>> TaskExtractorConfig(
            ...     predicates={"A": PlainPredicateConfig("A")},
            ...     windows={
            ...         "win1": WindowConfig(None, "event_not_trigger", True, False)
            ...     },
            ...     trigger=EventConfig("_ANY_EVENT"),
            ... )
            Traceback (most recent call last):
                ...
            KeyError: "Window 'win1' references undefined trigger event
            'event_not_trigger' -- must be trigger!"
            >>> TaskExtractorConfig(
            ...     predicates={"A": PlainPredicateConfig("A")},
            ...     windows={
            ...         "win1": WindowConfig("win2.end", "start -> A", True, False)
            ...     },
            ...     trigger=EventConfig("_ANY_EVENT"),
            ... )
            Traceback (most recent call last):
                ...
            KeyError: "Window 'win1' references undefined window 'win2' for event 'end'.
            Allowed windows: win1"
        """

        for name in self.windows:
            if re.match(r"^\w+$", name) is None:
                raise ValueError(
                    f"Window name '{name}' is invalid; must be composed of alphanumeric or '_' characters."
                )

        label_windows = []
        index_timestamp_windows = []
        for name, window in self.windows.items():
            if window.label:
                if window.label not in self.predicates:
                    raise ValueError(
                        f"Label must be one of the defined predicates. Got: {window.label} "
                        f"for window '{name}'"
                    )
                label_windows.append(name)
            if window.index_timestamp:
                if window.index_timestamp not in ["start", "end"]:
                    raise ValueError(
                        f"Index timestamp must be either 'start' or 'end'. Got: {window.index_timestamp} "
                        f"for window '{name}'"
                    )
                index_timestamp_windows.append(name)
        if len(label_windows) > 1:
            raise ValueError(
                f"Only one window can be labeled, found {len(label_windows)} labeled windows: "
                f"{', '.join(label_windows)}"
            )
        self.label_window = label_windows[0] if label_windows else None
        if len(index_timestamp_windows) > 1:
            raise ValueError(
                f"Only the 'start'/'end' of one window can be used as the index timestamp, "
                f"found {len(index_timestamp_windows)} windows with index_timestamp: "
                f"{', '.join(index_timestamp_windows)}"
            )
        self.index_timestamp_window = index_timestamp_windows[0] if index_timestamp_windows else None

        if self.trigger.predicate not in self.predicates and self.trigger.predicate not in [
            ANY_EVENT_COLUMN,
            START_OF_RECORD_KEY,
            END_OF_RECORD_KEY,
        ]:
            raise KeyError(
                f"Trigger event predicate '{self.trigger.predicate}' not found in predicates: "
                f"{', '.join(self.predicates.keys())}"
            )

        if self.trigger.until and self.trigger.until not in self.predicates:
            raise KeyError(
                f"Trigger 'until' predicate '{self.trigger.until}' not found in predicates: "
                f"{', '.join(self.predicates.keys())}"
            )
        if self.trigger.until and self.predicates[self.trigger.until].static:
            raise ValueError(
                f"Trigger 'until' predicate '{self.trigger.until}' is a static patient demographic; "
                "'until' must be an event with a timestamp."
            )

        trigger_node = Node("trigger")

        window_nodes = {"trigger": trigger_node}
        for name, window in self.windows.items():
            start_node = Node(f"{name}.start", endpoint_expr=window.start_endpoint_expr)
            end_node = Node(f"{name}.end", endpoint_expr=window.end_endpoint_expr)

            if window.root_node == "end":
                # In this case, the end_node will bound an unconstrained window, as it is the window between
                # a prior window and the defined anchor for this window, so it has no constraints. But the
                # start_node will have the constraints corresponding to this window, as it is defined relative
                # to the end node.
                end_node.constraints = {}
                start_node.constraints = window.has
                start_node.parent = end_node
            else:
                # In this case, the start_node will bound an unconstrained window, as it is the window between
                # a prior window and the defined anchor for this window, so it has no constraints. But the
                # start_node will have the constraints corresponding to this window, as it is defined relative
                # to the end node.
                end_node.constraints = window.has
                start_node.constraints = {}
                end_node.parent = start_node

            window_nodes[f"{name}.start"] = start_node
            window_nodes[f"{name}.end"] = end_node

        for name, window in self.windows.items():
            for predicate in window.referenced_predicates - {ANY_EVENT_COLUMN}:
                if predicate not in self.predicates:
                    raise KeyError(
                        f"Window '{name}' references undefined predicate '{predicate}'. "
                        f"Window predicates: {', '.join(window.referenced_predicates)}; "
                        f"Defined predicates: {', '.join(self.predicates.keys())}"
                    )

            if len(window.referenced_event) == 1:
                event = window.referenced_event[0]
                if event != "trigger":
                    raise KeyError(
                        f"Window '{name}' references undefined trigger event '{event}' -- must be trigger!"
                    )

                window_nodes[f"{name}.{window.root_node}"].parent = window_nodes[event]

            elif len(window.referenced_event) == 2:
                referenced_window, referenced_event = window.referenced_event
                if referenced_window not in self.windows:
                    raise KeyError(
                        f"Window '{name}' references undefined window '{referenced_window}' "
                        f"for event '{referenced_event}'. Allowed windows: {', '.join(self.windows.keys())}"
                    )
                # Might not be needed as valid window event references are already checked (line 660)
                if referenced_event not in {"start", "end"}:  # pragma: no cover
                    raise KeyError(
                        f"Window '{name}' references undefined event '{referenced_event}' "
                        f"for window '{referenced_window}'. Allowed events: 'start', 'end'"
                    )

                parent_node = f"{referenced_window}.{referenced_event}"
                window_nodes[f"{name}.{window.root_node}"].parent = window_nodes[parent_node]
            # Might not be needed as valid window event references are already checked (line 660)
            else:  # pragma: no cover
                raise ValueError(
                    f"Window '{name}' references invalid event '{window.referenced_event}' "
                    "must be of length 1 or 2."
                )

        # Clean up the tree
        nodes_to_remove = []

        # First pass: identify nodes to remove, reassign children's parent
        for n, node in window_nodes.items():
            if n != "trigger" and node.endpoint_expr is None:
                nodes_to_remove.append(n)
                for child in node.children:
                    # Reassign
                    child.parent = node.parent
                    if node.parent and child not in node.parent.children:
                        node.parent.children += (child,)

        # Second pass: remove nodes from parent's children
        for node_name in nodes_to_remove:
            node = window_nodes[node_name]
            if node.parent:
                # Remove
                node.parent.children = [child for child in node.parent.children if child.name != node_name]

        # Delete nodes_to_remove
        for node_name in nodes_to_remove:
            del window_nodes[node_name]

        self.window_nodes = window_nodes

    def __post_init__(self) -> None:
        self._initialize_predicates()
        self._initialize_windows()
        self._warn_about_look_ahead()

    def look_ahead_sources(self) -> dict[str, list[str]]:
        """Maps each predicate that can see events after the row it is evaluated at to the ``within``
        predicates that cause it: the predicate itself, or the ones it is derived from.

        Examples:
            >>> cfg = TaskExtractorConfig(
            ...     predicates={
            ...         "hf": PlainPredicateConfig("HF"),
            ...         "hf_again": WithinPredicateConfig(of="hf", start="1d", end="365d"),
            ...         "hf_before": WithinPredicateConfig(of="hf", end="0d", end_inclusive=False),
            ...         "confirmed": DerivedPredicateConfig("and(hf, hf_again, hf_before)"),
            ...         "after_confirmed": WithinPredicateConfig(of="confirmed", end="-1d"),
            ...     },
            ...     trigger=EventConfig("hf"),
            ...     windows={},
            ... )
            >>> cfg.look_ahead_sources()
            {'hf_again': ['hf_again'], 'confirmed': ['hf_again'], 'after_confirmed': ['hf_again']}
        """
        sources: dict[str, list[str]] = {}
        for name, predicate in self.derived_predicates.items():
            found = {name} if getattr(predicate, "looks_ahead", False) else set()
            for parent in predicate.input_predicates:
                found.update(sources.get(parent, []))
            if found:
                sources[name] = sorted(found)
        return sources

    def _warn_about_look_ahead(self) -> None:
        """Warns when a predicate that can see events after the row it is evaluated at (see
        ``look_ahead_sources``) selects the trigger or is used by a window other than the label window.

        There it makes the cohort depend on data recorded after the event, possibly after the prediction
        time: label leakage. In the label (the label predicate and the label window) it is expected.

        Examples:
            >>> import logging, sys
            >>> handler = logging.StreamHandler(sys.stdout)
            >>> logger.addHandler(handler)
            >>> cfg = TaskExtractorConfig(
            ...     predicates={
            ...         "hf": PlainPredicateConfig("HF"),
            ...         "death": PlainPredicateConfig("DEATH"),
            ...         "hf_again": WithinPredicateConfig(of="hf", start="1d", end="365d"),
            ...         "confirmed": DerivedPredicateConfig("and(hf, hf_again)"),
            ...     },
            ...     trigger=EventConfig("confirmed"),
            ...     windows={"target": WindowConfig("trigger", "start + 30d", False, True, label="death")},
            ... )  # doctest: +NORMALIZE_WHITESPACE
            Predicate 'confirmed' is used by the trigger but can count events after the row it is
            evaluated at (via the within predicate hf_again). The cohort then depends on data recorded after
            that event, which leaks the future if it is after the prediction time. Unless intended, end the
            window at or before the event (end: 0d or earlier; with truncate, end_inclusive: false).
            >>> logger.removeHandler(handler)
        """
        sources = self.look_ahead_sources()
        if not sources:
            return

        uses: dict[str, list[str]] = {}
        for predicate, use in [(self.trigger.predicate, "the trigger"), (self.trigger.until, "the trigger")]:
            if predicate in sources and use not in uses.get(predicate, []):
                uses.setdefault(predicate, []).append(use)
        for name, window in self.windows.items():
            if name == self.label_window:
                continue
            for predicate in sorted(window.referenced_predicates & set(sources)):
                uses.setdefault(predicate, []).append(f"window '{name}'")

        for predicate, used_by in uses.items():
            logger.warning(
                f"Predicate '{predicate}' is used by {', '.join(used_by)} but can count events after the row "
                f"it is evaluated at (via the within predicate {', '.join(sources[predicate])}). The cohort "
                "then depends on data recorded after that event, which leaks the future if it is after the "
                "prediction time. Unless intended, end the window at or before the event (end: 0d or "
                "earlier; with truncate, end_inclusive: false)."
            )

    @property
    def window_tree(self) -> Node:
        return self.window_nodes["trigger"]

    @property
    def predicates_DAG(self) -> nx.DiGraph:
        return self._predicate_dag_graph

    @property
    def plain_predicates(self) -> dict[str, PlainPredicateConfig]:
        """Returns a dictionary of plain predicates in {name: code} format."""
        return {p: cfg for p, cfg in self.predicates.items() if cfg.is_plain}

    @property
    def derived_predicates(self) -> OrderedDict[str, DerivedPredicateConfig]:
        """Returns an ordered dictionary mapping derived predicates to their configs in a proper order."""
        return {
            p: self.predicates[p]
            for p in nx.topological_sort(self.predicates_DAG)
            if not self.predicates[p].is_plain
        }
