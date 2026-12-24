"""This module contains functions for generating predicate columns for event sequences."""

import dataclasses
import logging
from pathlib import Path

import meds
import polars as pl
from omegaconf import DictConfig
from polars.exceptions import ColumnNotFoundError

from .config import ChangePredicateConfig, PlainPredicateConfig, TaskExtractorConfig
from .types import (
    ANY_EVENT_COLUMN,
    END_OF_RECORD_KEY,
    PRED_CNT_TYPE,
    START_OF_RECORD_KEY,
)

logger = logging.getLogger(__name__)

# Predicate names are word characters only, so this column name cannot clash with a predicate.
NON_BIRTH_EVENTS_COLUMN = "non-birth events"
# MEDS values are 32-bit floats, each up to 2**-24 (relative) off the recorded number. A change predicate
# takes two numbers as equal if they differ by at most this, relative to the larger one.
VALUE_ROUNDING = 2.0**-22


def direct_load_plain_predicates(
    data_path: Path, predicates: list[str], ts_format: str | None
) -> pl.DataFrame:
    """Loads a CSV file from disk and verifies that the necessary plain predicate columns are present.

    This CSV file must have the following columns:
        - subject_id: The subject identifier.
        - timestamp: The timestamp of the event, in the format "MM/DD/YYYY HH:MM".
        - Any additional columns specified in the set of desired plain predicates.

    Args:
        data_path: The path to the CSV file.
        predicates: The list of columns to read from the CSV file.

    Returns:
        The Polars DataFrame containing the specified columns.

    Example:
        >>> CSV_data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 1, 2, 2],
        ...     "timestamp": [None, "01/01/2021 00:00", None, "01/01/2021 12:00", "01/02/2021 00:00", None],
        ...     "is_admission": [0, 1, 0, 0, 1, 0],
        ...     "is_discharge": [0, 0, 0, 1, 0, 0],
        ...     "is_male": [1, 0, 0, 0, 0, 0],
        ...     "is_female": [0, 0, 0, 0, 0, 1],
        ...     "brown_eyes": [0, 0, 1, 0, 0, 0],
        ... })
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     CSV_data.write_parquet(data_path)
        ...     direct_load_plain_predicates(data_path, ["is_admission", "is_discharge", "is_male",
        ...          "is_female", "brown_eyes"], "%m/%d/%Y %H:%M")
        shape: (5, 7)
        ┌────────────┬─────────────────────┬──────────────┬──────────────┬─────────┬───────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ is_admission ┆ is_discharge ┆ is_male ┆ is_female ┆ brown_eyes │
        │ ---        ┆ ---                 ┆ ---          ┆ ---          ┆ ---     ┆ ---       ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64          ┆ i64          ┆ i64     ┆ i64       ┆ i64        │
        ╞════════════╪═════════════════════╪══════════════╪══════════════╪═════════╪═══════════╪════════════╡
        │ 1          ┆ null                ┆ 0            ┆ 0            ┆ 1       ┆ 0         ┆ 1          │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0            ┆ 1            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ null                ┆ 0            ┆ 0            ┆ 0       ┆ 1         ┆ 0          │
        └────────────┴─────────────────────┴──────────────┴──────────────┴─────────┴───────────┴────────────┘

    If the timestamp column is already a timestamp, then the `ts_format` argument id not needed, but can be
    used without an error.
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     (
        ...         CSV_data
        ...         .with_columns(pl.col("timestamp").str.strptime(pl.Datetime, format="%m/%d/%Y %H:%M"))
        ...         .write_parquet(data_path)
        ...     )
        ...     direct_load_plain_predicates(data_path, ["is_admission", "is_discharge", "is_male",
        ...          "is_female", "brown_eyes"], "%m/%d/%Y %H:%M")
        shape: (5, 7)
        ┌────────────┬─────────────────────┬──────────────┬──────────────┬─────────┬───────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ is_admission ┆ is_discharge ┆ is_male ┆ is_female ┆ brown_eyes │
        │ ---        ┆ ---                 ┆ ---          ┆ ---          ┆ ---     ┆ ---       ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64          ┆ i64          ┆ i64     ┆ i64       ┆ i64        │
        ╞════════════╪═════════════════════╪══════════════╪══════════════╪═════════╪═══════════╪════════════╡
        │ 1          ┆ null                ┆ 0            ┆ 0            ┆ 1       ┆ 0         ┆ 1          │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0            ┆ 1            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ null                ┆ 0            ┆ 0            ┆ 0       ┆ 1         ┆ 0          │
        └────────────┴─────────────────────┴──────────────┴──────────────┴─────────┴───────────┴────────────┘
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     (
        ...         CSV_data
        ...         .with_columns(pl.col("timestamp").str.strptime(pl.Datetime, format="%m/%d/%Y %H:%M"))
        ...         .write_parquet(data_path)
        ...     )
        ...     direct_load_plain_predicates(data_path, ["is_admission", "is_discharge", "is_male",
        ...          "is_female", "brown_eyes"], None)
        shape: (5, 7)
        ┌────────────┬─────────────────────┬──────────────┬──────────────┬─────────┬───────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ is_admission ┆ is_discharge ┆ is_male ┆ is_female ┆ brown_eyes │
        │ ---        ┆ ---                 ┆ ---          ┆ ---          ┆ ---     ┆ ---       ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64          ┆ i64          ┆ i64     ┆ i64       ┆ i64        │
        ╞════════════╪═════════════════════╪══════════════╪══════════════╪═════════╪═══════════╪════════════╡
        │ 1          ┆ null                ┆ 0            ┆ 0            ┆ 1       ┆ 0         ┆ 1          │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0            ┆ 1            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ null                ┆ 0            ┆ 0            ┆ 0       ┆ 1         ┆ 0          │
        └────────────┴─────────────────────┴──────────────┴──────────────┴─────────┴───────────┴────────────┘
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
        ...     data_path = Path(f.name)
        ...     CSV_data.write_csv(data_path)
        ...     direct_load_plain_predicates(data_path, ["is_admission", "is_discharge", "is_male",
        ...          "is_female", "brown_eyes"], "%m/%d/%Y %H:%M")
        shape: (5, 7)
        ┌────────────┬─────────────────────┬──────────────┬──────────────┬─────────┬───────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ is_admission ┆ is_discharge ┆ is_male ┆ is_female ┆ brown_eyes │
        │ ---        ┆ ---                 ┆ ---          ┆ ---          ┆ ---     ┆ ---       ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64          ┆ i64          ┆ i64     ┆ i64       ┆ i64        │
        ╞════════════╪═════════════════════╪══════════════╪══════════════╪═════════╪═══════════╪════════════╡
        │ 1          ┆ null                ┆ 0            ┆ 0            ┆ 1       ┆ 0         ┆ 1          │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0            ┆ 1            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1            ┆ 0            ┆ 0       ┆ 0         ┆ 0          │
        │ 2          ┆ null                ┆ 0            ┆ 0            ┆ 0       ┆ 1         ┆ 0          │
        └────────────┴─────────────────────┴──────────────┴──────────────┴─────────┴───────────┴────────────┘
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
        ...     data_path = Path(f.name)
        ...     CSV_data.write_csv(data_path)
        ...     direct_load_plain_predicates(data_path, ["is_discharge", "brown_eyes"], "%m/%d/%Y %H:%M")
        shape: (5, 4)
        ┌────────────┬─────────────────────┬──────────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ is_discharge ┆ brown_eyes │
        │ ---        ┆ ---                 ┆ ---          ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64          ┆ i64        │
        ╞════════════╪═════════════════════╪══════════════╪════════════╡
        │ 1          ┆ null                ┆ 0            ┆ 1          │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 0            ┆ 0          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 1            ┆ 0          │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 0            ┆ 0          │
        │ 2          ┆ null                ┆ 0            ┆ 0          │
        └────────────┴─────────────────────┴──────────────┴────────────┘
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
        ...     data_path = Path(f.name)
        ...     CSV_data.write_csv(data_path)
        ...     direct_load_plain_predicates(data_path, ["is_foobar"], "%m/%d/%Y %H:%M")
        Traceback (most recent call last):
            ...
        polars.exceptions.ColumnNotFoundError: ['is_foobar']
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".foo") as f:
        ...     data_path = Path(f.name)
        ...     CSV_data.write_csv(data_path)
        ...     direct_load_plain_predicates(data_path, ["is_discharge"], "%m/%d/%Y %H:%M")
        Traceback (most recent call last):
            ...
        ValueError: Unsupported file format: .foo
        >>> with tempfile.TemporaryDirectory() as d:
        ...     data_path = Path(d) / "data.csv"
        ...     assert not data_path.exists()
        ...     direct_load_plain_predicates(data_path, ["is_admission", "is_discharge"], "%m/%d/%Y %H:%M")
        Traceback (most recent call last):
            ...
        FileNotFoundError: Direct predicates file ... does not exist!
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     CSV_data.write_parquet(data_path)
        ...     direct_load_plain_predicates(data_path, ["is_admission", "is_discharge"], None)
        Traceback (most recent call last):
            ...
        ValueError: Must provide a timestamp format for direct predicates with str timestamps.
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     (
        ...         CSV_data
        ...         .with_columns(
        ...             pl.col("timestamp").str.strptime(pl.Datetime, format="%m/%d/%Y %H:%M")
        ...             .dt.timestamp()
        ...         )
        ...         .write_parquet(data_path)
        ...     )
        ...     direct_load_plain_predicates(data_path, ["is_admission", "is_discharge"], None)
        Traceback (most recent call last):
            ...
        TypeError: Passed predicates have timestamps of invalid type Int64.
    """

    columns = ["subject_id", "timestamp", *predicates]
    logger.info(f"Attempting to load {columns} from file {data_path.resolve()!s}")

    if not data_path.is_file():
        raise FileNotFoundError(f"Direct predicates file {data_path} does not exist!")

    match data_path.suffix:
        case ".csv":
            data = pl.scan_csv(data_path)
        case ".parquet":
            data = pl.scan_parquet(data_path)
        case _:
            raise ValueError(f"Unsupported file format: {data_path.suffix}")

    missing_columns = [col for col in columns if col not in data.collect_schema().names()]
    if missing_columns:
        raise ColumnNotFoundError(missing_columns)

    data = data.select(columns)
    ts_type = data.collect_schema()["timestamp"]
    if ts_type == pl.Utf8:
        if ts_format is None:
            raise ValueError("Must provide a timestamp format for direct predicates with str timestamps.")
        data = data.with_columns(pl.col("timestamp").str.strptime(pl.Datetime, format=ts_format))
    elif ts_type.is_temporal():
        if ts_format is not None:
            logger.info(
                f"Ignoring specified timestamp format of {ts_format} as timestamps are already {ts_type}"
            )
    else:
        raise TypeError(f"Passed predicates have timestamps of invalid type {ts_type}.")

    logger.info("Cleaning up predicates dataframe...")
    return (
        data.select("subject_id", "timestamp", *predicates)
        .group_by(["subject_id", "timestamp"], maintain_order=True)
        .agg(pl.all().sum().cast(PRED_CNT_TYPE))
        .collect()
    )


def expand_descendant_codes(
    predicates: dict[str, PlainPredicateConfig], data_path: Path
) -> dict[str, PlainPredicateConfig]:
    """Rewrites predicates with ``code: {descendants_of: [...]}`` to ``code: {any: [...]}``.

    The descendants of the listed codes (which are included themselves) are found by following the
    ``parent_codes`` links in the MEDS code metadata file, ``metadata/codes.parquet``, of the first parent
    directory of ``data_path`` that has one.

    Args:
        predicates: The dictionary of plain predicate configurations.
        data_path: The path to the MEDS data file (or shard) the predicates will be evaluated on.

    Returns:
        The predicates, with every ``descendants_of`` code replaced by the equivalent ``any`` list.

    Raises:
        ValueError: If ``descendants_of`` is not a non-empty list of codes.
        FileNotFoundError: If a predicate uses ``descendants_of`` but no code metadata file is found.

    Examples:
        >>> codes = pl.DataFrame({
        ...     "code": ["ICD10//I21", "ICD10//I21.0", "ICD10//I21.01", "ICD9//410", "ICD10//I50"],
        ...     "parent_codes": [None, ["ICD10//I21"], ["ICD10//I21.0"], ["ICD10//I21"], None],
        ... })
        >>> predicates = {
        ...     "mi": PlainPredicateConfig({"descendants_of": ["ICD10//I21"]}),
        ...     "hf": PlainPredicateConfig("ICD10//I50"),
        ... }
        >>> with tempfile.TemporaryDirectory() as root:
        ...     (Path(root) / "metadata").mkdir()
        ...     codes.write_parquet(Path(root) / "metadata" / "codes.parquet")
        ...     expanded = expand_descendant_codes(predicates, Path(root) / "data" / "train" / "0.parquet")
        >>> expanded["mi"].code
        {'any': ['ICD10//I21', 'ICD10//I21.0', 'ICD10//I21.01', 'ICD9//410']}
        >>> expanded["hf"].code
        'ICD10//I50'
        >>> with tempfile.TemporaryDirectory() as root:
        ...     expand_descendant_codes(predicates, Path(root) / "data" / "0.parquet")
        Traceback (most recent call last):
            ...
        FileNotFoundError: Predicate(s) 'mi' use 'descendants_of', which needs MEDS code metadata, but
        no 'metadata/codes.parquet' was found in any parent directory of .../data/0.parquet.
        >>> expand_descendant_codes({"mi": PlainPredicateConfig({"descendants_of": "ICD10//I21"})}, Path("."))
        Traceback (most recent call last):
            ...
        ValueError: Invalid specification in the code field! Got: {'descendants_of': 'ICD10//I21'}.
        Expected a list of strings for 'descendants_of'.
    """
    to_expand = {
        name: pred
        for name, pred in predicates.items()
        if isinstance(pred.code, dict) and "descendants_of" in pred.code
    }
    if not to_expand:
        return predicates

    for pred in to_expand.values():
        if len(pred.code) > 1:
            raise ValueError(
                f"Only one of 'regex', 'any' or 'descendants_of' can be specified in the code field! "
                f"Got: {list(pred.code.keys())}."
            )
        roots = pred.code["descendants_of"]
        if not roots or not isinstance(roots, list) or not all(isinstance(r, str) for r in roots):
            raise ValueError(
                f"Invalid specification in the code field! Got: {pred.code}. "
                "Expected a list of strings for 'descendants_of'."
            )

    codes_fp = next(
        (
            d / "metadata" / "codes.parquet"
            for d in data_path.resolve().parents
            if (d / "metadata" / "codes.parquet").is_file()
        ),
        None,
    )
    if codes_fp is None:
        raise FileNotFoundError(
            f"Predicate(s) '{', '.join(to_expand)}' use 'descendants_of', which needs MEDS code metadata, "
            f"but no 'metadata/codes.parquet' was found in any parent directory of {data_path}."
        )

    edges = pl.read_parquet(codes_fp, columns=["code", "parent_codes"]).explode("parent_codes")
    expanded = dict(predicates)
    for name, pred in to_expand.items():
        codes = set(pred.code["descendants_of"])
        new_codes = codes
        while new_codes:
            children = edges.filter(pl.col("parent_codes").is_in(list(new_codes)))["code"]
            new_codes = set(children) - codes
            codes |= new_codes
        logger.info(f"Expanded predicate '{name}' to {len(codes)} codes using {codes_fp}.")
        expanded[name] = dataclasses.replace(pred, code={"any": sorted(codes)})
    return expanded


def generate_plain_predicates_from_meds(
    data_path: Path,
    predicates: dict[str, PlainPredicateConfig],
    prune: bool = False,
    count_events: bool = False,
) -> pl.DataFrame:
    """Generate plain predicate columns from a MEDS dataset.

    To learn more about the MEDS format, please visit https://github.com/Medical-Event-Data-Standard/meds

    Only the columns the predicates need are read, and every predicate is evaluated in one pass.

    Args:
        data_path: The path to the MEDS dataset file.
        predicates: The dictionary of plain predicate configurations.
        prune: Keep only the events that can affect a query: events matching some predicate, static
            (null-time) events, and each subject's first and last timestamps (the record bounds). Every
            other (subject_id, timestamp) row would have all predicate counts equal to 0. Only safe when the
            task does not count every event (``_ANY_EVENT``); see ``get_predicates_df``.
        count_events: Add a ``NON_BIRTH_EVENTS_COLUMN`` column with the number of events at each
            (subject_id, timestamp) other than ``MEDS_BIRTH`` rows, which ``get_predicates_df`` uses for
            ``_ANY_EVENT``. ``MEDS_BIRTH`` rows are kept (they set ``_RECORD_START`` and can be matched by
            predicates, e.g. for age criteria) but are not events (issue #168).

    Returns:
        The Polars DataFrame containing the extracted predicates per subject per timestamp across the entire
        MEDS dataset.

    Example:
        >>> parquet_data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 2, 3],
        ...     "time": ["1/1/1989 00:00", "1/1/1989 01:00", "1/1/1989 01:00", "1/1/1989 02:00", None],
        ...     "code": ['admission', 'discharge', 'discharge', 'admission', "gender//male"],
        ... }).with_columns(pl.col("time").str.strptime(pl.Datetime, format="%m/%d/%Y %H:%M"))
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     parquet_data.write_parquet(data_path)
        ...     generate_plain_predicates_from_meds(
        ...         data_path,
        ...         {"discharge": PlainPredicateConfig("discharge"),
        ...             "male": PlainPredicateConfig("gender//male", static=True)}
        ...     )
        shape: (4, 4)
        ┌────────────┬─────────────────────┬───────────┬──────┐
        │ subject_id ┆ timestamp           ┆ discharge ┆ male │
        │ ---        ┆ ---                 ┆ ---       ┆ ---  │
        │ i64        ┆ datetime[μs]        ┆ i64       ┆ i64  │
        ╞════════════╪═════════════════════╪═══════════╪══════╡
        │ 1          ┆ 1989-01-01 00:00:00 ┆ 0         ┆ 0    │
        │ 1          ┆ 1989-01-01 01:00:00 ┆ 2         ┆ 0    │
        │ 2          ┆ 1989-01-01 02:00:00 ┆ 0         ┆ 0    │
        │ 3          ┆ null                ┆ 0         ┆ 1    │
        └────────────┴─────────────────────┴───────────┴──────┘

        With ``prune=True``, events that match no predicate are dropped unless they are static or at a
        subject's first or last timestamp (here the "lab" event at 01:00):
        >>> parquet_data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 1, 2],
        ...     "time": ["1/1/1989 00:00", "1/1/1989 01:00", "1/1/1989 02:00", "1/1/1989 03:00", None],
        ...     "code": ["admission", "lab", "discharge", "lab", "gender//male"],
        ... }).with_columns(pl.col("time").str.strptime(pl.Datetime, format="%m/%d/%Y %H:%M"))
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     parquet_data.write_parquet(data_path)
        ...     generate_plain_predicates_from_meds(
        ...         data_path, {"discharge": PlainPredicateConfig("discharge")}, prune=True
        ...     )
        shape: (4, 3)
        ┌────────────┬─────────────────────┬───────────┐
        │ subject_id ┆ timestamp           ┆ discharge │
        │ ---        ┆ ---                 ┆ ---       │
        │ i64        ┆ datetime[μs]        ┆ i64       │
        ╞════════════╪═════════════════════╪═══════════╡
        │ 1          ┆ 1989-01-01 00:00:00 ┆ 0         │
        │ 1          ┆ 1989-01-01 02:00:00 ┆ 1         │
        │ 1          ┆ 1989-01-01 03:00:00 ┆ 0         │
        │ 2          ┆ null                ┆ 0         │
        └────────────┴─────────────────────┴───────────┘
    """

    predicate_cols = list(predicates.keys())
    predicates = expand_descendant_codes(predicates, data_path)

    logger.info("Loading MEDS data...")
    data = pl.scan_parquet(data_path)
    available = set(data.collect_schema().names())
    needed = {"subject_id", "time", "code"}
    for plain_predicate in predicates.values():
        if plain_predicate.value_min is not None or plain_predicate.value_max is not None:
            needed.add("numeric_value")
        needed.update(plain_predicate.other_cols)
    # Columns a predicate names but the data lacks are left out so evaluating it raises the usual error.
    data = data.select(sorted(needed & available)).rename({"time": "timestamp"})

    # Cast `code` to Utf8 once up front. Older MEDS schemas sometimes emitted `code` as
    # a categorical / enum dtype, and both the birth-row check below and the predicate
    # expressions assume a string column.
    data = data.with_columns(pl.col("code").cast(pl.Utf8))

    # generate plain predicate columns
    logger.info("Generating plain predicate columns...")
    count_exprs = [p.MEDS_eval_expr().cast(PRED_CNT_TYPE).alias(name) for name, p in predicates.items()]
    count_cols = list(predicate_cols)
    if count_events:
        # MEDS_BIRTH rows stay in the record (they are its first timestamp and can be matched by predicates,
        # e.g. for age criteria), but they are not events, so _ANY_EVENT must not count them (issue #168).
        # Evaluated together with the predicates, as a predicate may be named `code` and replace that column.
        count_exprs.append(
            (pl.col("code") != meds.birth_code).cast(PRED_CNT_TYPE).alias(NON_BIRTH_EVENTS_COLUMN)
        )
        count_cols.append(NON_BIRTH_EVENTS_COLUMN)
    data = data.with_columns(count_exprs)

    if prune:
        logger.info("Dropping events that match no predicate (other than static events and record bounds)...")
        ts = pl.col("timestamp")
        keep = ts.is_null() | (ts == ts.min().over("subject_id")) | (ts == ts.max().over("subject_id"))
        if predicate_cols:
            keep = keep | pl.any_horizontal([pl.col(c) > 0 for c in predicate_cols])
        data = data.filter(keep)

    # clean up predicates_df
    logger.info("Cleaning up predicates dataframe...")
    return (
        data.select(["subject_id", "timestamp", *count_cols])
        .group_by(["subject_id", "timestamp"], maintain_order=True)
        .agg(*(pl.col(c).sum().cast(PRED_CNT_TYPE).alias(c) for c in count_cols))
        .collect()
    )


def process_esgpt_data(
    subjects_df: pl.DataFrame,
    events_df: pl.DataFrame,
    dynamic_measurements_df: pl.DataFrame,
    value_columns: dict[str, str],
    predicates: dict,
) -> pl.DataFrame:
    """Process ESGPT data to generate plain predicate columns.

    Args:
        events_df: The Polars DataFrame containing the events data.
        dynamic_measurements_df: The Polars DataFrame containing the dynamic measurements data.

    Returns:
        The Polars DataFrame containing the extracted predicates per subject per timestamp across the entire
        ESGPT dataset.

    Examples:
        >>> subjects_df = pl.DataFrame({
        ...    "subject_id": [1, 2],
        ...    "MRN": ["A123", "B456"],
        ...    "eye_colour": ["brown", "blue"],
        ...    "dob": [datetime(1980, 1, 1), datetime(1990, 1, 1)],
        ... })
        >>> events_df = pl.DataFrame({
        ...    "event_id": [1, 2, 3, 4],
        ...    "subject_id": [1, 1, 2, 2],
        ...    "timestamp": [
        ...         datetime(2021, 1, 1, 0, 0),
        ...         datetime(2021, 1, 1, 12, 0),
        ...         datetime(2021, 1, 2, 0, 0),
        ...         datetime(2021, 1, 2, 12, 0),
        ...    ],
        ...    "event_type": ["adm", "dis", "adm", "obs"],
        ...    "age": [30, 30, 40, 40],
        ... })
        >>> dynamic_measurements_df = pl.DataFrame({
        ...    "event_id": [1,     1,    1,    2,    2,    2,    3,     4,    5],
        ...    "adm_loc":  ["foo", None, None, None, None, None, "bar", None, None],
        ...    "dis_loc":  [None,  None, None, None, None, "H",  None,  None, None],
        ...    "HR":       [None,  150,  None, 120,  None, None, None,  177,  89],
        ...    "lab":      [None,  None, "K",  None, "K",  None, None,  None, "SpO2"],
        ...    "lab_val":  [None,  None, 5.1,  None, 3.8,  None, None,  None, 99],
        ... })
        >>> value_columns = {
        ...    "is_admission": None,
        ...    "is_discharge": None,
        ...    "high_HR": "HR",
        ...    "high_Potassium": "lab_val",
        ... }
        >>> predicates = {
        ...    "is_adm": PlainPredicateConfig(code="event_type//adm"),
        ...    "is_dis": PlainPredicateConfig(code="event_type//dis"),
        ...    "high_HR": PlainPredicateConfig(code="HR", value_min=140),
        ...    "high_Potassium": PlainPredicateConfig(code="lab//K", value_min=5.0),
        ...    "eye_colour": PlainPredicateConfig(code="eye_colour//brown", static=True),
        ... }
        >>> process_esgpt_data(subjects_df, events_df, dynamic_measurements_df, value_columns, predicates)
        shape: (6, 7)
        ┌────────────┬─────────────────────┬────────┬────────┬─────────┬────────────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ is_adm ┆ is_dis ┆ high_HR ┆ high_Potassium ┆ eye_colour │
        │ ---        ┆ ---                 ┆ ---    ┆ ---    ┆ ---     ┆ ---            ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64    ┆ i64    ┆ i64     ┆ i64            ┆ i64        │
        ╞════════════╪═════════════════════╪════════╪════════╪═════════╪════════════════╪════════════╡
        │ 1          ┆ null                ┆ 0      ┆ 0      ┆ 0       ┆ 0              ┆ 1          │
        │ 2          ┆ null                ┆ 0      ┆ 0      ┆ 0       ┆ 0              ┆ 0          │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1      ┆ 0      ┆ 1       ┆ 1              ┆ 0          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0      ┆ 1      ┆ 0       ┆ 0              ┆ 0          │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1      ┆ 0      ┆ 0       ┆ 0              ┆ 0          │
        │ 2          ┆ 2021-01-02 12:00:00 ┆ 0      ┆ 0      ┆ 1       ┆ 0              ┆ 0          │
        └────────────┴─────────────────────┴────────┴────────┴─────────┴────────────────┴────────────┘
    """

    logger.info("Generating plain predicate columns...")
    for name, plain_predicate in predicates.items():
        if "event_type" in plain_predicate.code:
            events_df = events_df.with_columns(
                plain_predicate.ESGPT_eval_expr().cast(PRED_CNT_TYPE).alias(name)
            )
        elif plain_predicate.static:
            subjects_df = subjects_df.with_columns(
                plain_predicate.ESGPT_eval_expr().cast(PRED_CNT_TYPE).alias(name),
            )
        else:
            values_column = value_columns[name]
            dynamic_measurements_df = dynamic_measurements_df.with_columns(
                plain_predicate.ESGPT_eval_expr(values_column).cast(PRED_CNT_TYPE).alias(name)
            )
        logger.info(f"Added predicate column '{name}'.")

    # clean up predicates_df
    logger.info("Cleaning up predicates dataframe...")
    predicate_cols = list(predicates.keys())

    # aggregate dynamic_measurements_df by summing predicates (counts)
    dynamic_measurements_df = (
        dynamic_measurements_df.group_by(["event_id"])
        .agg(
            *[
                pl.col(c).sum().cast(PRED_CNT_TYPE)
                for c in dynamic_measurements_df.columns
                if c in predicate_cols
            ],
        )
        .select(["event_id"] + [c for c in dynamic_measurements_df.columns if c in predicate_cols])
    )

    # join events_df and dynamic_measurements_df for the final predicates_df
    data = events_df.join(dynamic_measurements_df, on="event_id", how="left")

    # return concatenated subjects_df and data
    static_rows = subjects_df.select(
        "subject_id",
        pl.lit(None).alias("timestamp").cast(pl.Datetime),
        *[pl.lit(0).alias(c).cast(PRED_CNT_TYPE) for c in predicate_cols if not predicates[c].static],
        *[pl.col(c) for c in predicate_cols if predicates[c].static],
    )
    data = data.select(
        "subject_id",
        "timestamp",
        *[pl.col(c) for c in predicate_cols if not predicates[c].static],
        *[pl.lit(0).alias(c).cast(PRED_CNT_TYPE) for c in predicate_cols if predicates[c].static],
    )
    return pl.concat([static_rows, data])


def generate_plain_predicates_from_esgpt(data_path: Path, predicates: dict) -> pl.DataFrame:
    """Generate plain predicate columns from an ESGPT dataset.

    To learn more about the ESGPT format, please visit https://eventstreamml.readthedocs.io/en/latest/

    Args:
        data_path: The path to the ESGPT dataset directory.
        predicates: The dictionary of plain predicate configurations.

    Returns:
        The Polars DataFrame containing the extracted predicates per subject per timestamp across the entire
        ESGPT dataset.

        >>> generate_plain_predicates_from_esgpt(Path("/fake/path"), {})
        Traceback (most recent call last):
            ...
        ImportError: The 'EventStream' package is required to load ESGPT datasets. If you mean to use a
        MEDS dataset, please specify the 'MEDS' standard. Otherwise, please install the package from
        https://github.com/mmcdermott/EventStreamGPT and add the package to your PYTHONPATH.
    """

    try:
        from EventStream.data.dataset_polars import Dataset
    except ImportError as e:
        raise ImportError(
            "The 'EventStream' package is required to load ESGPT datasets. "
            "If you mean to use a MEDS dataset, please specify the 'MEDS' standard. "
            "Otherwise, please install the package from https://github.com/mmcdermott/EventStreamGPT and add "
            "the package to your PYTHONPATH."
        ) from e

    try:
        ESD = Dataset.load(data_path)
    except Exception as e:
        raise ValueError(
            f"Error loading data using ESGPT: {e}. "
            "Please ensure the path provided is a valid ESGPT dataset directory. "
            "If you mean to use a MEDS dataset, please specify the 'MEDS' standard."
        ) from e

    subjects_df = ESD.subjects_df
    events_df = ESD.events_df
    dynamic_measurements_df = ESD.dynamic_measurements_df
    config = ESD.config

    value_columns = {}
    for name, plain_predicate in predicates.items():
        if "event_type" in plain_predicate.code:
            value_columns[name] = None
        else:
            measurement_name = plain_predicate.code.split("//")[0]
            value_columns[name] = config.measurement_configs[measurement_name].values_column

    return process_esgpt_data(subjects_df, events_df, dynamic_measurements_df, value_columns, predicates)


def _special_predicates(cfg: TaskExtractorConfig) -> list[str]:
    """The special predicate columns (_ANY_EVENT, _RECORD_START, _RECORD_END) a task needs, in order."""
    special_predicates = []
    for window in cfg.windows.values():
        if ANY_EVENT_COLUMN in window.referenced_predicates and ANY_EVENT_COLUMN not in special_predicates:
            special_predicates.append(ANY_EVENT_COLUMN)
        if (
            START_OF_RECORD_KEY in window.constraint_predicates
            and START_OF_RECORD_KEY not in special_predicates
        ):
            special_predicates.append(START_OF_RECORD_KEY)
        if END_OF_RECORD_KEY in window.constraint_predicates and END_OF_RECORD_KEY not in special_predicates:
            special_predicates.append(END_OF_RECORD_KEY)

    if (
        cfg.trigger.predicate in [ANY_EVENT_COLUMN, START_OF_RECORD_KEY, END_OF_RECORD_KEY]
        and cfg.trigger.predicate not in special_predicates
    ):
        special_predicates.append(cfg.trigger.predicate)
    return special_predicates


def _counts_every_event(cfg: TaskExtractorConfig, special_predicates: list[str]) -> bool:
    """Whether the task counts every event (``_ANY_EVENT``, or a ``"*"`` constraint, which
    ``check_constraints`` reads as ``_ANY_EVENT``), so events matching no predicate still matter."""
    return ANY_EVENT_COLUMN in special_predicates or any(
        "*" in window.referenced_predicates for window in cfg.windows.values()
    )


def _unmatched_events_can_match(cfg: TaskExtractorConfig) -> bool:
    """Whether a row whose plain predicates are all 0 can still have a non-zero predicate the task uses.

    Pruning assumes it cannot. Static predicates break that: as soon as one derived predicate uses a static
    predicate, ``get_predicates_df`` copies every static predicate's value onto all of the subject's rows, so
    e.g. ``or(male, admission)`` is 1 on every event of a male subject. ``and(male, admission)`` is fine, as
    it still needs an ``admission`` event.

    Rather than restating the semantics of each operator, this evaluates the derived predicates on such a
    row (static predicates at 1 if they get broadcast, everything else at 0), so a new operator cannot
    silently make pruning unsafe. It also returns True when static values get broadcast and a window or the
    trigger uses a static predicate directly.

    Examples:
        >>> from aces.config import (
        ...     DerivedPredicateConfig, EventConfig, PlainPredicateConfig, WindowConfig
        ... )
        >>> def task(expr):
        ...     return TaskExtractorConfig(
        ...         predicates={
        ...             "adm": PlainPredicateConfig("ADM"),
        ...             "male": PlainPredicateConfig("M", static=True),
        ...             "d": DerivedPredicateConfig(expr),
        ...         },
        ...         trigger=EventConfig("d"),
        ...         windows={"w": WindowConfig(None, "trigger", True, True)},
        ...     )
        >>> _unmatched_events_can_match(task("or(male, adm)"))
        True
        >>> _unmatched_events_can_match(task("and(male, adm)"))
        False
    """
    static = {name for name, p in cfg.plain_predicates.items() if p.static}
    derived = cfg.derived_predicates
    # Mirrors the condition under which ``get_predicates_df`` broadcasts static values.
    broadcast = any(static & set(d.input_predicates) for d in derived.values())

    row = pl.DataFrame({p: [int(broadcast and p in static)] for p in cfg.plain_predicates})
    for name, d in derived.items():  # topological order, as in ``get_predicates_df``
        # A change predicate is only non-zero where its own measurement was taken.
        expr = pl.lit(0) if isinstance(d, ChangePredicateConfig) else d.eval_expr()
        row = row.with_columns(expr.cast(PRED_CNT_TYPE).alias(name))
    if any(row[name].item() > 0 for name in derived):
        return True

    if not broadcast:
        return False
    used = {cfg.trigger.predicate, cfg.trigger.until}
    for window in cfg.windows.values():
        used |= window.referenced_predicates | {window.label}
    return bool(static & used)


def read_values_from_meds(data_path: Path, predicate: PlainPredicateConfig) -> pl.DataFrame:
    """The values of the MEDS rows a plain predicate matches, for change predicates.

    Rows without a time or a finite value are left out. Only the columns the predicate needs are read.

    Args:
        data_path: The path to the MEDS dataset file.
        predicate: The plain predicate whose matching rows are read.

    Returns:
        A dataframe with the columns ``subject_id``, ``timestamp`` and ``value``, sorted by subject and time.

    Examples:
        >>> data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 1, 2],
        ...     "time": [datetime(2020, 1, 2), datetime(2020, 1, 1), datetime(2020, 1, 1), None,
        ...              datetime(2020, 1, 1)],
        ...     "code": ["CREAT", "CREAT", "HR", "CREAT", "CREAT"],
        ...     "numeric_value": [1.5, 1.0, 80.0, 2.0, None],
        ... })
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data.write_parquet(f.name)
        ...     read_values_from_meds(Path(f.name), PlainPredicateConfig("CREAT"))
        shape: (2, 3)
        ┌────────────┬─────────────────────┬───────┐
        │ subject_id ┆ timestamp           ┆ value │
        │ ---        ┆ ---                 ┆ ---   │
        │ i64        ┆ datetime[μs]        ┆ f64   │
        ╞════════════╪═════════════════════╪═══════╡
        │ 1          ┆ 2020-01-01 00:00:00 ┆ 1.0   │
        │ 1          ┆ 2020-01-02 00:00:00 ┆ 1.5   │
        └────────────┴─────────────────────┴───────┘
    """
    predicate = expand_descendant_codes({"of": predicate}, data_path)["of"]
    value = pl.col("numeric_value").cast(pl.Float64)
    return (
        pl.scan_parquet(data_path)
        .with_columns(pl.col("code").cast(pl.Utf8))  # as in ``generate_plain_predicates_from_meds``
        .filter(predicate.MEDS_eval_expr(), pl.col("time").is_not_null(), value.is_finite())
        .select("subject_id", pl.col("time").alias("timestamp"), value.alias("value"))
        .sort("subject_id", "timestamp")
        .collect()
    )


def _baselines(values: pl.DataFrame, cfg: ChangePredicateConfig) -> pl.DataFrame:
    """The earlier value ``cfg`` compares with, for each (subject, timestamp) in ``values`` that has one."""
    keys = ["subject_id", "timestamp"]
    ts, base = pl.col("timestamp"), pl.col("baseline")
    # One row per subject and timestamp with the lowest, highest or, for "last", mean value recorded there.
    summary = {"min": pl.Expr.min, "max": pl.Expr.max, "last": pl.Expr.mean}[cfg.vs]
    # Ratios to a value of 0 or less are meaningless, so for them such a value is no baseline (null).
    value = pl.when(pl.col("value") > 0).then("value") if cfg.is_ratio else pl.col("value")
    steps = values.group_by(keys, maintain_order=True).agg(summary(value).alias("baseline"))
    start, end = cfg.start_offset, cfg.end_offset

    if cfg.vs != "last" and start is not None and start < end:
        # An end of 0 excludes the row's own timestamp; other bounds are inclusive.
        return (
            steps.rolling(
                ts, period=end - start, offset=start, closed="both" if end else "left", group_by="subject_id"
            )
            .agg(summary(base))
            .filter(base.is_not_null())
        )

    # Otherwise the baseline can be read off at the latest timestamp in the look-back: the value there, or, if
    # the look-back has no start, the lowest or highest value up to there.
    earlier = steps.drop_nulls("baseline")
    if cfg.vs != "last" and start is None:
        running = base.cum_min() if cfg.vs == "min" else base.cum_max()
        earlier = earlier.with_columns(running.over("subject_id"))
    found = steps.select(*keys, (ts + end).alias("until")).join_asof(
        earlier.with_columns(ts.alias("seen")).rename({"timestamp": "from"}),
        left_on="until",
        right_on="from",
        by="subject_id",
        strategy="backward",
        allow_exact_matches=bool(end),
        check_sortedness=False,  # sorted by time within each subject, which polars cannot check with `by`
    )
    in_look_back = base.is_not_null() if start is None else pl.col("seen") >= ts + start
    return found.filter(in_look_back).select(*keys, "baseline")


def add_change_predicate(
    data: pl.DataFrame, name: str, cfg: ChangePredicateConfig, values: pl.DataFrame
) -> pl.DataFrame:
    """Adds the column ``name`` of a change predicate to a predicates dataframe.

    The column is 1 at the timestamps where some value of the measurement differs enough from the subject's
    earlier values (see ``ChangePredicateConfig``), else 0. Rows and their order are unchanged.

    Args:
        data: The predicates dataframe, with one row per ``subject_id`` and ``timestamp``.
        name: The name of the column to add.
        cfg: The change predicate.
        values: The values of the measurement ``cfg.of``, as returned by ``read_values_from_meds``.

    Examples:
        >>> times = [
        ...     datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3, 12), datetime(2020, 1, 9)
        ... ]
        >>> values = pl.DataFrame({"subject_id": 1, "timestamp": times, "value": [0.9, 1.2, 1.5, 1.4]})
        >>> data = pl.DataFrame({"subject_id": 1, "timestamp": [None, *times]})
        >>> def change(**kwargs):
        ...     cfg = ChangePredicateConfig(of="creatinine", **kwargs)
        ...     return add_change_predicate(data, "change", cfg, values)["change"].to_list()

        At least 0.3 above the lowest value of the previous 48 h (nothing was measured in the 48 h before
        Jan 9):

        >>> change(vs="min", start="-48h", delta_min=0.3)
        [0, 0, 1, 1, 0]

        At least 1.5 times the lowest value of the previous 7 days, and of the whole record:

        >>> change(vs="min", start="-7d", ratio_min=1.5)
        [0, 0, 0, 1, 0]
        >>> change(vs="min", start=None, ratio_min=1.5)
        [0, 0, 0, 1, 1]

        Lower than the most recent value:

        >>> change(vs="last", start=None, delta_max=0, max_inclusive=False)
        [0, 0, 0, 0, 1]
    """
    keys = ["subject_id", "timestamp"]
    value, base = pl.col("value"), pl.col("baseline")
    lower, upper = cfg.limits

    # Compare the value with baseline + delta or baseline * ratio. The two count as equal if they are as close
    # as the rounding of 32-bit floats can put them, so that 0.9 -> 1.2 is a rise of 0.3.
    def compare(limit: float) -> tuple[pl.Expr, pl.Expr]:
        gap = value - base * limit if cfg.is_ratio else value - base - limit
        size = pl.max_horizontal(value.abs(), (base * limit).abs() if cfg.is_ratio else base.abs())
        return gap, size * VALUE_ROUNDING

    hit = pl.lit(True)
    if lower is not None:
        gap, rounding = compare(lower)
        hit = hit & (gap >= -rounding if cfg.min_inclusive else gap > rounding)
    if upper is not None:
        gap, rounding = compare(upper)
        hit = hit & (gap <= rounding if cfg.max_inclusive else gap < -rounding)

    hits = (
        values.join(_baselines(values, cfg), on=keys, how="inner")
        .filter(hit)
        .select(keys)
        .unique()
        .with_columns(pl.lit(1, dtype=PRED_CNT_TYPE).alias(name))
    )
    return (
        data.drop(name, strict=False)
        .join(hits, on=keys, how="left", maintain_order="left")
        .with_columns(pl.col(name).fill_null(0))
    )


def get_predicates_df(cfg: TaskExtractorConfig, data_config: DictConfig) -> pl.DataFrame:
    """Generate predicate columns based on the configuration.

    Args:
        cfg: The TaskExtractorConfig object containing the predicates information.
        data_path: Path to external data (file path to .csv or .parquet, or ESGPT directory) as
            string or Path.
        standard: The data standard, either 'CSV, 'MEDS' or 'ESGPT'.

    Returns:
        pl.DataFrame: The Polars DataFrame with the added predicate columns.

    Raises:
        ValueError: If an invalid predicate type is specified in the configuration.

    Example:
        >>> from .config import DerivedPredicateConfig, EventConfig, WindowConfig
        >>> data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 2, 2, 2],
        ...     "timestamp": [
        ...         None,
        ...         "01/01/2021 00:00",
        ...         "01/01/2021 12:00",
        ...         None,
        ...         "01/02/2021 00:00",
        ...         "01/02/2021 12:00"],
        ...     "adm":       [0, 1, 0, 0, 1, 0],
        ...     "dis":       [0, 0, 1, 0, 0, 0],
        ...     "death":     [0, 0, 0, 0, 0, 1],
        ...     "male":      [1, 0, 0, 0, 0, 0],
        ...     "female":    [0, 0, 0, 1, 0, 0],
        ... })
        >>> predicates = {
        ...     "adm": PlainPredicateConfig("adm"),
        ...     "dis": PlainPredicateConfig("dis"),
        ...     "death": PlainPredicateConfig("death"),
        ...     "male": PlainPredicateConfig("male", static=True), # predicate match based on name for direct
        ...     "death_or_dis": DerivedPredicateConfig("or(death, dis)"),
        ... }
        >>> trigger = EventConfig("adm")
        >>> windows = {
        ...     "input": WindowConfig(
        ...         start=None,
        ...         end="trigger + 24h",
        ...         start_inclusive=True,
        ...         end_inclusive=True,
        ...         has={"_ANY_EVENT": "(32, None)"},
        ...     ),
        ...     "gap": WindowConfig(
        ...         start="input.end",
        ...         end="start + 24h",
        ...         start_inclusive=False,
        ...         end_inclusive=True,
        ...         has={
        ...             "death_or_dis": "(None, 0)",
        ...             "adm": "(None, 0)",
        ...         },
        ...     ),
        ...     "target": WindowConfig(
        ...         start="gap.end",
        ...         end="start -> death_or_dis",
        ...         start_inclusive=False,
        ...         end_inclusive=True,
        ...         has={},
        ...     ),
        ... }
        >>> config = TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
        ...     data_path = Path(f.name)
        ...     data.write_csv(data_path)
        ...     data_config = DictConfig({
        ...         "path": str(data_path), "standard": "direct", "ts_format": "%m/%d/%Y %H:%M"
        ...     })
        ...     get_predicates_df(config, data_config)
        shape: (6, 8)
        ┌────────────┬─────────────────────┬─────┬─────┬───────┬──────┬──────────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ adm ┆ dis ┆ death ┆ male ┆ death_or_dis ┆ _ANY_EVENT │
        │ ---        ┆ ---                 ┆ --- ┆ --- ┆ ---   ┆ ---  ┆ ---          ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64 ┆ i64 ┆ i64   ┆ i64  ┆ i64          ┆ i64        │
        ╞════════════╪═════════════════════╪═════╪═════╪═══════╪══════╪══════════════╪════════════╡
        │ 1          ┆ null                ┆ 0   ┆ 0   ┆ 0     ┆ 1    ┆ 0            ┆ null       │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1   ┆ 0   ┆ 0     ┆ 0    ┆ 0            ┆ 1          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0   ┆ 1   ┆ 0     ┆ 0    ┆ 1            ┆ 1          │
        │ 2          ┆ null                ┆ 0   ┆ 0   ┆ 0     ┆ 0    ┆ 0            ┆ null       │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1   ┆ 0   ┆ 0     ┆ 0    ┆ 0            ┆ 1          │
        │ 2          ┆ 2021-01-02 12:00:00 ┆ 0   ┆ 0   ┆ 1     ┆ 0    ┆ 1            ┆ 1          │
        └────────────┴─────────────────────┴─────┴─────┴───────┴──────┴──────────────┴────────────┘
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".parquet") as f:
        ...     data_path = Path(f.name)
        ...     (
        ...         data
        ...         .with_columns(pl.col("timestamp").str.strptime(pl.Datetime, format="%m/%d/%Y %H:%M"))
        ...         .write_parquet(data_path)
        ...     )
        ...     data_config = DictConfig({"path": str(data_path), "standard": "direct", "ts_format": None})
        ...     get_predicates_df(config, data_config)
        shape: (6, 8)
        ┌────────────┬─────────────────────┬─────┬─────┬───────┬──────┬──────────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ adm ┆ dis ┆ death ┆ male ┆ death_or_dis ┆ _ANY_EVENT │
        │ ---        ┆ ---                 ┆ --- ┆ --- ┆ ---   ┆ ---  ┆ ---          ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64 ┆ i64 ┆ i64   ┆ i64  ┆ i64          ┆ i64        │
        ╞════════════╪═════════════════════╪═════╪═════╪═══════╪══════╪══════════════╪════════════╡
        │ 1          ┆ null                ┆ 0   ┆ 0   ┆ 0     ┆ 1    ┆ 0            ┆ null       │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1   ┆ 0   ┆ 0     ┆ 0    ┆ 0            ┆ 1          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0   ┆ 1   ┆ 0     ┆ 0    ┆ 1            ┆ 1          │
        │ 2          ┆ null                ┆ 0   ┆ 0   ┆ 0     ┆ 0    ┆ 0            ┆ null       │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1   ┆ 0   ┆ 0     ┆ 0    ┆ 0            ┆ 1          │
        │ 2          ┆ 2021-01-02 12:00:00 ┆ 0   ┆ 0   ┆ 1     ┆ 0    ┆ 1            ┆ 1          │
        └────────────┴─────────────────────┴─────┴─────┴───────┴──────┴──────────────┴────────────┘
        >>> any_event_trigger = EventConfig("_ANY_EVENT")
        >>> adm_only_predicates = {"adm": PlainPredicateConfig("adm"), "male": PlainPredicateConfig("male")}
        >>> st_end_windows = {
        ...     "input": WindowConfig(
        ...         start="end - 365d",
        ...         end="trigger + 24h",
        ...         start_inclusive=True,
        ...         end_inclusive=True,
        ...         has={
        ...             "_RECORD_END": "(None, 0)",   # These are added just to show start/end predicates
        ...             "_RECORD_START": "(None, 0)", # These are added just to show start/end predicates
        ...         },
        ...     ),
        ... }
        >>> st_end_config = TaskExtractorConfig(
        ...     predicates=adm_only_predicates, trigger=any_event_trigger, windows=st_end_windows
        ... )
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
        ...     data_path = Path(f.name)
        ...     data.write_csv(data_path)
        ...     data_config = DictConfig({
        ...         "path": str(data_path), "standard": "direct", "ts_format": "%m/%d/%Y %H:%M"
        ...     })
        ...     get_predicates_df(st_end_config, data_config)
        shape: (6, 7)
        ┌────────────┬─────────────────────┬─────┬──────┬────────────┬───────────────┬─────────────┐
        │ subject_id ┆ timestamp           ┆ adm ┆ male ┆ _ANY_EVENT ┆ _RECORD_START ┆ _RECORD_END │
        │ ---        ┆ ---                 ┆ --- ┆ ---  ┆ ---        ┆ ---           ┆ ---         │
        │ i64        ┆ datetime[μs]        ┆ i64 ┆ i64  ┆ i64        ┆ i64           ┆ i64         │
        ╞════════════╪═════════════════════╪═════╪══════╪════════════╪═══════════════╪═════════════╡
        │ 1          ┆ null                ┆ 0   ┆ 1    ┆ null       ┆ null          ┆ null        │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1   ┆ 0    ┆ 1          ┆ 1             ┆ 0           │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0   ┆ 0    ┆ 1          ┆ 0             ┆ 1           │
        │ 2          ┆ null                ┆ 0   ┆ 0    ┆ null       ┆ null          ┆ null        │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1   ┆ 0    ┆ 1          ┆ 1             ┆ 0           │
        │ 2          ┆ 2021-01-02 12:00:00 ┆ 0   ┆ 0    ┆ 1          ┆ 0             ┆ 1           │
        └────────────┴─────────────────────┴─────┴──────┴────────────┴───────────────┴─────────────┘

        >>> data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 2, 2],
        ...     "timestamp": [
        ...         None,
        ...         "01/01/2021 00:00",
        ...         "01/01/2021 12:00",
        ...         "01/02/2021 00:00",
        ...         "01/02/2021 12:00"],
        ...     "adm":       [0, 1, 0, 1, 0],
        ...     "male":      [1, 0, 0, 0, 0],
        ... })
        >>> predicates = {
        ...     "adm": PlainPredicateConfig("adm"),
        ...     "male": PlainPredicateConfig("male", static=True), # predicate match based on name for direct
        ...     "male_adm": DerivedPredicateConfig("and(male, adm)", static=['male']),
        ... }
        >>> trigger = EventConfig("adm")
        >>> windows = {
        ...     "input": WindowConfig(
        ...         start=None,
        ...         end="trigger + 24h",
        ...         start_inclusive=True,
        ...         end_inclusive=True,
        ...         has={"_ANY_EVENT": "(32, None)"},
        ...     ),
        ...     "gap": WindowConfig(
        ...         start="input.end",
        ...         end="start + 24h",
        ...         start_inclusive=False,
        ...         end_inclusive=True,
        ...         has={
        ...             "adm": "(None, 0)",
        ...             "male_adm": "(None, 0)",
        ...         },
        ...     ),
        ... }
        >>> config = TaskExtractorConfig(predicates=predicates, trigger=trigger, windows=windows)
        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
        ...     data_path = Path(f.name)
        ...     data.write_csv(data_path)
        ...     data_config = DictConfig({
        ...         "path": str(data_path), "standard": "direct", "ts_format": "%m/%d/%Y %H:%M"
        ...     })
        ...     get_predicates_df(config, data_config)
        shape: (5, 6)
        ┌────────────┬─────────────────────┬─────┬──────┬──────────┬────────────┐
        │ subject_id ┆ timestamp           ┆ adm ┆ male ┆ male_adm ┆ _ANY_EVENT │
        │ ---        ┆ ---                 ┆ --- ┆ ---  ┆ ---      ┆ ---        │
        │ i64        ┆ datetime[μs]        ┆ i64 ┆ i64  ┆ i64      ┆ i64        │
        ╞════════════╪═════════════════════╪═════╪══════╪══════════╪════════════╡
        │ 1          ┆ null                ┆ 0   ┆ 1    ┆ 0        ┆ null       │
        │ 1          ┆ 2021-01-01 00:00:00 ┆ 1   ┆ 1    ┆ 1        ┆ 1          │
        │ 1          ┆ 2021-01-01 12:00:00 ┆ 0   ┆ 1    ┆ 0        ┆ 1          │
        │ 2          ┆ 2021-01-02 00:00:00 ┆ 1   ┆ 0    ┆ 0        ┆ 1          │
        │ 2          ┆ 2021-01-02 12:00:00 ┆ 0   ┆ 0    ┆ 0        ┆ 1          │
        └────────────┴─────────────────────┴─────┴──────┴──────────┴────────────┘

        >>> with tempfile.NamedTemporaryFile(mode="w", suffix=".csv") as f:
        ...     data_path = Path(f.name)
        ...     data.write_csv(data_path)
        ...     data_config = DictConfig({
        ...         "path": str(data_path), "standard": "buzz", "ts_format": "%m/%d/%Y %H:%M"
        ...     })
        ...     get_predicates_df(config, data_config)
        Traceback (most recent call last):
            ...
        ValueError: Invalid data standard: buzz. Options are 'direct', 'MEDS', 'ESGPT'.
    """

    standard = data_config.standard
    data_path = Path(data_config.path)

    expand_shards_enabled = getattr(data_config, "shard", False)
    if not expand_shards_enabled and data_path.is_dir():  # pragma: no cover
        logger.warning(
            "Expand shards is not enabled but your data path is a directory. "
            "If you are working with sharded datasets or large-scale queries, using `expand_shards` and"
            "`data=sharded` will improve efficiency and completeness."
        )

    special_predicates = _special_predicates(cfg)

    # plain predicates
    plain_predicates = cfg.plain_predicates
    changes = {n: p for n, p in cfg.derived_predicates.items() if isinstance(p, ChangePredicateConfig)}
    if standard.lower() != "meds" and changes:
        raise ValueError("'change' predicates read measured values, which only MEDS data provides here.")
    match standard.lower():
        case "direct":
            ts_format = data_config.ts_format
            data = direct_load_plain_predicates(data_path, list(plain_predicates.keys()), ts_format)
        case "meds":
            # Rows where every predicate count is 0 change no window count, no event bound (bounds are
            # predicate rows or record bounds, which are kept) and no static check (null-time rows are kept),
            # so they can be dropped up front unless the task counts every event, or broadcasting static
            # predicates (below) would make such rows non-zero.
            prune = bool(data_config.get("prune", True))
            if prune and _counts_every_event(cfg, special_predicates):
                logger.info("Not pruning MEDS events: the task counts every event (_ANY_EVENT or '*').")
                prune = False
            elif prune and _unmatched_events_can_match(cfg):
                logger.info(
                    "Not pruning MEDS events: a derived predicate using a static predicate can match events "
                    "that match no plain predicate (e.g. 'or(male, admission)')."
                )
                prune = False
            data = generate_plain_predicates_from_meds(
                data_path,
                plain_predicates,
                prune=prune,
                count_events=ANY_EVENT_COLUMN in special_predicates,
            )
        case "esgpt":
            data = generate_plain_predicates_from_esgpt(data_path, plain_predicates)
        case _:
            raise ValueError(f"Invalid data standard: {standard}. Options are 'direct', 'MEDS', 'ESGPT'.")
    predicate_cols = list(plain_predicates.keys())

    data = data.sort(by=["subject_id", "timestamp"], nulls_last=False)

    # derived predicates
    logger.info("Loaded plain predicates. Generating derived predicate columns...")
    static_variables = [pred for pred in cfg.plain_predicates if cfg.plain_predicates[pred].static]
    values = {}  # the measured values change predicates compare, by plain predicate; kept while still needed
    for name, code in cfg.derived_predicates.items():
        if any(x in static_variables for x in code.input_predicates):
            data = data.with_columns(
                [
                    pl.col(static_var)
                    .first()
                    .over("subject_id")  # take the first value in each subject_id group and propagate it
                    .alias(static_var)
                    for static_var in static_variables
                ]
            )
        if isinstance(code, ChangePredicateConfig):
            changes.pop(name)
            if code.of not in values:
                values[code.of] = read_values_from_meds(data_path, plain_predicates[code.of])
            data = add_change_predicate(data, name, code, values[code.of])
            if not any(other.of == code.of for other in changes.values()):
                del values[code.of]
        else:
            data = data.with_columns(code.eval_expr().cast(PRED_CNT_TYPE).alias(name))
        logger.info(f"Added predicate column '{name}'.")
        predicate_cols.append(name)

    # add special predicates:
    # a column of 1s representing any predicate
    # a column of 0s with 1 in the first event of each subject_id representing the start of record
    # a column of 0s with 1 in the last event of each subject_id representing the end of record
    logger.info("Generating special predicate columns...")
    if ANY_EVENT_COLUMN in special_predicates:
        # For MEDS data, a timestamp with only a MEDS_BIRTH row is not an event (issue #168).
        is_event = (
            (pl.col(NON_BIRTH_EVENTS_COLUMN) > 0) if NON_BIRTH_EVENTS_COLUMN in data.columns else pl.lit(True)
        )
        data = data.with_columns(
            pl.when(pl.col("timestamp").is_not_null())
            .then(is_event.cast(PRED_CNT_TYPE))
            .otherwise(pl.lit(None))
            .alias(ANY_EVENT_COLUMN)
            .cast(PRED_CNT_TYPE)
        ).drop(NON_BIRTH_EVENTS_COLUMN, strict=False)
        logger.info(f"Added predicate column '{ANY_EVENT_COLUMN}'.")
        predicate_cols.append(ANY_EVENT_COLUMN)
    if START_OF_RECORD_KEY in special_predicates:
        data = data.with_columns(
            [
                (pl.col("timestamp") == pl.col("timestamp").min().over("subject_id"))
                .cast(PRED_CNT_TYPE)
                .alias(START_OF_RECORD_KEY)
            ]
        )
        logger.info(f"Added predicate column '{START_OF_RECORD_KEY}'.")
    if END_OF_RECORD_KEY in special_predicates:
        data = data.with_columns(
            [
                (pl.col("timestamp") == pl.col("timestamp").max().over("subject_id"))
                .cast(PRED_CNT_TYPE)
                .alias(END_OF_RECORD_KEY)
            ]
        )
        logger.info(f"Added predicate column '{END_OF_RECORD_KEY}'.")
    predicate_cols += special_predicates

    return data
