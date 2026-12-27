"""This module contains functions for generating predicate columns for event sequences."""

import dataclasses
import logging
from pathlib import Path

import meds
import polars as pl
from omegaconf import DictConfig
from polars.exceptions import ColumnNotFoundError

from .config import (
    DerivedPredicateConfig,
    DuringPredicateConfig,
    PlainPredicateConfig,
    TaskExtractorConfig,
    WithinPredicateConfig,
)
from .types import (
    ANY_EVENT_COLUMN,
    END_OF_RECORD_KEY,
    PRED_CNT_TYPE,
    START_OF_RECORD_KEY,
)

logger = logging.getLogger(__name__)

# Predicate names are word characters only, so this column name cannot clash with a predicate.
NON_BIRTH_EVENTS_COLUMN = "non-birth events"
# Temporary row key of a within predicate; a space keeps it apart from every predicate name (``\w+``).
WITHIN_ROW_COLUMN = "within row"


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
    # A within predicate counting a special predicate needs it (for _ANY_EVENT: the non-birth event counts).
    special = (ANY_EVENT_COLUMN, START_OF_RECORD_KEY, END_OF_RECORD_KEY)
    for p in cfg.predicates.values():
        if isinstance(p, WithinPredicateConfig) and p.of in special and p.of not in special_predicates:
            special_predicates.append(p.of)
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
    # Within and during predicates look at other rows, so they can be non-zero at an unmatched row.
    relative = {name for name, d in derived.items() if not isinstance(d, DerivedPredicateConfig)}

    def synthetic_row(relative_value: int) -> pl.DataFrame:
        row = pl.DataFrame({p: [int(broadcast and p in static)] for p in cfg.plain_predicates})
        for name, d in derived.items():  # topological order, as in ``get_predicates_df``
            expr = pl.lit(relative_value) if name in relative else d.eval_expr()
            row = row.with_columns(expr.cast(PRED_CNT_TYPE).alias(name))
        return row

    row = synthetic_row(0)
    if any(row[name].item() > 0 for name in derived):
        return True

    used = {cfg.trigger.predicate, cfg.trigger.until}
    for window in cfg.windows.values():
        used |= window.referenced_predicates | {window.label}
    if relative:
        # With every within/during column at 1, no predicate the task uses, and none that one of them reads,
        # may be non-zero: ``and(event, in_stay)`` is 0; a bare ``in_stay`` or ``or(event, in_stay)`` is not.
        row = synthetic_row(1)
        read = {i for name in relative for i in derived[name].input_predicates}
        if any(name in row.columns and row[name].item() > 0 for name in (used | read) - {None}):
            return True

    if not broadcast:
        return False
    return bool(static & used)


def add_during_predicate(data: pl.DataFrame, name: str, cfg: DuringPredicateConfig) -> pl.DataFrame:
    """Adds the column ``name`` of a during predicate to a predicates dataframe sorted by subject and
    timestamp.

    One forward scan per subject over its (floored, if ``cfg.truncate`` is set) timestamps: with ``a`` and
    ``b`` the sums of the ``opens`` and ``closes`` columns at a timestamp, the interval is open after it if
    ``a > b``, closed if ``a < b`` and as before it if ``a == b``. A row at ``t`` is inside if the interval
    was open before ``t`` and nothing closes at ``t`` (or ``end_inclusive``), or something opens at ``t``
    (``start_inclusive``) and the interval is open after ``t`` (or a zero-length interval: ``end_inclusive``
    and something also closes at ``t``). See ``DuringPredicateConfig``. Null-time rows get 0. Rows and their
    order are unchanged.

    Examples:
        >>> from datetime import datetime
        >>> data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 1, 1, 1, 1, 2],
        ...     "timestamp": [None, datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3),
        ...                   datetime(2020, 1, 3, 20), datetime(2020, 1, 9), datetime(2020, 1, 9, 6),
        ...                   datetime(2020, 1, 5)],
        ...     "adm": [0, 1, 0, 0, 0, 1, 0, 0],
        ...     "dis": [0, 0, 0, 1, 0, 1, 0, 1],
        ... })

        Inside from the admission up to and including the discharge; the Jan 9 admission and discharge at
        one instant open and close a stay that is over by 06:00:

        >>> cfg = DuringPredicateConfig(opens="adm", closes="dis")
        >>> add_during_predicate(data, "in_stay", cfg)["in_stay"].to_list()
        [0, 1, 1, 1, 0, 1, 0, 0]

        Excluding the closing timestamp:

        >>> cfg = DuringPredicateConfig(opens="adm", closes="dis", end_inclusive=False)
        >>> add_during_predicate(data, "in_stay", cfg)["in_stay"].to_list()
        [0, 1, 1, 0, 0, 0, 0, 0]

        On calendar days, the evening of the discharge day is still inside, and so is the rest of Jan 9:

        >>> cfg = DuringPredicateConfig(opens="adm", closes="dis", truncate="1d")
        >>> add_during_predicate(data, "in_stay", cfg)["in_stay"].to_list()
        [0, 1, 1, 1, 1, 1, 1, 0]

        Stays at day resolution: the Jan 1-3 stay closes on the day the Jan 3-6 stay opens, so the second stay
        is open after Jan 3; the one-day stay on Jan 8 is closed after Jan 8:

        >>> days = pl.DataFrame({
        ...     "subject_id": [1] * 7,
        ...     "timestamp": [datetime(2020, 1, d) for d in (1, 3, 4, 6, 7, 8, 9)],
        ...     "adm": [1, 1, 0, 0, 0, 1, 0],
        ...     "dis": [0, 1, 0, 1, 0, 1, 0],
        ... })
        >>> cfg = DuringPredicateConfig(opens="adm", closes="dis")
        >>> add_during_predicate(days, "in_stay", cfg)["in_stay"].to_list()
        [1, 1, 1, 1, 0, 1, 0]
    """
    ts, subject = pl.col("timestamp"), pl.col("subject_id")
    t = ts.dt.truncate(cfg.truncate) if cfg.truncate else ts
    # The rows are sorted by subject and timestamp, so the rows of one subject and (floored) timestamp are
    # consecutive: a step of the forward scan. Steps are found from run boundaries and summed with cumulative
    # sums, so the scan is linear and needs no hashing. Null-time rows count nothing and get 0.
    counted = pl.when(ts.is_not_null())
    rows = data.select(
        subject.alias("s"),
        t.alias("t"),
        counted.then(pl.col(cfg.opens).cast(pl.Int64)).otherwise(0).fill_null(0).alias("a"),
        counted.then(pl.col(cfg.closes).cast(pl.Int64)).otherwise(0).fill_null(0).alias("b"),
    )
    s_, t_ = pl.col("s"), pl.col("t")
    new_subject = s_.ne_missing(s_.shift(1)).fill_null(True)
    first = new_subject | t_.ne_missing(t_.shift(1)).fill_null(True)
    last = (s_.ne_missing(s_.shift(-1)) | t_.ne_missing(t_.shift(-1))).fill_null(True)
    rows = rows.with_columns(
        new_subject.alias("new subject"),
        first.alias("first"),
        last.alias("last"),
        (first.cum_sum() - 1).alias("step"),
        pl.col("a").cum_sum().alias("cum a"),
        pl.col("b").cum_sum().alias("cum b"),
    )

    # One row per step (its last row): the numbers of opens (a) and closes (b) events at that timestamp.
    steps = rows.filter("last").select(
        "t",
        (pl.col("cum a") - pl.col("cum a").shift(1).fill_null(0)).alias("a"),
        (pl.col("cum b") - pl.col("cum b").shift(1).fill_null(0)).alias("b"),
        rows.filter("first")["new subject"],
    )
    a, b, starts = pl.col("a"), pl.col("b"), pl.col("new subject")
    # Open after the step if a > b, closed if a < b, unchanged (null, filled forward) if equal; each subject
    # starts closed, so the fill never crosses subjects.
    after = pl.when(a > b).then(True).when(a < b).then(False)
    after = pl.when(starts).then(after.fill_null(False)).otherwise(after).forward_fill()
    steps = steps.with_columns(after.alias("q"))
    q = pl.col("q")
    p = pl.when(starts).then(False).otherwise(q.shift(1))  # the state before the step
    start, end = pl.lit(cfg.start_inclusive), pl.lit(cfg.end_inclusive)
    # The second term reads "something opens here, and an interval starting here stays open or is zero-length"
    # (``q`` already holds when nothing closes here).
    inside = (p & ((b == 0) | end)) | (start & (a > 0) & (q | (end & (b > 0))))
    # Null-time rows count nothing, so they are 0 anyway; kept explicit for unsorted null-time rows.
    values = steps.select((inside & t_.is_not_null()).cast(PRED_CNT_TYPE)).to_series()

    return data.drop(name, strict=False).with_columns(values.gather(rows["step"]).alias(name))


def _counted_expr(of: str, columns: list[str]) -> pl.Expr:
    """The per-row count a within predicate sums for ``of``: the predicate's own column, or the value the
    special predicate ``of`` takes at that row (as ``get_predicates_df`` computes it)."""
    ts = pl.col("timestamp")
    if of == ANY_EVENT_COLUMN:
        # For MEDS data, a timestamp with only a MEDS_BIRTH row is not an event (issue #168).
        return (pl.col(NON_BIRTH_EVENTS_COLUMN) > 0) if NON_BIRTH_EVENTS_COLUMN in columns else pl.lit(True)
    if of == START_OF_RECORD_KEY:
        return ts == ts.min().over("subject_id")
    if of == END_OF_RECORD_KEY:
        return ts == ts.max().over("subject_id")
    return pl.col(of)


def add_within_predicate(data: pl.DataFrame, name: str, cfg: WithinPredicateConfig) -> pl.DataFrame:
    """Adds the column ``name`` of a within predicate to a predicates dataframe sorted by subject and
    timestamp.

    At each row with a timestamp ``t``, the predicate counts ``cfg.of`` over the subject's rows whose
    timestamp is in ``[t + start, t + end]`` (bounds per ``cfg``, after flooring every timestamp to
    ``cfg.truncate`` if set) and is 1 if the count is in ``[min, max]``. Null-time rows get 0. Rows and their
    order are unchanged.

    Examples:
        >>> from datetime import datetime
        >>> data = pl.DataFrame({
        ...     "subject_id": [1, 1, 1, 1, 1, 2, 2],
        ...     "timestamp": [None, datetime(2020, 1, 1), datetime(2020, 1, 2, 12), datetime(2020, 1, 5),
        ...                   datetime(2020, 1, 30), datetime(2020, 1, 1), datetime(2020, 1, 3)],
        ...     "hf": [0, 1, 2, 0, 1, 1, 0],
        ... })

        Another ``hf`` 1 to 30 days after the row (the row itself does not count):

        >>> cfg = WithinPredicateConfig(of="hf", start="1d", end="30d")
        >>> add_within_predicate(data, "hf_again", cfg)["hf_again"].to_list()
        [0, 1, 1, 1, 0, 0, 0]

        At least 3 ``hf`` events (counted per row: two at Jan 2) on or before the row:

        >>> cfg = WithinPredicateConfig(of="hf", start=None, end="0d", min=3)
        >>> add_within_predicate(data, "hf_3", cfg)["hf_3"].to_list()
        [0, 0, 1, 1, 1, 0, 0]

        No ``hf`` strictly before the row, i.e. the row is the subject's first ``hf`` (or before it):

        >>> cfg = WithinPredicateConfig(of="hf", end="0d", end_inclusive=False, max=0)
        >>> add_within_predicate(data, "first_hf", cfg)["first_hf"].to_list()
        [0, 1, 0, 0, 0, 1, 0]

        On calendar days: an ``hf`` on the same or the next day (Jan 2 12:00 is "the next day" of Jan 1):

        >>> cfg = WithinPredicateConfig(of="hf", start="0d", end="1d", truncate="1d")
        >>> add_within_predicate(data, "hf_day", cfg)["hf_day"].to_list()
        [0, 1, 1, 0, 1, 1, 0]
    """
    ts = pl.col("timestamp")
    t = ts.dt.truncate(cfg.truncate) if cfg.truncate else ts
    data = data.with_row_index(WITHIN_ROW_COLUMN)
    rows = data.filter(ts.is_not_null())

    # One row per (subject, floored time) with the running count of `of` up to and including that time.
    counted = (
        rows.select(
            "subject_id",
            t.alias("__within_t"),
            _counted_expr(cfg.of, data.columns).cast(PRED_CNT_TYPE).fill_null(0).alias("__within_n"),
        )
        .group_by("subject_id", "__within_t", maintain_order=True)
        .agg(pl.col("__within_n").sum())
        .with_columns(pl.col("__within_n").cum_sum().over("subject_id").alias("__within_cum"))
        .select("subject_id", "__within_t", "__within_cum")
    )
    queries = rows.select(WITHIN_ROW_COLUMN, "subject_id", t.alias("__within_q"))

    def cumulative_at(offset, inclusive: bool) -> pl.Series:
        """The running count at ``t + offset``: events at exactly that time count iff ``inclusive``."""
        # Both sides are sorted by time within each subject, which polars cannot check with `by`.
        joined = queries.with_columns(pl.col("__within_q") + offset).join_asof(
            counted,
            left_on="__within_q",
            right_on="__within_t",
            by="subject_id",
            strategy="backward",
            allow_exact_matches=inclusive,
            check_sortedness=False,
        )
        return joined["__within_cum"].fill_null(0)

    if cfg.end_offset is None:
        totals = counted.group_by("subject_id").agg(pl.col("__within_cum").last())
        upper = queries.join(totals, on="subject_id", how="left", maintain_order="left")["__within_cum"]
        upper = upper.fill_null(0)
    else:
        upper = cumulative_at(cfg.end_offset, cfg.end_inclusive)
    lower = 0 if cfg.start_offset is None else cumulative_at(cfg.start_offset, not cfg.start_inclusive)
    n = upper - lower
    hit = n >= cfg.min
    if cfg.max is not None:
        hit = hit & (n <= cfg.max)

    values = queries.select(WITHIN_ROW_COLUMN).with_columns(hit.cast(PRED_CNT_TYPE).alias(name))
    return (
        data.drop(name, strict=False)
        .join(values, on=WITHIN_ROW_COLUMN, how="left", maintain_order="left")
        .with_columns(pl.col(name).fill_null(0))
        .drop(WITHIN_ROW_COLUMN)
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
        if isinstance(code, WithinPredicateConfig):
            data = add_within_predicate(data, name, code)
        elif isinstance(code, DuringPredicateConfig):
            data = add_during_predicate(data, name, code)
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
