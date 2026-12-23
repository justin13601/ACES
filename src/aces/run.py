"""Main script for end-to-end cohort extraction."""

import logging
import os
import sys
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import hydra
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from meds import LabelSchema
from omegaconf import DictConfig, OmegaConf

from . import config, predicates, query
from .label_timing import LABEL_TIMING_COLUMNS, add_label_timing
from .node_stats import NodeStatsWriter
from .window_stats import window_stats_long

logger = logging.getLogger(__name__)
config_yaml = files("aces").joinpath("configs/_aces.yaml")

MEDS_LABEL_MANDATORY_TYPES = {
    LabelSchema.subject_id_name: pl.Int64,
}

MEDS_LABEL_OPTIONAL_TYPES = {
    LabelSchema.prediction_time_name: pl.Datetime("us"),
    LabelSchema.boolean_value_name: pl.Boolean,
    LabelSchema.integer_value_name: pl.Int64,
    LabelSchema.float_value_name: pl.Float64,
    LabelSchema.categorical_value_name: pl.String,
}

#: Whether the installed MEDS label schema has the label timing columns (``meds`` with
#: Medical-Event-Data-Standard/meds#115). Without them, the columns are dropped like any other extra column.
LABEL_TIMING_SUPPORTED = all(hasattr(LabelSchema, f"{c}_name") for c in LABEL_TIMING_COLUMNS)
if LABEL_TIMING_SUPPORTED:  # pragma: no cover - depends on the installed meds
    MEDS_LABEL_OPTIONAL_TYPES.update({c: pl.Duration("us") for c in LABEL_TIMING_COLUMNS})


def get_and_validate_label_schema(df: pl.DataFrame) -> pa.Table:
    """Validates the schema of a MEDS data DataFrame.

    This function validates the schema of a MEDS label DataFrame, ensuring that it has the correct columns
    and that the columns are of the correct type. This function will:
      1. Re-type any of the mandator MEDS column to the appropriate type.
      2. Attempt to add the ``numeric_value`` or ``time`` columns if either are missing, and set it to `None`.
         It will not attempt to add any other missing columns even if ``do_retype`` is `True` as the other
         columns cannot be set to `None`.

    Args:
        df: The MEDS label DataFrame to validate.

    Returns:
        pa.Table: The validated MEDS data DataFrame, with columns re-typed as needed.

    Raises:
        ValueError: if do_retype is False and the MEDS data DataFrame is not schema compliant.

    Examples:
        >>> df = pl.DataFrame({})
        >>> get_and_validate_label_schema(df)
        Traceback (most recent call last):
            ...
        ValueError: MEDS Label DataFrame must have a 'subject_id' column of type Int64.
        >>> df = pl.DataFrame({
        ...     "subject_id": pl.Series([1, 3, 2], dtype=pl.UInt32),
        ...     "time": [datetime(2021, 1, 1), datetime(2021, 1, 2), datetime(2021, 1, 3)],
        ...     "boolean_value": [1, 0, 100],
        ... })
        >>> get_and_validate_label_schema(df)
        pyarrow.Table
        subject_id: int64
        prediction_time: timestamp[us]
        boolean_value: bool
        integer_value: int64
        float_value: float
        categorical_value: string
        ----
        subject_id: [[1,3,2]]
        prediction_time: [[null,null,null]]
        boolean_value: [[true,false,true]]
        integer_value: [[null,null,null]]
        float_value: [[null,null,null]]
        categorical_value: [[null,null,null]]
    """

    schema = df.schema
    if LabelSchema.prediction_time_name not in schema:
        logger.warning(
            "Output DataFrame is missing a 'prediction_time' column. If this is not intentional, add a "
            "'index_timestamp' (yes, it should be different) key to the task configuration identifying "
            "which window's start or end time to use as the prediction time."
        )

    errors = []
    for col, dtype in MEDS_LABEL_MANDATORY_TYPES.items():
        if col in schema and schema[col] != dtype:
            df = df.with_columns(pl.col(col).cast(dtype, strict=False))
        elif col not in schema:
            errors.append(f"MEDS Label DataFrame must have a '{col}' column of type {dtype}.")

    if errors:
        raise ValueError("\n".join(errors))

    for col, dtype in MEDS_LABEL_OPTIONAL_TYPES.items():
        if col in schema and schema[col] != dtype:
            df = df.with_columns(pl.col(col).cast(dtype, strict=False))
        elif col not in schema and col not in LABEL_TIMING_COLUMNS:  # timing columns are left out when absent
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))

    unsupported_timing = [
        c for c in LABEL_TIMING_COLUMNS if c in schema and c not in MEDS_LABEL_OPTIONAL_TYPES
    ]
    if unsupported_timing:
        logger.info(
            "The installed meds label schema has no label timing columns; leaving them out. Install a meds "
            "release with them to keep them."
        )
        df = df.drop(unsupported_timing)

    extra_cols = [
        c
        for c in schema
        if c not in MEDS_LABEL_MANDATORY_TYPES
        and c not in MEDS_LABEL_OPTIONAL_TYPES
        and c not in unsupported_timing
    ]
    if extra_cols:
        err_cols_str = "\n".join(f"  - {c}" for c in extra_cols)
        logger.warning(
            "Output contains columns that are not valid MEDS label columns. For now, we are dropping them.\n"
            "If you need these columns, please comment on https://github.com/justin13601/ACES/issues/97\n"
            f"Columns:\n{err_cols_str}"
        )
        df = df.drop(extra_cols)

    return LabelSchema.align(df.to_arrow())


def write_window_stats(
    result: pl.DataFrame, task_cfg: config.TaskExtractorConfig, filepath: str | Path, window_stats_format: str
) -> None:
    """Writes the window summaries of a query result, as returned (``wide``) or one row per window (``long``).

    Examples:
        >>> import tempfile
        >>> from aces.config import EventConfig, PlainPredicateConfig, WindowConfig
        >>> task_cfg = config.TaskExtractorConfig(
        ...     predicates={"A": PlainPredicateConfig("A")},
        ...     trigger=EventConfig("A"),
        ...     windows={"target": WindowConfig("trigger", "start + 1d", False, True)},
        ... )
        >>> result = query.query(task_cfg, pl.DataFrame({
        ...     "subject_id": [1, 1], "timestamp": [datetime(2020, 1, 1), datetime(2020, 1, 2)], "A": [1, 0],
        ... }))
        >>> with tempfile.TemporaryDirectory() as d:
        ...     for window_stats_format in ("wide", "long"):
        ...         path = Path(d) / window_stats_format / "stats.parquet"
        ...         write_window_stats(result, task_cfg, path, window_stats_format)
        ...         print(window_stats_format, pl.read_parquet(path).columns)
        wide ['subject_id', 'trigger', 'target.end_summary']
        long ['subject_id', 'trigger', 'node', 'window', 'timestamp_at_start', 'timestamp_at_end', 'A']
        >>> write_window_stats(result, task_cfg, "unused.parquet", "tall")
        Traceback (most recent call last):
            ...
        ValueError: window_stats_format must be 'wide' or 'long', got 'tall'.
    """
    if window_stats_format == "long":
        result = window_stats_long(result, task_cfg)
    elif window_stats_format != "wide":
        raise ValueError(f"window_stats_format must be 'wide' or 'long', got '{window_stats_format}'.")
    Path(filepath).parent.mkdir(exist_ok=True, parents=True)
    result.write_parquet(filepath)
    logger.info(f"Window stats ({window_stats_format}) saved to '{filepath}'.")


@hydra.main(version_base=None, config_path=str(config_yaml.parent.resolve()), config_name=config_yaml.stem)
def main(cfg: DictConfig) -> None:  # pragma: no cover
    st = datetime.now()

    # load configuration
    logger.info(f"Loading config from '{cfg.config_path}'")
    if cfg.predicates_path:
        logger.info(f"Overriding predicates and/or demographics from '{cfg.predicates_path}'")
        predicates_path = Path(cfg.predicates_path)
    else:
        predicates_path = None
    task_cfg = config.TaskExtractorConfig.load(
        config_path=Path(cfg.config_path), predicates_path=predicates_path
    )

    logger.info(f"Attempting to get predicates dataframe given:\n{OmegaConf.to_yaml(cfg.data)}")
    predicates_df = predicates.get_predicates_df(task_cfg, cfg.data)

    # query results
    on_node = None
    if cfg.node_stats_dir:
        logger.info(f"Writing the trigger events at each node of the window tree to '{cfg.node_stats_path}'.")
        on_node = NodeStatsWriter(task_cfg, cfg.node_stats_path)
    result = query.query(task_cfg, predicates_df, on_node=on_node)
    result_is_empty = len(result) == 0

    # save results to parquet
    os.makedirs(os.path.dirname(cfg.output_filepath), exist_ok=True)

    if cfg.data.standard.lower() == "meds":
        # Only when the timing can be kept: in the label file (a meds with the columns) or the window stats.
        # Empty results get the (null) columns too, so every shard of a cohort has the same schema.
        if LABEL_TIMING_SUPPORTED or cfg.window_stats_dir:
            result = add_label_timing(result, predicates_df, task_cfg)
        for in_col, out_col in [
            ("subject_id", LabelSchema.subject_id_name),
            ("index_timestamp", LabelSchema.prediction_time_name),
            ("label", LabelSchema.boolean_value_name),
        ]:
            if in_col in result.columns:
                result = result.rename({in_col: out_col})
        if LabelSchema.subject_id_name not in result.columns:
            if not result_is_empty:
                raise ValueError("Output dataframe is missing a 'subject_id' column.")
            else:
                logger.warning("Output dataframe is empty; adding an empty patient ID column.")
                result = result.with_columns(pl.lit(None, dtype=pl.Int64).alias(LabelSchema.subject_id_name))
                result = result.head(0)
        if cfg.window_stats_dir:
            write_window_stats(result, task_cfg, cfg.window_stats_filepath, cfg.window_stats_format)
        result = get_and_validate_label_schema(result)
        pq.write_table(result, cfg.output_filepath)
    else:
        if cfg.window_stats_dir:
            write_window_stats(result, task_cfg, cfg.window_stats_filepath, cfg.window_stats_format)
        result.write_parquet(cfg.output_filepath, use_pyarrow=True)
    logger.info(f"Completed in {datetime.now() - st}. Results saved to '{cfg.output_filepath}'.")


# Python 3.14 added stricter validation of argparse ``help`` arguments (``ArgumentParser._check_help``),
# which rejects the lazily-rendered object hydra passes for its ``--shell-completion`` flag. Building
# hydra's CLI parser therefore raises ``ValueError: badly formed help string`` before any ACES code runs.
# This is an upstream hydra bug (no released fix as of hydra 1.3.6) and is not something ACES can work
# around -- we do not control how hydra registers its parser.
HYDRA_ARGPARSE_ISSUE_URL = "https://github.com/facebookresearch/hydra/issues/3121"


def _is_hydra_argparse_incompatibility(err: ValueError) -> bool:
    """Whether ``err`` is hydra failing to build its CLI parser under a stricter argparse.

    The check is made against the observed failure rather than against ``sys.version_info`` alone. A bare
    version cap would keep rejecting new interpreters even after hydra ships a fix, and would have to be
    remembered and removed; matching the error means the guard stops firing on its own.

    Examples:
        >>> _is_hydra_argparse_incompatibility(ValueError("badly formed help string"))
        True
        >>> _is_hydra_argparse_incompatibility(ValueError("Invalid predicate name 'foo'"))
        False
    """
    return "badly formed help string" in str(err)


def cli():
    """Main entry point for the script, allowing for no-arg help messages."""

    if len(sys.argv) == 1:
        print("Usage: aces-cli [OPTIONS]")
        print("Try 'aces-cli --help' for more information.")
        print("For more information, visit: https://eventstreamaces.readthedocs.io/en/latest/usage.html")
        sys.exit(1)

    try:
        main()
    except ValueError as e:
        if not _is_hydra_argparse_incompatibility(e):
            raise
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise SystemExit(
            f"The ACES command-line interface cannot start under Python {python_version} with "
            f"hydra {hydra.__version__}: hydra's argument parser is incompatible with this version of "
            f"Python's argparse. This is an upstream hydra bug, tracked at "
            f"{HYDRA_ARGPARSE_ISSUE_URL}.\n\n"
            f"Run the ACES CLI under Python 3.13 or earlier, or upgrade hydra once a fix is released.\n"
            f"The ACES Python API is unaffected and works normally on Python {python_version}."
        ) from e
