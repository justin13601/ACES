"""Tests for ``where:``, a dftly row filter on plain predicates (a first step towards issue #189)."""

from datetime import datetime

import polars as pl
import pytest
from omegaconf import DictConfig

from aces.config import PlainPredicateConfig, TaskExtractorConfig
from aces.predicates import generate_plain_predicates_from_meds, get_predicates_df

pytest.importorskip("dftly")

TASK_YAML = """
predicates:
  hb_normal_gdl:
    code: {regex: "^LAB//HB//"}
    where: '$numeric_value >= 11 and $numeric_value <= 14 and $unit == "g/dL"'
  hb_text_high:
    code: {regex: "^LAB//HB//"}
    where: '$text_value == "HIGH"'
  hb: {code: {regex: "^LAB//HB//"}}
  any_hb: {expr: "or(hb, hb_normal_gdl, hb_text_high)"}  # ACES only loads referenced predicates
trigger: any_hb
windows: {}
"""


def _write(tmp_path):
    path = tmp_path / "data.parquet"
    pl.DataFrame(
        {
            "subject_id": [1, 1, 1, 1, 2],
            "time": [datetime(2020, 1, d) for d in (1, 2, 3, 3, 1)],
            "code": ["LAB//HB//x", "LAB//HB//x", "LAB//HB//x", "LAB//HB//x", "LAB//PLT//x"],
            "numeric_value": pl.Series([12.0, 120.0, 13.0, None, 12.0], dtype=pl.Float32),
            "unit": ["g/dL", "g/L", "g/dL", "g/dL", "g/dL"],
            "text_value": [None, None, None, "HIGH", None],
        }
    ).write_parquet(path)
    return path


def test_where_filters_rows_before_the_per_timestamp_sum(tmp_path):
    config_path = tmp_path / "task.yaml"
    config_path.write_text(TASK_YAML)
    cfg = TaskExtractorConfig.load(config_path)
    assert cfg.predicates["hb_normal_gdl"].where.startswith("$numeric_value")
    assert cfg.predicates["hb_normal_gdl"].other_cols == {}
    df = generate_plain_predicates_from_meds(_write(tmp_path), cfg.plain_predicates)
    # Jan 3 has a 13 g/dL row and a text-only row: each predicate counts its own row only (row-level filter).
    assert df["hb_normal_gdl"].to_list() == [1, 0, 1, 0]
    assert df["hb_text_high"].to_list() == [0, 0, 1, 0]
    assert df["hb"].to_list() == [1, 1, 2, 0]


def test_where_is_meds_only_and_validated(tmp_path):
    with pytest.raises(ValueError, match="only supported for MEDS"):
        PlainPredicateConfig("HB", where="$numeric_value > 1").ESGPT_eval_expr()
    with pytest.raises(ValueError, match="Invalid 'where' expression"):
        PlainPredicateConfig("HB", where="$numeric_value >>> 1").MEDS_eval_expr()
    config_path = tmp_path / "task.yaml"
    config_path.write_text(TASK_YAML)
    cfg = TaskExtractorConfig.load(config_path)
    csv = tmp_path / "direct.csv"
    pl.DataFrame({"subject_id": [1], "timestamp": ["01/01/2020 00:00"], "hb": [1]}).write_csv(csv)
    with pytest.raises(ValueError, match="only supported for MEDS"):
        get_predicates_df(
            cfg, DictConfig({"path": str(csv), "standard": "direct", "ts_format": "%m/%d/%Y %H:%M"})
        )


def test_missing_column_raises(tmp_path):
    cfg = {"x": PlainPredicateConfig({"regex": "^LAB//HB//"}, where='$route == "IV"')}
    with pytest.raises(Exception, match="route"):
        generate_plain_predicates_from_meds(_write(tmp_path), cfg)
