from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.generate_gated_figures import (
    export_tables,
    figure6_values,
    figure7_values,
    load_published_gated_data,
)


ARTIFACT_DIR = Path("results/manuscript_v1_gated")
METRICS = ["DSR", "DRQ", "BRQ", "BSP"]
REQUIRED_ARTIFACTS = {
    "gated_case_metrics.csv",
    "table3_gated_values.csv",
    "figure6_gated_values.csv",
    "figure7_gated_summary.csv",
    "table4_gated_values.csv",
}


def test_manuscript_gated_artifact_inventory_is_complete() -> None:
    missing = sorted(name for name in REQUIRED_ARTIFACTS if not (ARTIFACT_DIR / name).is_file())
    assert missing == []
    assert Path("scripts/generate_gated_figures.py").is_file()


def test_published_csv_bytes_are_platform_independent() -> None:
    for name in REQUIRED_ARTIFACTS:
        assert b"\r\n" not in (ARTIFACT_DIR / name).read_bytes()


def test_case_metrics_cover_fixed_22_by_648_grid_and_all_model_drq() -> None:
    cases = pd.read_csv(ARTIFACT_DIR / "gated_case_metrics.csv")

    assert {"plan_valid", "run_status", "leaderboard_present", "aspect_present", "gate_valid"} <= set(
        cases.columns
    )
    assert len(cases) == 22 * 648
    assert cases[["model_name", "dataset_id"]].duplicated().sum() == 0
    assert cases["model_name"].nunique() == 22
    assert set(cases.groupby("model_name")["dataset_id"].nunique()) == {648}
    assert cases["DRQ"].notna().all()
    assert cases["DRQ"].between(0, 1).all()

    expected_gate = (
        cases["plan_valid"].astype(str).str.strip().str.lower().eq("true")
        & cases["run_status"].astype(str).str.strip().str.lower().eq("completed")
    )
    assert cases["gate_valid"].astype(bool).equals(expected_gate)


def test_public_script_can_regenerate_from_the_published_case_grid() -> None:
    cases = load_published_gated_data(ARTIFACT_DIR / "gated_case_metrics.csv")
    assert len(cases) == 22 * 648
    assert cases["model_name"].nunique() == 22


def test_public_case_grid_reproduces_derived_csvs_byte_for_byte(tmp_path: Path) -> None:
    cases = load_published_gated_data(ARTIFACT_DIR / "gated_case_metrics.csv")
    export_tables(cases, tmp_path)
    figure6_values(cases, tmp_path)
    figure7_values(cases, tmp_path)

    for name in REQUIRED_ARTIFACTS - {"gated_case_metrics.csv"}:
        assert (tmp_path / name).read_bytes() == (ARTIFACT_DIR / name).read_bytes()


def test_invalid_cases_are_zero_and_table3_uses_fixed_denominator() -> None:
    cases = pd.read_csv(ARTIFACT_DIR / "gated_case_metrics.csv")
    table3 = pd.read_csv(ARTIFACT_DIR / "table3_gated_values.csv").set_index("model_name")

    invalid = cases.loc[~cases["gate_valid"].astype(bool), METRICS]
    assert (invalid == 0).all().all()

    expected = cases.groupby("model_name")[METRICS].mean().sort_index()
    actual = table3[METRICS].sort_index()
    # Published CSVs use nine decimal places; allow only the corresponding
    # serialization-rounding error when recomputing means from case rows.
    pd.testing.assert_frame_equal(actual, expected, rtol=0, atol=1e-9)


def test_table4_and_figure6_are_derived_from_same_case_grid() -> None:
    cases = pd.read_csv(ARTIFACT_DIR / "gated_case_metrics.csv")
    table4 = pd.read_csv(ARTIFACT_DIR / "table4_gated_values.csv").set_index("signal_regime")
    figure6 = pd.read_csv(ARTIFACT_DIR / "figure6_gated_values.csv").set_index(
        ["model_name", "scenario_type"]
    )

    expected_table4 = cases.groupby("signal_regime")[METRICS].mean().sort_index()
    pd.testing.assert_frame_equal(
        table4[METRICS].sort_index(), expected_table4, rtol=0, atol=1e-9
    )

    expected_figure6 = cases.groupby(["model_name", "scenario_type"])[METRICS].mean().sort_index()
    pd.testing.assert_frame_equal(
        figure6[METRICS].sort_index(), expected_figure6, rtol=0, atol=1e-9
    )


def test_figure7_summary_is_model_level_complexity_summary() -> None:
    cases = pd.read_csv(ARTIFACT_DIR / "gated_case_metrics.csv")
    actual = pd.read_csv(ARTIFACT_DIR / "figure7_gated_summary.csv").sort_values(
        ["metric", "complexity_tier"]
    )

    model_values = cases.groupby(["model_name", "complexity_tier"], as_index=False)[METRICS].mean()
    long = model_values.melt(
        id_vars=["model_name", "complexity_tier"],
        value_vars=METRICS,
        var_name="metric",
        value_name="score",
    )
    expected = (
        long.groupby(["metric", "complexity_tier"], as_index=False)
        .agg(model_mean=("score", "mean"), model_min=("score", "min"), model_max=("score", "max"))
        .sort_values(["metric", "complexity_tier"])
    )
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True), rtol=0, atol=1e-9)


def test_gated_manifest_pins_schema_revision_rule_and_hashes() -> None:
    manifest = json.loads((ARTIFACT_DIR / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["aggregation_schema_id"] == "legacy-v1-manuscript-gated"
    assert manifest["source_metric_schema_id"] == "legacy-v1-report"
    assert manifest["dataset_revision"] == "manuscript-v1.0.0"
    assert manifest["model_count"] == 22
    assert manifest["case_count_per_model"] == 648
    assert manifest["gate_rule"] == "plan_valid == true AND run_status == completed"
    assert manifest["invalid_case_contribution"] == 0
    assert manifest["denominator_rule"] == "fixed benchmark or stratum size; invalid and missing rows remain in the denominator"
    assert manifest["rescored_with_current_evaluator"] is False

    for item in manifest["artifacts"]:
        path = ARTIFACT_DIR / item["file"]
        assert path.is_file()
        assert item["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert item["row_count"] == sum(1 for _ in path.open("r", encoding="utf-8-sig")) - 1


def test_root_manifest_keeps_compact_and_gated_aggregation_contracts_separate() -> None:
    manifest = json.loads(Path("results/release_manifest.json").read_text(encoding="utf-8"))

    assert "run_status=completed" in manifest["aggregation_rule"]
    gated = manifest["manuscript_gated_artifacts"]
    assert gated["aggregation_schema_id"] == "legacy-v1-manuscript-gated"
    assert gated["directory"] == "results/manuscript_v1_gated"
