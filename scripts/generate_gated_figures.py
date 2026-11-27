#!/usr/bin/env python3
"""Reproduce manuscript tables and figures with the plan-valid execution gate.

A case contributes its measured DSR/DRQ/BRQ/BSP values only when the run is
completed and ``plan_valid`` is true. Otherwise all four outcomes are set to
zero. Aggregation therefore retains the fixed 648-case denominator per model.

This script consumes the archived ``legacy-v1-report`` leaderboard files, the
historical per-case DRQ files, and the pinned manuscript scenario index. It does
not invoke or rescore rows with the current eleven-metric evaluator.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable


MODEL_SPECS = [
    ("gpt5.4", "GPT-5.4"),
    ("claude-4-6-opus", "Claude-4.6-Opus"),
    ("gemini-3.1-pro", "Gemini-3.1-Pro"),
    ("glm-5-1-fp8", "GLM 5.1"),
    ("qwen3-max", "Qwen3-Max"),
    ("qwen3-32b-instruct-agent-test", "Qwen3-32B-Instruct"),
    ("stream-server-qwen3-32b-thinking", "Qwen3-32B-Thinking"),
    ("stream-server-qwen3-14b-base", "Qwen3-14B-Base"),
    ("stream-server-qwen3-14b-ins", "Qwen3-14B-Instruct"),
    ("stream-server-qwen3-14b-thinking", "Qwen3-14B-Thinking"),
    ("qwen3-8b-base-agent-test", "Qwen3-8B-Base"),
    ("qwen3-8b-instruct-agent-test", "Qwen3-8B-Instruct"),
    ("qwen3-8b-thinking-agent-test", "Qwen3-8B-Thinking"),
    ("qwen3-4b-base-agent-test", "Qwen3-4B-Base"),
    ("qwen3-4b-instruct-agent-test", "Qwen3-4B-Instruct"),
    ("qwen3-4b-thinking-agent-test", "Qwen3-4B-Thinking"),
    ("qwen3-1.7b-base-agent-test", "Qwen3-1.7B-Base"),
    ("qwen3-1.7b-instruct-agent-test", "Qwen3-1.7B-Instruct"),
    ("qwen3-1.7b-thinking-agent-test", "Qwen3-1.7B-Thinking"),
    ("deepseek-v3.2-thinking-agent-test", "DeepSeek-V3.2"),
    ("llama3.1-8b-instruct-agent-test", "Llama-3.1-8B"),
    ("stream-server-deepseek-r1-llama-8b-instruct", "Distilled-Llama-8B"),
]

MODEL_ORDER = [model for model, _ in MODEL_SPECS]
DISPLAY_NAME = dict(MODEL_SPECS)
DISPLAY_ORDER = [label for _, label in MODEL_SPECS]

METRIC_COLUMNS = {
    "DSR": "de_recovery_score",
    "DRQ": "de_ranking_quality",
    "BRQ": "batch_reduction_score",
    "BSP": "bio_preservation_score",
}

SCENARIO_ORDER = [
    "single_workflow_compositional_baseline",
    "single_workflow_batch_aware",
    "single_workflow_missing_mnar",
    "single_workflow_mixed_mnar",
    "batch_correction_focus",
    "batch_correction_confounded",
    "batch_correction_with_missing",
    "paired_coupled_focus",
    "paired_coupled_confounded",
    "paired_coupled_mixed",
]

SCENARIO_LABELS = [
    "Comp.\nbase",
    "Batch\naware",
    "Missing\nMNAR",
    "Mixed\nMNAR",
    "Batch\nfocus",
    "Conf.",
    "Batch +\nmiss.",
    "Proxy\nfocus",
    "Conf.",
    "Proxy\nmixed",
]

# The four standalone Figure 6 panels intentionally preserve the labels and
# axis titles of the originally submitted standalone figures.  Keep this
# contract separate from the more descriptive labels used by the 2x2 audit
# composite above.
FIGURE6_PANEL_XLABELS = [
    "SW\nComp.",
    "SW\nBatch",
    "SW\nMNAR",
    "SW\nMixed",
    "BC\nFocus",
    "BC\nConf.",
    "BC\n+Miss",
    "PC\nFocus",
    "PC\nConf.",
    "PC\nMixed",
]
FIGURE6_PANEL_X_AXIS_TITLE = "Secondary scenarios (grouped by task family)"
FIGURE6_PANEL_Y_AXIS_TITLE = "Models"
FIGURE6_PANEL_MAIN_TITLES = {
    metric: f"{metric} across task families and secondary scenarios"
    for metric in METRIC_COLUMNS
}

PANEL_TITLES = {
    "DSR": "(a)  DSR  ·  Differential set recovery",
    "DRQ": "(b)  DRQ  ·  Differential ranking quality",
    "BRQ": "(c)  BRQ  ·  Batch removal quality",
    "BSP": "(d)  BSP  ·  Biological signal preservation",
}

COLOR_SCALES = {
    "DSR": {"vmin": 0.00, "vcenter": 0.62, "vmax": 0.67, "ticks": [0.00, 0.30, 0.62, 0.64, 0.67]},
    "DRQ": {"vmin": 0.00, "vcenter": 0.73, "vmax": 0.85, "ticks": [0.00, 0.35, 0.73, 0.79, 0.85]},
    "BRQ": {"vmin": 0.00, "vcenter": 0.18, "vmax": 0.55, "ticks": [0.00, 0.09, 0.18, 0.35, 0.55]},
    "BSP": {"vmin": 0.00, "vcenter": 0.60, "vmax": 0.80, "ticks": [0.00, 0.30, 0.60, 0.70, 0.80]},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-metrics",
        type=Path,
        help="Published gated_case_metrics.csv; regenerates tables and figures without private inputs.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="Directory containing the 22 archived legacy leaderboard CSVs.",
    )
    parser.add_argument(
        "--aspect-dir",
        type=Path,
        help="Directory containing the historical per-model DRQ CSVs.",
    )
    parser.add_argument(
        "--scenario-index",
        type=Path,
        help="Pinned manuscript-v1.0.0 scenario_index.csv.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "manuscript_v1_gated",
    )
    args = parser.parse_args()
    raw_inputs = (args.raw_dir, args.aspect_dir, args.scenario_index)
    if args.case_metrics is not None and any(value is not None for value in raw_inputs):
        parser.error("--case-metrics cannot be combined with raw-input arguments")
    if args.case_metrics is None and any(value is None for value in raw_inputs):
        parser.error(
            "provide --case-metrics, or provide all of --raw-dir, --aspect-dir, and --scenario-index"
        )
    return args


def _require_unique(df: pd.DataFrame, keys: list[str], name: str) -> None:
    duplicate_count = int(df.duplicated(keys).sum())
    if duplicate_count:
        raise ValueError(f"{name} has {duplicate_count} duplicate key rows for {keys}")


def load_gated_data(raw_dir: Path, aspect_dir: Path, scenario_index: Path) -> pd.DataFrame:
    raw_frames = []
    raw_usecols = [
        "model_name",
        "dataset_id",
        "plan_valid",
        "run_status",
        "de_recovery_score",
        "batch_reduction_score",
        "bio_preservation_score",
    ]
    for path in sorted(raw_dir.glob("*.csv")):
        match = re.match(r"^leaderboard_\d{8}_\d{6}_(.+)\.csv$", path.name)
        if not match or match.group(1) not in MODEL_ORDER:
            continue
        file_model = match.group(1)
        frame = pd.read_csv(path, usecols=raw_usecols, low_memory=False)
        # The file name is the authoritative run identity. A few rows contain
        # accidental model-name typos (for example 1.8B/1.9B in a 1.7B file).
        frame["model_name"] = file_model
        raw_frames.append(frame)
    if not raw_frames:
        raise FileNotFoundError(f"No selected leaderboard CSV files found in {raw_dir}")
    raw = pd.concat(raw_frames, ignore_index=True)
    _require_unique(raw, ["model_name", "dataset_id"], "leaderboard data")

    aspect_frames = []
    aspect_usecols = ["model_name", "dataset_id", "de_ranking_quality"]
    for model in MODEL_ORDER:
        path = aspect_dir / f"{model}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing aspect file: {path}")
        aspect_frames.append(pd.read_csv(path, usecols=aspect_usecols, low_memory=False))
    aspects = pd.concat(aspect_frames, ignore_index=True)
    _require_unique(aspects, ["model_name", "dataset_id"], "aspect data")

    index = pd.read_csv(scenario_index, low_memory=False)
    index_cols = ["dataset_id", "scenario_type", "task_family", "complexity_tier", "signal_regime"]
    index = index[index_cols]
    _require_unique(index, ["dataset_id"], "scenario index")
    if len(index) != 648:
        raise ValueError(f"Expected 648 scenario-index rows, found {len(index)}")

    # Construct the complete benchmark grid explicitly. A few leaderboard files
    # omit failed rows; those omissions must still occupy a denominator slot and
    # therefore become invalid, zero-scored cases.
    base = pd.MultiIndex.from_product(
        [MODEL_ORDER, index["dataset_id"].tolist()], names=["model_name", "dataset_id"]
    ).to_frame(index=False)
    merged = base.merge(
        raw,
        on=["model_name", "dataset_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    merged["leaderboard_present"] = merged["_merge"].eq("both")
    merged = merged.drop(columns="_merge").merge(
        aspects,
        on=["model_name", "dataset_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    # Some failed/skipped leaderboard rows have no aspect row. They remain in the
    # fixed 648-case denominator and contribute zero to all four outcomes.
    merged["aspect_present"] = merged["_merge"].eq("both")
    merged = merged.drop(columns="_merge").merge(index, on="dataset_id", how="left", validate="many_to_one")

    counts = merged.groupby("model_name")["dataset_id"].nunique().reindex(MODEL_ORDER)
    bad_counts = counts[counts != 648]
    if not bad_counts.empty:
        raise ValueError(f"Every model must have 648 cases; found {bad_counts.to_dict()}")

    plan_valid = merged["plan_valid"].astype(str).str.strip().str.lower().eq("true")
    completed = merged["run_status"].astype(str).str.strip().str.lower().eq("completed")
    merged["gate_valid"] = plan_valid & completed
    merged["model_display"] = merged["model_name"].map(DISPLAY_NAME)

    for short, source in METRIC_COLUMNS.items():
        values = pd.to_numeric(merged[source], errors="coerce").fillna(0.0)
        merged[f"{short}_ungated"] = values
        merged[short] = values.where(merged["gate_valid"], 0.0)

    return merged


def load_published_gated_data(path: Path) -> pd.DataFrame:
    """Validate and load the self-contained public model-case grid."""
    frame = pd.read_csv(path, low_memory=False)
    ungated_columns = [f"{metric}_ungated" for metric in METRIC_COLUMNS]
    required = {
        "model_name",
        "model_display",
        "dataset_id",
        "scenario_type",
        "task_family",
        "complexity_tier",
        "signal_regime",
        "plan_valid",
        "run_status",
        "leaderboard_present",
        "aspect_present",
        "gate_valid",
        *METRIC_COLUMNS,
        *ungated_columns,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Published case metrics are missing columns: {missing}")
    _require_unique(frame, ["model_name", "dataset_id"], "published case metrics")
    if len(frame) != len(MODEL_ORDER) * 648 or set(frame["model_name"]) != set(MODEL_ORDER):
        raise ValueError("Published case metrics must contain the complete 22-by-648 grid")
    counts = frame.groupby("model_name")["dataset_id"].nunique()
    if not counts.eq(648).all():
        raise ValueError(f"Every published model must have 648 cases; found {counts.to_dict()}")

    expected_gate = (
        frame["plan_valid"].astype(str).str.strip().str.lower().eq("true")
        & frame["run_status"].astype(str).str.strip().str.lower().eq("completed")
    )
    recorded_gate = frame["gate_valid"].astype(str).str.strip().str.lower().eq("true")
    if not recorded_gate.equals(expected_gate):
        raise ValueError("Published gate_valid values do not match plan_valid and run_status")
    frame["gate_valid"] = recorded_gate

    for metric in METRIC_COLUMNS:
        ungated = pd.to_numeric(frame[f"{metric}_ungated"], errors="raise").fillna(0.0)
        gated = pd.to_numeric(frame[metric], errors="raise").fillna(0.0)
        expected = ungated.where(recorded_gate, 0.0)
        if not np.allclose(gated, expected, rtol=0, atol=5e-10):
            raise ValueError(f"Published {metric} values do not match the recorded gate")
        frame[f"{metric}_ungated"] = ungated
        frame[metric] = gated
    return frame


def export_tables(df: pd.DataFrame, outdir: Path) -> None:
    order = pd.CategoricalDtype(MODEL_ORDER, ordered=True)
    table3 = df.groupby("model_name", as_index=False)[list(METRIC_COLUMNS)].mean()
    table3["model_name"] = table3["model_name"].astype(order)
    table3 = table3.sort_values("model_name")
    table3.insert(1, "model_display", table3["model_name"].astype(str).map(DISPLAY_NAME))
    table3.to_csv(
        outdir / "table3_gated_values.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.9f",
        lineterminator="\n",
    )

    signal_order = pd.CategoricalDtype(
        ["absent_or_weak", "moderate", "strong_or_confounded"], ordered=True
    )
    table4 = df.groupby("signal_regime", as_index=False)[list(METRIC_COLUMNS)].mean()
    table4["signal_regime"] = table4["signal_regime"].astype(signal_order)
    table4 = table4.sort_values("signal_regime")
    table4.to_csv(
        outdir / "table4_gated_values.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.9f",
        lineterminator="\n",
    )

    audit = (
        df.groupby(["model_name", "model_display"], as_index=False)
        .agg(
            valid_cases=("gate_valid", "sum"),
            total_cases=("dataset_id", "size"),
            BSP_ungated=("BSP_ungated", "mean"),
            BSP_gated=("BSP", "mean"),
        )
    )
    audit["valid_rate"] = audit["valid_cases"] / audit["total_cases"]
    audit["BSP_change"] = audit["BSP_gated"] - audit["BSP_ungated"]
    audit["model_name"] = audit["model_name"].astype(order)
    audit.sort_values("model_name").to_csv(
        outdir / "gate_audit_summary.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.9f",
        lineterminator="\n",
    )


def figure6_values(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    values = (
        df.groupby(["model_name", "model_display", "scenario_type"], as_index=False)[list(METRIC_COLUMNS)]
        .mean()
    )
    ungated_bsp = (
        df.groupby(["model_name", "model_display", "scenario_type"], as_index=False)["BSP_ungated"]
        .mean()
    )
    values = values.merge(
        ungated_bsp,
        on=["model_name", "model_display", "scenario_type"],
        how="left",
        validate="one_to_one",
    )
    values["BSP_changed"] = (values["BSP"] - values["BSP_ungated"]).abs() > 1e-12
    values.to_csv(
        outdir / "figure6_gated_values.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.9f",
        lineterminator="\n",
    )
    return values


def _figure6_matrix(values: pd.DataFrame, metric: str) -> np.ndarray:
    matrix = values.pivot(index="model_display", columns="scenario_type", values=metric)
    matrix = matrix.reindex(index=DISPLAY_ORDER, columns=SCENARIO_ORDER)
    if matrix.isna().any().any():
        raise ValueError(f"Figure 6 matrix for {metric} contains missing cells")
    return matrix.to_numpy()


def plot_figure6(values: pd.DataFrame, outdir: Path, annotated: bool) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelcolor": "#1f2937",
            "text.color": "#1f2937",
            "xtick.color": "#1f2937",
            "ytick.color": "#1f2937",
            "axes.edgecolor": "#6b7280",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(18, 14.3), constrained_layout=False)
    fig.subplots_adjust(left=0.13, right=0.94, top=0.94, bottom=0.085, wspace=0.20, hspace=0.34)

    for panel_index, (ax, metric) in enumerate(zip(axes.flat, METRIC_COLUMNS)):
        matrix = _figure6_matrix(values, metric)
        scale = COLOR_SCALES[metric]
        norm = TwoSlopeNorm(vmin=scale["vmin"], vcenter=scale["vcenter"], vmax=scale["vmax"])
        image = ax.imshow(matrix, aspect="auto", cmap="RdBu", norm=norm, interpolation="nearest")

        ax.set_title(PANEL_TITLES[metric], loc="left", fontweight="bold", pad=48)
        ax.set_xticks(np.arange(len(SCENARIO_LABELS)), SCENARIO_LABELS)
        ax.tick_params(axis="x", labelsize=10, length=0, pad=5)
        ax.set_yticks(np.arange(len(DISPLAY_ORDER)))
        if panel_index % 2 == 0:
            ax.set_yticklabels(DISPLAY_ORDER, fontsize=10)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0, pad=5)

        for boundary in (3.5, 6.5):
            ax.axvline(boundary, color="white", linewidth=2.0)
        for boundary in (4.5, 18.5):
            ax.axhline(boundary, color="white", linewidth=1.6)

        group_specs = [(0, 3, "Standard workflow"), (4, 6, "Batch-sensitive"), (7, 9, "Dependence proxy")]
        for start, end, label in group_specs:
            center = (start + end) / 2
            ax.text(
                center,
                1.024,
                label,
                ha="center",
                va="bottom",
                fontsize=11,
                transform=ax.get_xaxis_transform(),
            )

        if annotated:
            for row in range(matrix.shape[0]):
                for col in range(matrix.shape[1]):
                    value = matrix[row, col]
                    color = "white" if abs(norm(value) - 0.5) > 0.25 else "#111827"
                    effects = None
                    text_artist = ax.text(
                        col,
                        row,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=5.0,
                        fontweight="semibold",
                        color=color,
                    )
                    if effects:
                        text_artist.set_path_effects(effects)

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3.5%", pad=0.18)
        colorbar = fig.colorbar(image, cax=cax, ticks=scale["ticks"])
        colorbar.ax.tick_params(labelsize=10)
        tick_labels = colorbar.ax.get_yticklabels()
        center_index = scale["ticks"].index(scale["vcenter"])
        if center_index < len(tick_labels):
            tick_labels[center_index].set_fontweight("bold")

    footer = "Color scales are asymmetric. Bold ticks mark the color midpoints."
    if annotated:
        footer += " Cell labels are model-by-scenario means after gating."
    fig.text(0.52, 0.035, footer, ha="center", fontsize=10.5)

    suffix = "_annotated" if annotated else ""
    fig.savefig(outdir / f"figure6_gated{suffix}.png", dpi=300, bbox_inches="tight", facecolor="white")
    try:
        fig.savefig(outdir / f"figure6_gated{suffix}.pdf", bbox_inches="tight", facecolor="white")
    except PermissionError:
        fig.savefig(outdir / f"figure6_gated{suffix}_no_red.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figure6_panels(values: pd.DataFrame, outdir: Path) -> None:
    """Export annotated panels while preserving the original standalone layout."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 13,
            "axes.titlesize": 30,
            "axes.labelcolor": "#000000",
            "text.color": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.edgecolor": "#6b7280",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    stems = {
        "DSR": "figure6a_dsr",
        "DRQ": "figure6b_drq",
        "BRQ": "figure6c_brq",
        "BSP": "figure6d_bsp",
    }

    for metric in METRIC_COLUMNS:
        matrix = _figure6_matrix(values, metric)
        scale = COLOR_SCALES[metric]
        norm = TwoSlopeNorm(vmin=scale["vmin"], vcenter=scale["vcenter"], vmax=scale["vmax"])
        # The standalone panels are deliberately taller than the submitted
        # originals so that 22 model rows remain legible at journal width.
        fig, ax = plt.subplots(figsize=(17.2, 13.2))
        fig.subplots_adjust(left=0.21, right=0.895, top=0.925, bottom=0.145)
        image = ax.imshow(matrix, aspect="auto", cmap="RdBu", norm=norm, interpolation="nearest")

        ax.set_title(FIGURE6_PANEL_MAIN_TITLES[metric], pad=18, fontweight="normal")
        ax.set_xticks(np.arange(len(FIGURE6_PANEL_XLABELS)), FIGURE6_PANEL_XLABELS)
        ax.tick_params(axis="x", labelsize=18, length=6, width=1.2, pad=9)
        ax.set_yticks(np.arange(len(DISPLAY_ORDER)), DISPLAY_ORDER)
        ax.tick_params(axis="y", labelsize=18, length=6, width=1.2, pad=8)
        ax.set_xlabel(FIGURE6_PANEL_X_AXIS_TITLE, fontsize=23, labelpad=16)
        ax.set_ylabel(FIGURE6_PANEL_Y_AXIS_TITLE, fontsize=24, labelpad=18)

        for boundary in (3.5, 6.5):
            ax.axvline(boundary, color="#111111", linewidth=1.8)

        # Match the original heatmaps' fine white cell grid.
        ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
        ax.tick_params(which="minor", bottom=False, left=False)

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                color = "white" if abs(norm(value) - 0.5) > 0.25 else "#111827"
                ax.text(
                    col,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=11.5,
                    fontweight="normal",
                    color=color,
                )

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="2.8%", pad=0.28)
        colorbar = fig.colorbar(image, cax=cax, ticks=scale["ticks"])
        colorbar.ax.tick_params(labelsize=17, length=5, width=1.1)
        colorbar.set_label(metric, fontsize=22, labelpad=16)

        stem = stems[metric]
        fig.savefig(outdir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)


def figure7_values(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    model_values = (
        df.groupby(["model_name", "model_display", "complexity_tier"], as_index=False)[list(METRIC_COLUMNS)]
        .mean()
    )
    model_values.to_csv(
        outdir / "figure7_gated_model_values.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.9f",
        lineterminator="\n",
    )

    long = model_values.melt(
        id_vars=["model_name", "model_display", "complexity_tier"],
        value_vars=list(METRIC_COLUMNS),
        var_name="metric",
        value_name="score",
    )
    summary = (
        long.groupby(["metric", "complexity_tier"], as_index=False)
        .agg(model_mean=("score", "mean"), model_min=("score", "min"), model_max=("score", "max"))
    )
    summary.to_csv(
        outdir / "figure7_gated_summary.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.9f",
        lineterminator="\n",
    )
    return summary


def plot_figure7(summary: pd.DataFrame, outdir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelcolor": "#1f2937",
            "text.color": "#1f2937",
            "xtick.color": "#1f2937",
            "ytick.color": "#1f2937",
        }
    )
    metrics = ["DSR", "DRQ", "BRQ", "BSP"]
    tiers = ["simple", "moderate", "hard"]
    tier_labels = {"simple": "Simple", "moderate": "Moderate", "hard": "Hard"}
    colors = {"simple": "#4c78a8", "moderate": "#f28e2b", "hard": "#59a14f"}
    centers = np.array([0.0, 4.8, 9.6, 14.4])
    offsets = np.array([-1.0, 0.0, 1.0])

    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)

    all_positions = []
    all_tier_labels = []
    for metric_index, metric in enumerate(metrics):
        means = []
        positions = centers[metric_index] + offsets
        for tier_index, tier in enumerate(tiers):
            row = summary[(summary["metric"] == metric) & (summary["complexity_tier"] == tier)]
            if len(row) != 1:
                raise ValueError(f"Missing Figure 7 summary row for {metric}/{tier}")
            row = row.iloc[0]
            low, high, mean = row["model_min"], row["model_max"], row["model_mean"]
            ax.bar(
                positions[tier_index],
                high - low,
                bottom=low,
                width=0.72,
                color=colors[tier],
                alpha=0.34,
                edgecolor=colors[tier],
                linewidth=0.8,
                zorder=1,
            )
            means.append(mean)
            label_color = "#111827"
            ax.text(
                positions[tier_index],
                mean + (0.022 if metric != "BRQ" else 0.015),
                f"{mean:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="normal",
                color=label_color,
                zorder=4,
            )
        ax.plot(
            positions,
            means,
            color="#111827",
            linewidth=1.25,
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor="#111827",
            zorder=3,
        )
        ax.text(centers[metric_index], -0.125, metric, ha="center", va="top", transform=ax.get_xaxis_transform())
        all_positions.extend(positions.tolist())
        all_tier_labels.extend([tier_labels[tier] for tier in tiers])
        if metric_index < len(metrics) - 1:
            ax.axvline((centers[metric_index] + centers[metric_index + 1]) / 2, color="#d1d5db", linewidth=0.8)

    ax.set_xticks(all_positions, all_tier_labels, fontsize=8.3)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlim(centers[0] - 1.6, centers[-1] + 1.6)

    handles = [
        Patch(facecolor=colors[tier], edgecolor=colors[tier], alpha=0.34, label=f"{tier_labels[tier]} range")
        for tier in tiers
    ]
    handles.append(
        plt.Line2D([0], [0], color="#111827", marker="o", markerfacecolor="white", markersize=4, label="Mean trend")
    )
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.98, bottom=0.30)
    fig.savefig(outdir / "figure7_gated.png", dpi=300, bbox_inches="tight", facecolor="white")
    try:
        fig.savefig(outdir / "figure7_gated.pdf", bbox_inches="tight", facecolor="white")
    except PermissionError:
        pass
    fig.savefig(outdir / "figure7.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / "figure7.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def validate_expected_results(df: pd.DataFrame) -> None:
    table3 = df.groupby("model_name")[list(METRIC_COLUMNS)].mean()
    expected = {
        ("qwen3-1.7b-base-agent-test", "BSP"): 0.122390,
        ("qwen3-1.7b-instruct-agent-test", "BSP"): 0.153526,
        ("qwen3-1.7b-thinking-agent-test", "BSP"): 0.284525,
        ("qwen3-8b-thinking-agent-test", "BSP"): 0.689719,
        ("qwen3-4b-instruct-agent-test", "BRQ"): 0.266392,
    }
    for (model, metric), target in expected.items():
        actual = float(table3.loc[model, metric])
        if not math.isclose(actual, target, abs_tol=7e-7):
            raise AssertionError(f"Unexpected {model}/{metric}: {actual:.9f} != {target:.9f}")

    grand = df[list(METRIC_COLUMNS)].mean()
    expected_grand = {"DSR": 0.564314, "DRQ": 0.666296, "BRQ": 0.230883, "BSP": 0.601012}
    for metric, target in expected_grand.items():
        if not math.isclose(float(grand[metric]), target, abs_tol=7e-7):
            raise AssertionError(f"Unexpected grand mean {metric}: {grand[metric]:.9f} != {target:.9f}")


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.case_metrics is not None:
        data = load_published_gated_data(args.case_metrics)
    else:
        data = load_gated_data(args.raw_dir, args.aspect_dir, args.scenario_index)
    validate_expected_results(data)
    export_tables(data, args.outdir)
    figure6 = figure6_values(data, args.outdir)
    plot_figure6(figure6, args.outdir, annotated=False)
    plot_figure6(figure6, args.outdir, annotated=True)
    plot_figure6_panels(figure6, args.outdir)
    figure7 = figure7_values(data, args.outdir)
    plot_figure7(figure7, args.outdir)
    data[
        [
            "model_name",
            "model_display",
            "dataset_id",
            "scenario_type",
            "task_family",
            "complexity_tier",
            "signal_regime",
            "plan_valid",
            "run_status",
            "leaderboard_present",
            "aspect_present",
            "gate_valid",
            *[f"{metric}_ungated" for metric in METRIC_COLUMNS],
            *METRIC_COLUMNS,
        ]
    ].to_csv(
        args.outdir / "gated_case_metrics.csv",
        index=False,
        encoding="utf-8-sig",
        # Preserve sufficient source precision for byte-identical regeneration
        # of the nine-decimal aggregate tables on every platform.
        float_format="%.15g",
        lineterminator="\n",
    )
    print(f"Generated gated figures and audit tables in {args.outdir}")


if __name__ == "__main__":
    main()
