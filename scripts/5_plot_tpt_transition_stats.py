#!/usr/bin/env python3
"""Plot experiment 8: TPT prediction and loss transition proportions."""

from __future__ import annotations

# Output path helpers are embedded to keep this replot bundle standalone.
"""Shared output contract; inputs and experiment statistics are unaffected.

Plot entrypoints embed these small helpers so saved plotting code stays portable.
"""
from publication_style import (PUBLICATION_DEFAULTS, publication_config,
                               save_publication_figure, copy_plot_asset)

from pathlib import Path

CATEGORIES = frozenset({'metadata', 'logs', 'metrics', 'reports', 'predictions',
                        'checkpoints', 'plots', 'cache'})


def artifact_path(path):
    """Classify an artifact at its owning scope, without creating directories."""
    import os
    path = Path(path)
    # An already-running legacy scheduler can still launch new child processes.
    # Its worker CLI explicitly sets this mode until that execution is closed.
    if os.environ.get('TTA_OUTPUT_LAYOUT') == 'legacy':
        return path
    if path.parent.name in CATEGORIES:
        return path
    # Bundles and retained arrays are already owned by their purpose directory.
    if any(part in CATEGORIES for part in path.parent.parts):
        return path
    name = path.name
    if name.endswith('.log'):
        category = 'logs'
    elif name in {'report.md', 'summary.md', 'overview.md'}:
        category = 'reports'
    elif name in {'probe_state.pt', 'probe_state.pt.tmp'}:
        category = 'checkpoints'
    elif (name.startswith(('sample_', 'target_sample_', 'ce_probe_gradient_', 'ce_probe_right_'))
          or name in {'initial_context.npy', 'adapted_contexts.npy', 'adapted_context_samples.jsonl',
                      'ce_probe_sample_records.json'}):
        category = 'predictions'
    elif (name.endswith(('.yaml', '.yml')) or 'config' in name or 'manifest' in name
          or path.stem.upper() == path.stem or name in {'provenance.json', 'task_assignments.json',
              'task_plan.json', 'task_results.json', 'task_result.json', 'delta_energy_rebuild.json',
              'audit_checks.json', 'migration_report.json', 'delta_direction_audit.json'}):
        category = 'metadata'
    else:
        category = 'metrics'
    return path.parent / category / name


def writable(path):
    """Prepare only the directory needed by this particular writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_artifact(path):
    """Read a categorized result or an explicitly flat, movable plot bundle."""
    path = Path(path)
    canonical = artifact_path(path)
    return canonical if canonical.is_file() else path


def artifact_scope(path):
    """Return the owning task/summary rather than its category directory."""
    path = Path(path)
    return path.parent if path.name in CATEGORIES - {'plots'} else path


def task_seed_root(seed_root, task):
    """Convert a scheduler's seed handle into combination/seed ownership."""
    seed_root = Path(seed_root)
    return seed_root.parent / task / seed_root.name


def task_artifacts(root, filename):
    """Discover task records in the current layout or explicit legacy layout.

    Never include plot snapshots, summaries, or derived recovery copies.
    """
    root = Path(root)
    current = [p for p in root.rglob(filename)
               if p.parent.name == 'metadata' and p.parent.parent.name.startswith('seed_')
               and not any(x in {'partial_summary', 'original_view_summary', 'summary', 'plots', '.plot_history'}
                           for x in p.relative_to(root).parts)]
    legacy = list(root.glob('seed_*/*/' + filename))
    return sorted(set(current + legacy))


def new_execution(parent):
    """Allocate a fresh execution; never replace an earlier run implicitly."""
    from datetime import datetime
    path = Path(parent) / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    path.mkdir(parents=True, exist_ok=False)
    return path


def latest_execution(parent):
    """Choose the most recently modified saved execution, including legacy runs."""
    parent = Path(parent)
    runs = [p for p in parent.glob('run_*') if (p / 'summary/metrics').is_dir()]
    if not runs:
        return parent  # Explicit flat historical inputs remain readable.
    return max(runs, key=lambda p: p.stat().st_mtime_ns)


import argparse
import csv
import math
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tpt-matplotlib-cache")
)

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Circle, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG: dict[str, Any] = {"publication": dict(PUBLICATION_DEFAULTS),
    "enabled": True,
    "data": {
        "evaluation_config": "../evaluation/5_tpt_transition_stats.yaml",
        "accuracy": None,
        "loss": None,
        "statistics": None,
        "source": {},
    },
    "figure": {
        "figsize": [8.8, 5.2],
        "wide_figsize": [18.0, 6.4],
        "heatmap_figsize": [9.0, 8.0],
        "dpi": 300,
        "transparent": True,
    },
    "bars": {
        "width": 0.68,
        "group_width": 0.8,
        "face_alpha": 0.52,
        "edge_alpha": 0.95,
        "edge_width": 2.0,
        "value_labels": True,
        "value_format": "{:.1f}%",
        "value_fontsize": 9.0,
        "grouped_value_fontsize": 8.0,
    },
    "errorbar": {
        "enabled": True,
        "color": "#283236",
        "alpha": 0.82,
        "linewidth": 1.1,
        "capsize": 3.5,
    },
    "axis": {
        "ylabel": "Samples (%)",
        "ylim": [0, 105],
        "grid": True,
        "grid_color": "#DCE3E5",
        "grid_alpha": 0.8,
        "tick_rotation": 0,
    },
    "spines": {"linewidth": 2.5, "color": "#283236"},
    "colors": {
        "accuracy": ["#9BBEC0", "#971B49", "#80587E", "#4C79A2"],
        "loss": ["#9BBEC0", "#971B49", "#CC95A1", "#971B49", "#9BBEC0", "#7FB1B1", "#971B49", "#9BBEC0", "#999999"],
        "direction": ["#971B49", "#9BBEC0", "#999999"],
        "rates": ["#9BBEC0", "#971B49", "#4C79A2"],
    },
    "heatmap": {"low_color": "#FFFFFF", "high_color": "#004E51", "na_color": "#E8E8E8",
                "vmin": 0, "vmax": 100, "annotation_fontsize": 10, "value_format": "{:.1f}%"},
    "legend": {"enabled": True, "loc": "upper center", "bbox_to_anchor": [0.5, -0.16], "ncol": 4, "fontsize": 10},
    "annotations": {
        "accuracy": {
            "enabled": True,
            "offset_points": 20.0,
            "marker_size": 18.0,
            "symbol_linewidth": 2.4,
            "symbol_color": "#FFFFFF",
            "cross_color": "#971B49",
            "check_color": "#004E51",
            "transitions": {
                "correct_to_wrong": "cross",
                "wrong_to_correct": "check",
            },
        },
        "loss": {
            "enabled": True,
            "offset_points": 20.0,
            "marker_size": 18.0,
            "symbol_linewidth": 2.4,
            "symbol_color": "#FFFFFF",
            "cross_color": "#971B49",
            "check_color": "#004E51",
            "transitions": {
                "entropy_down_ce_down": "check",
                "entropy_down_ce_up": "cross",
            },
        },
    },
    "titles": {
        "accuracy": "Prediction Correctness Transitions",
        "loss": "Joint EM / CE Changes (All Samples)",
        "rates": "Correction, Damage and Net Accuracy Gain",
        "em": "EM Changes (All Samples)", "ce": "CE Changes (All Samples)",
        "em_by_transition": "EM Changes Within Prediction Transitions",
        "ce_by_transition": "CE Changes Within Prediction Transitions",
        "cross_within": "Joint EM / CE Changes Within Prediction Transitions",
        "cross_overall": "Joint EM / CE Changes Across All Samples",
    },
    "output": {"directory": None, "pdf": True},
}


def figure_output_path(path: Path) -> Path:
    """Keep PNG/PDF in sibling format folders, including portable redraw bundles."""
    path = Path(path)
    root = path.parent.parent if path.parent.name in {"png", "pdf"} else path.parent
    destination = root / path.suffix.lower().lstrip(".") / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve_relative(value: str | Path, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


@publication_config
def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Plot config does not exist: {path}")
    with path.open(encoding="utf-8") as stream:
        override = yaml.safe_load(stream) or {}
    if not isinstance(override, dict):
        raise ValueError("Plot config must contain a YAML mapping")
    unknown = set(override) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown plot config keys: {', '.join(sorted(unknown))}")
    config = deep_merge(DEFAULT_CONFIG, override)
    if not isinstance(config["enabled"], bool):
        raise ValueError("enabled must be true or false")
    if (not isinstance(config["figure"]["figsize"], list) or
            len(config["figure"]["figsize"]) != 2 or
            any(float(value) <= 0 for value in config["figure"]["figsize"])):
        raise ValueError("figure.figsize must contain two positive values")
    ylim = config["axis"]["ylim"]
    if (not isinstance(ylim, list) or len(ylim) != 2 or
            float(ylim[0]) >= float(ylim[1])):
        raise ValueError("axis.ylim must contain increasing values")
    for palette in config["colors"].values():
        if not isinstance(palette, list) or not palette:
            raise ValueError("Each colors palette must contain colors")
        for color in palette:
            mcolors.to_rgba(color)
    for key in ("face_alpha", "edge_alpha"):
        value = float(config["bars"][key])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"bars.{key} must be between 0 and 1")
    error_alpha = float(config["errorbar"]["alpha"])
    if not 0.0 <= error_alpha <= 1.0:
        raise ValueError("errorbar.alpha must be between 0 and 1")
    for kind, annotation in config["annotations"].items():
        if float(annotation["marker_size"]) <= 0:
            raise ValueError(f"annotations.{kind}.marker_size must be positive")
        if float(annotation["symbol_linewidth"]) <= 0:
            raise ValueError(f"annotations.{kind}.symbol_linewidth must be positive")
        for key in ("symbol_color", "cross_color", "check_color"):
            mcolors.to_rgba(annotation[key])
        invalid_markers = set(annotation["transitions"].values()) - {"cross", "check"}
        if invalid_markers:
            raise ValueError(
                f"annotations.{kind}.transitions supports only 'cross' and 'check'"
            )
    return config


def infer_latest_run(config: dict[str, Any], config_path: Path) -> Path:
    evaluation_value = config["data"]["evaluation_config"]
    if evaluation_value is None:
        raise ValueError("data.evaluation_config is required when data paths are omitted")
    evaluation_path = resolve_relative(evaluation_value, config_path.parent)
    with evaluation_path.open(encoding="utf-8") as stream:
        evaluation = yaml.safe_load(stream) or {}
    output_root = Path(evaluation["output_root"])
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    idea = evaluation.get("idea")
    if idea:
        output_root = output_root / f"idea_{'_'.join(str(idea).split())}"
    completed = sorted(
        path for path in output_root.glob("run_*")
        if (artifact_path(path / "COMPLETED.json")).is_file()
    )
    if not completed:
        raise FileNotFoundError(f"No completed run found under {output_root}")
    return completed[-1]


def infer_paths(
    config: dict[str, Any], config_path: Path
) -> tuple[Path, Path, Path]:
    accuracy_value = config["data"]["accuracy"]
    loss_value = config["data"]["loss"]
    if (accuracy_value is None) != (loss_value is None):
        raise ValueError("data.accuracy and data.loss must be set together")
    if accuracy_value is not None:
        output_value = config["output"]["directory"]
        output_dir = (
            resolve_relative(output_value, config_path.parent)
            if output_value is not None else config_path.parent
        )
        return (
            resolve_relative(accuracy_value, config_path.parent),
            resolve_relative(loss_value, config_path.parent),
            output_dir,
        )
    summary = infer_latest_run(config, config_path) / "summary"
    return (
        artifact_path(summary / "accuracy_transition_plot_data.csv"),
        artifact_path(summary / "loss_transition_plot_data.csv"),
        summary / "plots",
    )


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Plot data does not exist: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No plot rows found in {path}")
    required = {
        "model", "dataset", "learning_rate", "transition", "label", "order",
        "proportion_percent", "proportion_percent_std", "num_seeds", "total_count", "total_samples",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    for row_number, row in enumerate(rows, start=2):
        row["learning_rate"] = float(row["learning_rate"])
        row["order"] = int(row["order"])
        row["proportion_percent"] = float(row["proportion_percent"])
        std = row["proportion_percent_std"]
        row["proportion_percent_std"] = None if std in {"", "None", "null"} else float(std)
        row["num_seeds"] = int(row["num_seeds"])
        for field in ("learning_rate", "proportion_percent"):
            if not math.isfinite(row[field]):
                raise ValueError(f"Non-finite {field} at {path}:{row_number}")
    seen = set()
    for row in rows:
        key = (row["model"], row["dataset"], row["learning_rate"], row["transition"])
        if key in seen:
            raise ValueError(f"Duplicate transition in {path}: {key}")
        seen.add(key)
    return rows


def configure_style(config: dict[str, Any]) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def group_slug(model: str, dataset: str, learning_rate: float) -> str:
    rate = f"{learning_rate:.12g}".replace("-", "m").replace(".", "p")
    model_slug = "".join(char.lower() if char.isalnum() else "-" for char in model).strip("-")
    return f"{model_slug}__{dataset}__lr_{rate}"


def save_figure(figure, base: Path, config: dict[str, Any]) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = [figure_output_path(base.with_suffix(".png"))]
    save_publication_figure(
        figure, paths[0], dpi=config["figure"]["dpi"], bbox_inches="tight",
        transparent=config["figure"]["transparent"],
     config=config)
    if config["output"]["pdf"]:
        paths.append(figure_output_path(base.with_suffix(".pdf")))
        save_publication_figure(figure, paths[-1], bbox_inches="tight", config=config)
    plt.close(figure)
    return paths


def transition_marker(marker_type: str, config: dict[str, Any]) -> DrawingArea:
    size = float(config["marker_size"])
    linewidth = float(config["symbol_linewidth"])
    symbol_color = config["symbol_color"]
    drawing = DrawingArea(size, size, 0, 0)
    if marker_type == "cross":
        drawing.add_artist(Circle(
            (size / 2, size / 2), size * 0.47,
            facecolor=config["cross_color"], edgecolor="none",
        ))
        start, end = size * 0.30, size * 0.70
        for x_values, y_values in (
            ([start, end], [start, end]),
            ([start, end], [end, start]),
        ):
            drawing.add_artist(Line2D(
                x_values, y_values, color=symbol_color, linewidth=linewidth,
                solid_capstyle="round",
            ))
    else:
        inset = size * 0.04
        drawing.add_artist(FancyBboxPatch(
            (inset, inset), size - 2 * inset, size - 2 * inset,
            boxstyle=f"round,pad=0,rounding_size={size * 0.16}",
            facecolor=config["check_color"], edgecolor="none",
        ))
        drawing.add_artist(Line2D(
            [size * 0.24, size * 0.43, size * 0.77],
            [size * 0.51, size * 0.31, size * 0.70],
            color=symbol_color, linewidth=linewidth,
            solid_capstyle="round", solid_joinstyle="round",
        ))
    return drawing


def add_transition_annotations(
    axis, bars, rows: list[dict[str, Any]], annotation: dict[str, Any]
) -> None:
    if not annotation["enabled"]:
        return
    transitions = annotation["transitions"]
    for bar, row in zip(bars, rows):
        marker_type = transitions.get(row["transition"])
        if marker_type is None:
            continue
        marker = transition_marker(marker_type, annotation)
        artist = AnnotationBbox(
            marker,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xybox=(0, annotation["offset_points"]),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(0.5, 0.0),
            frameon=False,
            pad=0,
            zorder=6,
        )
        axis.add_artist(artist)


def plot_group(
    rows: list[dict[str, Any]],
    kind: str,
    output_dir: Path,
    config: dict[str, Any],
) -> list[Path]:
    rows = sorted(rows, key=lambda row: row["order"])
    model = rows[0]["model"]
    dataset = rows[0]["dataset"]
    learning_rate = rows[0]["learning_rate"]
    values = np.asarray([row["proportion_percent"] for row in rows], dtype=float)
    std_values = [row["proportion_percent_std"] for row in rows]
    errors = None
    if config["errorbar"]["enabled"] and any(value is not None for value in std_values):
        errors = np.asarray([0.0 if value is None else value for value in std_values], dtype=float)

    figure, axis = plt.subplots(figsize=config["figure"]["wide_figsize" if kind == "loss" else "figsize"])
    x = np.arange(len(rows), dtype=float)
    palette = config["colors"][kind][:len(rows)]
    if len(palette) < len(rows):
        raise ValueError(f"Not enough colors for {kind}")
    bars = axis.bar(
        x,
        values,
        width=config["bars"]["width"],
        color=[
            mcolors.to_rgba(color, config["bars"]["face_alpha"])
            for color in palette
        ],
        edgecolor=[
            mcolors.to_rgba(color, config["bars"]["edge_alpha"])
            for color in palette
        ],
        linewidth=config["bars"]["edge_width"],
        yerr=errors,
        error_kw={
            "ecolor": mcolors.to_rgba(
                config["errorbar"]["color"], config["errorbar"]["alpha"]
            ),
            "elinewidth": config["errorbar"]["linewidth"],
            "capsize": config["errorbar"]["capsize"],
        },
        zorder=3,
    )
    labels = [row["label"] for row in rows]
    if kind == "loss":
        labels = [label.replace(" / ", "\n") for label in labels]
    axis.set_xticks(x, labels, rotation=config["axis"]["tick_rotation"])
    axis.set_ylabel(config["axis"]["ylabel"])
    axis.set_ylim(*config["axis"]["ylim"])
    axis.set_title(
        f"{config['titles'][kind]}\n{model} / {dataset} / LR={learning_rate:g}"
    )
    if config["axis"]["grid"]:
        axis.grid(
            axis="y", color=config["axis"]["grid_color"],
            alpha=config["axis"]["grid_alpha"], linestyle="--", linewidth=0.8, zorder=0,
        )
    for spine in axis.spines.values():
        spine.set_linewidth(config["spines"]["linewidth"])
        spine.set_color(config["spines"]["color"])
    if config["bars"]["value_labels"]:
        for bar, value in zip(bars, values):
            axis.annotate(
                config["bars"]["value_format"].format(value),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom", fontsize=config["bars"]["value_fontsize"],
            )
    annotation = config["annotations"].get(kind)
    if annotation is not None:
        add_transition_annotations(axis, bars, rows, annotation)
    figure.tight_layout()
    return save_figure(figure, output_dir / f"{kind}_transitions", config)


PREDICTION_GROUPS = ("correct_to_correct", "correct_to_wrong", "wrong_to_wrong", "wrong_to_correct")
DIRECTIONS = ("up", "down", "equal")
JOINT_STATES = ("entropy_up_ce_down", "entropy_up_ce_up", "entropy_up_ce_equal",
                "entropy_down_ce_up", "entropy_down_ce_down", "entropy_down_ce_equal",
                "entropy_equal_ce_up", "entropy_equal_ce_down", "entropy_equal_ce_equal")
CHARTS = ("rates", "em", "ce", "em_by_transition", "ce_by_transition", "cross_within", "cross_overall")


def display_label(value: str) -> str:
    if value in PREDICTION_GROUPS:
        return value.replace("_to_", " -> ").replace("_", " ").title()
    if value in JOINT_STATES:
        return value.replace("entropy_", "EM ").replace("_ce_", "\nCE ")
    return value.capitalize() if value in DIRECTIONS else value


def read_statistics_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No statistics in {path}")
    seen = set()
    for row in rows:
        row["learning_rate"] = float(row["learning_rate"])
        for field in ("count", "denominator", "total_samples", "num_seeds"):
            row[field] = int(row[field])
        raw = row["proportion_percent"]
        value = None if raw in {"", "None", "null"} else float(raw)
        row["proportion_percent"] = value
        if value is not None and not math.isfinite(value):
            raise ValueError(f"Nonfinite percentage in {path}")
        denominator = row["denominator"]
        if denominator < 0 or (row["count"] < 0 and row["category"] != "Net accuracy gain"):
            raise ValueError(f"Invalid count or denominator in {path}")
        expected = 100 * row["count"] / denominator if denominator else None
        if (expected is None) != (value is None) or (value is not None and not math.isclose(value, expected, abs_tol=1e-10)):
            raise ValueError(f"Percentage does not match count / denominator in {path}")
        key = tuple(row[k] for k in ("model", "dataset", "learning_rate", "chart", "category", "series"))
        if key in seen:
            raise ValueError(f"Duplicate statistics cell in {path}: {key}")
        seen.add(key)
    return rows


def validate_statistics(rows: list[dict[str, Any]]) -> None:
    expected = {
        "rates": {(x, "") for x in ("Correction rate", "Damage rate", "Net accuracy gain")},
        "em": {(x, "") for x in DIRECTIONS}, "ce": {(x, "") for x in DIRECTIONS},
        "em_by_transition": {(x, y) for x in PREDICTION_GROUPS for y in DIRECTIONS},
        "ce_by_transition": {(x, y) for x in PREDICTION_GROUPS for y in DIRECTIONS},
        "cross_within": {(x, y) for x in JOINT_STATES for y in PREDICTION_GROUPS},
        "cross_overall": {(x, y) for x in JOINT_STATES for y in PREDICTION_GROUPS},
    }
    if {r["chart"] for r in rows} != set(expected):
        raise ValueError("Missing or unknown statistics chart")
    for chart, cells in expected.items():
        if {(r["category"], r["series"]) for r in rows if r["chart"] == chart} != cells:
            raise ValueError(f"Incomplete combinations for {chart}")


def style_statistics_axis(axis, chart: str, row: dict[str, Any], config: dict[str, Any]):
    axis.set_title(f"{config['titles'][chart]}\n{row['model']} / {row['dataset']} / LR={row['learning_rate']:g}")
    axis.set_ylabel("Rate (%) / net gain (pp)" if chart == "rates" else config["axis"]["ylabel"])
    lower, upper = config["axis"]["ylim"]
    if chart == "rates":
        values = [bar.get_height() for bar in axis.patches]
        lower = min(lower, min(values, default=0) - 8 if min(values, default=0) < 0 else lower)
    axis.set_ylim(lower, upper)
    if config["axis"]["grid"]:
        axis.grid(axis="y", color=config["axis"]["grid_color"], alpha=config["axis"]["grid_alpha"], linestyle="--", zorder=0)
    for spine in axis.spines.values():
        spine.set_linewidth(config["spines"]["linewidth"])
        spine.set_color(config["spines"]["color"])


def draw_stat_bars(axis, positions, rows, width, colors, config, label=None):
    values = [r["proportion_percent"] for r in rows]
    bars = axis.bar(positions, [0 if v is None else v for v in values], width=width,
                    color=[mcolors.to_rgba(c, config["bars"]["face_alpha"]) for c in colors],
                    edgecolor=[mcolors.to_rgba(c, config["bars"]["edge_alpha"]) for c in colors],
                    linewidth=config["bars"]["edge_width"], label=label, zorder=3)
    for bar, value in zip(bars, values):
        if value is None or config["bars"]["value_labels"]:
            text = "N/A" if value is None else config["bars"]["value_format"].format(value)
            negative = value is not None and value < 0
            axis.annotate(text, (bar.get_x() + bar.get_width()/2, bar.get_height()),
                          xytext=(0, -5 if negative else 5), textcoords="offset points",
                          ha="center", va="top" if negative else "bottom", fontsize=config["bars"]["grouped_value_fontsize" if label else "value_fontsize"])


def plot_statistics(rows: list[dict[str, Any]], chart: str, output_dir: Path, config: dict[str, Any]) -> list[Path]:
    cross = chart.startswith("cross_")
    grouped = cross or chart.endswith("_by_transition")
    categories = list(JOINT_STATES if cross else PREDICTION_GROUPS if grouped else
                      DIRECTIONS if chart in {"em", "ce"} else
                      ("Correction rate", "Damage rate", "Net accuracy gain"))
    series = PREDICTION_GROUPS if cross else DIRECTIONS if grouped else ("",)
    lookup = {(r["category"], r["series"]): r for r in rows}
    figure, axis = plt.subplots(figsize=config["figure"]["wide_figsize" if cross else "figsize"])
    x = np.arange(len(categories))
    palette = config["colors"]["accuracy" if cross else "direction" if chart != "rates" else "rates"]
    if len(palette) < (len(series) if grouped else len(categories)):
        raise ValueError(f"Not enough colors for {chart}")
    width = config["bars"]["group_width"] / len(series) if grouped else config["bars"]["width"]
    for index, name in enumerate(series):
        positions = x + (index - (len(series)-1)/2) * width if grouped else x
        selected = [lookup[(category, name)] for category in categories]
        colors = [palette[index]] * len(categories) if grouped else palette[:len(categories)]
        draw_stat_bars(axis, positions, selected, width, colors, config,
                       label=display_label(name) if grouped else None)
    axis.set_xticks(x, [display_label(c) for c in categories], rotation=config["axis"]["tick_rotation"])
    style_statistics_axis(axis, chart, rows[0], config)
    if grouped and config["legend"]["enabled"]:
        axis.legend(loc=config["legend"]["loc"], bbox_to_anchor=config["legend"]["bbox_to_anchor"],
                    ncol=config["legend"]["ncol"], fontsize=config["legend"]["fontsize"])
    figure.tight_layout()
    paths = save_figure(figure, output_dir / chart, config)
    if cross:
        figure, axis = plt.subplots(figsize=config["figure"]["heatmap_figsize"])
        matrix = np.array([[lookup[(state, group)]["proportion_percent"]
                            for group in PREDICTION_GROUPS] for state in JOINT_STATES], dtype=float)
        heat = config["heatmap"]
        cmap = mcolors.LinearSegmentedColormap.from_list("transition", [heat["low_color"], heat["high_color"]])
        cmap.set_bad(heat["na_color"])
        artist = axis.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=heat["vmin"], vmax=heat["vmax"], aspect="auto")
        for i, state in enumerate(JOINT_STATES):
            for j, group in enumerate(PREDICTION_GROUPS):
                cell = lookup[(state, group)]
                value = cell["proportion_percent"]
                percentage = "N/A" if value is None else heat["value_format"].format(value)
                color = "white" if value is not None and artist.norm(value) > 0.65 else config["spines"]["color"]
                axis.text(j, i, f"n={cell['count']}\n{percentage}", ha="center", va="center", color=color, fontsize=heat["annotation_fontsize"])
        axis.set_xticks(np.arange(4), [display_label(g).replace(" -> ", "\n-> ") for g in PREDICTION_GROUPS])
        axis.set_yticks(np.arange(9), [display_label(s).replace("\n", " / ") for s in JOINT_STATES])
        axis.set_title(f"{config['titles'][chart]}\n{rows[0]['model']} / {rows[0]['dataset']} / LR={rows[0]['learning_rate']:g}")
        for spine in axis.spines.values():
            spine.set_linewidth(config["spines"]["linewidth"])
            spine.set_color(config["spines"]["color"])
        figure.colorbar(artist, ax=axis, label="Samples (%)")
        figure.tight_layout()
        paths.extend(save_figure(figure, output_dir / f"{chart}_heatmap", config))
    return paths


def write_bundle(
    output_dir: Path,
    config: dict[str, Any],
    accuracy_path: Path,
    loss_path: Path,
    statistics_path: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy_copy = output_dir / "accuracy_transition_plot_data.csv"
    loss_copy = output_dir / "loss_transition_plot_data.csv"
    if accuracy_path.resolve() != accuracy_copy.resolve():
        copy_plot_asset(accuracy_path, accuracy_copy)
    if loss_path.resolve() != loss_copy.resolve():
        copy_plot_asset(loss_path, loss_copy)
    statistics_copy = output_dir / "statistics_plot_data.csv"
    if statistics_path.resolve() != statistics_copy.resolve():
        copy_plot_asset(statistics_path, statistics_copy)
    script_copy = output_dir / Path(__file__).name
    source_script = Path(__file__).resolve()
    if source_script != script_copy.resolve():
        copy_plot_asset(source_script, script_copy)
    effective = deep_merge(config, {
        "data": {
            "evaluation_config": None,
            "accuracy": accuracy_copy.name,
            "loss": loss_copy.name,
            "statistics": statistics_copy.name,
            "source": config["data"]["source"] or {
                "accuracy": str(accuracy_path), "loss": str(loss_path), "statistics": str(statistics_path)},
        },
        "output": {"directory": "."},
    })
    with (writable(output_dir / "plot_config.json")).open("w", encoding="utf-8") as stream:
        json.dump(effective, stream, indent=2)
    with (writable(output_dir / "plot_config.yaml")).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(effective, stream, sort_keys=False, allow_unicode=True)


def generate_plots(
    config_path: Path,
    accuracy_data: Path | None = None,
    loss_data: Path | None = None,
    output_dir: Path | None = None,
    statistics_data: Path | None = None,
) -> list[Path]:
    config_path = config_path.resolve()
    config = load_config(config_path)
    if not config["enabled"]:
        return []
    explicit_data = accuracy_data is not None or loss_data is not None
    if explicit_data and (accuracy_data is None or loss_data is None):
        raise ValueError("accuracy_data and loss_data must be provided together")
    if accuracy_data is not None and loss_data is not None:
        accuracy_path = accuracy_data.resolve()
        loss_path = loss_data.resolve()
        destination = (
            output_dir.resolve() if output_dir is not None else config_path.parent
        )
    else:
        accuracy_path, loss_path, inferred_output = infer_paths(config, config_path)
        destination = output_dir.resolve() if output_dir is not None else inferred_output
    accuracy_rows = read_rows(accuracy_path)
    loss_rows = read_rows(loss_path)
    statistics_value = config["data"]["statistics"]
    statistics_path = (statistics_data.resolve() if statistics_data is not None else
                       resolve_relative(statistics_value, config_path.parent) if statistics_value is not None else
                       artifact_path(artifact_scope(accuracy_path.parent) / "statistics_plot_data.csv"))
    statistics_rows = read_statistics_rows(statistics_path)
    configure_style(config)
    write_bundle(destination, config, accuracy_path, loss_path, statistics_path)

    accuracy_groups = {
        (row["model"], row["dataset"], row["learning_rate"])
        for row in accuracy_rows
    }
    loss_groups = {
        (row["model"], row["dataset"], row["learning_rate"])
        for row in loss_rows
    }
    statistics_groups = {(row["model"], row["dataset"], row["learning_rate"]) for row in statistics_rows}
    if accuracy_groups != loss_groups or accuracy_groups != statistics_groups:
        raise ValueError("Accuracy and loss plot data cover different experiment groups")
    paths: list[Path] = []
    for model, dataset, learning_rate in sorted(accuracy_groups):
        key = (model, dataset, learning_rate)
        for data_rows, expected in ((accuracy_rows, PREDICTION_GROUPS), (loss_rows, JOINT_STATES)):
            observed = {r["transition"] for r in data_rows if (r["model"], r["dataset"], r["learning_rate"]) == key}
            if observed != set(expected):
                raise ValueError(f"Incomplete or outdated prediction/loss transition data for {key}")
        group_dir = destination / group_slug(model, dataset, learning_rate)
        paths.extend(plot_group([
            row for row in accuracy_rows
            if (row["model"], row["dataset"], row["learning_rate"])
            == (model, dataset, learning_rate)
        ], "accuracy", group_dir, config))
        paths.extend(plot_group([
            row for row in loss_rows
            if (row["model"], row["dataset"], row["learning_rate"])
            == (model, dataset, learning_rate)
        ], "loss", group_dir, config))
        group_statistics = [row for row in statistics_rows
                            if (row["model"], row["dataset"], row["learning_rate"]) == (model, dataset, learning_rate)]
        validate_statistics(group_statistics)
        for chart in CHARTS:
            chart_rows = [r for r in group_statistics if r["chart"] == chart]
            paths.extend(plot_statistics(chart_rows, chart, group_dir, config))
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs/visualization/5_tpt_transition_stats.yaml",
    )
    parser.add_argument("--accuracy-data", type=Path)
    parser.add_argument("--loss-data", type=Path)
    parser.add_argument("--statistics-data", type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = generate_plots(args.config, args.accuracy_data, args.loss_data, args.output_dir, args.statistics_data)
    print(f"[SUCCESS] generated {len(paths)} TPT transition figures")


if __name__ == "__main__":
    main()
