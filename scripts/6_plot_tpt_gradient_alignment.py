#!/usr/bin/env python3
"""Plot experiment 8 from saved T/C gradient-alignment distributions."""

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
import shutil
from pathlib import Path
from typing import Any

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG: dict[str, Any] = {"publication": dict(PUBLICATION_DEFAULTS),
    "enabled": True,
    "data": {"evaluation_config": "../evaluation/6_tpt_gradient_alignment.yaml", "distribution": None},
    "figure": {"figsize": [15.0, 10.0], "metric_figsize": [15.0, 4.2], "dpi": 300, "transparent": True},
    "histogram": {"bins": 40, "density": True, "alpha": 0.45, "bar_alpha": 0.52, "linewidth": 1.7, "grid": True, "grid_color": "#DCE3E5", "grid_alpha": 0.75, "x_quantile_limits": [0.005, 0.995]},
    "colors": {"T": "#004E51", "C": "#971B49", "positive_bar": "#9BBEC0", "negative_bar": "#971B49"},
    "spines": {"linewidth": 2.0, "color": "#283236"},
    "text": {"title_prefix": "TPT Gradient Alignment", "xlabel_norm": "L2 norm", "xlabel_cosine": "Cosine similarity", "xlabel_dot": "Inner product", "ylabel": "Density"},
    "output": {"pdf": True},
}
GROUPS = ("all", "initial_correct", "initial_wrong")
MEASURES = ("norm", "cosine", "dot")


def figure_output_path(path: Path) -> Path:
    """Keep PNG/PDF in sibling format folders, including portable redraw bundles."""
    path = Path(path)
    root = path.parent.parent if path.parent.name in {"png", "pdf"} else path.parent
    destination = root / path.suffix.lower().lstrip(".") / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


@publication_config
def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        override = yaml.safe_load(stream) or {}
    return merge(DEFAULT_CONFIG, override)


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"group", "metric", "value"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Distribution CSV missing columns: {required}")
    for row in rows:
        row["value"] = float(row["value"])
        if not math.isfinite(row["value"]):
            raise ValueError("Distribution contains non-finite value")
    return rows


def safe_limits(values: np.ndarray, quantiles: list[float]) -> tuple[float, float]:
    low, high = np.quantile(values, quantiles)
    if low == high:
        pad = max(abs(float(low)) * 0.05, 1e-6)
        return float(low - pad), float(high + pad)
    pad = (high - low) * 0.08
    return float(low - pad), float(high + pad)


def index_values(rows: list[dict[str, Any]]) -> dict[tuple[str, str], np.ndarray]:
    values: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        values.setdefault((row["group"], row["metric"]), []).append(row["value"])
    return {key: np.asarray(value, dtype=float) for key, value in values.items()}


def plot_panel(axis: Any, values: dict[tuple[str, str], np.ndarray], kind: str, group: str, measure: str, config: dict[str, Any], compact: bool = False) -> None:
    histogram = config["histogram"]
    color = config["colors"]
    label_size = 8.5 if compact else 10
    if measure == "norm":
        t_values = values.get((group, f"{kind}_norm_T"), np.array([]))
        c_values = values.get((group, f"{kind}_norm_C"), np.array([]))
        present = [v for v in (t_values, c_values) if len(v)]
        if present:
            limits = safe_limits(np.concatenate(present), histogram["x_quantile_limits"])
            for label, data in (("T", t_values), ("C", c_values)):
                if len(data):
                    axis.hist(data, bins=histogram["bins"], range=limits, density=histogram["density"], histtype="step", alpha=1.0, linewidth=histogram["linewidth"], color=color[label], edgecolor=color[label])
        axis.text(0.02, 1.015, "T: entropy loss", transform=axis.transAxes, ha="left", va="bottom", color=color["T"], fontsize=label_size, fontweight="bold", clip_on=False)
        axis.text(0.98, 1.015, "C: supervised CE", transform=axis.transAxes, ha="right", va="bottom", color=color["C"], fontsize=label_size, fontweight="bold", clip_on=False)
    else:
        data = values.get((group, f"{kind}_{measure}"), np.array([]))
        if len(data):
            limits = safe_limits(data, histogram["x_quantile_limits"])
            limits = (min(limits[0], 0.0), max(limits[1], 0.0))
            edges = np.linspace(*limits, histogram["bins"] + 1)
            if limits[0] < 0 < limits[1]:
                edges = np.sort(np.unique(np.append(edges, 0.0)))
            heights, edges = np.histogram(data, bins=edges, density=histogram["density"])
            widths = np.diff(edges)
            pos_bar = color.get("positive_bar") or ("#9BBEC0" if color["T"].upper() == "#004E51" else color["T"])
            neg_bar = color.get("negative_bar") or color["C"]
            bar_colors = [neg_bar if right <= 0 else pos_bar for right in edges[1:]]
            axis.bar(edges[:-1], heights, width=widths, align="edge", alpha=histogram.get("bar_alpha", 0.52), color=bar_colors, edgecolor=bar_colors, linewidth=histogram["linewidth"] / 2)
            axis.set_xlim(limits)
            negative_ratio = np.count_nonzero(data < 0) / len(data)
            positive_ratio = np.count_nonzero(data > 0) / len(data)
            for x, label, shade in (
                ((limits[0] + 0.0) / 2, f"Negative {negative_ratio:.2%}", color["C"]),
                ((limits[1] + 0.0) / 2, f"Positive {positive_ratio:.2%}", color["T"]),
            ):
                axis.text(x, 1.015, label, transform=axis.get_xaxis_transform(), ha="center", va="bottom", color=shade, fontsize=label_size, fontweight="bold", clip_on=False)
        axis.axvline(0.0, color=config["spines"]["color"], linewidth=1.0, linestyle=":", zorder=3)
    axis.set_title(f"{group.replace('_', ' ').title()} / {measure}", pad=32)
    axis.set_xlabel(config["text"][f"xlabel_{measure}"])
    axis.set_ylabel(config["text"]["ylabel"])
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.8g"))
    axis.tick_params(axis="x", labelsize=8)
    if histogram["grid"]:
        axis.grid(axis="y", color=histogram["grid_color"], alpha=histogram["grid_alpha"], linestyle="--", linewidth=0.7)
    for spine in axis.spines.values():
        spine.set_linewidth(config["spines"]["linewidth"])
        spine.set_color(config["spines"]["color"])


def save_figure(fig: Any, output_dir: Path, stem: str, config: dict[str, Any]) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [figure_output_path(output_dir / f"{stem}.png")]
    save_publication_figure(fig, paths[0], dpi=config["figure"]["dpi"], bbox_inches="tight", transparent=config["figure"]["transparent"], config=config)
    if config["output"]["pdf"]:
        paths.append(figure_output_path(output_dir / f"{stem}.pdf"))
        save_publication_figure(fig, paths[-1], bbox_inches="tight", transparent=config["figure"]["transparent"], config=config)
    plt.close(fig)
    return paths


def plot_kind(rows: list[dict[str, Any]], kind: str, output_dir: Path, config: dict[str, Any]) -> list[Path]:
    values = index_values(rows)
    prefix = config["text"]["title_prefix"]
    description = "Raw Gradient Distributions" if kind == "raw" else "Optimizer-applied Update Distributions"
    fig, axes = plt.subplots(3, 3, figsize=config["figure"]["figsize"], squeeze=False)
    for row_index, group in enumerate(GROUPS):
        for column, measure in enumerate(MEASURES):
            plot_panel(axes[row_index, column], values, kind, group, measure, config, compact=True)
    fig.suptitle(f"{prefix}: {description}", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    paths = save_figure(fig, output_dir, f"{kind}_gradient_alignment", config)
    for measure in MEASURES:
        fig, axes = plt.subplots(1, 3, figsize=config["figure"]["metric_figsize"], squeeze=False)
        for column, group in enumerate(GROUPS):
            plot_panel(axes[0, column], values, kind, group, measure, config)
        fig.suptitle(f"{prefix}: {description} / {measure.title()}", fontsize=15)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        paths.extend(save_figure(fig, output_dir, f"{kind}_gradient_alignment_{measure}", config))
    return paths


def generate_plots(config_path: Path, distribution_path: Path | None = None, output_dir: Path | None = None) -> list[Path]:
    config_path = config_path.resolve()
    config = load_config(config_path)
    if not config["enabled"]:
        return []
    if distribution_path is None:
        configured = config["data"]["distribution"]
        if configured is None:
            raise ValueError("Provide --distribution or data.distribution in the plot config")
        distribution_path = Path(configured)
        if not distribution_path.is_absolute():
            distribution_path = (config_path.parent / distribution_path).resolve()
    distribution_path = distribution_path.resolve()
    destination = (output_dir or config_path.parent).resolve()
    rows = read_rows(distribution_path)
    destination.mkdir(parents=True, exist_ok=True)
    if distribution_path != destination / "distribution_data.csv":
        copy_plot_asset(distribution_path, destination / "distribution_data.csv")
    script_path = Path(__file__).resolve()
    if script_path != destination / script_path.name:
        copy_plot_asset(script_path, destination / script_path.name)
    effective = merge(config, {"data": {"evaluation_config": None, "distribution": "distribution_data.csv"}, "output": {"directory": "."}})
    with (writable(destination / "plot_config.yaml")).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(effective, stream, sort_keys=False, allow_unicode=True)
    groups = list(dict.fromkeys(
        (row.get("model", "model"), row.get("dataset", "dataset"), float(row.get("learning_rate", 0.0)))
        for row in rows
    ))
    paths: list[Path] = []
    for model, dataset, rate in groups:
        group_rows = [row for row in rows if row.get("model", "model") == model and row.get("dataset", "dataset") == dataset and float(row.get("learning_rate", 0.0)) == rate]
        slug = f"{model.lower().replace('/', '-')}__{dataset}__lr_{rate:.12g}".replace(".", "p")
        group_dir = destination / slug
        paths.extend(plot_kind(group_rows, "raw", group_dir, config))
        paths.extend(plot_kind(group_rows, "update", group_dir, config))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/visualization/6_tpt_gradient_alignment.yaml")
    parser.add_argument("--distribution", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    paths = generate_plots(args.config, args.distribution, args.output_dir)
    print(f"[SUCCESS] generated {len(paths)} gradient alignment files")


if __name__ == "__main__":
    main()
