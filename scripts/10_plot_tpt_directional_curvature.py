#!/usr/bin/env python3
"""Plot saved EM/CE directional curvatures; requires no model or image data."""

from __future__ import annotations

# Output path helpers are embedded to keep this replot bundle standalone.
"""Shared output contract; inputs and experiment statistics are unaffected.

Plot entrypoints embed these small helpers so saved plotting code stays portable.
"""
from publication_style import chart_csv_output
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
import copy
import csv
import json
import math
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like
from matplotlib.ticker import MaxNLocator
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"all": "All", "initial_correct": "Initial Correct", "initial_wrong": "Initial Wrong"}
DIFFERENCE = "EM_minus_CE"
LOSS_LABELS = {DIFFERENCE: "EM − CE"}
DEFAULTS = {"publication": dict(PUBLICATION_DEFAULTS),
    "data": {"distribution": None},
    "losses": ["EM", "CE"],
    "difference": {"enabled": True, "xlabel": "Directional curvature difference (EM − CE)"},
    "figure": {"figsize": [15, 4.8], "dpi": 300, "transparent": True},
    "histogram": {"bins": 40, "density": True, "alpha": 0.45,
                  "linewidth": 1.2, "x_quantile_limits": [0.005, 0.995]},
    "colors": {"EM": "#004E51", "CE": "#971B49",
               "positive": "#9BBEC0", "negative": "#971B49"},
    "style": {"spine_color": "#283236", "spine_linewidth": 2.0,
              "grid_color": "#DCE3E5", "grid_alpha": 0.75},
    "text": {"title": "TPT Original-view Directional Curvature", "xlabel": "Directional curvature"},
    "output": {"png": True, "pdf": True},
}


def figure_output_path(path: Path) -> Path:
    """Keep PNG/PDF in sibling format folders, including portable redraw bundles."""
    path = Path(path)
    root = path.parent.parent if path.parent.name in {"png", "pdf"} else path.parent
    destination = root / path.suffix.lower().lstrip(".") / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def merge_config(base, override, prefix=""):
    if not isinstance(override, dict):
        raise ValueError(f"{prefix or 'config'} must be a mapping")
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown plot config key: {prefix}{key}")
        result[key] = merge_config(base[key], value, f"{prefix}{key}.") if isinstance(base[key], dict) else value
    return result


@publication_config
def load_config(path: Path) -> dict:
    config = merge_config(DEFAULTS, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    losses, hist, figure = config["losses"], config["histogram"], config["figure"]
    if not isinstance(losses, list) or not losses or any(loss not in ("EM", "CE") for loss in losses) or len(set(losses)) != len(losses):
        raise ValueError("losses must be a nonempty, unique subset of [EM, CE]")
    if type(hist["bins"]) is not int or hist["bins"] < 1:
        raise ValueError("histogram.bins must be a positive integer")
    quantiles = hist["x_quantile_limits"]
    if not isinstance(quantiles, list) or len(quantiles) != 2 or not 0 <= quantiles[0] < quantiles[1] <= 1:
        raise ValueError("x_quantile_limits must satisfy 0 <= lower < upper <= 1")
    if len(figure["figsize"]) != 2 or any(not math.isfinite(value) or value <= 0 for value in figure["figsize"]) or figure["dpi"] <= 0:
        raise ValueError("figsize and dpi must be positive")
    for value in config["colors"].values():
        if not is_color_like(value):
            raise ValueError(f"Invalid plot color: {value}")
    for value in (hist["alpha"], config["style"]["grid_alpha"]):
        if not 0 <= value <= 1:
            raise ValueError("alpha must be in [0, 1]")
    for value in (hist["density"], figure["transparent"], config["difference"]["enabled"], *config["output"].values()):
        if type(value) is not bool:
            raise ValueError("density, transparent and output switches must be booleans")
    if not any(config["output"].values()):
        raise ValueError("Enable at least one of output.png / output.pdf")
    return config


def normalize_records(records: list[dict]) -> list[dict]:
    """Keep compact paired values; reject ambiguous identities and malformed OK values."""
    result, seen = [], set()
    for source in records:
        if source.get("evaluation_view") != "original":
            raise ValueError("Original-view evaluation required; rerun legacy selected-view measurements")
        row = {key: source[key] for key in ("sample_id", "model", "dataset")}
        row["evaluation_view"] = "original"
        row.update({key: float(source[key]) for key in ("learning_rate", "step_size")})
        row["seed"] = int(source["seed"])
        row["precision"] = source.get("precision", "unspecified")
        row["selection_key"] = source.get("selection_key", "legacy")
        if row["selection_key"] != "legacy":
            row.update(selection_mode=source["selection_mode"], selection_value=float(source["selection_value"]),
                       selection_count=int(source["selection_count"]))
        correct = source["initial_correct"]
        if correct not in (True, False, "True", "False", "true", "false"):
            raise ValueError(f"Invalid initial_correct: {correct}")
        row["initial_correct"] = correct in (True, "True", "true")
        if any(not math.isfinite(row[key]) or row[key] <= 0 for key in ("learning_rate", "step_size")):
            raise ValueError("learning_rate and step_size must be finite and positive")
        for loss in ("EM", "CE"):
            if f"{loss}_curvature" not in source:
                continue
            value = source[f"{loss}_curvature"]
            value = None if value is None or value == "" else float(value)
            status = source[f"{loss}_status"]
            if status not in ("ok", "zero_update", "unresolved_probe"):
                raise ValueError(f"Unknown {loss} status: {status}")
            if status == "ok" and (value is None or not math.isfinite(value)):
                raise ValueError(f"{loss} status=ok requires a finite curvature")
            row[f"{loss}_status"] = status
            row[f"{loss}_curvature"] = value if status == "ok" else None
        paired = all(row.get(f"{loss}_status") == "ok" for loss in ("EM", "CE"))
        difference = row["EM_curvature"] - row["CE_curvature"] if paired else None
        if difference is not None and not math.isfinite(difference):
            raise ValueError("EM − CE requires a finite paired difference")
        row[f"{DIFFERENCE}_curvature"] = difference
        row[f"{DIFFERENCE}_status"] = "ok" if paired else "invalid_pair"
        identity = tuple(row[key] for key in ("model", "dataset", "learning_rate", "step_size", "seed", "precision", "sample_id", "selection_key"))
        if identity in seen:
            raise ValueError(f"Duplicate sample identity: {identity}")
        seen.add(identity)
        result.append(row)
    if not result:
        raise ValueError("No curvature records to plot")
    return result


def read_records(path: Path) -> list[dict]:
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return normalize_records(list(csv.DictReader(stream)))
    if path.suffix == ".json":
        return normalize_records(json.loads(path.read_text(encoding="utf-8")))
    raise ValueError("Use a completed sample_curvatures.json/.csv or bundled distribution_data.csv")


def common_edges(rows: list[dict], losses: list[str], config: dict) -> np.ndarray:
    values = [row[f"{loss}_curvature"] for row in rows for loss in losses
              if row.get(f"{loss}_status") == "ok"]
    if values:
        low, high = np.quantile(values, config["histogram"]["x_quantile_limits"])
        if low == high:
            padding = max(abs(float(low)) * 0.05, 1e-6)
            low, high = low - padding, high + padding
        else:
            padding = (high - low) * 0.05
            low, high = low - padding, high + padding
        low, high = min(low, 0.0), max(high, 0.0)
    else:
        low, high = -1, 1
    edges = np.linspace(low, high, config["histogram"]["bins"] + 1)
    if low < 0 < high:
        edges = np.sort(np.unique(np.append(edges, 0.0)))
    return edges


def histogram_values(values: np.ndarray, edges: np.ndarray, density: bool) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    # Keep full-population normalization when tails are outside the display.
    return counts / (len(values) * np.diff(edges)) if density and len(values) else counts


def plot_panel(axis, rows, losses, edges, group, config):
    rows = [row for row in rows if group == "all" or row["initial_correct"] == (group == "initial_correct")]
    hist, colors, style = config["histogram"], config["colors"], config["style"]
    for index, loss in enumerate(losses):
        display_loss = LOSS_LABELS.get(loss, loss)
        values = np.array([row[f"{loss}_curvature"] for row in rows if row.get(f"{loss}_status") == "ok"])
        if len(values):
            heights = histogram_values(values, edges, hist["density"])
            if len(losses) == 1:
                shades = [colors["negative"] if right <= 0 else colors["positive"] for right in edges[1:]]
                axis.bar(edges[:-1], heights, width=np.diff(edges), align="edge", color=shades,
                         edgecolor=shades, alpha=0.52, linewidth=hist["linewidth"] / 2)
            else:
                axis.stairs(heights, edges, fill=True, color=colors[loss], alpha=hist["alpha"], label=loss)
                axis.stairs(heights, edges, color=colors[loss], linewidth=hist["linewidth"])
            negative, positive = np.mean(values < 0), np.mean(values > 0)
            zero = np.mean(values == 0)
            outside = np.mean((values < edges[0]) | (values > edges[-1]))
            label = f"{display_loss}  n={len(values):,}   − {negative:.1%}   + {positive:.1%}   zero {zero:.1%}"
            note = f"{display_loss}: invalid {len(rows) - len(values):,}; outside view {outside:.1%}"
        else:
            label = f"{display_loss}  n=0"
            note = f"{display_loss}: invalid/missing {len(rows):,}"
        axis.text(0.01, 1.04 + 0.09 * (len(losses) - index - 1), label,
                  transform=axis.transAxes, color=colors[loss], fontsize=8.5, fontweight="bold")
        axis.text(0.01, 0.97 - 0.065 * index, note, transform=axis.transAxes,
                  va="top", color=style["spine_color"], fontsize=7.5)
    if not rows:
        axis.text(0.5, 0.5, "No samples", transform=axis.transAxes, ha="center", color="#777777")
    elif not any(row.get(f"{loss}_status") == "ok" for row in rows for loss in losses):
        axis.text(0.5, 0.5, "No valid curvatures", transform=axis.transAxes, ha="center", color="#777777")
    axis.axvline(0, color=style["spine_color"], linestyle=":", linewidth=1, zorder=4)
    axis.set_xlim(edges[0], edges[-1])
    axis.set_ylim(bottom=0)
    axis.set_title(GROUPS[group], pad=46 if len(losses) > 1 else 27)
    axis.set_xlabel(config["text"]["xlabel"])
    axis.set_ylabel("Density" if hist["density"] else "Count")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.ticklabel_format(axis="both", style="sci", scilimits=(-3, 4), useMathText=True)
    if losses == [DIFFERENCE]:
        # Keep the density exponent from overlapping the paired-count annotation.
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axis.tick_params(labelsize=8)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=style["grid_color"], alpha=style["grid_alpha"], linestyle="--", linewidth=0.7)
    for spine in axis.spines.values():
        spine.set_linewidth(style["spine_linewidth"])
        spine.set_color(style["spine_color"])


def generate_plots(config_path: Path, distribution_path: Path | None = None,
                   output_dir: Path | None = None, records: list[dict] | None = None) -> list[Path]:
    config_path = config_path.resolve()
    config = load_config(config_path)
    if records is None:
        configured = distribution_path or config["data"]["distribution"]
        if configured is None:
            raise ValueError("Provide --run-dir, --distribution or data.distribution")
        path = Path(configured)
        records = read_records(path.resolve() if distribution_path is not None else path if path.is_absolute() else config_path.parent / path)
    else:
        records = normalize_records(records)
    destination = (output_dir or config_path.parent).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in records for key in row))
    if not (config_path.parent == destination and (destination / "distribution_data.csv").is_file()):
        with chart_csv_output(writable(destination / "distribution_data.csv")) as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(records)
    effective = copy.deepcopy(config)
    effective["data"]["distribution"] = "distribution_data.csv"
    (writable(destination / "plot_config.yaml")).write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
    script = Path(__file__).resolve()
    if script != destination / script.name:
        copy_plot_asset(script, destination / script.name)
    groups = {}
    for row in records:
        key = tuple(row[key] for key in ("model", "dataset", "learning_rate", "step_size", "precision", "selection_key"))
        groups.setdefault(key, []).append(row)
    paths = []
    populations = []
    for (model, dataset, rate, h, precision, selection_key), rows in groups.items():
        losses = [loss for loss in config["losses"] if any(f"{loss}_status" in row for row in rows)]
        if not losses:
            raise ValueError("None of the configured losses are present in the saved data")
        slug = re.sub(r"[^a-z0-9_-]", "-", model.lower())
        group_dir = destination / f"{slug}__{dataset}__lr_{repr(rate).replace('.', 'p')}__h_{repr(h).replace('.', 'p')}__{precision}"
        if selection_key != "legacy":
            group_dir = group_dir.with_name(group_dir.name + "__" + selection_key)
        group_dir.mkdir(parents=True, exist_ok=True)
        edges = common_edges(rows, losses, config)
        seeds = sorted({row["seed"] for row in rows})
        selections = [losses] if len(losses) == 1 else [losses, *[[loss] for loss in losses]]
        difference_edges = None
        if config["difference"]["enabled"] and set(losses) == {"EM", "CE"}:
            selections.append([DIFFERENCE])
            difference_edges = common_edges(rows, [DIFFERENCE], config)
        for selection in selections:
            is_difference = selection == [DIFFERENCE]
            panel_config = config
            panel_edges = edges
            if is_difference:
                panel_config = copy.deepcopy(config)
                panel_config["histogram"]["density"] = True
                panel_config["text"]["xlabel"] = config["difference"]["xlabel"]
                panel_config["colors"][DIFFERENCE] = config["style"]["spine_color"]
                panel_edges = difference_edges
            fig, axes = plt.subplots(1, 3, figsize=config["figure"]["figsize"])
            for axis, group in zip(axes, GROUPS):
                plot_panel(axis, rows, selection, panel_edges, group, panel_config)
            # Put the y-axis multiplier in its label, away from the sample
            # statistics above each panel. Drawing resolves the actual exponent.
            fig.canvas.draw()
            for axis in axes:
                multiplier = axis.yaxis.get_major_formatter().get_offset()
                if multiplier:
                    axis.set_ylabel(f"{axis.get_ylabel()} ({multiplier})")
                axis.yaxis.get_offset_text().set_visible(False)
            title = f"{config['text']['title']}: {' / '.join(LOSS_LABELS.get(loss, loss) for loss in selection)}"
            selection_label = f" · {selection_key} (views={rows[0]['selection_count']})" if selection_key != "legacy" else ""
            fig.suptitle(f"{title}\n{model} · {dataset} · LR={rate:g} · h={h:g} · {precision}{selection_label} · seeds={seeds}", fontsize=12.5)
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            stem = "directional_curvature_" + ("combined" if len(selection) > 1 else selection[0])
            try:
                for extension, enabled in config["output"].items():
                    if enabled:
                        path = figure_output_path(group_dir / f"{stem}.{extension}")
                        save_publication_figure(fig, path, dpi=config["figure"]["dpi"], bbox_inches="tight",
                                    transparent=config["figure"]["transparent"], config=config)
                        paths.append(path)
            finally:
                plt.close(fig)
        populations.append({"model": model, "dataset": dataset, "learning_rate": rate,
                            "step_size": h, "precision": precision, "seeds": seeds,
                            **{key: rows[0][key] for key in ("selection_key", "selection_mode", "selection_value", "selection_count") if key in rows[0]},
                            "image_seed_observations": len(rows), "losses": losses,
                            "paired_difference": {"definition": "EM_curvature - CE_curvature",
                                                  "valid_pairs": sum(row[f"{DIFFERENCE}_status"] == "ok" for row in rows),
                                                  "display_limits": [float(difference_edges[0]), float(difference_edges[-1])]} if difference_edges is not None else None,
                            "display_limits": [float(edges[0]), float(edges[-1])]})
    manifest = {"normalization": "Each loss uses all its valid image-seed observations; display tails are not renormalized.",
                "population": "Individual image-seed curvature values; pooled seeds are not averaged per image.",
                "groups": populations, "figure_files": [str(path.relative_to(destination)) for path in paths]}
    (writable(destination / "plot_manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return paths


def read_completed_task(task_dir: Path) -> list[dict]:
    task_dir = artifact_scope(task_dir)
    result_path = artifact_path(task_dir / "task_result.json")
    if not (artifact_path(artifact_scope(result_path.parent) / "COMPLETED.json")).is_file():
        raise ValueError(f"Task has no completion marker: {result_path.parent}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    rows = read_records(artifact_path(artifact_scope(result_path.parent) / "sample_curvatures.json"))
    if len(rows) != result["record_count"]:
        raise ValueError(f"Incomplete sample count: {result_path.parent}")
    if len(rows) != result["samples"] * len(result["step_sizes"]) or len({row["sample_id"] for row in rows}) != result["samples"]:
        raise ValueError(f"Sample / step-size grid mismatch: {result_path}")
    for row in rows:
        if any(row[key] != result[key] for key in ("seed", "model", "dataset", "learning_rate")):
            raise ValueError(f"Task identity mismatch: {result_path}")
        if row["selection_key"] != result.get("selection_key", "legacy"):
            raise ValueError(f"Task selection mismatch: {result_path}")
        if row["step_size"] not in result["step_sizes"] or any(f"{loss}_status" not in row for loss in result["losses"]):
            raise ValueError(f"Task loss / step-size mismatch: {result_path}")
    return rows


def generate_task_plots(task_dir: Path, config_path: Path) -> list[Path]:
    """Publish one completed task while sibling datasets/seeds may still be running."""
    task_dir = task_dir.resolve()
    (artifact_path(task_dir / "PLOTS_COMPLETED.json")).unlink(missing_ok=True)
    try:
        rows = read_completed_task(task_dir)
        paths = generate_plots(config_path, output_dir=task_dir / "plots", records=rows)
        payload = {"figure_files": len(paths), "record_count": len(rows), "scope": "task",
                   "plots": [str(path.relative_to(task_dir)) for path in paths]}
        (writable(artifact_path(task_dir / "PLOTS_COMPLETED.json"))).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (artifact_path(task_dir / "PLOTS_FAILED.json")).unlink(missing_ok=True)
        return paths
    except Exception as error:
        (writable(artifact_path(task_dir / "PLOTS_FAILED.json"))).write_text(json.dumps({"error": str(error)}) + "\n", encoding="utf-8")
        raise


def generate_run_plots(run_dir: Path, config_path: Path) -> list[Path]:
    """Replot a single execution using portable per-task paths, ignoring stored absolute paths."""
    run_dir = run_dir.resolve()
    results = sorted(task_artifacts(run_dir, 'task_result.json'))
    if not results:
        raise ValueError(f"No completed curvature tasks under {run_dir}; pass a single run directory")
    all_records = []
    for result_path in results:
        rows = read_completed_task(artifact_scope(result_path.parent))
        all_records.extend(rows)
    settings = artifact_path(run_dir / "resolved_config.yaml")
    if settings.is_file():
        config = yaml.safe_load(settings.read_text(encoding="utf-8"))
        selection_keys = [setting["selection_key"] for setting in config.get("selection_settings", [{"selection_key": "legacy"}])]
        expected = {(model, dataset, float(rate), seed, selection_key) for model in config["models"]
                    for dataset in config["datasets"] for rate in config["learning_rates"] for seed in config["seeds"]
                    for selection_key in selection_keys}
        actual = {(row["model"], row["dataset"], row["learning_rate"], row["seed"], row["selection_key"]) for row in all_records}
        if actual != expected:
            raise ValueError("Saved tasks do not match the run's resolved configuration")
    paths = []
    for seed in sorted({row["seed"] for row in all_records}):
        paths.extend(generate_plots(config_path, output_dir=run_dir / 'summary' / 'by_seed' / f'seed_{seed}' / "plots",
                                    records=[row for row in all_records if row["seed"] == seed]))
    paths.extend(generate_plots(config_path, output_dir=run_dir / "summary" / "plots", records=all_records))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().with_name("plot_config.yaml") if Path(__file__).with_name("plot_config.yaml").is_file() else PROJECT_ROOT / "configs/visualization/10_tpt_directional_curvature.yaml")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--run-dir", type=Path)
    inputs.add_argument("--task-dir", type=Path, help="Plot one completed task without waiting for the full run")
    inputs.add_argument("--distribution", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.task_dir is not None:
        if args.output_dir is not None:
            parser.error("--task-dir writes figures to <task_dir>/plots; omit --output-dir")
        paths = generate_task_plots(args.task_dir, args.config)
    elif args.run_dir is not None:
        if args.output_dir is not None:
            parser.error("--output-dir is for --distribution; run plots use seed/summary/plots and summary/plots")
        paths = generate_run_plots(args.run_dir, args.config)
        (writable(artifact_path(args.run_dir / "PLOTS_COMPLETED.json"))).write_text(json.dumps({"figure_files": len(paths)}) + "\n", encoding="utf-8")
        (artifact_path(args.run_dir / "PLOTS_FAILED.json")).unlink(missing_ok=True)
    else:
        paths = generate_plots(args.config, args.distribution, args.output_dir)
    print(f"[SUCCESS] generated {len(paths)} curvature figure files")


if __name__ == "__main__":
    main()
