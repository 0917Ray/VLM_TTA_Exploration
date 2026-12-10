#!/usr/bin/env python3
"""Plot saved prompt spectra. The copied plot bundle runs without this repository."""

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
import csv
import json
import math
import shutil
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import numpy as np
import yaml

DEFAULTS = {"publication": dict(PUBLICATION_DEFAULTS),
    "data_dir": None, "output_dir": None, "top_k": 50, "sample_count": 5, "sample_seed": 42,
    "figure": {"figsize": [7.2, 4.8], "dpi": 300, "pdf": True, "yscale": "linear", "transparent": True},
    "colors": {"before": "#004E51", "after": "#971B49"},
    "line": {"linewidth": 2.0, "alpha": 0.92, "marker_size": 5.5,
             "marker_face_alpha": 0.30, "marker_edge_alpha": 0.95, "marker_edge_width": 1.65,
             "before_marker": "o", "after_marker": "o", "max_markers": 12},
    "spines": {"linewidth": 2.5, "color": "#283236", "top": True, "right": True},
    "axis": {"target_x_ticks": 9, "target_y_ticks": 6, "minor_ticks": True,
             "tick_width": 1.3, "tick_length": 5.0, "grid": True, "grid_color": "#DCE3E5",
             "grid_alpha": 0.75, "grid_linewidth": 0.75, "grid_linestyle": "--",
             "xlim": None, "ylim": None, "x_margin": 0.08, "y_margin": 0.1},
    "text": {"font_family": "DejaVu Sans", "font_size": 11.0, "title_size": 11.0,
             "label_size": 12.0, "wrap_width": 78, "xlabel": "Singular value rank (descending)",
             "ylabel": "Singular value", "mean_ylabel": "Mean singular value",
             "before_label": "Before TPT", "after_label": "After TPT"},
    "legend": {"enabled": True, "loc": "best", "frameon": False, "fontsize": 10.5},
}


def figure_output_path(path: Path) -> Path:
    """Keep PNG/PDF in sibling format folders, including portable redraw bundles."""
    path = Path(path)
    root = path.parent.parent if path.parent.name in {"png", "pdf"} else path.parent
    destination = root / path.suffix.lower().lstrip(".") / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


@publication_config
def load_config(path: Path, overrides: dict | None = None) -> dict:
    with path.open(encoding="utf-8") as stream:
        supplied = json.load(stream) if path.suffix.lower() == ".json" else yaml.safe_load(stream)
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("Plot config must contain known fields only")
    overrides = overrides or {}
    config = {**DEFAULTS, **supplied, **overrides}
    if set(config) - set(DEFAULTS):
        raise ValueError("Unknown plot overrides")
    for key in ("figure", "colors", "line", "spines", "axis", "text", "legend"):
        value, override = supplied.get(key, {}), overrides.get(key, {})
        if (not isinstance(value, dict) or not isinstance(override, dict) or
                (set(value) | set(override)) - set(DEFAULTS[key])):
            raise ValueError(f"Unknown {key} fields")
        config[key] = {**DEFAULTS[key], **value, **override}
    for key, minimum in (("top_k", 1), ("sample_seed", 0)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    count = config["sample_count"]
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("sample_count must be null or a nonnegative integer")
    figure = config["figure"]
    if type(figure["dpi"]) is not int or figure["dpi"] < 1 or type(figure["pdf"]) is not bool:
        raise ValueError("figure.dpi must be positive and figure.pdf must be boolean")
    size = figure["figsize"]
    if (not isinstance(size, list) or len(size) != 2 or
            any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in size)):
        raise ValueError("figure.figsize must contain two positive finite numbers")
    if figure["yscale"] not in ("linear", "log"):
        raise ValueError("figure.yscale must be linear or log")
    for value in config["colors"].values():
        if not matplotlib.colors.is_color_like(value):
            raise ValueError(f"Invalid color: {value}")
    for group, keys in (("figure", ("transparent",)), ("spines", ("top", "right")),
                        ("axis", ("minor_ticks", "grid")), ("legend", ("enabled", "frameon"))):
        for key in keys:
            if type(config[group][key]) is not bool:
                raise ValueError(f"{group}.{key} must be boolean")
    for group, keys in (("line", ("linewidth", "marker_size", "marker_edge_width")),
                        ("spines", ("linewidth",)),
                        ("axis", ("tick_width", "tick_length", "grid_linewidth")),
                        ("text", ("font_size", "title_size", "label_size")),
                        ("legend", ("fontsize",))):
        for key in keys:
            value = config[group][key]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{group}.{key} must be positive and finite")
    for group, keys in (("line", ("alpha", "marker_face_alpha", "marker_edge_alpha")),
                        ("axis", ("grid_alpha", "x_margin", "y_margin"))):
        for key in keys:
            value = config[group][key]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{group}.{key} must be in [0, 1]")
    for group, key in (("line", "max_markers"), ("axis", "target_x_ticks"),
                       ("axis", "target_y_ticks"), ("text", "wrap_width")):
        if type(config[group][key]) is not int or config[group][key] < 2:
            raise ValueError(f"{group}.{key} must be an integer >= 2")
    for group, key in (("spines", "color"), ("axis", "grid_color")):
        if not matplotlib.colors.is_color_like(config[group][key]):
            raise ValueError(f"Invalid {group}.{key}")
    for key in ("before_marker", "after_marker"):
        MarkerStyle(config["line"][key])
    if config["axis"]["grid_linestyle"] not in ("-", "--", "-.", ":"):
        raise ValueError("Invalid axis.grid_linestyle")
    for key in ("xlim", "ylim"):
        limits = config["axis"][key]
        if limits is not None and (not isinstance(limits, list) or len(limits) != 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in limits) or
                limits[0] >= limits[1]):
            raise ValueError(f"axis.{key} must be null or increasing finite bounds")
    if figure["yscale"] == "log" and config["axis"]["ylim"] is not None and config["axis"]["ylim"][0] <= 0:
        raise ValueError("Log y-axis limits must be positive")
    for key in ("data_dir", "output_dir"):
        if config[key] is not None and not isinstance(config[key], str):
            raise ValueError(f"{key} must be a path string or null")
    return config


def select_samples(records: list[dict], count: int | None, seed: int) -> list[dict]:
    # Sort by stable path so selection does not depend on dataloader/output order.
    ordered = sorted(records, key=lambda row: row["sample_id"])
    if len({row["sample_id"] for row in ordered}) != len(ordered):
        raise ValueError("Duplicate sample_id in spectra")
    if count is None or count >= len(ordered):
        return ordered
    indices = sorted(np.random.default_rng(seed).choice(len(ordered), size=count, replace=False).tolist())
    return [ordered[i] for i in indices]


def validate_pair(before, after):
    before, after = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    if (before.ndim != 1 or not len(before) or before.shape != after.shape or
            not np.isfinite(before).all() or not np.isfinite(after).all() or
            np.any(before < 0) or np.any(after < 0) or
            np.any(np.diff(before) > 0) or np.any(np.diff(after) > 0)):
        raise ValueError("Expected complete, finite, nonnegative, descending paired spectra")
    return before, after


def draw_pair(before, after, title: str, stem: Path, config: dict, mean: bool = False) -> list[Path]:
    before, after = validate_pair(before, after)
    k = min(config["top_k"], len(before))
    x = np.arange(1, k + 1)
    figure, line, frame, axis, text = (config[key] for key in ("figure", "line", "spines", "axis", "text"))
    with matplotlib.rc_context({"font.family": text["font_family"], "font.size": text["font_size"],
                                "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=figure["figsize"], layout="constrained")
    try:
        markers = np.unique(np.linspace(0, k - 1, min(k, line["max_markers"]), dtype=int)).tolist()
        for key, values in (("before", before), ("after", after)):
            color = config["colors"][key]
            ax.plot(x, values[:k], color=to_rgba(color, line["alpha"]), label=text[f"{key}_label"],
                    linewidth=line["linewidth"], marker=line[f"{key}_marker"],
                    markersize=line["marker_size"], markevery=markers,
                    markerfacecolor=to_rgba(color, line["marker_face_alpha"]),
                    markeredgecolor=to_rgba(color, line["marker_edge_alpha"]),
                    markeredgewidth=line["marker_edge_width"], clip_on=False, zorder=3)
        ax.set_xlabel(text["xlabel"], fontsize=text["label_size"])
        ax.set_ylabel(text["mean_ylabel"] if mean else text["ylabel"], fontsize=text["label_size"])
        wrapped = "\n".join(textwrap.fill(part, width=text["wrap_width"], break_long_words=False)
                            for part in title.splitlines())
        ax.set_title(f"{wrapped}\nTop {k} of {len(before)} singular values", fontsize=text["title_size"], pad=12)
        ax.set_yscale(figure["yscale"])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=axis["target_x_ticks"]))
        if figure["yscale"] == "linear":
            ax.yaxis.set_major_locator(MaxNLocator(nbins=axis["target_y_ticks"]))
        if k <= axis["target_x_ticks"]:
            ax.set_xticks(x)
        if axis["minor_ticks"]:
            if k > axis["target_x_ticks"]:
                ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            if figure["yscale"] == "linear":
                ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.margins(x=axis["x_margin"], y=axis["y_margin"])
        if k == 1:
            ax.set_xlim(0.8, 1.2)
        if figure["yscale"] == "linear":
            ax.set_ylim(bottom=0)
        for key in ("xlim", "ylim"):
            if axis[key] is not None:
                getattr(ax, f"set_{key}")(axis[key])
        ax.set_axisbelow(True)
        if axis["grid"]:
            ax.grid(axis="y", which="major", color=axis["grid_color"], alpha=axis["grid_alpha"],
                    linewidth=axis["grid_linewidth"], linestyle=axis["grid_linestyle"])
        for name, spine in ax.spines.items():
            spine.set_visible(frame.get(name, True))
            spine.set_linewidth(frame["linewidth"])
            spine.set_edgecolor(frame["color"])
        ax.tick_params(which="major", direction="out", length=axis["tick_length"],
                       width=axis["tick_width"], color=frame["color"], labelsize=text["font_size"])
        ax.tick_params(which="minor", direction="out", length=axis["tick_length"] * 0.55,
                       width=axis["tick_width"] * 0.75, color=frame["color"])
        if config["legend"]["enabled"]:
            ax.legend(**{key: value for key, value in config["legend"].items() if key != "enabled"})
        for item in fig.findobj(matplotlib.text.Text):
            item.set_fontfamily(text["font_family"])
        paths = [figure_output_path(stem.with_suffix(".png"))]
        if config["figure"]["pdf"]:
            paths.append(figure_output_path(stem.with_suffix(".pdf")))
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
                save_publication_figure(fig, path, dpi=figure["dpi"], transparent=figure["transparent"], config=config)
        return paths
    finally:
        plt.close(fig)


def copy_file(source: Path, destination: Path):
    if source.resolve() != destination.resolve():
        copy_plot_asset(source, destination)


def generate_plots(config_path: Path, data_dir: Path | None = None,
                   output_dir: Path | None = None, overrides: dict | None = None) -> list[Path]:
    config_path = Path(config_path).resolve()
    config = load_config(config_path, overrides)
    def relative(value):
        path = Path(value)
        return path if path.is_absolute() else config_path.parent / path
    if data_dir is None and config["data_dir"] is None:
        raise ValueError("Supply --data-dir or set data_dir in the plot config")
    data_dir = Path(data_dir).resolve() if data_dir is not None else relative(config["data_dir"]).resolve()
    output_dir = (Path(output_dir).resolve() if output_dir is not None else
                  relative(config["output_dir"]).resolve() if config["output_dir"] is not None else data_dir / "plots")
    with (read_artifact(data_dir / "mean_spectrum.csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No mean spectrum records")
    groups = {}
    for row in rows:
        key = (row["model"], row["dataset"], row["matrix_scope"], row["full_prompt_class_index"])
        groups.setdefault(key, []).append(row)
    records = []
    sample_path = read_artifact(data_dir / "sample_spectra.jsonl")
    if sample_path.is_file():
        with sample_path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        if len(groups) != 1:
            raise ValueError("Per-sample plots require one task, not mixed datasets/models")
        for record in records:
            validate_pair(record["before"], record["after"])
    selected = select_samples(records, config["sample_count"], config["sample_seed"])
    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist the full chart inputs and config before rendering any image.
    copy_file(read_artifact(data_dir / "mean_spectrum.csv"), output_dir / "mean_spectrum.csv")
    if sample_path.is_file():
        copy_file(sample_path, output_dir / "sample_spectra.jsonl")
    else:
        # Do not reuse an unrelated per-sample file from an old plot destination.
        if (output_dir / "sample_spectra.jsonl").exists():
            raise ValueError("Summary plot destination contains per-sample data; choose another output directory")
    if (read_artifact(data_dir / "task_config.json")).is_file():
        copy_file(read_artifact(data_dir / "task_config.json"), output_dir / "task_config.json")
    saved = {**config, "data_dir": ".", "output_dir": "."}
    (writable(output_dir / "plot_config.yaml")).write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
    (writable(output_dir / "plot_config.json")).write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    copy_file(Path(__file__), output_dir / "plot_prompt_svd.py")
    selected_rows = [{"sample_index": row["sample_index"], "sample_id": row["sample_id"]} for row in selected]
    (writable(output_dir / "selected_samples.json")).write_text(json.dumps({"sample_seed": config["sample_seed"],
        "requested_m": config["sample_count"], "available_samples": len(records),
        "selected": selected_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    with chart_csv_output(writable(output_dir / "selected_spectra.csv")) as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_index", "sample_id", "rank", "before", "after"])
        writer.writeheader()
        for record in selected:
            writer.writerows({"sample_index": record["sample_index"], "sample_id": record["sample_id"],
                             "rank": i + 1, "before": b, "after": a}
                            for i, (b, a) in enumerate(zip(record["before"], record["after"])))
    paths = []
    for index, (key, group) in enumerate(groups.items()):
        model, dataset, scope, class_id = key
        group.sort(key=lambda row: int(row["rank"]))
        if [int(row["rank"]) for row in group] != list(range(1, len(group) + 1)):
            raise ValueError("Mean spectrum ranks must be unique and contiguous from 1")
        title = f"{model} / {dataset} / {scope}"
        if class_id:
            title += f" / class {class_id}"
        paths += draw_pair([float(row["before"]) for row in group], [float(row["after"]) for row in group],
                           title + f"\nDataset mean; n={group[0]['samples']}; seeds={group[0]['seeds']}",
                           output_dir / f"mean_spectrum_{index + 1:02d}", config, mean=True)
        for record in selected:
            paths += draw_pair(record["before"], record["after"],
                               title + "\n" + record["sample_id"],
                               output_dir / "samples" / f"sample_{record['sample_index']:06d}", config)
    (writable(output_dir / "plot_manifest.json")).write_text(json.dumps({
        "source_data": str(data_dir), "images": [str(path.relative_to(output_dir)) for path in paths],
        "requested_k": config["top_k"], "displayed_k": {str(key): min(len(group), config["top_k"]) for key, group in groups.items()},
        "mean_definition": "Per-rank mean of sample singular values; cross-seed summaries equally weight seed means.",
        "uncertainty": "No uncertainty band; seed sample standard deviations are saved in summary data.",
    }, indent=2), encoding="utf-8")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    bundled = Path(__file__).with_name("plot_config.json")
    if not bundled.is_file():
        bundled = bundled.with_suffix(".yaml")
    parser.add_argument("--config", type=Path, default=bundled if bundled.is_file() else
                        Path(__file__).resolve().parents[1] / "configs/visualization/8_tpt_prompt_svd.yaml")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Redraw every task and summary from saved run data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--all-samples", action="store_true")
    parser.add_argument("--sample-seed", type=int)
    cli = parser.parse_args(argv)
    if cli.all_samples and cli.sample_count is not None:
        parser.error("--all-samples and --sample-count are mutually exclusive")
    overrides = {key: getattr(cli, key) for key in ("top_k", "sample_count", "sample_seed") if getattr(cli, key) is not None}
    if cli.all_samples:
        overrides["sample_count"] = None
    if cli.run_dir is not None:
        if cli.data_dir is not None or cli.output_dir is not None:
            parser.error("--run-dir cannot be combined with --data-dir or --output-dir")
        run = cli.run_dir.resolve()
        data_dirs = sorted(artifact_scope(path.parent) for path in run.rglob("mean_spectrum.csv")
                           if "plots" not in path.relative_to(run).parts and "incremental" not in path.relative_to(run).parts
                           and ("summary" in artifact_scope(path.parent).relative_to(run).parts or (artifact_path(artifact_scope(path.parent) / "COMPUTE_COMPLETED.json")).is_file()))
        if not data_dirs:
            parser.error(f"No saved task/summary spectra found in {run}")
        paths = []
        for data in data_dirs:
            paths.extend(generate_plots(cli.config, data, data / "plots", overrides))
            print(f"[SUCCESS] redrawn: {data / 'plots'}", flush=True)
    else:
        paths = generate_plots(cli.config, cli.data_dir, cli.output_dir, overrides)
    print(f"[SUCCESS] wrote {len(paths)} figure artifacts")


if __name__ == "__main__":
    main()
