#!/usr/bin/env python3
"""Compare CE-probe TTA protocols with their paired zero-shot baseline."""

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
import re
import shutil
import statistics
from collections import defaultdict
from pathlib import Path


def figure_output_path(path: Path) -> Path:
    """Keep PNG/PDF in sibling format folders, including portable redraw bundles."""
    path = Path(path)
    root = path.parent.parent if path.parent.name in {"png", "pdf"} else path.parent
    destination = root / path.suffix.lower().lstrip(".") / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate_summary(rows: list[dict]) -> dict[tuple[str, float], list[dict]]:
    """Deduplicate baseline per task, then average paired methods across seeds."""
    tasks = defaultdict(dict)
    for row in rows:
        if row["group"] != "all":
            continue
        key = (row["model"], float(row["learning_rate"]), row["dataset"], int(row["seed"]))
        method = row["method"]
        if method not in {"em", "subspace", "aligned", "flip"} or method in tasks[key]:
            raise ValueError(f"Unknown or duplicate method {method}: {key}")
        count = int(row["samples"])
        initial, final = float(row["initial_accuracy"]), float(row["final_accuracy"])
        if count < 1 or not all(math.isfinite(x) and 0 <= x <= 1 for x in (initial, final)):
            raise ValueError(f"Invalid sample count or accuracy: {key}, {method}")
        tasks[key][method] = (count, initial, final)
    if not tasks:
        raise ValueError("No group=all summary rows found")
    series = defaultdict(list)
    method_sets = {}
    for (model, rate, dataset, seed), methods in tasks.items():
        group = (model, rate)
        present = set(methods)
        if method_sets.setdefault(group, present) != present:
            raise ValueError(f"Incomplete method comparisons for {group}, {dataset}, seed={seed}")
        baseline = next(iter(methods.values()))[:2]
        if any(value[:2] != baseline for value in methods.values()):
            raise ValueError(f"Methods do not share the same zero-shot baseline/sample count: {group}, {dataset}, {seed}")
        count, initial = baseline
        series[(model, rate, dataset, "zero_shot")].append((seed, count, initial * 100))
        for method, (_, _, final) in methods.items():
            series[(model, rate, dataset, method)].append((seed, count, final * 100))
    charts = defaultdict(list)
    for (model, rate, dataset, method), values in sorted(series.items()):
        accuracies = [value[2] for value in values]
        charts[(model, rate)].append({
            "model": model, "learning_rate": rate, "dataset": dataset, "method": method,
            "accuracy_mean_percent": statistics.fmean(accuracies),
            "accuracy_std_percent": statistics.pstdev(accuracies),
            "seed_count": len(values), "seeds": ";".join(str(value[0]) for value in sorted(values)),
            "samples_min": min(value[1] for value in values), "samples_max": max(value[1] for value in values),
        })
    return dict(charts)


def render(data_path: Path, config: dict, output: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt
    import numpy as np

    rows = read_csv(data_path)
    if not rows:
        raise ValueError("Chart data is empty")
    if len({(row["model"], float(row["learning_rate"])) for row in rows}) != 1:
        raise ValueError("Each figure must contain exactly one model and learning rate")
    lookup = {}
    for row in rows:
        key = row["dataset"], row["method"]
        if key in lookup:
            raise ValueError(f"Duplicate chart entry: {key}")
        value, error = float(row["accuracy_mean_percent"]), float(row["accuracy_std_percent"])
        if not (math.isfinite(value) and 0 <= value <= 100 and math.isfinite(error) and error >= 0):
            raise ValueError(f"Invalid chart value/error: {key}")
        lookup[key] = value, error
    present_methods = {key[1] for key in lookup}
    methods = [item for item in config["methods"] if item["id"] in present_methods]
    if {item["id"] for item in methods} != present_methods:
        raise ValueError("Plot config lacks labels/colors for some methods")
    present_datasets = {key[0] for key in lookup}
    datasets = [name for name in config["datasets"] if name in present_datasets]
    datasets += sorted(present_datasets - set(datasets))
    if len(lookup) != len(datasets) * len(methods):
        raise ValueError("Incomplete dataset × method chart data")
    with plt.rc_context({"font.size": config["figure"]["font_size"]}):
        figure, axis = plt.subplots(figsize=config["figure"]["figsize"])
        positions = np.arange(len(datasets))
        width = config["bars"]["group_width"] / len(methods)
        for index, method in enumerate(methods):
            values, errors = zip(*(lookup[(dataset, method["id"])] for dataset in datasets))
            x = positions + (index - (len(methods) - 1) / 2) * width
            show_error = config["errorbar"]["enabled"] and any(error > 0 for error in errors)
            bars = axis.bar(
                x, values, width=width * 0.80, label=method["label"], zorder=3,
                color=colors.to_rgba(method["color"], config["bars"]["face_alpha"]),
                edgecolor=colors.to_rgba(method["color"], config["bars"]["edge_alpha"]),
                linewidth=config["bars"]["edge_width"], yerr=errors if show_error else None,
                error_kw={"ecolor": config["errorbar"]["color"],
                          "elinewidth": config["errorbar"]["linewidth"],
                          "capsize": config["errorbar"]["capsize"]},
            )
            if config["value_labels"]["enabled"]:
                for bar, value, error in zip(bars, values, errors):
                    axis.annotate(config["value_labels"]["format"].format(value),
                                  (bar.get_x() + bar.get_width() / 2, value + (error if show_error else 0)),
                                  xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                                  fontsize=config["value_labels"]["fontsize"])
        axis.set_xticks(positions, [config["datasets"].get(name, name) for name in datasets],
                        rotation=config["axis"]["x_tick_rotation"])
        axis.set_ylabel(config["axis"]["ylabel"])
        upper = max(value + (error if config["errorbar"]["enabled"] else 0) for value, error in lookup.values())
        axis.set_ylim(config["axis"]["ylim"] or [0, max(10, upper * 1.16 + 3)])
        axis.set_axisbelow(True)
        if config["axis"]["grid"]:
            axis.grid(axis="y", linestyle="--", color="#DCE3E5", alpha=0.8)
        for spine in axis.spines.values():
            spine.set_linewidth(config["spines"]["linewidth"])
            spine.set_color("#283236")
        if config["text"]["title"]:
            axis.set_title(config["text"]["title"], pad=52 if config["legend"]["enabled"] else 12)
        if config["legend"]["enabled"]:
            axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False,
                        ncol=config["legend"]["ncol"], fontsize=config["legend"]["fontsize"])
        figure.tight_layout()
        output.parent.mkdir(parents=True, exist_ok=True)
        paths = [figure_output_path(output)]
        if config["output"]["pdf"]:
            paths.append(figure_output_path(output.with_suffix(".pdf")))
        for path in paths:
            save_publication_figure(figure, path, dpi=config["output"]["dpi"], bbox_inches="tight",
                           transparent=config["output"]["transparent"], config=config)
        plt.close(figure)
    return paths


@publication_config
def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        if path.suffix.lower() == ".json":
            return json.load(stream)
        import yaml

        return yaml.safe_load(stream)


def export_charts(summary: Path, config_path: Path, output_dir: Path) -> list[Path]:
    config = load_config(config_path)
    charts = aggregate_summary(read_csv(summary))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (model, rate), rows in charts.items():
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", model)
        rate_slug = f"{rate:.12g}".replace(".", "p").replace("-", "m")
        stem = f"accuracy_comparison__model_{slug}__lr_{rate_slug}"
        data_path = output_dir / f"{stem}_data.csv"
        with chart_csv_output(writable(data_path)) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        saved = copy.deepcopy(config)
        saved["data"].update({"input": data_path.name, "source": str(summary.resolve())})
        saved["output"]["filename"] = f"{stem}.png"
        if not saved["text"]["title"]:
            counts = sorted({row["seed_count"] for row in rows})
            seed_text = "/".join(map(str, counts))
            saved["text"]["title"] = f"{model} | lr={rate:g} | {seed_text} seed(s)\nMean accuracy; error bars: population SD across seeds"
        saved_path = output_dir / f"{stem}_config.json"
        writable(saved_path).write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        script_path = output_dir / f"{stem}_plot.py"
        if script_path.resolve() != Path(__file__).resolve():
            copy_plot_asset(__file__, script_path)
        paths.extend(render(data_path, saved, output_dir / saved["output"]["filename"]))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML or JSON config; internal paths relative to it")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--summary", type=Path, help="Run-level pooled_target_summary.csv; aggregate seeds")
    inputs.add_argument("--data", type=Path, help="Chart-ready CSV; redraw without aggregation")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    if args.summary:
        output_dir = args.output_dir or args.summary.resolve().parent / "plots"
        paths = export_charts(args.summary, config_path, output_dir)
    else:
        config = load_config(config_path)
        data_path = args.data or config["data"]["input"]
        if not data_path:
            parser.error("Provide --summary, --data, or data.input in the plot config")
        data_path = Path(data_path)
        if args.data is None and not data_path.is_absolute():
            data_path = config_path.parent / data_path
        output_dir = args.output_dir or config_path.parent
        paths = render(data_path, config, output_dir / config["output"]["filename"])
    for path in paths:
        print(f"[PLOT] {path}")


if __name__ == "__main__":
    main()
