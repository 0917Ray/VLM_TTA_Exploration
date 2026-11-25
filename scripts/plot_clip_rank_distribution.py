"""Plot saved CLIP label ranks and mean sorted prediction probabilities."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path


METRICS = {
    "exact": ("exact_ratio", "True label rank (k)", "Samples (%)"),
    "cumulative": ("cumulative_ratio", "Top-k predictions (k)", "Accuracy (%)"),
    "mean_probability": ("mean_probability", "Prediction rank (k)", "Mean probability (%)"),
    "cumulative_probability": (
        "cumulative_mean_probability", "Top-k predictions (k)", "Mean probability sum (%)"
    ),
}

METRIC_FIGURES = {
    "exact": ("true_label_rank", "True label rank distribution"),
    "cumulative": ("top_k_accuracy", "Top-k accuracy"),
    "mean_probability": ("mean_probability_by_rank", "Mean probability by rank"),
    "cumulative_probability": ("top_k_probability_sum", "Mean top-k probability sum"),
}

POPULATION_LABELS = {
    "all": "All samples",
    "correct": "Correct predictions",
    "incorrect": "Incorrect predictions",
}


DEFAULT_CONFIG = {
    "enabled": True,
    "data": None,
    "source": None,
    "layout": "dataset_task_model",
    "output_root": None,
    "metrics": list(METRICS),
    "color": "#BA6580",
    "figsize": [8.0, 4.8],
    "dpi": 300,
    "pdf": True,
    "transparent": True,
    "bar_width": 0.65,
    "face_alpha": 0.5,
    "edge_alpha": 0.95,
    "edge_width": 2.0,
    "spine_width": 2.5,
    "font_size": 11,
    "value_labels": True,
    "value_format": "{:.1f}",
    "ylim": [0, 110],
    "grid": True,
    "title": "{metric_title}\n{dataset} | {model} | {population_label} (n={samples})",
}


def model_directory(model: str) -> str:
    name = model.replace("/", "-")
    if not name or name in {".", ".."} or any(c in name for c in ("\\", "\0")):
        raise ValueError("model must map to a single directory-safe component")
    return name


def load_plot_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        if path.suffix.lower() == ".json":
            override = json.load(stream)
        else:
            import yaml

            override = yaml.safe_load(stream)
    if not isinstance(override, dict):
        raise ValueError("Plot config must be a mapping")
    unknown = set(override) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown plot config keys: {', '.join(sorted(unknown))}")
    config = {**DEFAULT_CONFIG, **override}
    if config["layout"] == "dataset_task":
        config["layout"] = "dataset_task_model"  # Accept previously saved global configs.
    if config["layout"] not in {"dataset_task_model", "flat"}:
        raise ValueError("layout must be dataset_task_model or flat")
    if config["output_root"] is not None and not isinstance(config["output_root"], str):
        raise ValueError("output_root must be a path string or null")
    for key in ("enabled", "pdf", "transparent", "value_labels", "grid"):
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be true or false")
    if (not isinstance(config["metrics"], list) or not config["metrics"]
            or any(metric not in METRICS for metric in config["metrics"])
            or len(set(config["metrics"])) != len(config["metrics"])):
        raise ValueError(f"metrics must select from {', '.join(METRICS)} without duplicates")
    for key in ("dpi", "bar_width", "edge_width", "spine_width", "font_size"):
        if (not isinstance(config[key], (int, float)) or isinstance(config[key], bool)
                or not math.isfinite(config[key]) or config[key] <= 0):
            raise ValueError(f"{key} must be a positive finite number")
    for key in ("face_alpha", "edge_alpha"):
        if not isinstance(config[key], (int, float)) or not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    for key in ("figsize", "ylim"):
        value = config[key]
        if (not isinstance(value, list) or len(value) != 2
                or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in value)):
            raise ValueError(f"{key} must contain two finite numbers")
    if min(config["figsize"]) <= 0 or config["ylim"][0] >= config["ylim"][1]:
        raise ValueError("figsize must be positive and ylim must increase")
    try:
        config["value_format"].format(12.5)
        config["title"].format(model="RN50", dataset="imagenet-a", population="all", seed=42,
                               samples=100, metric_title="Top-k accuracy", population_label="All samples")
    except (AttributeError, IndexError, KeyError, ValueError) as error:
        raise ValueError(f"Invalid value_format or title: {error}") from error
    if config["enabled"]:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "clip-rank-matplotlib"))
        from matplotlib.colors import to_rgba
        to_rgba(config["color"])
    return config


def save_plot_snapshot(rows: list[dict], config: dict, output_root: Path,
                       source: Path, *, layout: str, relative_output: str):
    """Save a standalone bundle with only the rows used by its figures."""
    output_root.mkdir(parents=True, exist_ok=True)
    saved_data = output_root / "rank_distribution_data.csv"
    with saved_data.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    saved_config = {**config, "data": saved_data.name, "layout": layout,
                    "output_root": relative_output, "source": config["source"] or str(source)}
    (output_root / "rank_distribution_config.json").write_text(
        json.dumps(saved_config, indent=2) + "\n", encoding="utf-8"
    )
    saved_script = output_root / "plot_clip_rank_distribution.py"
    if Path(__file__).resolve() != saved_script.resolve():
        shutil.copy2(__file__, saved_script)


def plot_bundle(data_path: Path | None, config_path: Path, output_root: Path) -> list[Path]:
    config_path = config_path.resolve()
    config = load_plot_config(config_path)
    if not config["enabled"]:
        return []
    if data_path is None:
        if not config["data"]:
            raise ValueError("Pass --data or set data in the plot config")
        data_path = Path(config["data"])
        if not data_path.is_absolute():
            data_path = config_path.parent / data_path
    data_path = data_path.resolve()
    with data_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Rank data is empty")
    groups = defaultdict(list)
    for row in rows:
        model_directory(row["model"])
        for key in ("dataset", "population"):
            value = row[key]
            if not value or value in {".", ".."} or any(c in value for c in ("/", "\\", "\0")):
                raise ValueError(f"{key} must be a single directory-safe component")
        groups[tuple(row[key] for key in ("model", "dataset", "population", "seed"))].append(row)
    for group in groups.values():
        group.sort(key=lambda row: int(row["rank"]))
        if [int(row["rank"]) for row in group] != list(range(1, int(group[0]["top_k"]) + 1)):
            raise ValueError("Each group must contain exactly one row per rank from 1 to top_k")
        for row in group:
            for metric in config["metrics"]:
                column = METRICS[metric][0]
                if column not in row:
                    raise ValueError(f"Data is missing {column}; select available metrics or rerun evaluation")
                value = row[column]
                if int(row["samples"]) == 0:
                    if value:
                        raise ValueError("Empty populations must have undefined ratios")
                # float32 softmax mass can exceed 1 by roundoff when k spans all classes.
                elif not value or not 0 <= float(value) <= 1 + 1e-6:
                    raise ValueError("Ratios and mean probabilities must be finite values between 0 and 1")

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "clip-rank-matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt

    face_color = colors.to_rgba(config["color"], config["face_alpha"])
    edge_color = colors.to_rgba(config["color"], config["edge_alpha"])
    output_root = output_root.resolve()
    if config["layout"] == "dataset_task_model":
        save_plot_snapshot(rows, config, output_root / "summary/plot_bundle", data_path,
                           layout="dataset_task_model", relative_output="../..")
        task_rows = defaultdict(list)
        for row in rows:
            task_rows[(row["dataset"], row["population"], row["model"])].append(row)
        for (dataset, population, model), selected_rows in task_rows.items():
            save_plot_snapshot(selected_rows, config,
                               output_root / dataset / population / model_directory(model) / "plots",
                               data_path, layout="flat", relative_output=".")
    else:
        save_plot_snapshot(rows, config, output_root, data_path, layout="flat", relative_output=".")

    context_seeds = defaultdict(set)
    for model, dataset, population, seed in groups:
        context_seeds[(model, dataset, population)].add(seed)
    paths = []
    with plt.rc_context({"font.size": config["font_size"]}):
        for (model, dataset, population, seed), group in groups.items():
            figure_root = (output_root / dataset / population / model_directory(model) / "plots"
                           if config["layout"] == "dataset_task_model" else output_root)
            ranks = [int(row["rank"]) for row in group]
            samples = int(group[0]["samples"])
            for metric in config["metrics"]:
                column, xlabel, ylabel = METRICS[metric]
                stem, metric_title = METRIC_FIGURES[metric]
                fig, ax = plt.subplots(figsize=config["figsize"])
                try:
                    if samples:
                        values = [100 * float(row[column]) for row in group]
                        bars = ax.bar(ranks, values, width=config["bar_width"],
                                      color=face_color, edgecolor=edge_color,
                                      linewidth=config["edge_width"], zorder=3)
                        if config["value_labels"]:
                            ax.bar_label(bars, labels=[config["value_format"].format(x) for x in values],
                                         padding=3, fontsize=config["font_size"] * 0.8)
                    else:
                        ax.text(0.5, 0.5, "N/A: empty population", ha="center", va="center",
                                transform=ax.transAxes)
                    ax.set_title(config["title"].format(
                        model=model, dataset=dataset, population=population, seed=seed, samples=samples,
                        metric_title=metric_title, population_label=POPULATION_LABELS.get(population, population)
                    ), fontsize=config["font_size"], pad=14)
                    ax.set_xlabel(xlabel)
                    ax.set_ylabel(ylabel)
                    ax.set_xticks(ranks)
                    ax.set_ylim(config["ylim"])
                    ax.set_axisbelow(True)
                    if config["grid"]:
                        ax.grid(axis="y", linestyle="--", alpha=0.25)
                    for spine in ax.spines.values():
                        spine.set_linewidth(config["spine_width"])
                        spine.set_color("#3A3D42")
                    fig.tight_layout()
                    if config["layout"] == "flat" and len(context_seeds) > 1:
                        stem += f"_{dataset}_{population}_{model_directory(model)}"
                    if len(context_seeds[(model, dataset, population)]) > 1:
                        stem += f"_seed{seed}"
                    for suffix in (["png", "pdf"] if config["pdf"] else ["png"]):
                        path = figure_root / f"{stem}.{suffix}"
                        fig.savefig(path, dpi=config["dpi"], transparent=config["transparent"])
                        paths.append(path)
                finally:
                    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "rank_distribution_config.json")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    config = load_plot_config(args.config)
    if args.output_root is not None:
        output_root = args.output_root
    elif config["output_root"] is not None:
        output_root = Path(config["output_root"])
        if not output_root.is_absolute():
            output_root = args.config.resolve().parent / output_root
    else:
        output_root = args.config.resolve().parent
    paths = plot_bundle(args.data, args.config, output_root)
    print(f"[SUCCESS] saved {len(paths)} plot files to {output_root}")


if __name__ == "__main__":
    main()
