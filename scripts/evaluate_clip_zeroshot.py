"""Evaluate CLIP zero-shot accuracy, label ranks and sorted prediction probabilities."""

from __future__ import annotations

from artifact_paths import new_execution, artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from output_summaries import partition_summaries
from overall_progress import OverallProgress
from runtime_optimizations import configure_cpu_threads
from task_outputs import atomic_output, atomic_text

configure_cpu_threads(2)


import argparse
import csv
import json
import logging
import os
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from threading import Lock
from typing import Iterable

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import yaml

from plot_clip_rank_distribution import METRIC_FIGURES, model_directory


def find_project_root() -> Path:
    source_root = Path(__file__).resolve().parents[1]
    if (source_root / "pyproject.toml").is_file():
        return source_root
    return Path.cwd().resolve()


PROJECT_ROOT = find_project_root()
DATASET_NAMES = ("imagenetv2", "imagenet-a", "imagenet-r", "imagenet-sketch")
POPULATIONS = ("all", "correct", "incorrect")
MODEL_PATHS = {
    "RN50": PROJECT_ROOT / "models/RN50.pt",
    "ViT-B/16": PROJECT_ROOT / "models/ViT-B-16.pt",
}
MODEL_FILES = {name: path.name for name, path in MODEL_PATHS.items()}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jpeg"}
CONFIG_KEYS = {
    "data_root", "class_index", "class_names", "model_root", "output_root", "idea", "datasets", "models",
    "batch_size", "num_workers", "devices", "device", "prompt_template", "seeds", "seed",
    "limit", "log_file", "top_k", "plot_config",
}
DEFAULTS = {
    "data_root": "data/raw",
    "class_index": "configs/visualization/imagenet_class_index.json",
    "class_names": "configs/evaluation/imagenet_classes_tpt.json",
    "model_root": "models",
    "output_root": "runs/1_clip_zero_shot",
    "idea": None,
    "datasets": ["imagenet-a"],
    "models": list(MODEL_PATHS),
    "batch_size": 256,
    "num_workers": min(8, os.cpu_count() or 1),
    "devices": [f"cuda:{index}" for index in range(4)],
    "prompt_template": "a photo of a {}.",
    "seeds": [42],
    "limit": None,
    "log_file": "run.log",
    "top_k": 10,
    "plot_config": "configs/visualization/1_clip_zero_shot_plots.yaml",
}


@dataclass
class Result:
    model: str
    dataset: str
    samples: int
    correct: int
    top1_accuracy: float
    candidate_classes: int
    class_names_source: str
    prompt_template: str
    seed: int
    device: str
    idea: str | None


@dataclass
class RankResult:
    model: str
    dataset: str
    population: str
    seed: int
    device: str
    total_samples: int
    samples: int
    candidate_classes: int
    counts: list[int]
    prompt_template: str
    class_names_source: str
    idea: str | None
    probability_sums: list[float]


def rank_rows(result: RankResult) -> list[dict]:
    """Use the selected population as denominator, retaining full precision."""
    metadata = asdict(result)
    counts = metadata.pop("counts")
    probability_sums = metadata.pop("probability_sums")
    cumulative = 0
    cumulative_probability_sum = 0.0
    rows = []
    for rank, count in enumerate(counts, start=1):
        cumulative += count
        probability_sum = probability_sums[rank - 1]
        cumulative_probability_sum += probability_sum
        rows.append({
            **metadata, "top_k": len(counts), "rank": rank,
            "exact_count": count, "exact_ratio": count / result.samples if result.samples else None,
            "cumulative_count": cumulative,
            "cumulative_ratio": cumulative / result.samples if result.samples else None,
            "outside_top_k_count": result.samples - sum(counts),
            "probability_sum": probability_sum,
            "mean_probability": probability_sum / result.samples if result.samples else None,
            "cumulative_mean_probability": (
                cumulative_probability_sum / result.samples if result.samples else None
            ),
        })
    return rows


class VariantDataset(Dataset):
    def __init__(self, root: Path, dataset_name: str, class_index: dict[str, list[str]], transform):
        self.root = root
        self.dataset_name = dataset_name
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        by_wnid = {entry[0]: int(index) for index, entry in class_index.items()}

        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {root}")
        for category in sorted(path for path in root.iterdir() if path.is_dir()):
            if dataset_name == "imagenetv2":
                try:
                    label = int(category.name)
                except ValueError as error:
                    raise ValueError(f"ImageNet-V2 category is not numeric: {category}") from error
                if label not in range(len(class_index)):
                    raise ValueError(f"ImageNet-V2 category is outside [0, 999]: {category.name}")
            else:
                if category.name not in by_wnid:
                    raise ValueError(f"Unknown ImageNet WNID in {root}: {category.name}")
                label = by_wnid[category.name]
            for path in sorted(category.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                    self.samples.append((path, label))

        if not self.samples:
            raise ValueError(f"No supported images found under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                return self.transform(image), label
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Cannot read image {path}: {error}") from error


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"Config file does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream) or {}
    except (OSError, yaml.YAMLError) as error:
        raise SystemExit(f"Cannot read config {path}: {error}") from error
    if not isinstance(config, dict):
        raise SystemExit("Config must contain a YAML mapping")
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(sorted(unknown))}")
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> tuple[argparse.Namespace, Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs/evaluation/1_clip_zero_shot.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--class-index", type=Path)
    parser.add_argument("--class-names", type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--idea")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--plot-config", type=Path)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--devices", nargs="+")
    device_group.add_argument("--device", help=argparse.SUPPRESS)
    parser.add_argument("--prompt-template")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seeds", type=int, nargs="+")
    seed_group.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int,
                        help="Optionally evaluate only the first N samples of each dataset.")
    cli = parser.parse_args()
    config_path = resolve_path(cli.config)
    config = load_config(config_path)
    if "device" in config:
        if "devices" in config:
            raise SystemExit("Config cannot contain both device and devices")
        config["devices"] = [config.pop("device")]
    if "seed" in config:
        if "seeds" in config:
            raise SystemExit("Config cannot contain both seed and seeds")
        config["seeds"] = [config.pop("seed")]
    values = dict(DEFAULTS)
    values.update(config)
    for key in CONFIG_KEYS - {"log_file", "seed", "device"}:
        value = getattr(cli, key, None)
        if value is not None:
            values[key] = value
    if cli.device is not None:
        values["devices"] = [cli.device]
    if cli.seed is not None:
        values["seeds"] = [cli.seed]
    for key in ("data_root", "class_index", "class_names", "model_root", "output_root", "plot_config"):
        values[key] = resolve_path(values[key])
    idea = values["idea"]
    if idea is not None and not isinstance(idea, str):
        raise SystemExit("idea must be a string or null")
    if isinstance(idea, str):
        idea = "_".join(idea.split())
        if idea in {".", ".."} or any(character in idea for character in ("/", "\\", "\0")):
            raise SystemExit("idea must be a single directory-safe name without path separators")
    values["idea"] = idea or None
    if values["idea"] is not None:
        values["output_root"] = values["output_root"] / f"idea_{values['idea']}"
    if not values["datasets"] or any(name not in DATASET_NAMES for name in values["datasets"]):
        raise SystemExit(f"datasets must contain only: {', '.join(DATASET_NAMES)}")
    if not values["models"] or any(name not in MODEL_PATHS for name in values["models"]):
        raise SystemExit(f"models must contain only: {', '.join(MODEL_PATHS)}")
    max_k = 200 if any(name in {"imagenet-a", "imagenet-r"} for name in values["datasets"]) else 1000
    if (not isinstance(values["top_k"], int) or isinstance(values["top_k"], bool)
            or not 1 <= values["top_k"] <= max_k):
        raise SystemExit(f"top_k must be an integer in [1, {max_k}] for the selected datasets")
    if values["batch_size"] < 1 or values["num_workers"] < 0:
        raise SystemExit("batch_size must be positive and num_workers must be non-negative")
    if (not isinstance(values["devices"], list) or not values["devices"] or
            any(not isinstance(device, str) or not device for device in values["devices"])):
        raise SystemExit("devices must be a non-empty list of device names")
    if len(set(values["devices"])) != len(values["devices"]):
        raise SystemExit("devices must not contain duplicate values")
    for device_name in values["devices"]:
        try:
            device = torch.device(device_name)
        except (RuntimeError, ValueError) as error:
            raise SystemExit(f"Invalid device {device_name}: {error}") from error
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise SystemExit(f"CUDA is unavailable, cannot use {device_name}")
            index = device.index if device.index is not None else 0
            if index >= torch.cuda.device_count():
                raise SystemExit(
                    f"CUDA device index {index} is unavailable; found {torch.cuda.device_count()} GPUs"
                )
    if (not isinstance(values["seeds"], list) or not values["seeds"] or
            any(not isinstance(seed, int) or isinstance(seed, bool) for seed in values["seeds"])):
        raise SystemExit("seeds must be a non-empty list of integers")
    if len(set(values["seeds"])) != len(values["seeds"]):
        raise SystemExit("seeds must not contain duplicate values")
    if values["limit"] is not None and values["limit"] < 1:
        raise SystemExit("limit must be positive")
    return argparse.Namespace(**values), config_path


def setup_logging(output_root: Path, log_file: str) -> logging.Logger:
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_file)
    if not log_path.is_absolute():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = artifact_path(output_root / log_path.with_name(
            f"{log_path.stem}_{timestamp}{log_path.suffix or '.log'}"
        ))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("clip_zero_shot")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(writable(log_path), mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    warnings_logger = logging.getLogger("py.warnings")
    warnings_logger.handlers.clear()
    warnings_logger.setLevel(logging.WARNING)
    warnings_logger.propagate = False
    warnings_logger.addHandler(handler)
    logging.captureWarnings(True)
    worker_filter = "ignore:pkg_resources is deprecated as an API:UserWarning"
    existing_filters = os.environ.get("PYTHONWARNINGS")
    os.environ["PYTHONWARNINGS"] = (
        f"{existing_filters},{worker_filter}" if existing_filters else worker_filter
    )
    logger.info("run log: %s", log_path)
    return logger


def clear_previous_outputs(output_root: Path) -> None:
    """Do not expose a previous run's results while replacing the same idea."""
    output_root.mkdir(parents=True, exist_ok=True)
    result_names = (
        "results.json", "results.csv", "average_results.json", "average_results.csv",
        "average_results.md",
        "rank_distribution.json", "rank_distribution.csv", "rank_distribution.md",
        "prediction_probability.json", "prediction_probability.csv", "prediction_probability.md",
        "resolved_config.yaml", "task_assignments.json",
        "COMPUTE_COMPLETED.json", "PLOTS_COMPLETED.json", "PLOTS_FAILED.json", "COMPLETED.json",
        "overview.md",
    )
    # Also clear the previous flat layout when replacing the same experiment.
    result_roots = [output_root, output_root / "summary"]
    task_roots = [output_root / dataset / population
                  for dataset in DATASET_NAMES for population in POPULATIONS]
    model_roots = [root / model_directory(model) for root in task_roots for model in MODEL_PATHS]
    result_roots.extend([*task_roots, *model_roots])
    for root in result_roots:
        for name in result_names:
            artifact_path(root / name).unlink(missing_ok=True)
    plot_roots = [output_root / "rank_plots", output_root / "summary/plot_bundle",
                  output_root / "summary/plots"]
    plot_roots.extend(root / "plots" for root in [*task_roots, *model_roots])
    figure_patterns = [f"{stem}{suffix}.{extension}"
                       for stem, _ in METRIC_FIGURES.values()
                       for suffix in ("", "_*") for extension in ("png", "pdf")]
    for root in plot_roots:
        for extension in ("png", "pdf"):
            format_root = root / extension
            for pattern in [f"rank_distribution_*.{extension}", *figure_patterns]:
                for path in format_root.glob(pattern):
                    path.unlink()
            if format_root.is_dir() and not any(format_root.iterdir()):
                format_root.rmdir()
        for pattern in ["rank_distribution_*.png", "rank_distribution_*.pdf",
                        "rank_distribution_data.csv", "rank_distribution_config.json",
                        "plot_clip_rank_distribution.py", "publication_style.py", *figure_patterns]:
            for path in root.glob(pattern):
                path.unlink()
    # Remove only empty generated directories; keep unrelated notes and other files.
    for root in result_roots:
        for category in ("metrics", "metadata", "reports", "logs"):
            folder = root / category
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
    for root in [*plot_roots, *model_roots, *task_roots, *(output_root / name for name in DATASET_NAMES),
                 output_root / "summary"]:
        if root.is_dir() and not any(root.iterdir()):
            root.rmdir()


def load_class_index(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as stream:
        class_index = json.load(stream)
    if not isinstance(class_index, dict) or len(class_index) != 1000:
        raise ValueError(f"Expected a 1000-class ImageNet mapping: {path}")
    return {str(index): value for index, value in class_index.items()}


def load_class_names(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    names = payload.get("classes") if isinstance(payload, dict) else payload
    if (not isinstance(names, list) or len(names) != 1000 or
            any(not isinstance(name, str) or not name.strip() for name in names)):
        raise ValueError(f"Expected 1000 non-empty ImageNet class names: {path}")
    return names


def candidate_class_indices(dataset: VariantDataset, dataset_name: str) -> list[int]:
    if dataset_name not in {"imagenet-a", "imagenet-r"}:
        return list(range(1000))
    indices = sorted({label for _, label in dataset.samples})
    if len(indices) != 200:
        raise ValueError(
            f"{dataset_name} must contain exactly 200 classes for the standard protocol; "
            f"found {len(indices)}"
        )
    return indices


def encode_text(clip_module, model, names: Iterable[str], prompt_template: str, device: torch.device):
    prompts = [prompt_template.format(name) for name in names]
    tokens = clip_module.tokenize(prompts).to(device)
    with torch.inference_mode():
        features = model.encode_text(tokens)
        features /= features.norm(dim=-1, keepdim=True)
    return features


def evaluate_dataset(model, text_features, dataset: Dataset, batch_size: int, num_workers: int,
                     device: torch.device, model_name: str, dataset_name: str, seed: int,
                     limit: int | None, progress_position: int,
                     candidate_indices: list[int], population: str = "all", top_k: int = 10):
    if population not in POPULATIONS:
        raise ValueError(f"Unknown population: {population}")
    if not 1 <= top_k <= len(candidate_indices):
        raise ValueError("top_k must be within the candidate class count")
    if limit is not None:
        dataset = torch.utils.data.Subset(dataset, range(min(limit, len(dataset))))
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
        "generator": generator,
    }
    if num_workers > 0:
        loader_kwargs["multiprocessing_context"] = "spawn"
    loader = DataLoader(dataset, **loader_kwargs)
    correct = 0
    samples = 0
    group_samples = 0
    rank_counts = torch.zeros(top_k, dtype=torch.long, device=device)
    probability_sums = torch.zeros(top_k, dtype=torch.float64, device=device)
    global_class_indices = torch.tensor(candidate_indices, device=device)
    progress = tqdm(
        loader, desc=f"{device} / {model_name} / {dataset_name} / {population} / seed={seed}",
        unit="batch", position=progress_position, leave=(progress_position == 0),
        disable=not sys.stderr.isatty(),
    )
    with torch.inference_mode():
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            image_features = model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            logits = 100.0 * image_features @ text_features.T
            probabilities = logits.float().softmax(dim=-1)
            # Stable ties follow candidate class order (ascending global class index).
            order = probabilities.argsort(dim=-1, descending=True, stable=True)
            top_classes = global_class_indices[order[:, :top_k]]
            is_correct = top_classes[:, 0] == labels
            selected = (torch.ones_like(is_correct) if population == "all" else
                        is_correct if population == "correct" else ~is_correct)
            sorted_probabilities = probabilities.gather(1, order[:, :top_k])
            # Sum over samples, not over batch means; uneven batches retain their weight.
            probability_sums += sorted_probabilities[selected].double().sum(dim=0)
            matches = top_classes == labels[:, None]
            rank_counts += (matches & selected[:, None]).sum(dim=0)
            group_samples += int(selected.sum().item())
            correct += int(is_correct.sum().item())
            samples += labels.numel()
            progress.set_postfix(accuracy=f"{100 * correct / samples:.2f}%")
    return samples, correct, group_samples, rank_counts.tolist(), probability_sums.tolist()


def write_rank_results(results: list[RankResult], output_root: Path, *, complete: bool = False):
    rows = [row for result in results for row in rank_rows(result)]
    with atomic_output(artifact_path(output_root / "rank_distribution.json")) as stream:
        json.dump({"complete": complete, "rows": rows}, stream, indent=2, ensure_ascii=False)
    with atomic_output(artifact_path(output_root / "rank_distribution.csv"), newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# CLIP Zero-shot 正确标签排名分布", "",
        f"状态：{'全部任务完成' if complete else '部分任务完成，统计持续更新'}。", "",
        "按候选类别 logits 的 float32 softmax 概率降序排列；概率相同时按候选类别索引升序。",
        "恰好第 m 名 = 标签排名等于 m 的样本数 / 该分组样本数；"
        "前 m 名累计 = 第 1 至第 m 名计数之和 / 该分组样本数。",
        "所有比例以当前分组为分母，空分组记为 N/A，不记为 0%。",
        "correct / incorrect 按 Top-1 是否正确划分：正确组第 1 名占比必为 100%，错误组必为 0%。",
        "zero-shot 无随机增强，默认仅记录 seed 42；不同 seed 不是独立统计重复。", "",
    ]
    for result in results:
        lines.extend([
            f"## {result.model} / {result.dataset} / {result.population} / seed {result.seed}", "",
            f"分组样本数：{result.samples} / 总样本数：{result.total_samples}；"
            f"候选类别数：{result.candidate_classes}；设备：`{result.device}`。", "",
            "| m | 恰好第 m 名数量 | 恰好第 m 名比例 | 前 m 名累计数量 | 前 m 名累计比例 |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in rank_rows(result):
            exact = f"{100 * row['exact_ratio']:.4f}%" if result.samples else "N/A"
            cumulative = f"{100 * row['cumulative_ratio']:.4f}%" if result.samples else "N/A"
            lines.append(f"| {row['rank']} | {row['exact_count']} | {exact} | "
                         f"{row['cumulative_count']} | {cumulative} |")
        outside = result.samples - sum(result.counts)
        outside_ratio = f"{100 * outside / result.samples:.4f}%" if result.samples else "N/A"
        lines.extend(["", f"前 {len(result.counts)} 名之外：{outside}（{outside_ratio}）。", ""])
    atomic_text(artifact_path(output_root / "rank_distribution.md"), "\n".join(lines))


def write_probability_results(results: list[RankResult], output_root: Path, *, complete: bool = False):
    rank_only_fields = {"exact_count", "exact_ratio", "cumulative_count", "cumulative_ratio",
                        "outside_top_k_count"}
    rows = [{key: value for key, value in row.items() if key not in rank_only_fields}
            for result in results for row in rank_rows(result)]
    with atomic_output(artifact_path(output_root / "prediction_probability.json")) as stream:
        json.dump({"complete": complete, "rows": rows}, stream, indent=2, ensure_ascii=False)
    with atomic_output(artifact_path(output_root / "prediction_probability.csv"), newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# CLIP Zero-shot Top-k 平均预测概率", "",
        f"状态：{'全部任务完成' if complete else '部分任务完成，统计持续更新'}。", "",
        "每张图像先在全部候选类别上做 float32 softmax，再将预测概率降序排列为 p_(1), p_(2), …。",
        "第 m 大平均预测概率 = 分组中所有样本 p_(m) 的总和 / 分组样本数；"
        "前 m 项累计均值 = 第 1 至第 m 大平均预测概率之和。",
        "累计值也等于每个样本前 m 大预测概率之和的分组平均；截取前 k 项后不重新归一化。",
        "分组 all / correct / incorrect 分别表示全部 / Top-1 正确 / Top-1 错误样本；"
        "各组用自己的样本数作为分母。空分组记为 N/A。",
        "这里按概率大小统计，不以真实标签的类别索引作为第 m 项。",
        "zero-shot 无随机增强，默认只记录 seed 42。CSV/JSON 保存原始概率，表中显示百分比。", "",
    ]
    for result in results:
        lines.extend([
            f"## {result.model} / {result.dataset} / {result.population} / seed {result.seed}", "",
            f"分组样本数：{result.samples} / 总样本数：{result.total_samples}；"
            f"候选类别数：{result.candidate_classes}；设备：`{result.device}`。", "",
            "| m | 第 m 大平均预测概率 | 前 m 项平均预测概率累和 |",
            "| ---: | ---: | ---: |",
        ])
        for row in rank_rows(result):
            mean = f"{100 * row['mean_probability']:.6f}%" if result.samples else "N/A"
            cumulative = f"{100 * row['cumulative_mean_probability']:.6f}%" if result.samples else "N/A"
            lines.append(f"| {row['rank']} | {mean} | {cumulative} |")
        lines.append("")
    atomic_text(artifact_path(output_root / "prediction_probability.md"), "\n".join(lines))


def write_grouped_results(results: list[Result], ranks: list[RankResult], output_root: Path,
                          *, complete: bool = False, completed_tasks=None):
    """Persist dataset/task reports and a separate, unpooled experiment summary."""
    summary_root = output_root / "summary"
    summary_root.mkdir(parents=True, exist_ok=True)
    if results:
        write_results(results, summary_root)
    write_rank_results(ranks, summary_root, complete=complete)
    write_probability_results(ranks, summary_root, complete=complete)
    groups = defaultdict(list)
    for result in ranks:
        groups[(result.dataset, result.population, result.model)].append(result)
    for (dataset, population, model), group in groups.items():
        task_root = output_root / dataset / population / model_directory(model)
        task_root.mkdir(parents=True, exist_ok=True)
        task_complete = complete or (model, dataset, population) in (completed_tasks or set())
        write_rank_results(group, task_root, complete=task_complete)
        write_probability_results(group, task_root, complete=task_complete)
        accuracies = [row for row in results if row.dataset == dataset and row.model == model]
        if population == "all" and accuracies:
            write_results(accuracies, task_root)

    def percent(value):
        return "N/A" if value is None else f"{100 * value:.4f}%"

    lines = [
        "# CLIP Zero-shot 汇总索引", "",
        f"统计状态：{'全部任务完成' if complete else '部分任务完成，持续更新'}。", "",
        "结果依次按数据集、任务 all / correct / incorrect、模型分开。每行保留各任务自己的分母，"
        "不混合数据集或任务求平均；k 见各行。绘图状态请查看日志和对应 plots 目录。", "",
        "完整统计：[正确标签排名](../metrics/rank_distribution.md) · "
        "[平均预测概率](../metrics/prediction_probability.md)。", "",
        "| 数据集 | 任务 | 模型 | Seed | 分组/总样本 | k | 标签前 k 比例 | 第 1 大平均概率 | 前 k 项平均概率累和 | 详情 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for result in ranks:
        rows = rank_rows(result)
        relative = f"../../{result.dataset}/{result.population}/{model_directory(result.model)}"
        links = (f"[排名]({relative}/metrics/rank_distribution.md) · "
                 f"[概率]({relative}/metrics/prediction_probability.md) · [图表]({relative}/plots/)")
        lines.append(
            f"| {result.dataset} | {result.population} | {result.model} | {result.seed} | "
            f"{result.samples}/{result.total_samples} | {len(result.counts)} | "
            f"{percent(rows[-1]['cumulative_ratio'])} | {percent(rows[0]['mean_probability'])} | "
            f"{percent(rows[-1]['cumulative_mean_probability'])} | {links} |"
        )
    (writable(artifact_path(summary_root / "overview.md"))).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_results(results: list[Result], output_root: Path):
    output_root.mkdir(parents=True, exist_ok=True)
    with atomic_output(artifact_path(output_root / "results.json")) as stream:
        json.dump([asdict(result) for result in results], stream, indent=2, ensure_ascii=False)
    with atomic_output(artifact_path(output_root / "results.csv"), newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def average_results(results: list[Result], models: list[str], datasets: list[str]) -> list[dict]:
    averages = []
    for model_name in models:
        for dataset_name in datasets:
            group = [result for result in results
                     if result.model == model_name and result.dataset == dataset_name]
            if not group:
                continue
            accuracies = [result.top1_accuracy for result in group]
            averages.append({
                "idea": group[0].idea,
                "model": model_name,
                "dataset": dataset_name,
                "num_seeds": len(group),
                "seeds": [result.seed for result in group],
                "samples_per_seed": group[0].samples,
                "device": group[0].device,
                "average_top1_accuracy": statistics.fmean(accuracies),
                "std_top1_accuracy": statistics.pstdev(accuracies),
                "min_top1_accuracy": min(accuracies),
                "max_top1_accuracy": max(accuracies),
                "prompt_template": group[0].prompt_template,
            })
    return averages


def write_average_results(averages: list[dict], output_root: Path,
                          models: list[str], datasets: list[str]):
    with atomic_output(artifact_path(output_root / "average_results.json")) as stream:
        json.dump(averages, stream, indent=2, ensure_ascii=False)
    csv_rows = [{**row, "seeds": " ".join(map(str, row["seeds"]))} for row in averages]
    with atomic_output(artifact_path(output_root / "average_results.csv"), newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    by_pair = {(row["model"], row["dataset"]): row for row in averages}
    lines = [
        "# Average Top-1 Accuracy",
        "",
    ]
    if averages[0].get("idea") is not None:
        lines.extend([f"Idea: `{averages[0]['idea']}`", ""])
    lines.extend([
        "Seeds: " + ", ".join(map(str, averages[0]["seeds"])),
        "",
        "Values are mean +/- population standard deviation across seeds.",
        "",
        "| Model | " + " | ".join(datasets) + " |",
        "| --- | " + " | ".join("---:" for _ in datasets) + " |",
    ])
    for model_name in models:
        cells = []
        for dataset_name in datasets:
            row = by_pair[(model_name, dataset_name)]
            mean = 100 * row["average_top1_accuracy"]
            std = 100 * row["std_top1_accuracy"]
            cells.append(f"{mean:.4f}% +/- {std:.4f}%")
        lines.append(f"| {model_name} | " + " | ".join(cells) + " |")
    lines.append("")
    atomic_text(artifact_path(output_root / "average_results.md"), "\n".join(lines))


def evaluate_job(clip_module, args, class_index, names, model_name: str, dataset_name: str,
                 population: str, device_name: str, progress_position: int,
                 logger: logging.Logger) -> tuple[list[Result], list[RankResult]]:
    device = torch.device(device_name)
    model_path = args.model_root / MODEL_FILES[model_name]
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {model_path}")

    logger.info("starting %s / %s / %s on %s", model_name, dataset_name, population, device)
    tqdm.write(f"[INFO] {device}: loading {model_name} for {dataset_name} / {population}", file=sys.stdout)
    sys.stdout.flush()
    model, preprocess = clip_module.load(str(model_path), device=device, jit=False)
    model.eval()
    dataset = VariantDataset(args.data_root / dataset_name, dataset_name, class_index, preprocess)
    candidate_indices = candidate_class_indices(dataset, dataset_name)
    candidate_names = [names[index] for index in candidate_indices]
    text_features = encode_text(
        clip_module, model, candidate_names, args.prompt_template, device
    )
    logger.info("%s uses %d candidate classes", dataset_name, len(candidate_indices))
    job_results = []
    rank_results = []
    try:
        for seed in args.seeds:
            samples, correct, group_samples, counts, probability_sums = evaluate_dataset(
                model, text_features, dataset, args.batch_size, args.num_workers,
                device, model_name, dataset_name, seed, args.limit, progress_position,
                candidate_indices, population, args.top_k,
            )
            result = Result(
                model=model_name,
                dataset=dataset_name,
                samples=samples,
                correct=correct,
                top1_accuracy=correct / samples,
                candidate_classes=len(candidate_indices),
                class_names_source=args.class_names.name,
                prompt_template=args.prompt_template,
                seed=seed,
                device=str(device),
                idea=args.idea,
            )
            if population == "all":
                job_results.append(result)
            rank_results.append(RankResult(
                model=model_name, dataset=dataset_name, population=population,
                seed=seed, device=str(device), total_samples=samples, samples=group_samples,
                candidate_classes=len(candidate_indices), counts=counts,
                prompt_template=args.prompt_template, class_names_source=args.class_names.name,
                idea=args.idea,
                probability_sums=probability_sums,
            ))
            tqdm.write(
                f"[RESULT] {device} seed={seed} {model_name} {dataset_name} / {population}: "
                f"group={group_samples}/{samples}, overall top1={100 * result.top1_accuracy:.4f}%",
                file=sys.stdout,
            )
            sys.stdout.flush()
            logger.info("result %s seed=%d %s %s %s: %d/%d (%.4f%%)", device, seed,
                        model_name, dataset_name, population, correct, samples,
                        100 * result.top1_accuracy)
    finally:
        del text_features, model
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    return job_results, rank_results


def run_device_queue(clip_module, args, class_index, names, device_name: str,
                     jobs: list[tuple[str, str, str]], progress_position: int,
                     logger: logging.Logger, record_results,
                     *, overall: OverallProgress | None = None):
    logger.info("assigned to %s: %s", device_name, jobs)
    for model_name, dataset_name, population in jobs:
        if overall is not None:
            overall.start_subtask()
        try:
            job_results, rank_results = evaluate_job(
                clip_module, args, class_index, names, model_name, dataset_name,
                population, device_name, progress_position, logger,
            )
        except BaseException:
            if overall is not None:
                overall.advance(1, failed=1, finish_active=1)
            raise
        record_results(job_results, rank_results)
        if overall is not None:
            overall.advance(1, finish_active=1)


def assign_jobs(models: list[str], datasets: list[str], devices: list[str]) -> dict[str, list[tuple]]:
    """Each device has one serial queue of model × dataset × population tasks."""
    jobs = list(product(models, datasets, POPULATIONS))
    assignments = {device: [] for device in devices[:min(len(devices), len(jobs))]}
    active_devices = list(assignments)
    for index, job in enumerate(jobs):
        assignments[active_devices[index % len(active_devices)]].append(job)
    return assignments


def main():
    args, config_path = parse_args()
    args.output_root = new_execution(args.output_root)
    # Validate plotting settings before loading checkpoints or touching previous outputs.
    from plot_clip_rank_distribution import load_plot_config, plot_bundle
    plot_config = load_plot_config(args.plot_config)
    clear_previous_outputs(args.output_root)
    logger = setup_logging(args.output_root, args.log_file)
    logger.info("config: %s", config_path)
    logger.info("resolved arguments: %s", vars(args))
    with atomic_output(artifact_path(args.output_root / "resolved_config.yaml")) as stream:
        yaml.safe_dump({key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()}, stream, sort_keys=False)
    import clip

    class_index = load_class_index(args.class_index)
    names = load_class_names(args.class_names)
    results: list[Result] = []
    rank_results: list[RankResult] = []
    results_lock = Lock()
    model_order = {name: index for index, name in enumerate(args.models)}
    dataset_order = {name: index for index, name in enumerate(args.datasets)}
    seed_order = {seed: index for index, seed in enumerate(args.seeds)}
    population_order = {name: index for index, name in enumerate(POPULATIONS)}
    completed_tasks = set()

    def record_results(job_results: list[Result], job_ranks: list[RankResult]):
        with results_lock:
            results.extend(job_results)
            results.sort(key=lambda result: (
                model_order[result.model], dataset_order[result.dataset], seed_order[result.seed]
            ))
            rank_results.extend(job_ranks)
            rank_results.sort(key=lambda result: (
                model_order[result.model], dataset_order[result.dataset],
                population_order[result.population], seed_order[result.seed],
            ))
            from task_outputs import complete_task_outputs
            task_keys = {(r.model, r.dataset, r.population) for r in job_ranks}
            completed_tasks.update(task_keys)
            write_grouped_results(results, rank_results, args.output_root,
                                  completed_tasks=completed_tasks)
            # Matplotlib and shared summaries are serialized by results_lock.
            # Only the just-completed task is redrawn, not every earlier task.
            for model, dataset, population in task_keys:
                task_root = args.output_root / dataset / population / model_directory(model)
                def plot():
                    plot_bundle(artifact_path(args.output_root / "summary/rank_distribution.csv"),
                                args.plot_config, args.output_root,
                                task_keys={(model, dataset, population)})
                complete_task_outputs(task_root, plot if plot_config["enabled"] else None)

    assignments = assign_jobs(args.models, args.datasets, args.devices)
    devices = list(assignments)
    worker_count = len(devices)
    job_count = sum(map(len, assignments.values()))
    with atomic_output(artifact_path(args.output_root / "task_assignments.json")) as stream:
        json.dump(assignments, stream, indent=2)
    print(f"[INFO] scheduling {job_count} jobs across {len(devices)} devices: "
          f"{', '.join(devices)}", flush=True)
    logger.info("scheduling %d jobs across devices: %s", job_count, devices)

    with OverallProgress(job_count, desc="Overall", unit="tasks") as overall:
        if worker_count == 1:
            run_device_queue(
                clip, args, class_index, names, devices[0], assignments[devices[0]],
                overall.child_position(0), logger, record_results, overall=overall,
            )
        else:
            with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="clip-gpu") as executor:
                futures = [
                    executor.submit(
                        run_device_queue, clip, args, class_index, names, device_name,
                        device_jobs, overall.child_position(position), logger, record_results,
                        overall=overall,
                    )
                    for position, (device_name, device_jobs) in enumerate(assignments.items())
                ]
                for future in as_completed(futures):
                    future.result()

    averages = average_results(results, args.models, args.datasets)
    write_grouped_results(results, rank_results, args.output_root, complete=True)
    write_average_results(averages, args.output_root / "summary", args.models, args.datasets)
    if plot_config["enabled"]:
        # Every task already rendered its own figures. Do not overwrite them
        # during final aggregation, especially if that aggregation is interrupted.
        print(f"[SUCCESS] plots: {args.output_root}/<dataset>/<task>/<model>/plots/", flush=True)
    for row in averages:
        print(f"[AVERAGE] {row['model']} {row['dataset']}: "
              f"{100 * row['average_top1_accuracy']:.4f}% +/- "
              f"{100 * row['std_top1_accuracy']:.4f}%", flush=True)
        logger.info("average %s %s: %.4f%% +/- %.4f%%", row["model"], row["dataset"],
                    100 * row["average_top1_accuracy"], 100 * row["std_top1_accuracy"])
    logger.info("wrote grouped results and summary to %s", args.output_root)
    partition_summaries(args.output_root)
    writable(artifact_path(args.output_root / "COMPLETED.json")).write_text(json.dumps({"status": "complete"}) + "\n")
    print(f"[INFO] summary: {artifact_path(args.output_root / 'summary/overview.md')}")


if __name__ == "__main__":
    main()
