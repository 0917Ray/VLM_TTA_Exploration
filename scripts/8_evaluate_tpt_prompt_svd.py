#!/usr/bin/env python3
"""Collect complete paired prompt singular spectra before and after episodic TPT."""

from __future__ import annotations

from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from output_summaries import partition_summaries
from overall_progress import OverallProgress


import argparse
import csv
import importlib
import json
import logging
import math
import multiprocessing
import os
import statistics
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from evaluate_tpt import (
    DATASET_NAMES, MODEL_FILES, TPTClassifier, TPTTransform,
    candidate_class_indices, initialize_progress_lock, load_class_index,
    load_class_names, set_seed, tune_prompt,
)

_shared = importlib.import_module("4_evaluate_datawise_lr_tpt")
from runtime_optimizations import configure_cpu_threads, dataloader_worker_init, unpack_views_batch

configure_cpu_threads(2)
IdentifiedVariantDataset = _shared.IdentifiedVariantDataset
atomic_write_json = _shared.atomic_write_json
atomic_write_text = _shared.atomic_write_text
json_ready = _shared.json_ready
safe_component = _shared.safe_component
slugify = _shared.slugify

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "data_root": "data/raw", "class_index": "configs/visualization/imagenet_class_index.json",
    "class_names": "configs/evaluation/imagenet_classes_tpt.json", "model_root": "models",
    "output_root": "runs/8_tpt_prompt_svd", "idea": None, "run_name": None,
    "datasets": ["imagenet-a"], "models": ["ViT-B/16"], "devices": ["cuda:0"],
    "seeds": [123], "num_workers": 2, "limit": None, "views": 64,
    "selection_fraction": 0.1, "tta_steps": 1, "learning_rate": 0.005,
    "weight_decay": 0.01, "prompt_init": "a photo of a", "resolution": 224,
    "print_frequency": 100, "top_k": 5, "matrix_scope": "context", "full_prompt_class_index": None,
    "save_prompt_matrices": False,
    "plot": {"enabled": True, "config": "configs/visualization/8_tpt_prompt_svd.yaml"},
}


def project_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evaluation/8_tpt_prompt_svd.yaml")
    for key in ("data_root", "class_index", "class_names", "model_root", "output_root",
                "idea", "run_name", "prompt_init", "matrix_scope"):
        parser.add_argument("--" + key.replace("_", "-"))
    for key in ("datasets", "models", "devices", "seeds"):
        parser.add_argument("--" + key, nargs="+", type=int if key == "seeds" else str)
    for key in ("num_workers", "limit", "views", "tta_steps", "resolution",
                "print_frequency", "top_k", "full_prompt_class_index"):
        parser.add_argument("--" + key.replace("_", "-"), type=int)
    for key in ("selection_fraction", "learning_rate", "weight_decay"):
        parser.add_argument("--" + key.replace("_", "-"), type=float)
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--save-prompt-matrices", action=argparse.BooleanOptionalAction, default=None)
    cli = parser.parse_args(argv)
    source = project_path(cli.config)
    with source.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or set(config) - set(DEFAULTS):
        raise ValueError("Config must be a mapping with known fields only")
    values = {**DEFAULTS, **config}
    for key in DEFAULTS.keys() - {"plot"}:
        if getattr(cli, key, None) is not None:
            values[key] = getattr(cli, key)
    plot = values["plot"]
    if not isinstance(plot, dict) or set(plot) - {"enabled", "config"}:
        raise ValueError("plot accepts only enabled and config")
    values["plot"] = {**DEFAULTS["plot"], **plot}
    if cli.plot is not None:
        values["plot"]["enabled"] = cli.plot
    if not isinstance(values["plot"]["enabled"], bool):
        raise ValueError("plot.enabled must be boolean")
    if not isinstance(values["save_prompt_matrices"], bool):
        raise ValueError("save_prompt_matrices must be boolean")
    for key in ("data_root", "class_index", "class_names", "model_root", "output_root"):
        values[key] = project_path(values[key])
    values["plot"]["config"] = project_path(values["plot"]["config"])
    for key, allowed in (("datasets", DATASET_NAMES), ("models", MODEL_FILES)):
        entries = values[key]
        if (not isinstance(entries, list) or not entries or
                any(not isinstance(x, str) or x not in allowed for x in entries) or
                len(set(entries)) != len(entries)):
            raise ValueError(f"{key} must be a nonempty, unique list from {list(allowed)}")
    seeds = values["seeds"]
    if (not isinstance(seeds, list) or not seeds or
            any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds) or
            len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be unique integers in [0, 2**32)")
    for key in ("num_workers", "views", "tta_steps", "resolution", "print_frequency", "top_k"):
        minimum = 0 if key == "num_workers" else 1
        if type(values[key]) is not int or values[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if values["top_k"] > 1000:
        raise ValueError("top_k must be <= 1000 (classification ranks; SVD display uses plot.top_k)")
    if values["limit"] is not None and (type(values["limit"]) is not int or values["limit"] < 1):
        raise ValueError("limit must be null or a positive integer")
    for key in ("selection_fraction", "learning_rate", "weight_decay"):
        value = values[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not 0 < values["selection_fraction"] <= 1:
        raise ValueError("selection_fraction must be in (0, 1]")
    if not isinstance(values["prompt_init"], str) or not values["prompt_init"].replace("_", " ").strip():
        raise ValueError("prompt_init must be a nonempty string")
    if values["matrix_scope"] not in ("context", "full_prompt"):
        raise ValueError("matrix_scope must be context or full_prompt")
    class_id = values["full_prompt_class_index"]
    if class_id is not None and (type(class_id) is not int or not 0 <= class_id < 1000):
        raise ValueError("full_prompt_class_index must be null or an integer in [0, 999]")
    if values["matrix_scope"] == "context" and class_id is not None:
        raise ValueError("full_prompt_class_index is only used with full_prompt")
    devices = values["devices"]
    if (not isinstance(devices, list) or not devices or
            any(not isinstance(x, str) for x in devices) or len(set(devices)) != len(devices)):
        raise ValueError("devices must be a nonempty unique list")
    canonical_devices = []
    for name in devices:
        device = torch.device(name)
        if device.type not in ("cpu", "cuda") or (device.type == "cpu" and device.index is not None):
            raise ValueError("Only cpu and cuda:N devices are supported")
        index = device.index if device.index is not None else 0
        if device.type == "cuda" and (not torch.cuda.is_available() or index >= torch.cuda.device_count()):
            raise ValueError(f"Unavailable device: {name}")
        canonical_devices.append(f"cuda:{index}" if device.type == "cuda" else "cpu")
    if len(set(canonical_devices)) != len(canonical_devices):
        raise ValueError("devices contains aliases for the same device")
    values["devices"] = canonical_devices
    for key in ("idea", "run_name"):
        values[key] = safe_component(values[key], key)
    if values["plot"]["enabled"]:
        importlib.import_module("8_plot_tpt_prompt_svd").load_config(values["plot"]["config"])
    return argparse.Namespace(**values), source


def validate_inputs(args):
    for path in (args.class_index, args.class_names,
                 *(args.model_root / MODEL_FILES[name] for name in args.models)):
        if not path.is_file():
            raise FileNotFoundError(path)
    for name in args.datasets:
        if not (args.data_root / name).is_dir():
            raise FileNotFoundError(args.data_root / name)


def prompt_matrix(learner, scope: str, local_class: int = 0) -> torch.Tensor:
    """The raw input embeddings, before position embeddings or text encoding."""
    context = learner.ctx.detach()
    if scope == "context":
        return context
    if scope != "full_prompt":
        raise ValueError(f"Unknown matrix scope: {scope}")
    return torch.cat((learner.token_prefix[local_class].detach(),
                      context.to(learner.clip_dtype),
                      learner.token_suffix[local_class].detach()), dim=0)


def singular_values(matrix: torch.Tensor) -> np.ndarray:
    """Uncentered, unnormalized, complete descending spectrum; CPU float64 SVD."""
    matrix = matrix.detach().to(device="cpu", dtype=torch.float64)
    if matrix.ndim != 2 or min(matrix.shape) == 0 or not torch.isfinite(matrix).all():
        raise ValueError("SVD requires a finite, nonempty 2D matrix")
    return torch.linalg.svdvals(matrix).numpy()


def write_table(root: Path, stem: str, rows: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(artifact_path(root / f"{stem}.json"), rows)
    with (writable(artifact_path(root / f"{stem}.csv"))).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                         for k, v in row.items()} for row in rows)
    columns = list(rows[0])
    def display(value):
        return f"{value:.8g}" if isinstance(value, float) else str(value)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines += ["| " + " | ".join(display(row[k]) for k in columns) + " |" for row in rows]
    atomic_write_text(artifact_path(root / f"{stem}.md"), "\n".join(lines) + "\n")


def mean_rows(result: dict) -> list[dict]:
    return [{"model": result["model"], "dataset": result["dataset"],
             "matrix_scope": result["matrix_scope"], "full_prompt_class_index": result["full_prompt_class_index"],
             "rank": i + 1, "before": before, "after": after, "delta": after - before,
             "samples": result["samples"], "seeds": [result["seed"]]}
            for i, (before, after) in enumerate(zip(result["mean_before"], result["mean_after"]))]


def aggregate_spectra(results: list[dict], expected_seeds: list[int]) -> list[dict]:
    groups = {}
    for result in results:
        key = (result["model"], result["dataset"], result["matrix_scope"], result["full_prompt_class_index"])
        groups.setdefault(key, []).append(result)
    rows = []
    for group in groups.values():
        if sorted(x["seed"] for x in group) != sorted(expected_seeds):
            raise ValueError("Cannot complete summary: missing or duplicate seeds")
        if len({len(x["mean_before"]) for x in group}) != 1:
            raise ValueError("Cannot aggregate different matrix shapes")
        for rank, template in enumerate(mean_rows(group[0])):
            before = [x["mean_before"][rank] for x in group]
            after = [x["mean_after"][rank] for x in group]
            b, a = statistics.mean(before), statistics.mean(after)
            rows.append({**template, "before": b, "after": a, "delta": a - b,
                         "before_seed_std": statistics.stdev(before) if len(group) > 1 else None,
                         "after_seed_std": statistics.stdev(after) if len(group) > 1 else None,
                         "samples": sum(x["samples"] for x in group), "seeds": expected_seeds,
                         "seed_count": len(group), "aggregation": "equal_weight_seed_means; sample_std_ddof_1"})
    return rows


def prediction_record(logits: torch.Tensor, label: int, candidates: list[int], top_k: int, prefix: str) -> dict:
    """Map dataset-local output columns to global ImageNet labels before scoring."""
    local = logits.detach().topk(min(top_k, len(candidates)), dim=1).indices[0].cpu().tolist()
    predictions = [candidates[index] for index in local]
    return {f"{prefix}_topk_predictions": predictions,
            **{f"{prefix}_top{k}_correct": label in predictions[:k]
               for k in range(1, len(predictions) + 1)}}


def accuracy_rows(results: list[dict]) -> list[dict]:
    """One scalar row per task, without the long spectrum arrays."""
    return [{key: value for key, value in result.items() if key not in ("mean_before", "mean_after")}
            for result in results]


def aggregate_accuracy(results: list[dict], expected_seeds: list[int]) -> list[dict]:
    dimensions = ("model", "dataset", "matrix_scope", "full_prompt_class_index", "top_k",
                  "learning_rate", "tta_steps", "views", "selection_fraction", "weight_decay",
                  "prompt_init", "resolution", "limit")
    groups = {}
    for result in results:
        groups.setdefault(tuple(result[key] for key in dimensions), []).append(result)
    rows = []
    for key, group in groups.items():
        if sorted(result["seed"] for result in group) != sorted(expected_seeds):
            raise ValueError("Cannot complete accuracy summary: missing or duplicate seeds")
        for k in range(1, group[0]["top_k"] + 1):
            before = [result[f"zero_shot_top{k}_accuracy_percent"] for result in group]
            after = [result[f"tpt_top{k}_accuracy_percent"] for result in group]
            gains = [a - b for a, b in zip(after, before)]
            rows.append({**dict(zip(dimensions, key)), "rank": k, "seeds": expected_seeds,
                "seed_count": len(group), "samples": sum(result["samples"] for result in group),
                "samples_per_seed": {str(result["seed"]): result["samples"] for result in group},
                "zero_shot_accuracy_percent": statistics.mean(before),
                "tpt_accuracy_percent": statistics.mean(after),
                "gain_percentage_points": statistics.mean(gains),
                "zero_shot_seed_std_percentage_points": statistics.stdev(before) if len(group) > 1 else None,
                "tpt_seed_std_percentage_points": statistics.stdev(after) if len(group) > 1 else None,
                "gain_seed_std_percentage_points": statistics.stdev(gains) if len(group) > 1 else None,
                "aggregation": "equal_weight_seed_accuracies; sample_std_ddof_1"})
    return rows


def evaluate_task(serialized: dict, model_name: str, dataset_name: str,
                  seed: int, device_name: str, position: int) -> dict:
    args = argparse.Namespace(**serialized)
    task_root = Path(args.output_root) / f"{slugify(model_name)}__{dataset_name}" / f"seed_{seed}"
    task_root.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(f"prompt_svd.{os.getpid()}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(writable(artifact_path(task_root / "task.log")), encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    logging.captureWarnings(True)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("[WARNING] %(message)s"))
    console.addFilter(lambda record: "pkg_resources is deprecated as an API" not in record.getMessage())
    logging.getLogger("py.warnings").handlers = [handler, console]
    logging.getLogger("py.warnings").propagate = False
    matrix_storage = None
    matrix_index = None
    try:
        import clip
        device = torch.device(device_name)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        set_seed(seed)
        np.random.seed(seed)
        torch.backends.cudnn.benchmark = False
        names = load_class_names(Path(args.class_names))
        dataset = IdentifiedVariantDataset(
            Path(args.data_root) / dataset_name, dataset_name, load_class_index(Path(args.class_index)),
            TPTTransform(args.resolution, args.views, True))
        candidates = candidate_class_indices(dataset, dataset_name)
        class_id = None
        local_class = 0
        if args.matrix_scope == "full_prompt":
            class_id = args.full_prompt_class_index if args.full_prompt_class_index is not None else candidates[0]
            if class_id not in candidates:
                raise ValueError(f"Full prompt class {class_id} is outside {dataset_name} candidates")
            local_class = candidates.index(class_id)
        model = TPTClassifier(clip, Path(args.model_root) / MODEL_FILES[model_name],
                              [names[i] for i in candidates], args.prompt_init, device).to(device).eval()
        if int(model.image_encoder.input_resolution) != args.resolution:
            raise ValueError(f"{model_name} requires resolution {model.image_encoder.input_resolution}")
        trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        if len(trainable) != 1 or trainable[0][0] != "prompt_learner.ctx":
            raise ValueError("Expected prompt_learner.ctx to be the sole trainable parameter")
        matrix = prompt_matrix(model.prompt_learner, args.matrix_scope, local_class)
        before = singular_values(matrix)
        shape = list(matrix.shape)
        context_shape = list(model.prompt_learner.ctx.shape)
        if args.limit is not None:
            dataset = Subset(dataset, range(min(args.limit, len(dataset))))
        loader_options = {"batch_size": 1, "shuffle": False, "num_workers": args.num_workers,
                          "pin_memory": device.type == "cuda", "generator": torch.Generator().manual_seed(seed)}
        if args.num_workers:
            loader_options["multiprocessing_context"] = "spawn"
        loader = DataLoader(dataset, **loader_options)
        metadata = {"model": model_name, "dataset": dataset_name, "seed": seed,
                    "matrix_scope": args.matrix_scope, "matrix_shape": shape,
                    "optimized_parameter": "prompt_learner.ctx",
                    "optimized_parameter_shape": context_shape,
                    "optimized_parameter_dtype": str(model.prompt_learner.ctx.dtype),
                    "optimized_parameter_numel": model.prompt_learner.ctx.numel(),
                    "full_prompt_class_index": class_id,
                    "full_prompt_class_name": names[class_id] if class_id is not None else None,
                    "svd": "CPU float64; raw embeddings; no centering/normalization/position embeddings"}
        if getattr(args, "save_prompt_matrices", False):
            initial_context = model.prompt_learner.ctx.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            np.save(writable(artifact_path(task_root / "initial_context.npy")), initial_context)
            matrix_storage = np.lib.format.open_memmap(
                writable(artifact_path(task_root / "adapted_contexts.npy")), mode="w+", dtype=np.float32,
                shape=(len(dataset), *context_shape))
            matrix_index = (writable(artifact_path(task_root / "adapted_context_samples.jsonl"))).open(
                "w", encoding="utf-8", buffering=1)
            metadata["prompt_matrix_storage"] = {
                "initial": "initial_context.npy", "adapted": "adapted_contexts.npy",
                "index": "adapted_context_samples.jsonl", "dtype": "float32",
                "adapted_shape": [len(dataset), *context_shape],
                "row_mapping": "adapted_context_samples.jsonl matrix_index",
                "per_token_vectors_and_cosines": "predictions/token_vectors/",
            }
        atomic_write_json(artifact_path(task_root / "task_config.json"), {**serialized, **metadata, "device": device_name})
        message = (f"{model_name}/{dataset_name}: prompt_learner.ctx shape={context_shape}, "
                   f"numel={model.prompt_learner.ctx.numel()}, dtype={model.prompt_learner.ctx.dtype}")
        logger.info("[INFO] %s", message)
        print(f"[INFO] {message}", flush=True)
        total = np.zeros_like(before)
        samples = 0
        top_k = min(args.top_k, len(candidates))
        correct_counts = {f"{prefix}_top{k}_correct_count": 0
                          for prefix in ("zero_shot", "tpt") for k in range(1, top_k + 1)}
        started = time.perf_counter()
        progress = tqdm(loader, desc=f"{device} / SVD / {model_name} / {dataset_name} / seed={seed}",
                        unit="image", position=position, leave=(position == 0), disable=not sys.stderr.isatty())
        with (writable(artifact_path(task_root / "sample_spectra.jsonl"))).open("w", encoding="utf-8", buffering=1) as stream, \
                (writable(artifact_path(task_root / "sample_spectra.csv"))).open("w", encoding="utf-8", newline="", buffering=1) as csv_stream, \
                (writable(artifact_path(task_root / "sample_predictions.csv"))).open("w", encoding="utf-8", newline="", buffering=1) as prediction_stream:
            writer = csv.DictWriter(csv_stream, fieldnames=["sample_index", "sample_id", "label", "rank", "before", "after", "delta"])
            writer.writeheader()
            prediction_writer = csv.DictWriter(prediction_stream, fieldnames=["sample_index", "sample_id", "label",
                "zero_shot_topk_predictions", "tpt_topk_predictions",
                *(f"{prefix}_top{k}_correct" for prefix in ("zero_shot", "tpt") for k in range(1, top_k + 1))])
            prediction_writer.writeheader()
            for view_list, labels, sample_ids in progress:
                with torch.no_grad():
                    model.reset()
                # Fresh optimizer/scaler prevents state or AMP scale leaking across images.
                optimizer = torch.optim.AdamW([model.prompt_learner.ctx], lr=args.learning_rate,
                                              weight_decay=args.weight_decay)
                scaler = _shared.make_scaler(device)
                views = unpack_views_batch(view_list, device)
                initial_logits = tune_prompt(model, views, optimizer, scaler, args.selection_fraction, args.tta_steps, device)
                # Score the same canonical center crop before and after adaptation.
                with torch.no_grad(), _shared.autocast_context(device):
                    adapted_logits = model(views[:1])
                after = singular_values(prompt_matrix(model.prompt_learner, args.matrix_scope, local_class))
                identity = {"sample_index": samples, "sample_id": sample_ids[0], "label": int(labels.item())}
                if matrix_storage is not None:
                    matrix_storage[samples] = model.prompt_learner.ctx.detach().to(
                        device="cpu", dtype=torch.float32).numpy()
                    matrix_index.write(json.dumps({"matrix_index": samples,
                                                   "sample_id": identity["sample_id"],
                                                   "label": identity["label"]},
                                                  ensure_ascii=False) + "\n")
                predictions = {**prediction_record(initial_logits, identity["label"], candidates, top_k, "zero_shot"),
                               **prediction_record(adapted_logits, identity["label"], candidates, top_k, "tpt")}
                for prefix in ("zero_shot", "tpt"):
                    for k in range(1, top_k + 1):
                        correct_counts[f"{prefix}_top{k}_correct_count"] += int(predictions[f"{prefix}_top{k}_correct"])
                prediction_writer.writerow({**identity, **{key: json.dumps(value) if isinstance(value, list) else value
                                                          for key, value in predictions.items()}})
                record = {**identity, **predictions, "before": before.tolist(), "after": after.tolist()}
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                writer.writerows({**identity, "rank": i + 1, "before": float(b), "after": float(a), "delta": float(a - b)}
                                 for i, (b, a) in enumerate(zip(before, after)))
                total += after
                samples += 1
                progress.set_postfix(zero_shot=f"{100 * correct_counts['zero_shot_top1_correct_count'] / samples:.2f}%",
                                     tpt=f"{100 * correct_counts['tpt_top1_correct_count'] / samples:.2f}%")
                if samples % args.print_frequency == 0 or samples == len(dataset):
                    if matrix_storage is not None:
                        matrix_storage.flush()
                    status = (f"{samples}/{len(dataset)}; zero_shot_top1="
                              f"{100 * correct_counts['zero_shot_top1_correct_count'] / samples:.4f}%; "
                              f"tpt_top1={100 * correct_counts['tpt_top1_correct_count'] / samples:.4f}%")
                    logger.info("[INFO] progress %s", status)
                    if not sys.stderr.isatty():
                        print(f"[INFO] seed={seed} {model_name}/{dataset_name}: {status}", flush=True)
        if matrix_storage is not None:
            matrix_storage.flush()
            matrix_index.close()
            importlib.import_module("9_analyze_tpt_prompt_tokens").export_tokens(task_root)
        result = {**metadata, "samples": samples, "dataset_complete": args.limit is None or samples == len(dataset.dataset),
                  "learning_rate": args.learning_rate, "tta_steps": args.tta_steps,
                  "views": args.views, "selection_fraction": args.selection_fraction,
                  "selection_count": max(1, int(args.views * args.selection_fraction)),
                  "weight_decay": args.weight_decay, "prompt_init": args.prompt_init,
                  "resolution": args.resolution, "limit": args.limit, "top_k": top_k,
                  "evaluation_view": "original",
                  "accuracy_protocol": "canonical center crop; global ImageNet labels; accuracy in percent",
                  **correct_counts,
                  **{f"{prefix}_top{k}_accuracy_percent": 100 * correct_counts[f"{prefix}_top{k}_correct_count"] / samples
                     for prefix in ("zero_shot", "tpt") for k in range(1, top_k + 1)},
                  "device": device_name, "mean_before": before.tolist(), "mean_after": (total / samples).tolist(),
                  "elapsed_seconds": time.perf_counter() - started,
                  "task_dir": str(task_root), "status": "computed"}
        write_table(task_root, "results", [result])
        write_table(task_root, "accuracy_results", accuracy_rows([result]))
        write_table(task_root, "mean_spectrum", mean_rows(result))
        atomic_write_json(artifact_path(task_root / "COMPUTE_COMPLETED.json"), {
            "samples": samples,
            "saved_prompt_matrices": bool(getattr(args, "save_prompt_matrices", False)),
            "prompt_matrix_shape": metadata.get("prompt_matrix_storage", {}).get("adapted_shape"),
        })
        persist_task_outputs(args, result)
        return result
    except BaseException:
        if matrix_storage is not None:
            matrix_storage.flush()
        if matrix_index is not None and not matrix_index.closed:
            matrix_index.close()
        logger.exception("[FAIL] task failed; incremental files remain partial")
        raise



def persist_task_outputs(args, result):
    from task_outputs import complete_task_outputs

    root = Path(result['task_dir'])
    def plot():
        importlib.import_module('8_plot_tpt_prompt_svd').generate_plots(args.plot['config'], root)
    complete_task_outputs(root, plot if args.plot['enabled'] else None)


def main(argv=None):
    args, source = parse_args(argv)
    validate_inputs(args)
    root = args.output_root
    if args.idea:
        root /= f"idea_{args.idea}"
    root /= f"run_{args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    root.mkdir(parents=True, exist_ok=False)
    args.output_root = root
    resolved = json_ready(vars(args))
    atomic_write_text(artifact_path(root / "resolved_config.yaml"), yaml.safe_dump(resolved, sort_keys=False))
    def git_value(arguments):
        return subprocess.run(["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    atomic_write_json(artifact_path(root / "provenance.json"), {"source_config": str(source), "command": sys.argv,
        "started_at": datetime.now().astimezone().isoformat(),
        "git_commit": git_value(["rev-parse", "HEAD"]), "git_status": git_value(["status", "--short"]),
        "torch": torch.__version__, "numpy": np.__version__, "deterministic_algorithms": False,
        "cudnn_benchmark": False, "note": "Seeds reset per task; CUDA bitwise reproducibility is not guaranteed."})
    log_path = artifact_path(root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    results = []
    generate_plots = importlib.import_module("8_plot_tpt_prompt_svd").generate_plots if args.plot["enabled"] else None
    jobs = list(product(args.models, args.datasets))
    context = multiprocessing.get_context("spawn")
    lock = context.RLock()
    try:
        total_subtasks = len(args.seeds) * len(jobs)
        with writable(log_path).open("w", encoding="utf-8", buffering=1) as log:
            log.write(json.dumps(resolved) + "\n")
            print(f"[INFO] run directory: {root}", flush=True)
            with OverallProgress(total_subtasks, desc="Overall", unit="tasks", lock=lock) as overall:
                for seed_index, seed in enumerate(args.seeds):
                    overall.write(f"[INFO] Seed {seed} ({seed_index + 1}/{len(args.seeds)})")
                    seed_root = root / "summary" / "by_seed" / f"seed_{seed}"
                    seed_results = []
                    with ExitStack() as stack:
                        executors = [stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=context,
                            initializer=initialize_progress_lock, initargs=(lock,)))
                            for _ in args.devices[:len(jobs)]]
                        futures = []
                        for index, (model, dataset) in enumerate(jobs):
                            position = index % len(executors)
                            device = args.devices[position]
                            log.write(f"seed={seed} model={model} dataset={dataset} device={device}\n")
                            futures.append(executors[position].submit(
                                evaluate_task, resolved, model, dataset, seed, device,
                                overall.child_position(position),
                            ))
                        for future in as_completed(futures):
                            try:
                                result = future.result()
                            except BaseException:
                                overall.advance(1, failed=1)
                                raise
                            seed_results.append(result)
                            results.append(result)
                            write_table(seed_root, "results", seed_results)
                            write_table(seed_root, "accuracy_results", accuracy_rows(seed_results))
                            overall.write(
                                f"[SUCCESS] seed={seed} {result['model']}/{result['dataset']}: {result['samples']} spectra pairs; "
                                f"Top-1 {result['zero_shot_top1_accuracy_percent']:.4f}% -> {result['tpt_top1_accuracy_percent']:.4f}%"
                            )
                            overall.advance(1)
                    summary = root / "summary" / "by_seed" / f"seed_{seed}"
                    write_table(summary, "results", seed_results)
                    write_table(summary, "accuracy_results", accuracy_rows(seed_results))
                    write_table(summary, "average_accuracy_results", aggregate_accuracy(seed_results, [seed]))
                    write_table(summary, "mean_spectrum", [row for result in seed_results for row in mean_rows(result)])
                    if generate_plots:
                        generate_plots(args.plot["config"], summary)
                    atomic_write_json(artifact_path(summary / "COMPLETED.json"), {"seed": seed, "tasks": len(seed_results)})
            summary = root / "summary"
            write_table(summary, "results", results)
            write_table(summary, "accuracy_results", accuracy_rows(results))
            write_table(summary, "average_accuracy_results", aggregate_accuracy(results, args.seeds))
            averages = aggregate_spectra(results, args.seeds)
            write_table(summary, "average_results", averages)
            write_table(summary, "mean_spectrum", averages)
            if generate_plots:
                generate_plots(args.plot["config"], summary)
            partition_summaries(root)
            atomic_write_json(artifact_path(root / "COMPLETED.json"), {"status": "complete", "seeds": args.seeds,
                                                       "tasks": len(results), "summary": str(summary)})
    except BaseException as error:
        with writable(log_path).open("a", encoding="utf-8") as log:
            log.write("[FAIL] " + traceback.format_exc() + "\n")
        atomic_write_json(artifact_path(root / "FAILED.json"), {"error": str(error), "completed_tasks": len(results)})
        print(f"[FAIL] {error}; logs: {log_path} and <task>/seed_*/logs/task.log", file=sys.stderr)
        raise
    print(f"[SUCCESS] results and plots: {root}")


if __name__ == "__main__":
    main()
