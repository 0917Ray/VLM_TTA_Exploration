#!/usr/bin/env python3
"""Evaluate CE-probe-guided, label-free test-time prompt tuning."""

from __future__ import annotations

from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from output_summaries import partition_summaries
from overall_progress import OverallProgress


import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from queue import Empty, PriorityQueue
from typing import Any

import torch
import yaml
from tqdm import tqdm

from evaluate_tpt import (
    DATASET_NAMES,
    MODEL_FILES,
    TPTClassifier,
    TPTTransform,
    VariantDataset,
    average_entropy,
    candidate_class_indices,
    load_class_index,
    load_class_names,
    set_seed,
)

_transitions = __import__("5_evaluate_tpt_transition_stats")
marginal_cross_entropy = _transitions.marginal_cross_entropy
select_low_entropy_count = _transitions.select_low_entropy_count

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS = ("em", "subspace", "aligned", "flip")
METHOD_LABELS = {
    "em": "standard_em",
    "subspace": "ce_probe_subspace",
    "aligned": "probe_aligned_em",
    "flip": "probe_flip_conflicts",
}
DEFAULTS: dict[str, Any] = {
    "data_root": "data/raw",
    "class_index": "configs/visualization/imagenet_class_index.json",
    "class_names": "configs/evaluation/imagenet_classes_tpt.json",
    "model_root": "models",
    "output_root": "runs/7_ce_probe_tta",
    "datasets": ["imagenet-a"],
    "models": ["ViT-B/16"],
    "devices": ["cuda:0"],
    "seeds": [123],
    "learning_rates": [0.003],
    "views": 64,
    "selection_fraction": 0.1,
    "probe_size": 64,
    "probe_rank": 8,
    "eval_limit": 128,
    "limit": None,
    "alignment_threshold": 0.05,
    "flip_strength": 1.0,
    "tta_steps": 1,
    "weight_decay": 0.01,
    "optimizer": "adamw",
    "project_updates": True,
    "row_normalize": False,
    "prompt_init": "a photo of a",
    "resolution": 224,
    "methods": list(METHODS),
    "save_vectors": False,
    "plot": {"enabled": True, "config": "configs/visualization/7_ce_probe_tta_plots.yaml"},
}
CONFIG_KEYS = set(DEFAULTS) | {"run_name", "idea"}
PROGRESS_PREFIX = "CE_PROBE_PROGRESS "


def report_progress(stage: str, completed: int = 0, total: int = 0) -> None:
    """Send progress to the parent, which owns all terminal progress bars."""
    print(PROGRESS_PREFIX + json.dumps({"stage": stage, "completed": completed, "total": total}), flush=True)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        result[key] = deep_merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Config file does not exist: {path}")
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise SystemExit("Config must contain a YAML mapping")
    unknown = set(values) - CONFIG_KEYS
    if unknown:
        raise SystemExit(f"Unknown config keys: {', '.join(sorted(unknown))}")
    return values


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/evaluation/7_ce_probe_tta.yaml")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--devices", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--learning-rates", type=float, nargs="+")
    parser.add_argument("--probe-size", type=int)
    parser.add_argument("--probe-rank", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--views", type=int)
    parser.add_argument("--selection-fraction", type=float)
    parser.add_argument("--alignment-threshold", type=float)
    parser.add_argument("--flip-strength", type=float)
    parser.add_argument("--tta-steps", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--prompt-init")
    parser.add_argument("--save-vectors", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--validate", action="store_true")
    cli = parser.parse_args(argv)
    source = resolve(cli.config)
    values = deep_merge(DEFAULTS, load_yaml(source))
    overrides = {
        "output_root": cli.output_root,
        "run_name": cli.run_name,
        "datasets": cli.datasets, "models": cli.models, "devices": cli.devices,
        "seeds": cli.seeds, "learning_rates": cli.learning_rates,
        "probe_size": cli.probe_size, "probe_rank": cli.probe_rank, "eval_limit": cli.eval_limit,
        "limit": cli.limit, "views": cli.views, "selection_fraction": cli.selection_fraction,
        "alignment_threshold": cli.alignment_threshold, "flip_strength": cli.flip_strength,
        "tta_steps": cli.tta_steps, "prompt_init": cli.prompt_init, "weight_decay": cli.weight_decay,
        "save_vectors": cli.save_vectors,
    }
    if cli.learning_rate is not None:
        overrides["learning_rates"] = [cli.learning_rate]
    for key, value in overrides.items():
        if value is not None:
            values[key] = value
    for key in ("data_root", "class_index", "class_names", "model_root", "output_root"):
        values[key] = resolve(values[key])
    if not values["datasets"] or any(x not in DATASET_NAMES for x in values["datasets"]):
        raise SystemExit(f"datasets must be drawn from: {', '.join(DATASET_NAMES)}")
    if not values["models"] or any(x not in MODEL_FILES for x in values["models"]):
        raise SystemExit(f"models must be drawn from: {', '.join(MODEL_FILES)}")
    if not values["devices"] or len(set(values["devices"])) != len(values["devices"]):
        raise SystemExit("devices must not be empty")
    canonical_devices = []
    for device_name in values["devices"]:
        try:
            device = torch.device(device_name)
        except (RuntimeError, ValueError) as error:
            raise SystemExit(f"Invalid device {device_name}: {error}") from error
        if device.type not in ("cpu", "cuda"):
            raise SystemExit("devices supports only cpu and cuda")
        canonical_devices.append("cuda:0" if str(device) == "cuda" else str(device))
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise SystemExit(f"CUDA is unavailable, cannot use {device_name}")
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise SystemExit(f"CUDA device {device_name} is unavailable")
    if len(set(canonical_devices)) != len(canonical_devices):
        raise SystemExit("devices must not name the same GPU through aliases such as cuda and cuda:0")
    for field in ("models", "datasets", "seeds", "learning_rates"):
        if len(set(values[field])) != len(values[field]):
            raise SystemExit(f"{field} must not contain duplicates")
    if not values["seeds"]:
        raise SystemExit("seeds must be a non-empty list")
    if not values["learning_rates"] or any(float(x) < 0 for x in values["learning_rates"]):
        raise SystemExit("learning_rates must be non-negative")
    for name in ("views", "probe_size", "probe_rank", "tta_steps"):
        if not isinstance(values[name], int) or values[name] < 1:
            raise SystemExit(f"{name} must be a positive integer")
    if values["eval_limit"] is not None and values["eval_limit"] < 1:
        raise SystemExit("eval_limit must be positive or null")
    if values["limit"] is not None and values["limit"] < 1:
        raise SystemExit("limit must be positive or null")
    fraction = float(values["selection_fraction"])
    if not 0 < fraction <= 1:
        raise SystemExit("selection_fraction must be in (0, 1]")
    values["selection_count"] = max(1, int(values["views"] * fraction))
    if values["selection_count"] > values["views"]:
        raise SystemExit("selection_fraction selects more views than available")
    if float(values["alignment_threshold"]) < 0:
        raise SystemExit("alignment_threshold must be non-negative")
    if float(values["flip_strength"]) < 0:
        raise SystemExit("flip_strength must be non-negative")
    if values["optimizer"] not in ("adamw", "sgd"):
        raise SystemExit("optimizer must be adamw or sgd")
    methods = list(values["methods"])
    if not methods or len(set(methods)) != len(methods) or any(x not in METHODS for x in methods):
        raise SystemExit(f"methods must be drawn from: {', '.join(METHODS)}")
    plot = values["plot"]
    if not isinstance(plot, dict) or not isinstance(plot.get("enabled"), bool):
        raise SystemExit("plot.enabled must be true or false")
    if plot["enabled"]:
        if not plot.get("config") or not resolve(plot["config"]).is_file():
            raise SystemExit("plot.config must point to an existing YAML or JSON plot config")
        plot["config"] = str(resolve(plot["config"]))
    if values["probe_rank"] > values["probe_size"]:
        raise SystemExit("probe_rank cannot exceed probe_size")
    run_name = values.get("run_name") or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    values["run_name"] = run_name
    values["output_root"] = values["output_root"] / (run_name if str(run_name).startswith("run_") else f"run_{run_name}")
    values["validate"] = cli.validate
    return argparse.Namespace(**values), source


def flatten(value: torch.Tensor) -> torch.Tensor:
    return value.detach().float().reshape(-1)


def safe_slug(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in str(value)).strip("-")


def rate_slug(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace(".", "p")


def task_slug(model: str, dataset: str, seed: int, learning_rate: float, args: argparse.Namespace) -> str:
    return (
        f"model_{safe_slug(model)}__dataset_{safe_slug(dataset)}__seed_{seed}"
        f"__lr_{rate_slug(learning_rate)}__probeK_{args.probe_size}"
        f"__rank_{args.probe_rank}__views_{args.views}__steps_{args.tta_steps}"
    )


def probe_slug(model: str, dataset: str, seed: int, args: argparse.Namespace) -> str:
    return (f"model_{safe_slug(model)}__dataset_{safe_slug(dataset)}__seed_{seed}"
            f"__probeK_{args.probe_size}__rank_{args.probe_rank}__views_{args.views}")


def dataset_signature(dataset: VariantDataset) -> str:
    digest = hashlib.sha256()
    for path, target in dataset.samples:
        digest.update(f"{path.relative_to(dataset.root)}\t{target}\n".encode("utf-8"))
    return digest.hexdigest()


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        writable(path).write_text("", encoding="utf-8")
        return
    with writable(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def get_views(dataset: VariantDataset, index: int, seed: int, device: torch.device) -> tuple[torch.Tensor, int]:
    set_seed(seed)
    views, label = dataset[index]
    stacked = views if torch.is_tensor(views) else torch.stack(views)
    return stacked.to(device), int(label)


def loss_and_gradient(model: TPTClassifier, views: torch.Tensor, target: int, objective: str) -> tuple[torch.Tensor, float, torch.Tensor]:
    model.prompt_learner.ctx.grad = None
    logits = model(views.float())
    loss = average_entropy(logits) if objective == "EM" else marginal_cross_entropy(logits, target)
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite {objective} loss")
    loss.backward()
    gradient = model.prompt_learner.ctx.grad
    if gradient is None or not torch.isfinite(gradient).all():
        raise RuntimeError(f"Missing or non-finite {objective} gradient")
    return flatten(gradient).clone(), float(loss.detach().item()), logits.detach()


def probe_basis(model: TPTClassifier, dataset: VariantDataset, indices: list[int], args: argparse.Namespace,
                device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    ce_rows, em_rows, records = [], [], []
    candidates = candidate_class_indices(dataset, dataset.dataset_name)
    local = {global_id: i for i, global_id in enumerate(candidates)}
    report_progress("CE probe", 0, len(indices))
    for completed, index in enumerate(indices, 1):
        views, global_target = get_views(dataset, index, seed + index, device)
        target = local[global_target]
        with torch.no_grad():
            model.reset()
            initial_logits = model(views)
            _, selected = select_low_entropy_count(initial_logits, args.selection_count)
        selected_views = views[selected]
        with torch.no_grad():
            model.reset()
        em, em_loss, _ = loss_and_gradient(model, selected_views, target, "EM")
        with torch.no_grad():
            model.reset()
        ce, ce_loss, _ = loss_and_gradient(model, selected_views, target, "CE")
        ce_rows.append(ce)
        em_rows.append(em)
        records.append({"index": index, "target": global_target, "selected_views": selected.cpu().tolist(), "CE_loss": ce_loss, "EM_loss": em_loss, "gradient_objective_view": "selected"})
        report_progress("CE probe", completed, len(indices))
    Gc = torch.stack(ce_rows)
    Ge = torch.stack(em_rows)
    svd_input = Gc / Gc.norm(dim=1, keepdim=True).clamp_min(1e-12) if args.row_normalize else Gc
    report_progress("probe SVD")
    _, singular, vh = torch.linalg.svd(svd_input, full_matrices=False)
    rank = min(args.probe_rank, vh.shape[0])
    V = vh[:rank].T.contiguous()
    return V, singular[:rank], Gc, Ge, records


def direction_statistics(V: torch.Tensor, Gc: torch.Tensor, Ge: torch.Tensor, threshold: float) -> tuple[list[dict[str, Any]], torch.Tensor]:
    products = (Gc @ V) * (Ge @ V)
    denominator = products.abs().sum(dim=0).clamp_min(1e-12)
    scores = products.sum(dim=0) / denominator
    labels = torch.where(scores > threshold, torch.ones_like(scores), torch.where(scores < -threshold, -torch.ones_like(scores), torch.zeros_like(scores)))
    rows = []
    for j in range(V.shape[1]):
        p = products[:, j]
        direction_label = "good" if labels[j] > 0 else "bad" if labels[j] < 0 else "neutral"
        rows.append({"direction_rank": j + 1, "direction_name": f"v_{j + 1:02d}", "probe_samples": int(p.shape[0]), "weighted_alignment_score": float(scores[j]), "positive_ratio": float((p > 0).float().mean()), "negative_ratio": float((p < 0).float().mean()), "near_zero_ratio": float((p.abs() <= threshold).float().mean()), "label": int(labels[j]), "direction_label": direction_label})
    return rows, labels


def transformed_gradient(gradient: torch.Tensor, V: torch.Tensor, labels: torch.Tensor, method: str, flip_strength: float) -> torch.Tensor:
    if method == "em":
        return gradient
    coordinates = V.T @ gradient
    if method == "subspace":
        weights = torch.ones_like(coordinates)
    elif method == "aligned":
        weights = (labels > 0).to(gradient.dtype)
    elif method == "flip":
        weights = torch.where(labels > 0, torch.ones_like(coordinates), torch.where(labels < 0, -flip_strength * torch.ones_like(coordinates), torch.zeros_like(coordinates)))
    else:
        raise ValueError(f"Unknown method: {method}")
    return V @ (coordinates * weights)


def apply_step(model: TPTClassifier, gradient: torch.Tensor, theta_before: torch.Tensor, V: torch.Tensor,
               labels: torch.Tensor, method: str, args: argparse.Namespace, optimizer: torch.optim.Optimizer) -> float:
    surrogate = transformed_gradient(gradient, V, labels, method, args.flip_strength)
    model.prompt_learner.ctx.grad = surrogate.reshape_as(model.prompt_learner.ctx).clone()
    optimizer.step()
    delta = model.prompt_learner.ctx.detach() - theta_before
    if method != "em" and args.project_updates:
        if method == "aligned":
            active = labels > 0
        elif method == "flip":
            active = labels != 0
        else:
            active = torch.ones_like(labels, dtype=torch.bool)
        basis = V[:, active]
        delta = basis @ (basis.T @ flatten(delta)) if basis.shape[1] else torch.zeros_like(flatten(delta))
        with torch.no_grad():
            model.prompt_learner.ctx.copy_(theta_before + delta.reshape_as(theta_before))
    return float(torch.linalg.vector_norm(delta).item())


def evaluate_sample(model: TPTClassifier, views: torch.Tensor, global_target: int, target: int, V: torch.Tensor,
                    labels: torch.Tensor, args: argparse.Namespace) -> list[dict[str, Any]]:
    with torch.no_grad():
        model.reset()
        initial_logits = model(views)
        _, selected = select_low_entropy_count(initial_logits, args.selection_count)
    selected_views = views[selected]
    canonical_before = int(initial_logits[0].argmax().item())
    initial_em = float(average_entropy(initial_logits[:1]).item())
    initial_ce = float(marginal_cross_entropy(initial_logits[:1], target).item())
    rows = []
    for method in args.methods:
        with torch.no_grad():
            model.reset()
        optimizer_class = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.SGD
        optimizer = optimizer_class([model.prompt_learner.ctx], lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
        update_norms = []
        for _ in range(args.tta_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model(selected_views.float())
            loss = average_entropy(logits)
            loss.backward()
            gradient = flatten(model.prompt_learner.ctx.grad).clone()
            theta_before = model.prompt_learner.ctx.detach().clone()
            update_norms.append(apply_step(model, gradient, theta_before, V, labels, method, args, optimizer))
        with torch.no_grad():
            final_logits = model(views[:1])
            final_em = float(average_entropy(final_logits).item())
            final_ce = float(marginal_cross_entropy(final_logits, target).item())
            canonical_after = int(final_logits[0].argmax().item())
        rows.append({"evaluation_view": "original", "update_objective_view": "selected", "method": method, "method_label": METHOD_LABELS[method], "initial_em": initial_em, "final_em": final_em, "delta_em": final_em - initial_em, "initial_ce": initial_ce, "final_ce": final_ce, "delta_ce": final_ce - initial_ce, "initial_prediction": canonical_before, "final_prediction": canonical_after, "global_target": global_target, "initial_correct": canonical_before == target, "final_correct": canonical_after == target, "changed": canonical_before != canonical_after, "update_norm": statistics.fmean(update_norms), "steps": args.tta_steps})
    return rows


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    experiment_keys = sorted({(r["model"], r["dataset"], int(r["seed"]), float(r["learning_rate"])) for r in records})
    for model, dataset, seed, learning_rate in experiment_keys:
        experiment_records = [r for r in records if r["model"] == model and r["dataset"] == dataset and int(r["seed"]) == seed and float(r["learning_rate"]) == learning_rate]
        for method in METHODS:
            subset = [r for r in experiment_records if r["method"] == method]
            for group, group_rows in [("all", subset), ("initial_correct", [r for r in subset if r["initial_correct"]]), ("initial_wrong", [r for r in subset if not r["initial_correct"]])]:
                if not group_rows:
                    continue
                rows.append({"model": model, "dataset": dataset, "seed": seed, "learning_rate": learning_rate, "method": method, "method_label": METHOD_LABELS[method], "group": group, "samples": len(group_rows), "initial_accuracy": statistics.fmean(float(r["initial_correct"]) for r in group_rows), "final_accuracy": statistics.fmean(float(r["final_correct"]) for r in group_rows), "mean_delta_ce": statistics.fmean(r["delta_ce"] for r in group_rows), "mean_delta_em": statistics.fmean(r["delta_em"] for r in group_rows), "wrong_to_correct": sum(not r["initial_correct"] and r["final_correct"] for r in group_rows), "correct_to_wrong": sum(r["initial_correct"] and not r["final_correct"] for r in group_rows)})
    return rows


def run_task(args: argparse.Namespace, model_name: str, dataset_name: str, seed: int, device_name: str,
             learning_rate: float, task_root: Path, display_device: str | None = None,
             probe_root: Path | None = None, kind: str = "method") -> None:
    report_progress("loading CLIP")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_seed(seed)
    import clip
    class_index = load_class_index(args.class_index)
    names = load_class_names(args.class_names)
    transform = TPTTransform(args.resolution, args.views, True)
    report_progress("scanning dataset")
    dataset = VariantDataset(args.data_root / dataset_name, dataset_name, class_index, transform)
    candidates = candidate_class_indices(dataset, dataset_name)
    report_progress("loading model")
    model = TPTClassifier(clip, args.model_root / MODEL_FILES[model_name], [names[i] for i in candidates], args.prompt_init, device).to(device).eval()
    if probe_root is None:
        raise ValueError("A shared probe_root is required")
    signature = dataset_signature(dataset)
    if kind == "probe":
        pool = list(range(min(len(dataset), args.limit or len(dataset))))
        if args.probe_size >= len(pool):
            raise ValueError("probe_size must be smaller than the available sample pool")
        random.Random(seed).shuffle(pool)
        probe_indices = pool[:args.probe_size]
        target_indices = pool[args.probe_size:]
        if args.eval_limit is not None:
            target_indices = target_indices[:args.eval_limit]
        V, singular, Gc, Ge, probe_records = probe_basis(model, dataset, probe_indices, args, device, seed)
        direction_rows, labels = direction_statistics(V, Gc, Ge, args.alignment_threshold)
        energy = singular.square()
        total_energy = energy.sum().clamp_min(1e-12)
        cumulative = 0.0
        for index, row in enumerate(direction_rows):
            cumulative += float(energy[index] / total_energy)
            row["singular_value"] = float(singular[index])
            row["explained_energy_ratio"] = float(energy[index] / total_energy)
            row["cumulative_energy_ratio"] = cumulative
        probe_root.mkdir(parents=True, exist_ok=True)
        torch.save({"vectors": V.cpu(), "singular_values": singular.cpu()}, writable(artifact_path(probe_root / "ce_probe_right_singular_vectors.pt")))
        if args.save_vectors:
            torch.save({"ce": Gc.cpu(), "em": Ge.cpu()}, writable(artifact_path(probe_root / "ce_probe_gradient_matrices.pt")))
        write_rows(artifact_path(probe_root / "ce_probe_direction_statistics.csv"), direction_rows)
        (writable(artifact_path(probe_root / "ce_probe_sample_records.json"))).write_text(json.dumps(probe_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        state = {
            "vectors": V.cpu(), "labels": labels.cpu(), "singular_values": singular.cpu(),
            "probe_indices": probe_indices, "target_indices": target_indices,
            "dataset_signature": signature, "candidate_indices": candidates,
            "model": model_name, "dataset": dataset_name, "seed": seed,
        }
        temporary = artifact_path(probe_root / "probe_state.pt.tmp")
        torch.save(state, writable(temporary))
        temporary.replace(artifact_path(probe_root / "probe_state.pt"))
        manifest = {key: value for key, value in state.items() if not isinstance(value, torch.Tensor)}
        manifest.update({"probe_size": len(probe_indices), "eval_size": len(target_indices),
                         "probe_rank": V.shape[1], "device": display_device or device_name})
        (writable(artifact_path(probe_root / "probe_manifest.json"))).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        report_progress("probe cached")
        return
    if len(args.methods) != 1:
        raise ValueError("Each method worker must evaluate exactly one method")
    report_progress("loading shared probe")
    if not (artifact_path(probe_root / "COMPLETED.json")).is_file():
        raise RuntimeError(f"Shared probe is not complete: {probe_root}")
    state = torch.load(artifact_path(probe_root / "probe_state.pt"), map_location="cpu", weights_only=True)
    if (state["dataset_signature"] != signature or state["candidate_indices"] != candidates
            or (state["model"], state["dataset"], state["seed"]) != (model_name, dataset_name, seed)):
        raise RuntimeError("Shared probe does not match model, dataset ordering, candidates or seed")
    V, labels = state["vectors"].to(device), state["labels"].to(device)
    singular = state["singular_values"]
    probe_indices, target_indices = state["probe_indices"], state["target_indices"]
    task_root.mkdir(parents=True, exist_ok=True)
    all_records = []
    report_progress("target TTA", 0, len(target_indices))
    for ordinal, index in enumerate(target_indices):
        views, global_target = get_views(dataset, index, seed + 1000003 + index, device)
        target = {global_id: i for i, global_id in enumerate(candidates)}[global_target]
        rows = evaluate_sample(model, views, global_target, target, V, labels, args)
        for row in rows:
            row.update({"sample_index": index, "sample_ordinal": ordinal, "model": model_name, "dataset": dataset_name, "seed": seed, "learning_rate": learning_rate})
        all_records.extend(rows)
        report_progress("target TTA", ordinal + 1, len(target_indices))
    report_progress("saving results")
    write_rows(artifact_path(task_root / "target_sample_results.csv"), all_records)
    (writable(artifact_path(task_root / "target_sample_results.json"))).write_text(json.dumps(all_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = summarize(all_records)
    write_rows(artifact_path(task_root / "target_summary.csv"), summary)
    (writable(artifact_path(task_root / "target_summary.json"))).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {"model": model_name, "dataset": dataset_name, "seed": seed, "learning_rate": learning_rate, "probe_size": len(probe_indices), "eval_size": len(target_indices), "probe_rank": V.shape[1], "singular_values": singular.tolist(), "methods": args.methods, "probe_root": str(probe_root), "dataset_signature": signature, "device": display_device or device_name, "runtime_device": device_name, "probe_indices": probe_indices, "target_indices": target_indices, "label_source": "probe_only; target labels are used only for evaluation metrics"}
    (writable(artifact_path(task_root / "task_manifest.json"))).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [jsonable(item) for item in value]
    return value


def task_environment(device_name: str) -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment.setdefault(name, "1")
    device = torch.device(device_name)
    if device.type != "cuda":
        environment["CUDA_VISIBLE_DEVICES"] = ""
        return environment
    index = device.index or 0
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        visible_devices = [item.strip() for item in visible.split(",") if item.strip()]
        if index >= len(visible_devices):
            raise RuntimeError(f"Configured {device_name} is outside CUDA_VISIBLE_DEVICES={visible}")
        environment["CUDA_VISIBLE_DEVICES"] = visible_devices[index]
    else:
        environment["CUDA_VISIBLE_DEVICES"] = str(index)
    return environment


def run_worker(task_config: Path) -> None:
    payload = json.loads(task_config.read_text(encoding="utf-8"))
    serialized_args = payload["args"]
    for key in ("data_root", "class_index", "class_names", "model_root", "output_root"):
        serialized_args[key] = Path(serialized_args[key])
    args = argparse.Namespace(**serialized_args)
    run_task(
        args, payload["model_name"], payload["dataset_name"], int(payload["seed"]),
        payload["runtime_device_name"], float(payload["learning_rate"]), Path(payload["task_root"]),
        payload["device_name"], Path(payload["probe_root"]), payload["kind"],
    )


def build_tasks(args: argparse.Namespace) -> list[dict[str, Any]]:
    tasks = []
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                for rate in args.learning_rates:
                    for method in args.methods:
                        task_args = jsonable(vars(args))
                        task_args.update({"learning_rate": float(rate), "methods": [method]})
                        tasks.append({
                            "kind": "method", "method": method,
                            "args": task_args, "model_name": model, "dataset_name": dataset,
                            "seed": seed, "learning_rate": float(rate),
                            "probe_root": str(args.output_root / "shared_probes" / probe_slug(model, dataset, seed, args).replace(f"__seed_{seed}", "") / f"seed_{seed}"),
                            "task_root": str(args.output_root / (task_slug(model, dataset, seed, float(rate), args).replace(f"__seed_{seed}", "") + f"__method_{method}") / f"seed_{seed}"),
                        })
    return tasks


def build_probe_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    probes = {}
    for task in tasks:
        probes.setdefault(task["probe_root"], {
            **task, "kind": "probe", "method": "probe", "task_root": task["probe_root"],
        })
    return list(probes.values())


def write_summary_bundle(root: Path, rows: list[dict[str, Any]]) -> None:
    """Persist individual task statistics and comparable cross-seed statistics."""
    rows = sorted(rows, key=lambda row: (row["model"], row["dataset"], row["seed"], row["learning_rate"], row["method"], row["group"]))
    write_rows(artifact_path(root / "pooled_target_summary.csv"), rows)
    (writable(artifact_path(root / "pooled_target_summary.json"))).write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    groups = {}
    for row in rows:
        key = (row["model"], row["dataset"], row["learning_rate"], row["method"], row["group"])
        groups.setdefault(key, []).append(row)
    averages = []
    for (model, dataset, rate, method, group), values in sorted(groups.items()):
        if len({row["seed"] for row in values}) != len(values):
            raise ValueError("Duplicate seed in summary group")
        item = {"model": model, "dataset": dataset, "learning_rate": rate, "method": method,
                "group": group, "seed_count": len(values), "seeds": sorted(row["seed"] for row in values),
                "samples_min": min(row["samples"] for row in values), "samples_max": max(row["samples"] for row in values)}
        for metric in ("initial_accuracy", "final_accuracy", "mean_delta_ce", "mean_delta_em", "wrong_to_correct", "correct_to_wrong"):
            observations = [row[metric] for row in values]
            item[f"{metric}_mean"] = statistics.fmean(observations)
            item[f"{metric}_std"] = statistics.pstdev(observations)
        averages.append(item)
    write_rows(artifact_path(root / "average_target_summary.csv"), averages)
    (writable(artifact_path(root / "average_target_summary.json"))).write_text(json.dumps(averages, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Target accuracy statistics", "", "Equal-weight means and population SD across seeds. Accuracies below are percentages; CSV/JSON accuracies are fractions. Empty initial-correct/wrong groups omit those seeds.", "",
             "| Model | Dataset | LR | Method | Group | Seeds | Zero-shot (%) | TTA (%) | Wrong → correct (mean) | Correct → wrong (mean) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in averages:
        lines.append(f"| {row['model']} | {row['dataset']} | {row['learning_rate']:g} | {row['method']} | {row['group']} | {row['seed_count']} | "
                     f"{100 * row['initial_accuracy_mean']:.2f} ± {100 * row['initial_accuracy_std']:.2f} | "
                     f"{100 * row['final_accuracy_mean']:.2f} ± {100 * row['final_accuracy_std']:.2f} | "
                     f"{row['wrong_to_correct_mean']:.2f} | {row['correct_to_wrong_mean']:.2f} |")
    (writable(artifact_path(root / "average_target_summary.md"))).write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_comparison_plots(args: argparse.Namespace, root: Path) -> None:
    if not args.plot["enabled"]:
        return
    try:
        result = subprocess.run([
            sys.executable, str(PROJECT_ROOT / "scripts/7_plot_ce_probe_tta.py"),
            "--config", args.plot["config"], "--summary", str(artifact_path(root / "pooled_target_summary.csv")),
            "--output-dir", str(root / "plots"),
        ], check=True, capture_output=True, text=True)
        (writable(artifact_path(root / "plot.log"))).write_text(result.stdout + result.stderr, encoding="utf-8")
        for line in result.stdout.splitlines():
            tqdm.write(line, file=sys.stdout)
    except (OSError, subprocess.CalledProcessError) as error:
        detail = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            detail += "\n" + (error.stdout or "") + (error.stderr or "")
        (writable(artifact_path(root / "PLOT_FAILED.json"))).write_text(json.dumps({"error": detail}, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"Plot generation failed; evaluation results retained in {root}") from error


def finalize_dataset(args: argparse.Namespace, dataset: str, tasks: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    root = args.output_root / "summary" / "by_dataset" / dataset
    write_summary_bundle(root, rows)
    (writable(artifact_path(root / "EVALUATION_COMPLETED.json"))).write_text(json.dumps({"tasks": len(tasks)}) + "\n", encoding="utf-8")
    generate_comparison_plots(args, root)
    (writable(artifact_path(root / "COMPLETED.json"))).write_text(json.dumps({"status": "complete", "dataset": dataset, "tasks": len(tasks)}) + "\n", encoding="utf-8")
    tqdm.write(f"[DATASET DONE] {dataset}: statistics and plots saved to {root}", file=sys.stdout)


def persist_task_outputs(args, root, rows):
    from task_outputs import complete_task_outputs

    write_summary_bundle(root, rows)
    complete_task_outputs(root, (lambda: generate_comparison_plots(args, root))
                          if args.plot["enabled"] else None)


def run_jobs(args: argparse.Namespace, tasks: list[dict[str, Any]], worker_script: Path | None = None) -> list[dict[str, Any]]:
    """Build each shared probe once, then schedule one method per device."""
    probes = build_probe_tasks(tasks)
    dependents = {probe["probe_root"]: [] for probe in probes}
    dataset_tasks = {dataset: [] for dataset in args.datasets}
    for task in tasks:
        dependents[task["probe_root"]].append(task)
        dataset_tasks[task["dataset_name"]].append(task)
    pending: PriorityQueue = PriorityQueue()
    sequence = iter(range(len(tasks) + len(probes)))

    def enqueue(task: dict[str, Any]) -> None:
        pending.put((0 if task["kind"] == "method" else 1, next(sequence), task))

    for probe in probes:
        enqueue(probe)
    script = worker_script or Path(__file__).resolve()
    devices = args.devices[:min(len(args.devices), len(tasks))]
    active: dict[str, subprocess.Popen] = {}
    process_lock, state_lock = threading.Lock(), threading.Lock()
    stopping = threading.Event()
    failures, completed, post_futures = [], [], []
    total_work = len(tasks) + len(probes)
    remaining = total_work
    dataset_rows = {dataset: [] for dataset in args.datasets}
    dataset_counts = {dataset: 0 for dataset in args.datasets}
    tqdm.write(f"[INFO] {len(tasks)} method tasks; {len(probes)} shared probes; {len(devices)} device slots: {', '.join(devices)}", file=sys.stdout)

    def postprocess_dataset(dataset: str, rows: list[dict[str, Any]]) -> None:
        try:
            finalize_dataset(args, dataset, dataset_tasks[dataset], rows)
        except Exception as error:
            root = args.output_root / "summary" / "by_dataset" / dataset
            root.mkdir(parents=True, exist_ok=True)
            (writable(artifact_path(root / "POSTPROCESS_FAILED.json"))).write_text(json.dumps({"error": str(error)}) + "\n", encoding="utf-8")
            raise

    with OverallProgress(total_work, desc="Overall", unit="tasks", file=sys.stdout, log_file=sys.stdout) as overall:
        def device_loop(device: str, position: int) -> None:
            nonlocal remaining
            with tqdm(total=0, desc=f"{device} | waiting", position=position, unit="sample",
                      leave=(position == 0),
                      file=sys.stdout, dynamic_ncols=True, mininterval=0.5, disable=not sys.stdout.isatty()) as bar:
                while not stopping.is_set():
                    try:
                        _, _, task = pending.get(timeout=0.2)
                    except Empty:
                        with state_lock:
                            if remaining == 0:
                                break
                        continue
                    root = Path(task["task_root"])
                    payload = {**task, "device_name": device,
                               "runtime_device_name": "cuda:0" if torch.device(device).type == "cuda" else device}
                    identity = f"{device} | {task['model_name']} | {task['dataset_name']} | {task['method']} | seed={task['seed']}"
                    if task["kind"] == "method":
                        identity += f" | lr={task['learning_rate']:g}"
                    progress_identity = f"{device} | {task['dataset_name']} | {task['method']}"
                    process = None
                    task_stage = "compute"
                    overall.start_subtask()
                    overall_recorded = False
                    try:
                        root.mkdir(parents=True, exist_ok=True)
                        config = artifact_path(root / "task_launch_config.json")
                        writable(config).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                        tqdm.write(f"[START] {identity}", file=sys.stdout)
                        bar.reset(total=0)
                        bar.set_description_str(f"{progress_identity} | starting")
                        environment = task_environment(device)
                        environment["PYTHONUNBUFFERED"] = "1"
                        with process_lock:
                            if stopping.is_set():
                                break
                            process = subprocess.Popen(
                                [sys.executable, "-u", str(script), "--task-config", str(config)],
                                env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1,
                            )
                            active[device] = process
                        stage = None
                        with (writable(artifact_path(root / "worker.log"))).open("w", encoding="utf-8", buffering=1) as log:
                            assert process.stdout is not None
                            with process.stdout:
                                for line in process.stdout:
                                    log.write(line)
                                    if line.startswith(PROGRESS_PREFIX):
                                        event = json.loads(line[len(PROGRESS_PREFIX):])
                                        if event["stage"] != stage:
                                            stage = event["stage"]
                                            bar.reset(total=event["total"])
                                            bar.set_description_str(f"{progress_identity} | {stage}")
                                            if not sys.stdout.isatty():
                                                tqdm.write(f"[{progress_identity}] {stage}", file=sys.stdout)
                                        bar.update(event["completed"] - bar.n)
                                        if event["total"] and event["completed"] == event["total"]:
                                            bar.refresh()
                                    else:
                                        tqdm.write(f"[{progress_identity}] {line.rstrip()}", file=sys.stdout)
                        returncode = process.wait()
                        if returncode:
                            raise RuntimeError(f"worker exited with code {returncode}; see {artifact_path(root / 'worker.log')}")
                        rows = []
                        if task["kind"] == "method":
                            rows = json.loads((artifact_path(root / "target_summary.json")).read_text(encoding="utf-8"))
                            expected = (task["model_name"], task["dataset_name"], task["seed"], task["learning_rate"], task["method"])
                            if not rows or any((row["model"], row["dataset"], row["seed"], row["learning_rate"], row["method"]) != expected for row in rows):
                                raise RuntimeError("Worker results do not match their assigned task")
                        elif not (artifact_path(root / "probe_state.pt")).is_file():
                            raise RuntimeError("Probe worker did not save probe_state.pt")
                        if task["kind"] == "method":
                            task_stage = "postprocess"
                            persist_task_outputs(args, root, rows)
                        else:
                            (writable(artifact_path(root / "COMPLETED.json"))).write_text(json.dumps({"status": "complete", "kind": task["kind"], "method": task["method"], "device": device}) + "\n", encoding="utf-8")
                        with state_lock:
                            if task["kind"] == "probe":
                                for child in dependents[task["probe_root"]]:
                                    enqueue(child)
                            else:
                                completed.extend(rows)
                                dataset = task["dataset_name"]
                                dataset_rows[dataset].extend(rows)
                                dataset_counts[dataset] += 1
                                if dataset_counts[dataset] == len(dataset_tasks[dataset]):
                                    post_futures.append((dataset, post_executor.submit(postprocess_dataset, dataset, list(dataset_rows[dataset]))))
                        bar.set_description_str(f"{progress_identity} | complete")
                        tqdm.write(f"[DONE] {identity}", file=sys.stdout)
                        overall.advance(1, finish_active=1)
                        overall_recorded = True
                    except Exception as error:
                        if not stopping.is_set():
                            failure = {"task_root": str(root), "kind": task["kind"], "method": task["method"], "device": device, "error": str(error)}
                            skipped_count = 0
                            with state_lock:
                                failures.append(failure)
                                if task["kind"] == "probe":
                                    for child in dependents[task["probe_root"]]:
                                        child_root = Path(child["task_root"])
                                        child_root.mkdir(parents=True, exist_ok=True)
                                        (writable(artifact_path(child_root / "SKIPPED.json"))).write_text(json.dumps({"reason": "shared probe failed", "probe_root": task["probe_root"]}) + "\n", encoding="utf-8")
                                    skipped_count = len(dependents[task["probe_root"]])
                                    remaining -= skipped_count
                            marker = "COMPUTE_FAILED.json" if task_stage == "compute" else "POSTPROCESS_FAILED.json"
                            (writable(artifact_path(root / marker))).write_text(json.dumps({**failure, "stage": task_stage}, indent=2) + "\n", encoding="utf-8")
                            tqdm.write(f"[FAIL] {identity}: {error}", file=sys.stdout)
                            overall.advance(1 + skipped_count, ok=0, failed=1, skipped=skipped_count, finish_active=1)
                            overall_recorded = True
                    finally:
                        if not overall_recorded:
                            overall.finish_subtask()
                        if process is not None and process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                        with process_lock:
                            active.pop(device, None)
                        with state_lock:
                            remaining -= 1
            return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as post_executor:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
                futures = [executor.submit(device_loop, device, overall.child_position(index)) for index, device in enumerate(devices)]
                try:
                    for future in concurrent.futures.as_completed(futures):
                        future.result()
                except BaseException:
                    stopping.set()
                    with process_lock:
                        for process in active.values():
                            process.terminate()
                    raise
            for dataset, future in post_futures:
                try:
                    future.result()
                except Exception as error:
                    failures.append({"dataset": dataset, "kind": "postprocess", "error": str(error)})
                    tqdm.write(f"[FAIL] {dataset} statistics/plots: {error}", file=sys.stdout)
    for dataset, required in dataset_tasks.items():
        if dataset_counts[dataset] < len(required):
            root = args.output_root / "summary" / "by_dataset" / dataset
            root.mkdir(parents=True, exist_ok=True)
            write_rows(artifact_path(root / "partial_target_summary.csv"), dataset_rows[dataset])
            (writable(artifact_path(root / "partial_target_summary.json"))).write_text(json.dumps(dataset_rows[dataset], indent=2) + "\n", encoding="utf-8")
            (writable(artifact_path(root / "INCOMPLETE.json"))).write_text(json.dumps({"expected_tasks": len(required), "completed_tasks": dataset_counts[dataset]}) + "\n", encoding="utf-8")
    if failures:
        (writable(artifact_path(args.output_root / "FAILED.json"))).write_text(json.dumps({"failures": failures}, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"{len(failures)} jobs failed; saved results retained in {args.output_root}")
    completed.sort(key=lambda row: (row["model"], row["dataset"], row["seed"], row["learning_rate"], row["method"], row["group"]))
    return completed


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] == "--task-config":
        run_worker(Path(argv[1]))
        return
    args, source = parse_args(argv)
    if args.validate:
        tasks = build_tasks(args)
        task_count = len(tasks)
        probe_count = len(build_probe_tasks(tasks))
        print(f"[SUCCESS] config valid: datasets={args.datasets}, models={args.models}, probe_size={args.probe_size}, probe_rank={args.probe_rank}, methods={args.methods}, tasks={task_count}, shared_probes={probe_count}, parallel_slots={min(len(args.devices), task_count)}")
        return
    args.output_root.mkdir(parents=True, exist_ok=False)
    resolved = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (writable(artifact_path(args.output_root / "resolved_config.yaml"))).write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    all_tasks = build_tasks(args)
    all_summaries = run_jobs(args, all_tasks)
    task_count = len(all_tasks)
    write_summary_bundle(args.output_root / "summary", all_summaries)
    generate_comparison_plots(args, args.output_root / "summary")
    partition_summaries(args.output_root)
    (writable(artifact_path(args.output_root / "COMPLETED.json"))).write_text(json.dumps({"status": "complete", "source_config": str(source), "tasks": task_count}, indent=2) + "\n", encoding="utf-8")
    print(f"[SUCCESS] results written to {args.output_root}")


if __name__ == "__main__":
    main()
