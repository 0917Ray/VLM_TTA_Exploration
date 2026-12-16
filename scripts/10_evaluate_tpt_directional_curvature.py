#!/usr/bin/env python3
"""Estimate paired per-sample EM/CE curvature along one-step AdamW updates."""

from __future__ import annotations

from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from output_summaries import partition_summaries
from overall_progress import OverallProgress


import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import importlib
import hashlib
from itertools import product
import json
import logging
import math
import os
from pathlib import Path
from queue import Empty, Queue
import statistics
import subprocess
import shutil
import sys
import time
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm
import yaml

from evaluate_tpt import (
    DATASET_NAMES, MODEL_FILES, TPTClassifier, TPTTransform, average_entropy,
    candidate_class_indices, load_class_index, load_class_names, set_seed,
)

_shared = importlib.import_module("6_evaluate_tpt_gradient_alignment")
from runtime_optimizations import configure_cpu_threads, dataloader_worker_init, unpack_views_batch

configure_cpu_threads(2)
IdentifiedVariantDataset = _shared.IdentifiedVariantDataset
atomic_write_json = _shared.atomic_write_json
atomic_write_text = _shared.atomic_write_text
json_ready = _shared.json_ready
write_csv = _shared.write_csv
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROGRESS_PREFIX = "[CURVATURE_PROGRESS] "
PROGRESS_FORMAT = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} | Used {elapsed} | Left {remaining}{postfix}"
SHORT_CRITERIA = {
    "low_entropy": "low_H",
    "low_energy": "low_E",
    "high_delta_energy": "high_dE",
    "low_delta_energy2": "low_dE2",
    "high_delta_energy2": "high_dE2",
    "high_entropy": "high_H",
    "high_energy": "high_E",
}
SHORT_LOSSES = {
    "entropy": "H",
    "entropy_minus_delta_energy": "H-{lam}dE",
    "entropy_plus_exp_neg_delta_energy": "H+{lam}exp(-dE)",
    "neg_delta_energy": "-dE",
    "energy": "E",
    "entropy_plus_energy": "H+{lam}E",
    "entropy_plus_exp_energy": "H+{lam}exp(E)",
    "delta_energy2": "dE2",
    "entropy_plus_delta_energy2": "H+{lam}dE2",
    "neg_delta_energy2": "-dE2",
    "entropy_minus_delta_energy2": "H-{lam}dE2",
    "entropy_plus_exp_neg_delta_energy2": "H+{lam}exp(-dE2)",
}


def report_progress(completed: int, total: int, started: float, phase: str, **metrics: float) -> None:
    """Small stdout events are consumed by the parent; diagnostics stay in worker.log."""
    payload = {"completed": completed, "total": total,
               "elapsed": time.perf_counter() - started, "phase": phase, **metrics}
    print(PROGRESS_PREFIX + json.dumps(payload), flush=True)


def format_progress_metrics(event: dict) -> str:
    parts = []
    if event.get("top1") is not None:
        parts.append(f"top1={event['top1']:.2f}%")
    if event.get("zero_shot_top1") is not None:
        parts.append(f"zs={event['zero_shot_top1']:.2f}%")
    return " ".join(parts)


def progress_message(description: str, event: dict) -> str:
    completed, total, elapsed = event["completed"], event["total"], event["elapsed"]
    remaining = elapsed * (total - completed) / completed if completed else None
    used = tqdm.format_interval(elapsed)
    left = tqdm.format_interval(remaining) if remaining is not None else "?"
    speed = f"{elapsed / completed:.2f}s/image" if completed else "?s/image"
    extra = format_progress_metrics(event)
    return (f"[INFO] {description} | {event['phase']} | {completed}/{total} images "
            f"| Used {used} | Left {left} | {speed}" + (f" | {extra}" if extra else ""))


def compact_bar_description(spec: dict, device: str, phase: str, max_width: int | None = None) -> str:
    parts = [device, spec["dataset"], f"s{spec['seed']}"]
    if "n" in spec:
        n_vals = [spec["n"], *(s["n"] for s in spec.get("sibling_specs", ()) if isinstance(s, dict) and "n" in s)]
        parts.append("n=" + ",".join(str(v) for v in n_vals))
    if "views" in spec:
        parts.append(f"v={spec['views']}")
    if "selection_key" in spec:
        mode, val = spec.get("selection_mode"), spec.get("selection_value")
        parts.append(f"c={val}" if mode == "count" else f"f={val:g}" if isinstance(val, (int, float)) else str(spec["selection_key"]))
    elif "selection" in spec:
        sel = spec["selection"]
        mode, val = sel.get("selection_mode"), sel.get("selection_value")
        parts.append(f"c={val}" if mode == "count" else f"f={val:g}" if isinstance(val, (int, float)) else str(sel.get("selection_key", "")))
    if "selection_criterion" in spec:
        parts.append(SHORT_CRITERIA.get(spec["selection_criterion"], spec["selection_criterion"]))
    if "loss_function" in spec:
        lam = spec.get("lambda_weight")
        lam_text = "" if lam is None else f"{lam:g}"
        parts.append(SHORT_LOSSES.get(spec["loss_function"], spec["loss_function"]).format(lam=lam_text))
    p_val = spec.get("mask_p")
    if isinstance(p_val, (int, float)) and type(p_val) is not bool:
        parts.append(f"p={float(p_val) * 100:g}%")
    elif isinstance(p_val, (list, tuple)) and p_val:
        parts.append("p=" + ",".join(f"{float(v) * 100:g}%" for v in p_val))
    if phase != "computing":
        parts.append(f"[{phase}]")
    text = " ".join(p for p in parts if p)
    if max_width is not None and len(text) > max_width:
        text = text[:max(8, max_width - 1)] + "~"
    return text


def run_task_process(config_path: Path, device: str, position: int, *, entrypoint: Path | None = None) -> None:
    """The parent owns all terminal bars; child stdout is streamed and logged."""
    spec = json.loads(config_path.read_text(encoding="utf-8"))
    description = f"{device} {spec['dataset']} {spec['model']} seed={spec['seed']}"
    if 'learning_rate' in spec:
        description += f" lr={spec['learning_rate']:g}"
    if 'views' in spec:
        description += f" views={spec['views']}"
    if 'n' in spec:
        description += f" n={spec['n']}"
    if 'selection_key' in spec:
        description += f" {spec['selection_key']}"
    if 'selection_criterion' in spec:
        description += f" sel={spec['selection_criterion']}"
    if 'loss_function' in spec:
        description += f" {spec['loss_function']} lambda={spec['lambda_weight']}"
    p_val = spec.get('mask_p')
    if isinstance(p_val, (int, float)) and type(p_val) is not bool:
        description += f" p={float(p_val):g}"
    elif isinstance(p_val, (list, tuple)) and p_val:
        description += f" p={list(p_val)}"
    if "selection" in spec:
        description += f" {spec['selection']['selection_key']}"
    interactive = sys.stderr.isatty()
    command = [sys.executable, "-u", str(entrypoint or Path(__file__).resolve()), "--task-config", str(config_path)]
    cols = shutil.get_terminal_size((120, 20)).columns
    bar = tqdm(total=None, desc=compact_bar_description(spec, device, "loading", max(16, cols - 60)),
               position=position, leave=(position == 0), unit="image", dynamic_ncols=True, smoothing=0,
               disable=not interactive, bar_format=PROGRESS_FORMAT)
    last_console = time.monotonic()
    try:
        with (writable(artifact_path(artifact_scope(config_path.parent) / "worker.log"))).open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, env=_shared.task_environment(device), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                assert process.stdout is not None
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if not line.startswith(PROGRESS_PREFIX):
                        continue
                    event = json.loads(line[len(PROGRESS_PREFIX):])
                    bar.total = event["total"]
                    extra = format_progress_metrics(event)
                    cols = shutil.get_terminal_size((120, 20)).columns
                    reserved = 56 + (len(extra) + 2 if extra else 0)
                    bar.set_description_str(
                        compact_bar_description(spec, device, event["phase"], max(16, cols - reserved)),
                        refresh=False,
                    )
                    bar.set_postfix_str(extra, refresh=False)
                    if interactive:
                        # Reset ETA timing after dataset/model setup. Elapsed is
                        # measured by the worker, independent of pipe latency.
                        bar.start_t = bar._time() - event["elapsed"]
                        delta = event["completed"] - bar.n
                        if delta:
                            bar.update(delta)
                        else:
                            bar.refresh()
                    now = time.monotonic()
                    periodic = event["completed"] % spec["args"]["print_frequency"] == 0
                    if not interactive and (periodic or now - last_console >= 30 or event["phase"] != "computing"):
                        tqdm.write(progress_message(description, event))
                        sys.stdout.flush()
                        last_console = now
                code = process.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command)
    finally:
        bar.close()


def em_loss(logits: torch.Tensor, target: int) -> torch.Tensor:
    # Accumulate scalar objectives in FP64 even when model precision is FP32.
    return average_entropy(logits.double())


def ce_loss(logits: torch.Tensor, target: int) -> torch.Tensor:
    """Standard supervised CE over the supplied views (one original row for evaluation)."""
    labels = torch.full((len(logits),), target, device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits.double(), labels, reduction="mean")


# A named scalar loss(logits, local_target) is the extension point. No dynamic
# imports or unimplemented custom-loss configuration are exposed in this version.
LOSS_FUNCTIONS = {"EM": em_loss, "CE": ce_loss}
DEFAULTS = {
    "data_root": "data/raw",
    "class_index": "configs/visualization/imagenet_class_index.json",
    "class_names": "configs/evaluation/imagenet_classes_tpt.json",
    "model_root": "models",
    "output_root": "runs/10_tpt_directional_curvature",
    "idea": None,
    "run_name": None,
    "datasets": ["imagenetv2", "imagenet-a", "imagenet-r", "imagenet-sketch"],
    "models": ["ViT-B/16"],
    "devices": ["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
    "seeds": [123],
    "losses": ["EM", "CE"],
    "learning_rates": [0.003],
    "step_sizes": [0.003],
    "precision": "float64",
    "class_batch_size": 64,
    "num_workers": 2,
    "views": 64,
    "selection_fraction": 0.1,
    "selection_fractions": True,
    "selection_counts": False,
    "fraction_options": None,
    "count_options": None,
    "weight_decay": 0.01,
    "prompt_init": "a photo of a",
    "resolution": 224,
    "print_frequency": 100,
    "limit": None,
    "plot": {"enabled": True, "config": "configs/visualization/10_tpt_directional_curvature.yaml"},
}


def parse_args(argv=None, *, defaults=None, default_config=None, plot_loader=None, description=None):
    defaults = DEFAULTS if defaults is None else defaults
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument("--config", type=Path, default=default_config or PROJECT_ROOT / "configs/evaluation/10_tpt_directional_curvature.yaml")
    for name in ("data_root", "class_index", "class_names", "model_root", "output_root"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    for name in ("idea", "run_name", "precision", "prompt_init"):
        parser.add_argument("--" + name.replace("_", "-"))
    for name in ("datasets", "models", "devices", "losses"):
        parser.add_argument("--" + name, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=None)
    for name in ("learning_rates", "step_sizes"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, nargs="+")
    for name in ("num_workers", "views", "resolution", "print_frequency", "limit", "class_batch_size"):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("selection_fraction", "weight_decay"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    parser.add_argument("--selection-fractions", type=float, nargs="+")
    parser.add_argument("--selection-counts", type=int, nargs="+")
    cli = vars(parser.parse_args(argv))
    fraction_override = cli.pop("selection_fractions")
    count_override = cli.pop("selection_counts")
    if sum(value is not None for value in (cli["selection_fraction"], fraction_override, count_override)) > 1:
        parser.error("Use only one of --selection-fraction, --selection-fractions, --selection-counts")
    config_path = _shared.resolve_project_path(cli.pop("config"))
    config = _shared.load_yaml(config_path)
    if unknown := set(config) - set(defaults):
        parser.error(f"Unknown config keys: {', '.join(sorted(unknown))}")
    plot_override = cli.pop("plot")
    values = {**defaults, **config, **{key: value for key, value in cli.items() if value is not None}}
    if cli["selection_fraction"] is not None or fraction_override is not None:
        values.update(selection_fractions=True, selection_counts=False,
                      fraction_options=fraction_override if fraction_override is not None else [cli["selection_fraction"]])
    if count_override is not None:
        values.update(selection_fractions=False, selection_counts=True, count_options=count_override)
    plot = values["plot"]
    if not isinstance(plot, dict) or set(plot) - {"enabled", "config"}:
        parser.error("plot accepts only enabled and config")
    plot = {**defaults["plot"], **plot}
    if plot_override is not None:
        plot["enabled"] = plot_override
    if type(plot["enabled"]) is not bool:
        parser.error("plot.enabled must be a boolean")
    plot["config"] = _shared.resolve_project_path(plot["config"])
    if plot["enabled"]:
        loader = plot_loader or importlib.import_module("10_plot_tpt_directional_curvature").load_config
        loader(plot["config"])
    values["plot"] = plot
    for name in ("datasets", "models", "devices", "seeds", "losses", "learning_rates", "step_sizes"):
        items = values[name]
        if not isinstance(items, list) or not items or any(isinstance(item, (list, dict)) for item in items) or len(set(items)) != len(items):
            parser.error(f"{name} must be a non-empty list without duplicates")
    for name, allowed in (("datasets", DATASET_NAMES), ("models", MODEL_FILES), ("losses", LOSS_FUNCTIONS)):
        if any(item not in allowed for item in values[name]):
            parser.error(f"{name} must contain only: {', '.join(allowed)}")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in values["seeds"]):
        parser.error("seeds must contain integers in [0, 2**32)")
    for name in ("learning_rates", "step_sizes"):
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in values[name]):
            parser.error(f"{name} must contain finite positive numbers")
        values[name] = [float(value) for value in values[name]]
    for name in ("views", "resolution", "print_frequency", "num_workers", "limit", "class_batch_size"):
        value = values[name]
        if name == "limit" and value is None:
            continue
        if type(value) is not int or value < (0 if name == "num_workers" else 1):
            parser.error(f"Invalid {name}: {value}")
    if type(values["weight_decay"]) not in (float, int) or not math.isfinite(values["weight_decay"]) or values["weight_decay"] < 0:
        parser.error("weight_decay must be finite and non-negative")
    fraction_mode, count_mode = values["selection_fractions"], values["selection_counts"]
    if type(fraction_mode) is not bool or type(count_mode) is not bool or fraction_mode == count_mode:
        parser.error("Set exactly one of selection_fractions or selection_counts to true (booleans)")
    mode = "fraction" if fraction_mode else "count"
    options = values["fraction_options"] if fraction_mode else values["count_options"]
    if fraction_mode and options is None:
        options = [values["selection_fraction"]]  # Legacy scalar configuration / CLI.
    if not isinstance(options, list) or not options:
        parser.error(f"{mode}_options must be a non-empty list")
    if fraction_mode:
        if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1 for value in options):
            parser.error("fraction_options must contain finite numbers in (0, 1]")
        options = [float(value) for value in options]
        if any(int(values["views"] * value) < 1 for value in options):
            parser.error("Each fraction must select at least one view; increase views or fraction")
        values["fraction_options"] = options
    else:
        if any(type(value) is not int or not 1 <= value <= values["views"] for value in options):
            parser.error("count_options must contain integers between 1 and views")
        values["count_options"] = options
    if len(set(options)) != len(options):
        parser.error(f"{mode}_options must not contain duplicates")
    values["selection_settings"] = [
        {"selection_mode": mode, "selection_value": value,
         "selection_count": int(values["views"] * value) if fraction_mode else value,
         "selection_key": f"{mode}_{repr(value).replace('.', 'p')}"} for value in options]
    if values["precision"] not in ("float32", "float64"):
        parser.error("precision must be float32 or float64")
    if not isinstance(values["prompt_init"], str) or not values["prompt_init"].strip():
        parser.error("prompt_init must be a non-empty string")
    for name in values["devices"]:
        if not isinstance(name, str):
            parser.error("devices must contain device names")
        _shared.validate_device(name)
        if torch.device(name).type not in ("cuda", "cpu"):
            parser.error("Only cpu and cuda devices are supported")
    devices = ["cuda:0" if name == "cuda" else "cpu" if torch.device(name).type == "cpu" else str(torch.device(name)) for name in values["devices"]]
    if len(set(devices)) != len(devices):
        parser.error("devices must not refer to the same device through different aliases")
    values["devices"] = devices
    for name in ("data_root", "class_index", "class_names", "model_root", "output_root"):
        values[name] = _shared.resolve_project_path(values[name])
    for name in ("class_index", "class_names"):
        if not values[name].is_file():
            parser.error(f"Missing {name}: {values[name]}")
    for dataset in values["datasets"]:
        if not (values["data_root"] / dataset).is_dir():
            parser.error(f"Missing dataset: {values['data_root'] / dataset}")
    for model in values["models"]:
        if not (values["model_root"] / MODEL_FILES[model]).is_file():
            parser.error(f"Missing checkpoint: {values['model_root'] / MODEL_FILES[model]}")
    for name in ("idea", "run_name"):
        values[name] = _shared.safe_component(values[name], name)
    run_name = values["run_name"] or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parent = values["output_root"] / (f"idea_{values['idea']}" if values["idea"] else "")
    values["output_root"] = parent / f"run_{run_name}"
    return argparse.Namespace(**values), config_path


def configure_model_precision(model: TPTClassifier, precision: str) -> None:
    dtype = getattr(torch, precision)
    # OpenAI CLIP's LayerNorm.forward unconditionally casts its input to FP32.
    # Use the native, dtype-preserving equivalent for FP64, with identical eps
    # and affine parameters. This change is confined to this experiment's model.
    if dtype == torch.float64:
        def replace_layer_norm(parent):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.LayerNorm):
                    replacement = nn.LayerNorm(child.normalized_shape, eps=child.eps,
                                               elementwise_affine=child.elementwise_affine)
                    replacement.load_state_dict(child.state_dict())
                    replacement.requires_grad_(False)
                    setattr(parent, name, replacement)
                else:
                    replace_layer_norm(child)
        replace_layer_norm(model)
    model.to(dtype=dtype)
    model.clip_dtype = dtype
    model.prompt_learner.clip_dtype = dtype
    model.text_encoder.dtype = dtype
    model.eval()


def logits_from_features(model: TPTClassifier, image_features: torch.Tensor,
                         class_batch_size: int = 64) -> torch.Tensor:
    prompts = model.prompt_learner()
    tokens = model.prompt_learner.tokenized_prompts
    chunks = []
    for start in range(0, len(prompts), class_batch_size):
        prompt_chunk = prompts[start:start + class_batch_size]
        token_chunk = tokens[start:start + class_batch_size]
        if torch.is_grad_enabled() and prompt_chunk.requires_grad:
            # Checkpoint each independent text batch. All class logits still
            # enter ONE shared softmax/loss; never average class-wise losses.
            features = checkpoint(model.text_encoder, prompt_chunk, token_chunk, use_reentrant=False)
        else:
            features = model.text_encoder(prompt_chunk, token_chunk)
        chunks.append(features)
    text_features = torch.cat(chunks)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return model.logit_scale.exp() * image_features @ text_features.t()


def estimate_branch(parameter: nn.Parameter, loss_fn: Callable[[], torch.Tensor],
                    learning_rate: float, weight_decay: float,
                    step_sizes: list[float], *,
                    evaluation_loss_fn: Callable[[], torch.Tensor]) -> dict[float, dict]:
    """Independent one-step AdamW direction; symmetric probes at the ORIGINAL point.

    loss_fn defines the selected-view update; evaluation_loss_fn measures the
    original view at the center and both probes. Always
    restore parameters (including on failure); probes never advance the optimizer.
    """
    theta0 = parameter.detach().clone()
    optimizer = torch.optim.AdamW([parameter], lr=learning_rate, weight_decay=weight_decay)
    try:
        optimizer.zero_grad(set_to_none=True)
        base_loss = loss_fn()
        if not torch.isfinite(base_loss):
            raise RuntimeError("Non-finite center loss")
        base_loss.backward()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError("Missing or non-finite prompt gradient")
        gradient_norm = float(parameter.grad.detach().double().norm().item())
        update_loss = float(base_loss.detach().item())
        with torch.no_grad():
            loss_zero = float(evaluation_loss_fn().item())
        if not math.isfinite(loss_zero):
            raise RuntimeError("Non-finite original-view center loss")
        del base_loss
        optimizer.step()
        with torch.no_grad():
            update = parameter.detach() - theta0
            update_norm = float(update.double().norm().item())
            if not math.isfinite(update_norm):
                raise RuntimeError("Non-finite AdamW update")
            common = {"loss_zero": loss_zero, "update_loss": update_loss, "gradient_norm": gradient_norm,
                      "update_norm": update_norm}
            if update_norm == 0:
                return {h: {**common, "status": "zero_update", "curvature": None,
                            "loss_plus": None, "loss_minus": None, "second_difference": None,
                            "probe_plus_norm": None, "probe_minus_norm": None} for h in step_sizes}
            direction = update / update_norm
            results = {}
            for h in step_sizes:
                parameter.copy_(theta0 + h * direction)
                plus_norm = float((parameter - theta0).double().norm().item())
                loss_plus = float(evaluation_loss_fn().item())
                parameter.copy_(theta0 - h * direction)
                minus_norm = float((parameter - theta0).double().norm().item())
                loss_minus = float(evaluation_loss_fn().item())
                if not all(math.isfinite(x) for x in (loss_plus, loss_minus)):
                    raise RuntimeError(f"Non-finite probe loss at step_size={h}")
                second_difference = math.fsum([loss_plus, loss_minus, -2 * loss_zero])
                # Detect probes lost to parameter rounding rather than reporting
                # their resulting zero as a measured flat direction.
                resolved = plus_norm > 0 and minus_norm > 0
                curvature = second_difference / h**2 if resolved else None
                if curvature is not None and not math.isfinite(curvature):
                    raise RuntimeError(f"Non-finite curvature at step_size={h}")
                results[h] = {**common, "status": "ok" if resolved else "unresolved_probe",
                              "curvature": curvature, "loss_plus": loss_plus,
                              "loss_minus": loss_minus, "second_difference": second_difference,
                              "probe_plus_norm": plus_norm, "probe_minus_norm": minus_norm}
            return results
    finally:
        with torch.no_grad():
            parameter.copy_(theta0)
        parameter.grad = None


def paired_records(identity: dict, branches: dict[str, dict[float, dict]], step_sizes: list[float]) -> list[dict]:
    records = []
    for h in step_sizes:
        row = {**identity, "step_size": h}
        for loss_name, estimates in branches.items():
            for key, value in estimates[h].items():
                row[f"{loss_name}_{key}"] = value
        records.append(row)
    return records


def task_slug(model: str, dataset: str, rate: float, selection_key: str) -> str:
    # repr keeps distinct float sweep values from sharing a rounded directory.
    return f"{_shared.slugify(model)}__{dataset}__lr_{repr(rate).replace('.', 'p')}__{selection_key}"


def evaluate_task(spec: dict) -> dict:
    args = argparse.Namespace(**spec["args"])
    selection = spec["selection"]
    model_name, dataset_name, seed = spec["model"], spec["dataset"], spec["seed"]
    task_root = Path(spec["task_root"])
    device = torch.device(spec["runtime_device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Keep center/backward and no-grad probes on the same attention path.
    torch.backends.mha.set_fastpath_enabled(False)
    import clip
    class_index = load_class_index(Path(args.class_index))
    all_names = load_class_names(Path(args.class_names))
    full_dataset = IdentifiedVariantDataset(Path(args.data_root) / dataset_name, dataset_name,
                                           class_index, TPTTransform(args.resolution, args.views, True))
    candidates = candidate_class_indices(full_dataset, dataset_name)
    global_to_local = {label: index for index, label in enumerate(candidates)}
    dataset = full_dataset if args.limit is None else Subset(full_dataset, range(min(args.limit, len(full_dataset))))
    model = TPTClassifier(clip, Path(args.model_root) / MODEL_FILES[model_name],
                          [all_names[index] for index in candidates], args.prompt_init, device)
    configure_model_precision(model, args.precision)
    model.to(device)
    if int(model.image_encoder.input_resolution) != args.resolution:
        raise ValueError(f"{model_name} expects resolution {model.image_encoder.input_resolution}")
    loader_kwargs = dict(batch_size=1, shuffle=False, num_workers=args.num_workers,
                         persistent_workers=args.num_workers > 0, pin_memory=device.type == "cuda",
                         worker_init_fn=dataloader_worker_init if args.num_workers > 0 else None,
                         generator=torch.Generator().manual_seed(seed))
    if args.num_workers:
        loader_kwargs["multiprocessing_context"] = "spawn"
    loader = DataLoader(dataset, **loader_kwargs)
    started = time.perf_counter()
    records = []
    report_progress(0, len(dataset), started, "computing")
    with (writable(artifact_path(task_root / "sample_curvatures.jsonl"))).open("w", encoding="utf-8", buffering=1) as stream:
        for index, (view_list, labels, sample_ids) in enumerate(loader):
            views = unpack_views_batch(view_list, device, dtype=model.clip_dtype)
            true_label = int(labels.item())
            local_target = global_to_local[true_label]
            with torch.no_grad():
                model.reset()
                # The image encoder is frozen. Reuse these identical features
                # at every probe; text encoding is still recomputed each time.
                features = model.image_encoder(views)
                features = features / features.norm(dim=-1, keepdim=True)
                initial_logits = logits_from_features(model, features, args.class_batch_size)
                _, selected = _shared.select_low_entropy_count(initial_logits, selection["selection_count"])
                prediction = candidates[int(initial_logits[0].argmax().item())]
                selected_features = features[selected].detach()
                original_features = features[:1].detach()
            branches = {}
            for loss_name in args.losses:
                objective = LOSS_FUNCTIONS[loss_name]
                branches[loss_name] = estimate_branch(
                    model.prompt_learner.ctx,
                    lambda: objective(logits_from_features(model, selected_features, args.class_batch_size), local_target),
                    spec["learning_rate"], args.weight_decay, args.step_sizes,
                    evaluation_loss_fn=lambda: objective(logits_from_features(model, original_features, args.class_batch_size), local_target))
            identity = {
                "sample_index": index, "sample_id": sample_ids[0],
                "evaluation_view": "original", "update_objective_view": "selected",
                "image_path": str((Path(args.data_root) / dataset_name / sample_ids[0]).resolve()),
                "model": model_name, "dataset": dataset_name, "seed": seed,
                "learning_rate": spec["learning_rate"], "precision": args.precision,
                **selection,
                "true_label": true_label, "local_target": local_target,
                "initial_prediction": prediction, "initial_correct": prediction == true_label,
                "selected_view_indices": selected.cpu().tolist(),
            }
            for record in paired_records(identity, branches, args.step_sizes):
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            report_progress(index + 1, len(dataset), started,
                            "saving" if index + 1 == len(dataset) else "computing")
            if (index + 1) % args.print_frequency == 0 or index + 1 == len(dataset):
                print(f"[INFO] samples={index + 1}/{len(dataset)} records={len(records)}", flush=True)
    if not records:
        raise RuntimeError("No samples were processed")
    atomic_write_json(artifact_path(task_root / "sample_curvatures.json"), records)
    write_csv(artifact_path(task_root / "sample_curvatures.csv"), records)
    result = {"model": model_name, "dataset": dataset_name, "seed": seed,
              "evaluation_view": "original", "update_objective_view": "selected",
              "learning_rate": spec["learning_rate"], "samples": len(dataset),
              "record_count": len(records), "losses": args.losses, "step_sizes": args.step_sizes,
              "precision": args.precision, "device": spec["device"],
              **selection,
              "elapsed_minutes": (time.perf_counter() - started) / 60,
              "sample_results": str(artifact_path(task_root / "sample_curvatures.json"))}
    write_summaries(task_root, records, args.losses, args.seeds)
    atomic_write_json(artifact_path(task_root / "task_result.json"), result)
    atomic_write_json(artifact_path(task_root / "COMPLETED.json"), {"status": "complete", **result})
    return result


def summarize_records(records: list[dict], losses: list[str]) -> list[dict]:
    groups = {}
    for row in records:
        for loss in losses:
            key = (row["model"], row["dataset"], row["learning_rate"], row["step_size"], row["seed"], loss,
                   row.get("selection_key", "legacy"))
            groups.setdefault(key, []).append(row)
    summaries = []
    for (model, dataset, rate, h, seed, loss, selection_key), rows in groups.items():
        values = [row[f"{loss}_curvature"] for row in rows if row[f"{loss}_status"] == "ok"]
        summary = {"model": model, "dataset": dataset, "learning_rate": rate,
                   "step_size": h, "seed": seed, "loss": loss, "samples": len(rows),
                   "invalid_count": len(rows) - len(values),
                   **_shared.metric_stats(values, "curvature")}
        summary.update({key: rows[0][key] for key in ("selection_key", "selection_mode", "selection_value", "selection_count") if key in rows[0]})
        summaries.append(summary)
    return summaries


def average_seed_summaries(summaries: list[dict], expected_seeds: list[int]) -> list[dict]:
    groups = {}
    for row in summaries:
        key = (row["model"], row["dataset"], row["learning_rate"], row["step_size"], row["loss"],
               row.get("selection_key", "legacy"))
        groups.setdefault(key, []).append(row)
    results = []
    for (model, dataset, rate, h, loss, selection_key), rows in groups.items():
        seed_means = [row["mean"] for row in rows if row["mean"] is not None]
        results.append({
            "model": model, "dataset": dataset, "learning_rate": rate, "step_size": h, "loss": loss,
            "expected_seeds": expected_seeds, "completed_seeds": [row["seed"] for row in rows],
            "expected_seed_count": len(expected_seeds),
            "completed_seed_count": len(rows), "valid_seed_count": len(seed_means),
            "per_seed_means": {str(row["seed"]): row["mean"] for row in rows},
            "mean": statistics.mean(seed_means) if seed_means else None,
            "standard_deviation": statistics.stdev(seed_means) if len(seed_means) > 1 else None,
            "sample_count": sum(row["samples"] for row in rows),
            "valid_count": sum(row["valid_count"] for row in rows),
            **{key: rows[0][key] for key in ("selection_key", "selection_mode", "selection_value", "selection_count") if key in rows[0]},
        })
    return results


def write_table_bundle(root: Path, basename: str, rows: list[dict]) -> None:
    atomic_write_json(artifact_path(root / f"{basename}.json"), rows)
    write_csv(artifact_path(root / f"{basename}.csv"), rows)
    columns = ("model", "dataset", "learning_rate", "selection_key", "selection_count", "step_size", "loss", "seed",
               "mean", "standard_deviation", "valid_count", "invalid_count", "completed_seed_count")
    columns = [key for key in columns if rows and key in rows[0]]
    lines = [f"# {basename}", "", "Per-seed std: sample std of image curvatures (ddof=1).",
             "Cross-seed std: sample std of seed means (ddof=1); seed means receive equal weight.",
             "Undefined values are n/a. Counts are image-seed observations, not unique images across seeds.",
             "", "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        def fmt(value):
            return "n/a" if value is None else f"{value:.8g}" if isinstance(value, float) else str(value)
        lines.append("| " + " | ".join(fmt(row[key]) for key in columns) + " |")
    atomic_write_text(artifact_path(root / f"{basename}.md"), "\n".join(lines) + "\n")


def write_summaries(root: Path, records: list[dict], losses: list[str], expected_seeds: list[int]) -> None:
    summaries = summarize_records(records, losses)
    write_table_bundle(root, "results", summaries)
    write_table_bundle(root, "average_results", average_seed_summaries(summaries, expected_seeds))


def run_task_plot_process(task_root: Path, config_path: Path, *, entrypoint: Path | None = None) -> None:
    # Matplotlib has shared state: parallel device threads use isolated CPU
    # processes after the CUDA computation worker has exited.
    command = [sys.executable, str(entrypoint or PROJECT_ROOT / "scripts/10_plot_tpt_directional_curvature.py"),
               "--task-dir", str(task_root), "--config", str(config_path)]
    with (writable(artifact_path(task_root / "plots.log"))).open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_jobs(args, *, task_runner=None, plot_runner=None) -> list[dict]:
    task_runner = task_runner or run_task_process
    plot_runner = plot_runner or run_task_plot_process
    combinations = Queue()
    for combination in product(args.models, args.datasets, args.learning_rates, args.selection_settings):
        combinations.put(combination)
    serialized = json_ready(vars(args))
    total_tasks = combinations.qsize() * len(args.seeds)

    with OverallProgress(total_tasks, desc="Overall", unit="tasks") as overall:
        def run_device(position, device):
            results, failures = [], []
            child_pos = overall.child_position(position)
            while True:
                try:
                    model, dataset, rate, selection = combinations.get_nowait()
                except Empty:
                    return results, failures
                # Seeds of one combination run in configured order on the same GPU.
                for seed in args.seeds:
                    task_root = args.output_root / task_slug(model, dataset, rate, selection["selection_key"]) / f"seed_{seed}"
                    task_root.mkdir(parents=True, exist_ok=False)
                    spec = {"args": serialized, "model": model, "dataset": dataset,
                            "learning_rate": rate, "seed": seed, "device": device,
                            "selection": selection,
                            "runtime_device": "cuda:0" if torch.device(device).type == "cuda" else device,
                            "task_root": str(task_root)}
                    path = artifact_path(task_root / "task_config.json")
                    atomic_write_json(path, spec)
                    overall.start_subtask()
                    overall.write(f"[INFO] {device}: seed={seed} {model} {dataset} lr={rate:g} {selection['selection_key']}")
                    stage = "computing"
                    try:
                        task_runner(path, device, child_pos)
                        results.append(json.loads((artifact_path(task_root / "task_result.json")).read_text(encoding="utf-8")))
                        overall.write(f"[SUCCESS] {device} released; {task_root}")
                        if args.plot["enabled"]:
                            stage = "plotting"
                            overall.write(f"[INFO] plotting completed task: {task_root}")
                            plot_runner(task_root, args.plot["config"])
                            overall.write(f"[SUCCESS] task figures ready: {task_root / 'plots'}")
                        overall.advance(1, finish_active=1)
                    except Exception as error:
                        failure = {"task_root": str(task_root), "error": str(error), "seed": seed, "stage": stage}
                        marker = "PLOTS_FAILED.json" if stage == "plotting" else "FAILED.json"
                        atomic_write_json(artifact_path(task_root / marker), failure)
                        failures.append(failure)
                        log_name = "plots.log" if stage == "plotting" else "worker.log"
                        overall.write(f"[FAIL] {stage} {task_root}; see {log_name}: {error}")
                        overall.advance(1, failed=1, finish_active=1)

        results, failures = [], []
        devices = args.devices[:min(len(args.devices), combinations.qsize())]
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(run_device, position, device) for position, device in enumerate(devices)]
            for future in as_completed(futures):
                completed, failed = future.result()
                results.extend(completed)
                failures.extend(failed)
    if failures:
        atomic_write_json(artifact_path(args.output_root / "FAILED.json"), {"failures": failures, "completed_tasks": len(results)})
        raise RuntimeError(f"{len(failures)} tasks failed; completed and incremental results retained")
    return sorted(results, key=lambda row: (args.seeds.index(row["seed"]), args.models.index(row["model"]),
                                           args.datasets.index(row["dataset"]), args.learning_rates.index(row["learning_rate"]),
                                           [setting["selection_key"] for setting in args.selection_settings].index(row["selection_key"])))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    worker_parser = argparse.ArgumentParser(add_help=False)
    worker_parser.add_argument("--task-config", type=Path)
    worker, remaining = worker_parser.parse_known_args(argv)
    if worker.task_config is not None:
        if remaining:
            worker_parser.error(f"Unexpected worker arguments: {remaining}")
        evaluate_task(json.loads(worker.task_config.read_text(encoding="utf-8")))
        return
    args, config_path = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=False)
    if args.plot["enabled"]:
        source_plot_config = args.plot["config"]
        args.plot["config"] = artifact_path(args.output_root / "curvature_plot_config.yaml")
        shutil.copy2(source_plot_config, writable(args.plot["config"]))
    logging.basicConfig(filename=writable(artifact_path(args.output_root / "run.log")), level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    payload = {**json_ready(vars(args)), "source_config": str(config_path),
               "generated_at": datetime.now().astimezone().isoformat(),
               "torch_version": str(torch.__version__), "numpy_version": np.__version__,
               "python_version": sys.version, "command": argv,
               "entrypoint_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8},
               "update_ce_definition": "mean_selected_view_cross_entropy",
               "ce_definition": "original_view_cross_entropy",
               "evaluation_view": "original", "update_objective_view": "selected", "tf32": False}
    atomic_write_text(artifact_path(args.output_root / "resolved_config.yaml"), yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
    try:
        results = run_jobs(args)
        # Read one seed at a time; retain only compact seed-level summaries for
        # cross-seed aggregation rather than pooling every image in memory.
        summaries = []
        for seed in args.seeds:
            records = []
            for result in results:
                if result["seed"] == seed:
                    records.extend(json.loads(Path(result["sample_results"]).read_text(encoding="utf-8")))
            seed_summaries = summarize_records(records, args.losses)
            write_table_bundle(args.output_root / 'summary' / 'by_seed' / f'seed_{seed}', "results", seed_summaries)
            summaries.extend(seed_summaries)
        summary_root = args.output_root / "summary"
        write_table_bundle(summary_root, "results", summaries)
        write_table_bundle(summary_root, "average_results", average_seed_summaries(summaries, args.seeds))
        atomic_write_json(artifact_path(args.output_root / "task_results.json"), results)
        plot_files = []
        if args.plot["enabled"]:
            try:
                print("[INFO] plotting per-seed and pooled curvature distributions", flush=True)
                plot_files = importlib.import_module("10_plot_tpt_directional_curvature").generate_run_plots(
                    args.output_root, args.plot["config"])
                atomic_write_json(artifact_path(args.output_root / "PLOTS_COMPLETED.json"), {"figure_files": len(plot_files)})
            except Exception as error:
                atomic_write_json(artifact_path(args.output_root / "PLOTS_FAILED.json"), {"error": str(error)})
                raise
        partition_summaries(args.output_root)
        atomic_write_json(artifact_path(args.output_root / "COMPLETED.json"), {"status": "complete", "tasks": len(results),
                          "expected_tasks": len(args.models) * len(args.datasets) * len(args.learning_rates) * len(args.seeds) * len(args.selection_settings),
                          "completed_seeds": args.seeds, "summary": str(summary_root),
                          "plot_status": "complete" if args.plot["enabled"] else "disabled",
                          "figure_files": len(plot_files)})
        print(f"[SUCCESS] paired curvature results: {args.output_root}", flush=True)
    except Exception as error:
        logging.exception("Curvature workflow failed")
        if not (artifact_path(args.output_root / "FAILED.json")).exists():
            atomic_write_json(artifact_path(args.output_root / "FAILED.json"), {"error": str(error)})
        raise


if __name__ == "__main__":
    main()
