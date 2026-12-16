"""Evaluate Test-Time Prompt Tuning on ImageNet variants."""

from __future__ import annotations

from artifact_paths import new_execution, artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from output_summaries import partition_summaries
from overall_progress import OverallProgress
from runtime_optimizations import (
    GPUViewAugmenter,
    apply_subset_idea_guard,
    configure_cpu_threads,
    dataloader_worker_init,
    expand_device_slots,
    pil_to_uint8_tensor,
    stratified_subset_indices,
    unpack_views_batch,
    validate_subset_and_limit,
    validate_workers_per_gpu,
)
from task_outputs import atomic_output, atomic_text

configure_cpu_threads(2)


import argparse
import csv
import importlib
import json
import logging
import math
import multiprocessing
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_NAMES = ("imagenetv2", "imagenet-a", "imagenet-r", "imagenet-sketch")
MODEL_FILES = {"RN50": "RN50.pt", "ViT-B/16": "ViT-B-16.pt"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CONFIG_KEYS = {
    "data_root", "class_index", "class_names", "model_root", "output_root", "idea",
    "datasets", "models", "devices", "device", "workers_per_gpu", "seeds", "seed", "num_workers", "views",
    "selection_fraction", "selection_fractions", "selection_counts", "fraction_options",
    "count_options", "only_origin", "augment", "gpu_augment",
    "top_k", "tta_steps", "tta_step_options", "learning_rate", "learning_rates",
    "weight_decay",
    "prompt_init", "resolution", "print_frequency", "limit", "subset_ratio", "log_file", "plot",
}
DEFAULTS = {
    "data_root": "data/raw",
    "class_index": "configs/visualization/imagenet_class_index.json",
    "class_names": "configs/evaluation/imagenet_classes_tpt.json",
    "model_root": "models",
    "output_root": "runs/2_tpt_classification",
    "idea": None,
    "datasets": list(DATASET_NAMES),
    "models": ["RN50"],
    "devices": ["cuda:0"] if torch.cuda.is_available() else ["cpu"],
    "workers_per_gpu": 1,
    "seeds": [0],
    "num_workers": min(4, os.cpu_count() or 1),
    "views": 64,
    "selection_fraction": 0.1,
    "selection_fractions": True,
    "selection_counts": False,
    "fraction_options": None,
    "count_options": None,
    "only_origin": False,
    "augment": True,
    "gpu_augment": False,
    "top_k": 5,
    "tta_steps": 1,
    "tta_step_options": None,
    "learning_rate": 5e-3,
    "learning_rates": None,
    "weight_decay": 1e-2,
    "prompt_init": "a photo of a",
    "resolution": 224,
    "print_frequency": 100,
    "limit": None,
    "subset_ratio": None,
    "log_file": "run.log",
    "plot": {"enabled": False, "kind": "ablation", "config": None},
}


@dataclass
class Result:
    method: str
    idea: str | None
    model: str
    dataset: str
    samples: int
    correct_top1: int
    correct_top5: int
    top1_accuracy: float
    top5_accuracy: float
    topk_correct: list[int]
    topk_accuracy: list[float]
    zero_shot_correct_top1: int
    zero_shot_correct_top5: int
    zero_shot_top1_accuracy: float
    zero_shot_top5_accuracy: float
    zero_shot_topk_correct: list[int]
    zero_shot_topk_accuracy: list[float]
    candidate_classes: int
    class_names_source: str
    prompt_init: str
    views: int
    selection_fraction: float
    selection_count: int
    augment: bool
    only_origin: bool
    selected_views: int
    tta_steps: int
    learning_rate: float
    weight_decay: float
    seed: int
    device: str
    elapsed_minutes: float
    evaluation_view: str = "original"
    selection_mode: str = "count"
    augmentation_backend: str = "pil_cpu"
    subset_ratio: float | None = None


class TPTTransform:
    """Row 0 is the original CLIP view for evaluation; others are TPT augmentations."""

    def __init__(self, resolution: int, views: int, augment: bool = True, gpu_augment: bool = False):
        normalize = transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
        self.canonical = transforms.Compose([
            transforms.Resize(resolution, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            normalize,
        ])
        self.preaugment = transforms.Compose([
            transforms.RandomResizedCrop(resolution),
            transforms.RandomHorizontalFlip(),
        ])
        self.preprocess = transforms.Compose([transforms.ToTensor(), normalize])
        self.views = views if augment else 1
        self.gpu_augment = bool(gpu_augment and self.views > 1)

    def __call__(self, image: Image.Image):
        canonical = self.canonical(image)
        if self.gpu_augment:
            return canonical, pil_to_uint8_tensor(image)
        if self.views <= 1:
            return canonical.unsqueeze(0)
        output = [canonical]
        output.extend(self.preprocess(self.preaugment(image)) for _ in range(self.views - 1))
        return torch.stack(output, dim=0)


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
                if label not in range(1000):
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
                return self.transform(image.convert("RGB")), label
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Cannot read image {path}: {error}") from error


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts: torch.Tensor, tokenized_prompts: torch.Tensor) -> torch.Tensor:
        x = prompts + self.positional_embedding.to(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).to(self.dtype)
        indices = tokenized_prompts.argmax(dim=-1)
        return x[torch.arange(x.shape[0], device=x.device), indices] @ self.text_projection


class PromptLearner(nn.Module):
    def __init__(self, clip_module, clip_model, class_names: list[str], prompt_init: str):
        super().__init__()
        prompt_init = prompt_init.replace("_", " ").strip()
        if not prompt_init:
            raise ValueError("prompt_init must not be empty")
        self.clip_dtype = clip_model.dtype
        self.n_ctx = len(prompt_init.split())
        init_tokens = clip_module.tokenize([prompt_init]).to(clip_model.positional_embedding.device)
        with torch.no_grad():
            init_embedding = clip_model.token_embedding(init_tokens).to(self.clip_dtype)
        initial_context = init_embedding[0, 1:1 + self.n_ctx].float()
        if initial_context.shape[0] != self.n_ctx:
            raise ValueError(f"Cannot initialize {self.n_ctx} context tokens from {prompt_init!r}")
        self.ctx = nn.Parameter(initial_context)
        self.register_buffer("initial_context", initial_context.detach().clone())

        prompts = [f"{prompt_init} {name}." for name in class_names]
        tokenized = clip_module.tokenize(prompts).to(clip_model.positional_embedding.device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized).to(self.clip_dtype)
        self.register_buffer("tokenized_prompts", tokenized)
        self.register_buffer("token_prefix", embedding[:, :1])
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:])

    def reset(self):
        self.ctx.copy_(self.initial_context)

    def forward(self) -> torch.Tensor:
        context = self.ctx.to(self.clip_dtype).unsqueeze(0).expand(
            self.token_prefix.shape[0], -1, -1
        )
        return torch.cat((self.token_prefix, context, self.token_suffix), dim=1)


class TPTClassifier(nn.Module):
    def __init__(self, clip_module, checkpoint: Path, class_names: list[str],
                 prompt_init: str, device: torch.device):
        super().__init__()
        clip_model, _ = clip_module.load(str(checkpoint), device=device, jit=False)
        # The official TPT CLIP fork keeps master weights in FP32 and uses AMP at runtime.
        clip_model.float()
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.prompt_learner = PromptLearner(clip_module, clip_model, class_names, prompt_init)
        self.register_buffer("logit_scale", clip_model.logit_scale.detach().clone())
        self.clip_dtype = clip_model.dtype

        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.prompt_learner.ctx.requires_grad_(True)
        self._episode_views: torch.Tensor | None = None
        self._episode_views_version: int = -1
        self._episode_exec_mode: tuple[bool, torch.dtype] | None = None
        self._episode_image_features: torch.Tensor | None = None
        self._initial_text_cache: dict[tuple[bool, torch.dtype], torch.Tensor] = {}

    def _clear_episode_cache(self) -> None:
        self._episode_views = None
        self._episode_views_version = -1
        self._episode_exec_mode = None
        self._episode_image_features = None

    def _apply(self, fn):
        super()._apply(fn)
        self._clear_episode_cache()
        self._initial_text_cache.clear()
        return self

    def reset(self):
        self._clear_episode_cache()
        self.prompt_learner.reset()

    def _current_exec_mode(self, input_dtype: torch.dtype) -> tuple[bool, torch.dtype]:
        ac = torch.is_autocast_enabled()
        dt = torch.get_autocast_gpu_dtype() if ac else input_dtype
        return (ac, dt)

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        exec_mode = self._current_exec_mode(images.dtype)
        if (
            self._episode_views is not None
            and self._episode_image_features is not None
            and self._episode_exec_mode == exec_mode
            and images.data_ptr() == self._episode_views.data_ptr()
            and images._version == self._episode_views_version
            and images.shape[1:] == self._episode_views.shape[1:]
            and images.stride() == self._episode_views.stride()
            and images.shape[0] <= self._episode_image_features.shape[0]
        ):
            return self._episode_image_features[:images.shape[0]]

        with torch.no_grad():
            image_features = self.image_encoder(images.to(self.clip_dtype))
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        if (
            self._episode_views is None
            or self._episode_exec_mode != exec_mode
            or images.data_ptr() != self._episode_views.data_ptr()
            or images.shape[0] > self._episode_views.shape[0]
        ):
            self._episode_views = images
            self._episode_views_version = images._version
            self._episode_exec_mode = exec_mode
            self._episode_image_features = image_features.detach()
        return image_features

    def precompute_episode(self, views: torch.Tensor) -> torch.Tensor:
        """Encode and cache all views for the current test episode once."""
        return self.encode_images(views)

    def encode_text(self) -> torch.Tensor:
        can_cache_initial = (
            not torch.is_grad_enabled()
            and torch.equal(self.prompt_learner.ctx, self.prompt_learner.initial_context)
        )
        mode_key = self._current_exec_mode(self.clip_dtype)
        if can_cache_initial and mode_key in self._initial_text_cache:
            return self._initial_text_cache[mode_key]
        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        if can_cache_initial:
            self._initial_text_cache[mode_key] = text_features.detach()
        return text_features

    def _logits_from_image_features(self, image_features: torch.Tensor) -> torch.Tensor:
        text_features = self.encode_text()
        if not torch.is_autocast_enabled() and image_features.dtype != text_features.dtype:
            image_features = image_features.to(text_features.dtype)
        return self.logit_scale.exp() * image_features @ text_features.t()

    def forward_selected(self, views: torch.Tensor, selected_indices: torch.Tensor) -> torch.Tensor:
        exec_mode = self._current_exec_mode(views.dtype)
        if (
            self._episode_views is not None
            and self._episode_image_features is not None
            and self._episode_exec_mode == exec_mode
            and views.data_ptr() == self._episode_views.data_ptr()
            and views._version == self._episode_views_version
            and views.shape == self._episode_views.shape
            and views.stride() == self._episode_views.stride()
        ):
            image_features = self._episode_image_features[selected_indices]
        else:
            with torch.no_grad():
                selected = views[selected_indices]
                image_features = self.image_encoder(selected.to(self.clip_dtype))
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        return self._logits_from_image_features(image_features)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        image_features = self.encode_images(images)
        return self._logits_from_image_features(image_features)


def forward_selected_views(
    model: nn.Module, views: torch.Tensor, selected_indices: torch.Tensor
) -> torch.Tensor:
    """Evaluate selected views using cached image features when supported by TPTClassifier."""
    if hasattr(model, "forward_selected"):
        return model.forward_selected(views, selected_indices)
    return model(views[selected_indices])


def select_confident_samples(logits: torch.Tensor, fraction: float | None = None,
                             count: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if (fraction is None) == (count is None):
        raise ValueError("Provide exactly one of fraction or count")
    entropy = -(logits.softmax(dim=1) * logits.log_softmax(dim=1)).sum(dim=1)
    if count is None:
        count = max(1, int(logits.shape[0] * fraction))
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= logits.shape[0]:
        raise ValueError(f"count must be between 1 and {logits.shape[0]}")
    indices = torch.argsort(entropy)[:count]
    return logits[indices], indices


def average_entropy(logits: torch.Tensor) -> torch.Tensor:
    log_probabilities = logits - logits.logsumexp(dim=-1, keepdim=True)
    average_log_probability = log_probabilities.logsumexp(dim=0) - math.log(logits.shape[0])
    average_log_probability = torch.clamp(
        average_log_probability, min=torch.finfo(average_log_probability.dtype).min
    )
    return -(average_log_probability * average_log_probability.exp()).sum()


def tune_prompt(model: TPTClassifier, views: torch.Tensor, optimizer, scaler,
                selection_fraction: float, tta_steps: int, device: torch.device):
    """Adapt on selected views; return original-view logits for baseline evaluation."""
    initial_canonical_logits = None
    selected_indices = None
    for _ in range(tta_steps):
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            if selected_indices is None:
                logits = model(views)
                initial_canonical_logits = logits[:1].detach()
                logits, selected_indices = select_confident_samples(logits, selection_fraction)
            else:
                logits = forward_selected_views(model, views, selected_indices)
            loss = average_entropy(logits)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    return initial_canonical_logits


def tune_prompt_trajectory(
    model: TPTClassifier,
    views: torch.Tensor,
    optimizer,
    scaler,
    selection_fraction: float,
    target_steps: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Run one max(target_steps) trajectory and record original-view logits at each target step."""
    max_step = max(target_steps)
    target_set = set(target_steps)
    initial_canonical_logits = None
    selected_indices = None
    step_logits: dict[int, torch.Tensor] = {}
    for step_num in range(1, max_step + 1):
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            if selected_indices is None:
                logits = model(views)
                initial_canonical_logits = logits[:1].detach()
                logits, selected_indices = select_confident_samples(logits, selection_fraction)
            else:
                logits = forward_selected_views(model, views, selected_indices)
            loss = average_entropy(logits)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step_num in target_set:
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
            ):
                step_logits[step_num] = model(views[:1]).detach()
    assert initial_canonical_logits is not None
    return initial_canonical_logits, step_logits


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
                        default=PROJECT_ROOT / "configs/evaluation/2_tpt_classification.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--class-index", type=Path)
    parser.add_argument("--class-names", type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--idea")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--models", nargs="+")
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--devices", nargs="+")
    device_group.add_argument("--device", help=argparse.SUPPRESS)
    parser.add_argument("--workers-per-gpu", type=int)
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seeds", type=int, nargs="+")
    seed_group.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--views", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gpu-augment", action=argparse.BooleanOptionalAction, default=None)
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument("--selection-fraction", type=float)
    selection_group.add_argument("--selection-fractions", type=float, nargs="+")
    selection_group.add_argument("--selection-counts", type=int, nargs="+")
    tta_step_group = parser.add_mutually_exclusive_group()
    tta_step_group.add_argument("--tta-steps", type=int)
    tta_step_group.add_argument("--tta-step-options", type=int, nargs="+")
    learning_rate_group = parser.add_mutually_exclusive_group()
    learning_rate_group.add_argument("--learning-rate", type=float)
    learning_rate_group.add_argument("--learning-rates", type=float, nargs="+")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--prompt-init")
    parser.add_argument("--prompt-inits", nargs="+")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--print-frequency", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subset-ratio", type=float)
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--plot-kind", choices=("auto", "ablation", "lr_steps"))
    parser.add_argument("--plot-config", type=Path)
    cli = parser.parse_args()

    config_path = resolve_path(cli.config)
    config = load_config(config_path)
    if "learning_rate" in config and "learning_rates" in config:
        raise SystemExit("Config cannot contain both learning_rate and learning_rates")
    if "tta_steps" in config and "tta_step_options" in config:
        raise SystemExit("Config cannot contain both tta_steps and tta_step_options")
    if cli.prompt_init is not None and cli.prompt_inits is not None:
        raise SystemExit("Use either --prompt-init or --prompt-inits")
    if isinstance(config.get("selection_fractions"), list):
        if "fraction_options" in config:
            raise SystemExit("Use either legacy selection_fractions list or fraction_options")
        config["fraction_options"] = config.pop("selection_fractions")
        config["selection_fractions"] = True
    if isinstance(config.get("selection_counts"), list):
        if "count_options" in config:
            raise SystemExit("Use either legacy selection_counts list or count_options")
        config["count_options"] = config.pop("selection_counts")
        config["selection_counts"] = True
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
    for key in CONFIG_KEYS - {
        "log_file", "device", "seed", "selection_counts", "selection_fractions",
        "fraction_options", "count_options", "only_origin", "augment", "top_k",
        "tta_steps", "tta_step_options", "learning_rate", "learning_rates", "plot",
    }:
        value = getattr(cli, key, None)
        if value is not None:
            values[key] = value
    if cli.prompt_init is not None:
        values["prompt_init"] = cli.prompt_init
    elif cli.prompt_inits is not None:
        values["prompt_init"] = cli.prompt_inits
    if cli.device is not None:
        values["devices"] = [cli.device]
    if cli.seed is not None:
        values["seeds"] = [cli.seed]
    if cli.selection_fraction is not None:
        values["selection_fraction"] = cli.selection_fraction
        values["selection_fractions"] = True
        values["selection_counts"] = False
        values["fraction_options"] = [cli.selection_fraction]
    if cli.selection_fractions is not None:
        values["selection_fractions"] = True
        values["selection_counts"] = False
        values["fraction_options"] = cli.selection_fractions
    if cli.selection_counts is not None:
        values["selection_counts"] = True
        values["selection_fractions"] = False
        values["count_options"] = cli.selection_counts
    if cli.top_k is not None:
        values["top_k"] = cli.top_k
    if cli.augment is not None:
        values["augment"] = cli.augment
        values["only_origin"] = not cli.augment
    if cli.learning_rate is not None:
        values["learning_rate"] = cli.learning_rate
        values["learning_rates"] = [cli.learning_rate]
    elif cli.learning_rates is not None:
        values["learning_rates"] = cli.learning_rates
    if cli.tta_steps is not None:
        values["tta_steps"] = cli.tta_steps
        values["tta_step_options"] = [cli.tta_steps]
    elif cli.tta_step_options is not None:
        values["tta_step_options"] = cli.tta_step_options
    for key in ("data_root", "class_index", "class_names", "model_root", "output_root"):
        values[key] = resolve_path(values[key])

    values["workers_per_gpu"] = validate_workers_per_gpu(values["workers_per_gpu"])
    if not isinstance(values["gpu_augment"], bool):
        raise SystemExit("gpu_augment must be true or false")
    if values["limit"] is not None and (isinstance(values["limit"], bool) or not isinstance(values["limit"], int) or values["limit"] < 1):
        raise SystemExit("limit must be positive")
    values["subset_ratio"] = validate_subset_and_limit(values["subset_ratio"], values["limit"])

    idea = values["idea"]
    if idea is not None and not isinstance(idea, str):
        raise SystemExit("idea must be a string or null")
    if isinstance(idea, str):
        idea = "_".join(idea.split())
        if idea in {".", ".."} or any(character in idea for character in ("/", "\\", "\0")):
            raise SystemExit("idea must be a single directory-safe name without path separators")
    values["idea"] = apply_subset_idea_guard(idea or None, values["subset_ratio"])
    if values["idea"] is not None:
        values["output_root"] = values["output_root"] / f"idea_{values['idea']}"

    if not values["datasets"] or any(name not in DATASET_NAMES for name in values["datasets"]):
        raise SystemExit(f"datasets must contain only: {', '.join(DATASET_NAMES)}")
    if not values["models"] or any(name not in MODEL_FILES for name in values["models"]):
        raise SystemExit(f"models must contain only: {', '.join(MODEL_FILES)}")
    if (not isinstance(values["devices"], list) or not values["devices"] or
            len(set(values["devices"])) != len(values["devices"])):
        raise SystemExit("devices must be a non-empty list without duplicates")
    for device_name in values["devices"]:
        device = torch.device(device_name)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise SystemExit(f"CUDA is unavailable, cannot use {device_name}")
            index = device.index if device.index is not None else 0
            if index >= torch.cuda.device_count():
                raise SystemExit(f"CUDA device {device_name} is unavailable")
    if (not isinstance(values["seeds"], list) or not values["seeds"] or
            any(not isinstance(seed, int) or isinstance(seed, bool) for seed in values["seeds"])):
        raise SystemExit("seeds must be a non-empty list of integers")
    if len(set(values["seeds"])) != len(values["seeds"]):
        raise SystemExit("seeds must not contain duplicates")
    if values["num_workers"] < 0:
        raise SystemExit("num_workers must be non-negative")
    if not isinstance(values["only_origin"], bool) or not isinstance(values["augment"], bool):
        raise SystemExit("only_origin and augment must be true or false")
    if values["views"] < 1 or (values["augment"] and values["views"] < 2):
        raise SystemExit("views must be at least 2 with augmentation, otherwise at least 1")
    if not isinstance(values["top_k"], int) or values["top_k"] < 1:
        raise SystemExit("top_k must be a positive integer")
    fraction_mode = values["selection_fractions"]
    count_mode = values["selection_counts"]
    if not isinstance(fraction_mode, bool) or not isinstance(count_mode, bool):
        raise SystemExit("selection_fractions and selection_counts must be true or false")
    if fraction_mode == count_mode:
        raise SystemExit("Set exactly one of selection_fractions or selection_counts to true")
    if "selection_fraction" in config and "fraction_options" not in config:
        values["fraction_options"] = [values["selection_fraction"]]
    if count_mode:
        selection_counts = values["count_options"]
        if (not isinstance(selection_counts, list) or not selection_counts or
                any(not isinstance(count, int) or isinstance(count, bool) for count in selection_counts)):
            raise SystemExit("count_options must be a non-empty list of integers")
        max_count = values["views"] if values["augment"] else 1
        if len(set(selection_counts)) != len(selection_counts) or any(count < 1 or count > max_count for count in selection_counts):
            if not values["augment"]:
                raise SystemExit(
                    "augment=false leaves one view per image, so count_options can only be [1]. "
                    "Set augment=true to scan counts from 1 to 10; use only_origin=true "
                    "to add an origin-only baseline alongside that ablation."
                )
            raise SystemExit(f"count_options must be unique and between 1 and {max_count}")
        selection_fractions = [count / max_count for count in selection_counts]
        values["selection_count_mode"] = True
    else:
        selection_fractions = values["fraction_options"]
        if selection_fractions is None:
            selection_fractions = [1.0 if values["only_origin"] else values["selection_fraction"]]
        values["selection_count_mode"] = False
    if (not isinstance(selection_fractions, list) or not selection_fractions or
            any(isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                for fraction in selection_fractions)):
        raise SystemExit("fraction_options must be a non-empty list of numbers")
    selection_fractions = [float(fraction) for fraction in selection_fractions]
    if len(set(selection_fractions)) != len(selection_fractions):
        raise SystemExit("selection_fractions must not contain duplicates")
    if any(not 0 < fraction <= 1 for fraction in selection_fractions):
        raise SystemExit("every selection fraction must be in (0, 1]")
    if any(int((values["views"] if values["augment"] else 1) * fraction) < 1 for fraction in selection_fractions):
        raise SystemExit("views * every selection fraction must select at least one view")
    values["selection_values"] = selection_fractions
    values["selection_fraction"] = selection_fractions[0]
    tta_steps = values["tta_step_options"]
    if tta_steps is None:
        tta_steps = [values["tta_steps"]]
    if (not isinstance(tta_steps, list) or not tta_steps or
            any(not isinstance(steps, int) or isinstance(steps, bool)
                for steps in tta_steps)):
        raise SystemExit("tta_step_options must be a non-empty list of integers")
    if len(set(tta_steps)) != len(tta_steps):
        raise SystemExit("tta_step_options must not contain duplicates")
    if any(steps < 1 for steps in tta_steps):
        raise SystemExit("every TTA step count must be positive")
    values["tta_step_values"] = tta_steps
    values["tta_steps"] = tta_steps[0]
    learning_rates = values["learning_rates"]
    if learning_rates is None:
        learning_rates = [values["learning_rate"]]
    if (not isinstance(learning_rates, list) or not learning_rates or
            any(isinstance(rate, bool) or not isinstance(rate, (int, float))
                for rate in learning_rates)):
        raise SystemExit("learning_rates must be a non-empty list of numbers")
    learning_rates = [float(rate) for rate in learning_rates]
    if len(set(learning_rates)) != len(learning_rates):
        raise SystemExit("learning_rates must not contain duplicates")
    if any(not math.isfinite(rate) or rate <= 0 for rate in learning_rates):
        raise SystemExit("every learning rate must be finite and positive")
    values["learning_rate_values"] = learning_rates
    values["learning_rate"] = learning_rates[0]
    if (isinstance(values["weight_decay"], bool) or
            not isinstance(values["weight_decay"], (int, float)) or
            not math.isfinite(float(values["weight_decay"])) or
            values["weight_decay"] < 0):
        raise SystemExit("weight_decay must be finite and non-negative")
    values["weight_decay"] = float(values["weight_decay"])
    if values["resolution"] < 1 or values["print_frequency"] < 1:
        raise SystemExit("resolution and print_frequency must be positive")
    prompt_inits = values["prompt_init"]
    if isinstance(prompt_inits, str):
        prompt_inits = [prompt_inits]
    if (not isinstance(prompt_inits, list) or not prompt_inits or
            any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompt_inits)):
        raise SystemExit("prompt_init must be a non-empty string or list of non-empty strings")
    if len(set(prompt_inits)) != len(prompt_inits):
        raise SystemExit("prompt_init entries must not contain duplicates")
    values["prompt_init_values"] = prompt_inits
    values["prompt_init"] = prompt_inits[0]
    if values["limit"] is not None and values["limit"] < 1:
        raise SystemExit("limit must be positive")
    plot = values["plot"]
    if not isinstance(plot, dict) or set(plot) - {"enabled", "kind", "config"}:
        raise SystemExit("plot must contain only enabled, kind, and config")
    plot = {**DEFAULTS["plot"], **plot}
    if cli.plot is not None:
        plot["enabled"] = cli.plot
    if cli.plot_kind is not None:
        plot["kind"] = cli.plot_kind
    if cli.plot_config is not None:
        plot["config"] = cli.plot_config
    if not isinstance(plot["enabled"], bool):
        raise SystemExit("plot.enabled must be true or false")
    if plot["kind"] not in {"auto", "ablation", "lr_steps"}:
        raise SystemExit("plot.kind must be auto, ablation, or lr_steps")
    if plot["config"] is not None:
        if not isinstance(plot["config"], (str, Path)):
            raise SystemExit("plot.config must be a path or null")
        plot["config"] = resolve_path(plot["config"])
    selection_axis = "selection_count" if values["selection_count_mode"] else "selection_percent"
    selection_points = len(values["selection_values"]) + (1 if values["only_origin"] and values["augment"] else 0)
    varied_axes: list[str] = []
    if selection_points > 1:
        varied_axes.append(selection_axis)
    if len(values["prompt_init_values"]) > 1:
        varied_axes.append("prompt_init")
    if len(values["learning_rate_values"]) > 1:
        varied_axes.append("learning_rate")
    if len(values["tta_step_values"]) > 1:
        varied_axes.append("tta_steps")
    if plot["kind"] == "auto":
        if set(varied_axes) == {"learning_rate", "tta_steps"}:
            plot["kind"] = "lr_steps"
            plot["auto_axis"] = None
            plot["summary_auto_skip"] = False
            if cli.plot_config is None and (
                plot["config"] is None or plot["config"].name == "3_tpt_ablations_plots.yaml"
            ):
                plot["config"] = PROJECT_ROOT / "configs/visualization/3_tpt_lr_steps_plots.yaml"
        else:
            plot["kind"] = "ablation"
            plot["summary_auto_skip"] = len(varied_axes) > 1
            plot["auto_axis"] = varied_axes[0] if len(varied_axes) == 1 else selection_axis
            if plot["config"] is None:
                plot["config"] = PROJECT_ROOT / "configs/visualization/3_tpt_ablations_plots.yaml"
    else:
        plot["summary_auto_skip"] = False
        plot["auto_axis"] = varied_axes[0] if len(varied_axes) == 1 else selection_axis
    if plot["enabled"] and plot["config"] is None:
        raise SystemExit("plot.config is required when plot.enabled is true")
    if plot["enabled"] and not plot["config"].is_file():
        raise SystemExit(f"Plot config file does not exist: {plot['config']}")
    values["plot"] = plot
    return argparse.Namespace(**values), config_path


def setup_main_logging(output_root: Path, log_file: str) -> tuple[logging.Logger, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_file)
    if not log_path.is_absolute():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = artifact_path(output_root / log_path.with_name(
            f"{log_path.stem}_{timestamp}{log_path.suffix or '.log'}"
        ))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tpt")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(writable(log_path), mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(processName)s: %(message)s"))
    logger.addHandler(handler)
    logging.captureWarnings(True)
    warnings_logger = logging.getLogger("py.warnings")
    warnings_logger.handlers.clear()
    warnings_logger.addHandler(handler)
    warnings_logger.propagate = False
    worker_filter = "ignore:pkg_resources is deprecated as an API:UserWarning"
    existing_filters = os.environ.get("PYTHONWARNINGS")
    os.environ["PYTHONWARNINGS"] = (
        f"{existing_filters},{worker_filter}" if existing_filters else worker_filter
    )
    return logger, log_path


def setup_worker_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger(f"tpt.worker.{os.getpid()}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(writable(log_path), mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(processName)s: %(message)s"))
    logger.addHandler(handler)
    logging.captureWarnings(True)
    warnings_logger = logging.getLogger("py.warnings")
    warnings_logger.handlers.clear()
    warnings_logger.addHandler(handler)
    warnings_logger.propagate = False
    return logger


def initialize_progress_lock(lock):
    tqdm.set_lock(lock)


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
        raise ValueError(f"{dataset_name} must contain exactly 200 classes; found {len(indices)}")
    return indices


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accumulate_topk_correct(logits: torch.Tensor, labels: torch.Tensor,
                            global_indices: torch.Tensor, counts: list[int]) -> torch.Tensor:
    local_topk = logits.topk(k=min(len(counts), logits.shape[1]), dim=1).indices
    predictions = global_indices[local_topk]
    matches = predictions == labels.unsqueeze(1)
    for index in range(predictions.shape[1]):
        counts[index] += int(matches[:, :index + 1].any(dim=1).sum().item())
    return predictions


def evaluate_job(serialized_args: dict, model_name: str, dataset_name: str, prompt_init: str, seed: int,
                 selection_fraction: float, learning_rate: float, tta_steps: int | tuple[int, ...] | list[int],
                 device_name: str, progress_position: int, log_path: str,
                 origin_only_job: bool = False) -> dict | list[dict]:
    configure_cpu_threads(2)
    logger = setup_worker_logging(log_path)
    args = argparse.Namespace(**serialized_args)
    args.prompt_init = prompt_init
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_seed(seed)
    torch.backends.cudnn.benchmark = True
    origin_only_job = origin_only_job or not args.augment
    selected_view_count = max(1, int(args.views * selection_fraction))
    mode_label = (
        "Only origin" if origin_only_job else
        f"count={selected_view_count}" if args.selection_count_mode else
        f"fraction={selection_fraction:.2%}"
    )
    trajectory_mode = isinstance(tta_steps, (list, tuple))
    step_targets = sorted({int(s) for s in tta_steps}) if trajectory_mode else [int(tta_steps)]
    steps_desc = f"{step_targets[0]}..{step_targets[-1]}" if len(step_targets) > 1 else str(step_targets[0])
    logger.info(
        "starting %s / %s / prompt=%r / seed=%d / %s / lr=%g / steps=%s on %s",
        model_name, dataset_name, prompt_init, seed, mode_label, learning_rate, steps_desc, device,
    )

    import clip

    class_index = load_class_index(args.class_index)
    all_names = load_class_names(args.class_names)
    do_augment = args.augment and not origin_only_job
    use_gpu_augment = bool(getattr(args, "gpu_augment", False) and do_augment and args.views > 1)
    transform = TPTTransform(args.resolution, args.views, do_augment, gpu_augment=use_gpu_augment)
    gpu_augmenter = GPUViewAugmenter(args.resolution, args.views) if use_gpu_augment else None
    full_dataset = VariantDataset(
        args.data_root / dataset_name, dataset_name, class_index, transform
    )
    candidate_indices = candidate_class_indices(full_dataset, dataset_name)
    candidate_names = [all_names[index] for index in candidate_indices]
    dataset: Dataset = full_dataset
    subset_ratio = getattr(args, "subset_ratio", None)
    if args.limit is not None:
        dataset = Subset(full_dataset, range(min(args.limit, len(full_dataset))))
    elif subset_ratio is not None and subset_ratio < 1.0:
        sub_indices = stratified_subset_indices(full_dataset.samples, subset_ratio, seed)
        if sub_indices is not None:
            dataset = Subset(full_dataset, sub_indices)

    checkpoint = args.model_root / MODEL_FILES[model_name]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint does not exist: {checkpoint}")
    model = TPTClassifier(clip, checkpoint, candidate_names, args.prompt_init, device).to(device)
    model.eval()
    model_resolution = int(model.image_encoder.input_resolution)
    if model_resolution != args.resolution:
        raise ValueError(
            f"{model_name} expects resolution {model_resolution}, got {args.resolution}"
        )
    optimizer = torch.optim.AdamW(
        [model.prompt_learner.ctx], lr=learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, init_scale=1000, enabled=device.type == "cuda")

    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {
        "batch_size": 1,
        "shuffle": True,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
        "worker_init_fn": dataloader_worker_init if args.num_workers > 0 else None,
        "generator": generator,
    }
    if args.num_workers > 0:
        loader_kwargs["multiprocessing_context"] = "spawn"
    loader = DataLoader(dataset, **loader_kwargs)
    global_indices = torch.tensor(candidate_indices, device=device)
    reported_k = max(args.top_k, 5)
    correct_by_step = {step_num: [0] * reported_k for step_num in step_targets}
    zero_shot_correct_topk = [0] * reported_k
    samples = 0
    started = time.perf_counter()

    progress = tqdm(
        loader,
        desc=(f"{device} / {mode_label} / lr={learning_rate:g} / steps={steps_desc} / "
              f"seed={seed} / "
              f"{model_name} / {dataset_name}"),
        unit="image",
        position=progress_position,
        leave=(progress_position == 0),
        disable=not sys.stderr.isatty(),
    )
    max_target_step = step_targets[-1]
    for view_list, labels in progress:
        views = unpack_views_batch(view_list, device, gpu_augmenter=gpu_augmenter)
        labels = labels.to(device, non_blocking=True)
        with torch.no_grad():
            model.reset()
        optimizer.state.clear()
        tune_fraction = 1.0 if origin_only_job else selection_fraction
        if len(step_targets) == 1:
            only_step = step_targets[0]
            zero_shot_logits = tune_prompt(
                model, views, optimizer, scaler, tune_fraction, only_step, device
            )
            with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(views[:1])
            accumulate_topk_correct(logits, labels, global_indices, correct_by_step[only_step])
        else:
            zero_shot_logits, step_logits_map = tune_prompt_trajectory(
                model, views, optimizer, scaler, tune_fraction, step_targets, device
            )
            for step_num in step_targets:
                accumulate_topk_correct(
                    step_logits_map[step_num], labels, global_indices, correct_by_step[step_num]
                )
        accumulate_topk_correct(
            zero_shot_logits, labels, global_indices, zero_shot_correct_topk
        )
        samples += labels.numel()
        accuracy = 100 * correct_by_step[max_target_step][0] / samples
        progress.set_postfix(top1=f"{accuracy:.2f}%")
        if samples % args.print_frequency == 0 or samples == len(dataset):
            logger.info("progress %d/%d top1=%.4f%%", samples, len(dataset), accuracy)

    elapsed = time.perf_counter() - started
    aug_backend = "torchvision_v2_gpu" if use_gpu_augment else "pil_cpu"
    built_results: list[Result] = []
    for step_num in step_targets:
        correct_topk = correct_by_step[step_num]
        res = Result(
            method="TPT",
            idea=args.idea,
            model=model_name,
            dataset=dataset_name,
            samples=samples,
            correct_top1=correct_topk[0],
            correct_top5=correct_topk[4],
            top1_accuracy=correct_topk[0] / samples,
            top5_accuracy=correct_topk[4] / samples,
            topk_correct=correct_topk[:args.top_k],
            topk_accuracy=[count / samples for count in correct_topk[:args.top_k]],
            zero_shot_correct_top1=zero_shot_correct_topk[0],
            zero_shot_correct_top5=zero_shot_correct_topk[4],
            zero_shot_top1_accuracy=zero_shot_correct_topk[0] / samples,
            zero_shot_top5_accuracy=zero_shot_correct_topk[4] / samples,
            zero_shot_topk_correct=zero_shot_correct_topk[:args.top_k],
            zero_shot_topk_accuracy=[
                count / samples for count in zero_shot_correct_topk[:args.top_k]
            ],
            candidate_classes=len(candidate_indices),
            class_names_source=args.class_names.name,
            prompt_init=args.prompt_init,
            views=1 if origin_only_job else args.views,
            selection_fraction=0.0 if origin_only_job else selection_fraction,
            selection_count=0 if origin_only_job else selected_view_count,
            augment=not origin_only_job,
            only_origin=origin_only_job,
            selected_views=1 if origin_only_job else selected_view_count,
            tta_steps=step_num,
            learning_rate=learning_rate,
            weight_decay=args.weight_decay,
            seed=seed,
            device=str(device),
            elapsed_minutes=elapsed / 60,
            selection_mode="count" if args.selection_count_mode else "fraction",
            augmentation_backend=aug_backend,
            subset_ratio=subset_ratio,
        )
        logger.info(
            "completed %s / %s / prompt=%r / seed=%d / %s / lr=%g / steps=%d: "
            "top1=%.4f%% top5=%.4f%% in %.2f min",
            model_name, dataset_name, prompt_init, seed,
            "Only origin" if res.only_origin else mode_label, learning_rate, step_num,
            100 * res.top1_accuracy, 100 * res.top5_accuracy, res.elapsed_minutes,
        )
        built_results.append(res)
    # Each worker publishes its own artifacts before taking another queued job.
    # This remains independent of the parent collecting all futures successfully.
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for res in built_results:
        persist_task_outputs(args, res)
    if trajectory_mode:
        return [asdict(res) for res in built_results]
    return asdict(built_results[0])


def persist_task_outputs(args, result: Result) -> Path:
    from hashlib import sha256
    from output_summaries import export_rows
    from task_outputs import complete_task_outputs, write_status

    identity = {key: getattr(result, key) for key in (
        "model", "dataset", "prompt_init", "selection_fraction", "selection_count",
        "only_origin", "learning_rate", "tta_steps", "weight_decay", "views",
    )}
    digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    label = f"{result.model.replace('/', '-')}__{result.dataset}__{digest}"
    root = Path(args.output_root) / f"task_{label}" / f"seed_{result.seed}"
    write_status(root, "task_result.json", asdict(result))
    export_rows(root / "metrics/results", [asdict(result)])
    averages = write_average_results(
        [result], root, [result.model], [result.dataset],
        [] if result.only_origin else [result.selection_fraction],
        [result.learning_rate], [result.tta_steps], [result.prompt_init],
    )
    chart = write_selection_fraction_results(averages, root)

    def plot():
        kind = args.plot["kind"]
        use_lr_steps = kind == "lr_steps" and not result.only_origin
        module = importlib.import_module(
            "3_plot_tpt_lr_steps_ablation" if use_lr_steps else "3_plot_tpt_ablations")
        # A task chart must show its own identity, even when the run-level style
        # config selects a different model/dataset for the final comparison.
        config_source = (PROJECT_ROOT / "configs/visualization/3_tpt_ablations_plots.yaml"
                         if kind == "lr_steps" and result.only_origin else Path(args.plot["config"]))
        config = module.load_config(config_source)
        config["data"].update(model=result.model, dataset=result.dataset)
        if not use_lr_steps and config["data"].get("x_column") == "auto":
            preferred = "selection_count" if result.only_origin else args.plot.get("auto_axis")
            config = module.resolve_auto_config(config, preferred_axis=preferred)
        for key in ("selection_fraction", "selection_count", "weight_decay",
                    "learning_rate", "prompt_init", "tta_steps"):
            if key in config["data"]:
                config["data"][key] = None
        # Explicit chart/output paths make the saved config independent of its
        # former location beside the project's evaluation YAML.
        config["data"]["evaluation_config"] = None
        config_path = artifact_path(root / "task_plot_config.json")
        writable(config_path).write_text(json.dumps(config, indent=2) + "\n")
        module.generate_plots(config_path, data_path=chart, output_dir=root / "plots")

    complete_task_outputs(root, plot if args.plot["enabled"] else None)
    return root


def write_results(results: list[Result], output_root: Path):
    output_root.mkdir(parents=True, exist_ok=True)
    with atomic_output(artifact_path(output_root / "results.json")) as stream:
        json.dump([asdict(result) for result in results], stream, indent=2, ensure_ascii=False)
    with atomic_output(artifact_path(output_root / "results.csv"), newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def write_average_results(results: list[Result], output_root: Path, models: list[str],
                          datasets: list[str], selection_fractions: list[float],
                          learning_rates: list[float],
                          tta_steps: list[int], prompt_inits: list[str]) -> list[dict]:
    output_root.mkdir(parents=True, exist_ok=True)
    averages = []

    def summarize(group: list[Result], fraction: float) -> dict:
        return {
            "idea": group[0].idea,
            "model": group[0].model,
            "dataset": group[0].dataset,
            "prompt_init": group[0].prompt_init,
            "selection_mode": group[0].selection_mode,
            "selection_fraction": fraction,
            "selection_count": group[0].selection_count,
            "augment": group[0].augment,
            "only_origin": group[0].only_origin,
            "selected_views": group[0].selected_views,
            "views": group[0].views,
            "tta_steps": group[0].tta_steps,
            "learning_rate": group[0].learning_rate,
            "weight_decay": group[0].weight_decay,
            "num_seeds": len(group),
            "seeds": [result.seed for result in group],
            "samples_per_seed": group[0].samples,
            "average_top1_accuracy": statistics.fmean(r.top1_accuracy for r in group),
            "std_top1_accuracy": statistics.pstdev(r.top1_accuracy for r in group),
            "average_top5_accuracy": statistics.fmean(r.top5_accuracy for r in group),
            "std_top5_accuracy": statistics.pstdev(r.top5_accuracy for r in group),
            "average_zero_shot_top1_accuracy": statistics.fmean(
                r.zero_shot_top1_accuracy for r in group
            ),
            "std_zero_shot_top1_accuracy": statistics.pstdev(
                r.zero_shot_top1_accuracy for r in group
            ),
            "average_zero_shot_top5_accuracy": statistics.fmean(
                r.zero_shot_top5_accuracy for r in group
            ),
            "std_zero_shot_top5_accuracy": statistics.pstdev(
                r.zero_shot_top5_accuracy for r in group
            ),
            **{
                f"average_top{index + 1}_accuracy": statistics.fmean(
                    result.topk_accuracy[index] for result in group
                )
                for index in range(len(group[0].topk_accuracy))
            },
            **{
                f"std_top{index + 1}_accuracy": statistics.pstdev(
                    result.topk_accuracy[index] for result in group
                )
                for index in range(len(group[0].topk_accuracy))
            },
            **{
                f"average_zero_shot_top{index + 1}_accuracy": statistics.fmean(
                    result.zero_shot_topk_accuracy[index] for result in group
                )
                for index in range(len(group[0].zero_shot_topk_accuracy))
            },
            **{
                f"std_zero_shot_top{index + 1}_accuracy": statistics.pstdev(
                    result.zero_shot_topk_accuracy[index] for result in group
                )
                for index in range(len(group[0].zero_shot_topk_accuracy))
            },
            "average_elapsed_minutes": statistics.fmean(r.elapsed_minutes for r in group),
        }

    for model_name in models:
        for dataset_name in datasets:
            for prompt_init in prompt_inits:
                for selection_fraction in selection_fractions:
                    for learning_rate in learning_rates:
                        for steps in tta_steps:
                            group = [
                                result for result in results
                                if (not result.only_origin and result.model == model_name and
                                    result.dataset == dataset_name and
                                    result.prompt_init == prompt_init and
                                    result.selection_fraction == selection_fraction and
                                    result.learning_rate == learning_rate and
                                    result.tta_steps == steps)
                            ]
                            if not group:
                                raise ValueError(
                                    f"Missing results for {model_name}, {dataset_name}, prompt={prompt_init!r}, "
                                    f"selection_fraction={selection_fraction}, "
                                    f"learning_rate={learning_rate}, tta_steps={steps}"
                                )
                            averages.append(summarize(group, selection_fraction))
    if any(result.only_origin for result in results):
        for model_name in models:
            for dataset_name in datasets:
                for prompt_init in prompt_inits:
                    for learning_rate in learning_rates:
                        for steps in tta_steps:
                            group = [
                                result for result in results
                                if (result.only_origin and result.model == model_name and
                                    result.dataset == dataset_name and
                                    result.prompt_init == prompt_init and
                                    result.learning_rate == learning_rate and
                                    result.tta_steps == steps)
                            ]
                            if group:
                                averages.append(summarize(group, 0.0))
    with atomic_output(artifact_path(output_root / "average_results.json")) as stream:
        json.dump(averages, stream, indent=2, ensure_ascii=False)
    csv_rows = [{**row, "seeds": " ".join(map(str, row["seeds"]))} for row in averages]
    with atomic_output(artifact_path(output_root / "average_results.csv"), newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    by_key = {
        (row["model"], row["dataset"], row["prompt_init"], row["selection_fraction"],
         row["learning_rate"], row["tta_steps"]): row
        for row in averages
    }
    lines = ["# TPT Average Top-1 Accuracy", ""]
    if results[0].idea is not None:
        lines.extend([f"Idea: `{results[0].idea}`", ""])
    lines.extend([
        "Values are mean +/- population standard deviation across seeds.", "",
        "| Model | Prompt init | Selection fraction | Learning rate | Steps | " + " | ".join(datasets) + " |",
        "| --- | --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in datasets) + " |",
    ])
    for model_name in models:
        for prompt_init in prompt_inits:
            for selection_fraction in selection_fractions:
                for learning_rate in learning_rates:
                    for steps in tta_steps:
                        cells = []
                        for dataset_name in datasets:
                            row = by_key[(
                                model_name, dataset_name, prompt_init, selection_fraction,
                                learning_rate, steps,
                            )]
                            cells.append(
                                f"{100 * row['average_top1_accuracy']:.4f}% +/- "
                                f"{100 * row['std_top1_accuracy']:.4f}%"
                            )
                        lines.append(
                            f"| {model_name} | {prompt_init} | {100 * selection_fraction:.0f}% | "
                            f"{learning_rate:g} | {steps} | " + " | ".join(cells) + " |"
                        )
    lines.append("")
    lines.extend([
        "## Average Runtime (minutes)", "",
        "| Model | Prompt init | Selection fraction | Learning rate | Steps | " + " | ".join(datasets) + " |",
        "| --- | --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in datasets) + " |",
    ])
    for model_name in models:
        for prompt_init in prompt_inits:
            for selection_fraction in selection_fractions:
                for learning_rate in learning_rates:
                    for steps in tta_steps:
                        cells = [
                            f"{by_key[(model_name, dataset_name, prompt_init, selection_fraction, learning_rate, steps)]['average_elapsed_minutes']:.2f}"
                            for dataset_name in datasets
                        ]
                        lines.append(
                            f"| {model_name} | {prompt_init} | {100 * selection_fraction:.0f}% | "
                            f"{learning_rate:g} | {steps} | " + " | ".join(cells) + " |"
                        )
    lines.append("")
    atomic_text(artifact_path(output_root / "average_results.md"), "\n".join(lines))
    return averages


def write_selection_fraction_results(averages: list[dict], output_root: Path) -> Path:
    rows = []
    for average in averages:
        top_indices = sorted(
            int(key[len("average_top"):-len("_accuracy")])
            for key in average
            if key.startswith("average_top") and key.endswith("_accuracy")
        )
        zero_shot_top_indices = sorted(
            int(key[len("average_zero_shot_top"):-len("_accuracy")])
            for key in average
            if key.startswith("average_zero_shot_top") and key.endswith("_accuracy")
        )
        rows.append({
            "idea": average["idea"],
            "model": average["model"],
            "dataset": average["dataset"],
            "prompt_init": average["prompt_init"],
            "selection_mode": average.get("selection_mode", "count"),
            "selection_fraction": average["selection_fraction"],
            "selection_percent": 100 * average["selection_fraction"],
            "selected_views": average["selected_views"],
            "selection_count": average["selection_count"],
            "augment": average["augment"],
            "only_origin": average["only_origin"],
            "views": average["views"],
            "tta_steps": average["tta_steps"],
            "learning_rate": average["learning_rate"],
            "weight_decay": average["weight_decay"],
            "num_seeds": average["num_seeds"],
            "seeds": average["seeds"],
            "samples_per_seed": average["samples_per_seed"],
            "top1_accuracy": average["average_top1_accuracy"],
            "top1_accuracy_percent": 100 * average["average_top1_accuracy"],
            "top1_std": average["std_top1_accuracy"],
            "top1_std_percent": 100 * average["std_top1_accuracy"],
            "top5_accuracy": average["average_top5_accuracy"],
            "top5_accuracy_percent": 100 * average["average_top5_accuracy"],
            "top5_std": average["std_top5_accuracy"],
            "top5_std_percent": 100 * average["std_top5_accuracy"],
            "zero_shot_top1_accuracy_percent": 100 * average["average_zero_shot_top1_accuracy"],
            "zero_shot_top1_std_percent": 100 * average["std_zero_shot_top1_accuracy"],
            "zero_shot_top5_accuracy_percent": 100 * average["average_zero_shot_top5_accuracy"],
            "zero_shot_top5_std_percent": 100 * average["std_zero_shot_top5_accuracy"],
            **{
                f"top{index}_accuracy_percent": 100 * average[f"average_top{index}_accuracy"]
                for index in top_indices
            },
            **{
                f"top{index}_std_percent": 100 * average[f"std_top{index}_accuracy"]
                for index in top_indices
            },
            **{
                f"zero_shot_top{index}_accuracy_percent": 100 * average[
                    f"average_zero_shot_top{index}_accuracy"
                ]
                for index in zero_shot_top_indices
            },
            **{
                f"zero_shot_top{index}_std_percent": 100 * average[
                    f"std_zero_shot_top{index}_accuracy"
                ]
                for index in zero_shot_top_indices
            },
            "average_elapsed_minutes": average["average_elapsed_minutes"],
        })

    json_path = artifact_path(output_root / "selection_fraction_results.json")
    with writable(json_path).open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2, ensure_ascii=False)

    csv_rows = [{**row, "seeds": " ".join(map(str, row["seeds"]))} for row in rows]
    csv_path = artifact_path(output_root / "selection_fraction_results.csv")
    with writable(csv_path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    chart_fields = [
        "model", "dataset", "prompt_init", "selection_mode", "selection_fraction", "selection_percent", "selection_count",
        "learning_rate", "tta_steps", "weight_decay",
        "selected_views", "views", "augment", "only_origin", "top1_accuracy_percent", "top1_std_percent", "top5_accuracy_percent",
        "top5_std_percent", "average_elapsed_minutes",
    ]
    chart_fields = list(dict.fromkeys(chart_fields + [
        field for field in rows[0]
        if field.startswith(("top", "zero_shot_top")) and
        field.endswith(("_accuracy_percent", "_std_percent"))
    ]))
    chart_path = artifact_path(output_root / "selection_fraction_chart_data.csv")
    with writable(chart_path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=chart_fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in chart_fields} for row in rows)

    lines = [
        "# TPT Ablation Results", "",
        "Accuracy values are means across the configured seeds; standard deviation is the "
        "population standard deviation.", "",
        "| Model | Dataset | Fraction | Learning rate | Steps | Selected views | Top-1 | Top-5 | Runtime (min) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        selection_label = "Only origin" if row["only_origin"] else f"{row['selection_percent']:.0f}%"
        lines.append(
            f"| {row['model']} | {row['dataset']} | "
            f"{selection_label} | "
            f"{row['learning_rate']:g} | "
            f"{row['tta_steps']} | "
            f"{row['selected_views']}/{row['views']} | "
            f"{row['top1_accuracy_percent']:.4f}% +/- {row['top1_std_percent']:.4f}% | "
            f"{row['top5_accuracy_percent']:.4f}% +/- {row['top5_std_percent']:.4f}% | "
            f"{row['average_elapsed_minutes']:.2f} |"
        )
    lines.append("")
    (writable(artifact_path(output_root / "selection_fraction_results.md"))).write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return chart_path


def main():
    args, config_path = parse_args()
    args.output_root = new_execution(args.output_root)
    logger, _ = setup_main_logging(args.output_root, args.log_file)
    writable(artifact_path(args.output_root / "resolved_config.yaml")).write_text(
        yaml.safe_dump(json.loads(json.dumps(vars(args), default=str)), sort_keys=False))
    logger.info("config: %s", config_path)
    logger.info("resolved arguments: %s", vars(args))

    step_job_specs = (
        [tuple(args.tta_step_values)]
        if len(args.tta_step_values) > 1
        else list(args.tta_step_values)
    )
    ablation_jobs = [
        (model_name, dataset_name, prompt_init, fraction, learning_rate, steps_spec, seed, False)
        for (model_name, dataset_name, prompt_init, fraction, learning_rate, steps_spec, seed) in product(
            args.models, args.datasets, args.prompt_init_values, args.selection_values,
            args.learning_rate_values, step_job_specs, args.seeds,
        )
    ]
    origin_jobs = []
    if args.only_origin and args.augment:
        origin_jobs = [
            (model_name, dataset_name, prompt_init, 0.0, learning_rate, steps_spec, seed, True)
            for model_name in args.models
            for dataset_name in args.datasets
            for prompt_init in args.prompt_init_values
            for learning_rate in args.learning_rate_values
            for steps_spec in step_job_specs
            for seed in args.seeds
        ]
    jobs = ablation_jobs + origin_jobs
    execution_slots = expand_device_slots(args.devices, getattr(args, "workers_per_gpu", 1))
    worker_count = min(len(execution_slots), len(jobs))
    devices = execution_slots[:worker_count]
    assignments = [[] for _ in devices]
    for index, job in enumerate(jobs):
        assignments[index % worker_count].append(job)
    logical_total = (
        len(ablation_jobs) * len(args.tta_step_values)
        + len(origin_jobs) * len(args.tta_step_values)
    )
    coalesced_note = (
        f" (coalesced from {logical_total} step-tasks)"
        if logical_total != len(jobs) else ""
    )
    print(
        f"[INFO] scheduling {len(jobs)} TPT jobs{coalesced_note} across {worker_count} worker slots: "
        f"{', '.join(devices)}",
        flush=True,
    )
    logger.info("assignments: %s", list(zip(devices, assignments)))

    seed_log_paths = {}
    for seed in args.seeds:
        seed_root = args.output_root / f"seed_{seed}"
        seed_root.mkdir(parents=True, exist_ok=True)
        configured_log = Path(args.log_file)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        seed_log_name = configured_log.with_name(
            f"{configured_log.stem}_{timestamp}{configured_log.suffix or '.log'}"
        )
        seed_log_paths[seed] = str(artifact_path(seed_root / seed_log_name))

    serialized_args = vars(args)
    results: list[Result] = []
    model_order = {name: index for index, name in enumerate(args.models)}
    dataset_order = {name: index for index, name in enumerate(args.datasets)}
    fraction_order = {
        fraction: index for index, fraction in enumerate(args.selection_values)
    }
    if origin_jobs:
        fraction_order[0.0] = -1
    seed_order = {seed: index for index, seed in enumerate(args.seeds)}
    learning_rate_order = {
        rate: index for index, rate in enumerate(args.learning_rate_values)
    }
    tta_step_order = {
        steps: index for index, steps in enumerate(args.tta_step_values)
    }
    prompt_order = {prompt: index for index, prompt in enumerate(args.prompt_init_values)}
    spawn_context = multiprocessing.get_context("spawn")
    progress_lock = spawn_context.RLock()

    with OverallProgress(
        logical_total,
        desc="Overall",
        unit="tasks",
        lock=progress_lock,
        total_runs=len(jobs),
        enabled=len(jobs) > 1,
    ) as overall:
        with ExitStack() as stack:
            executors = [
                stack.enter_context(ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=spawn_context,
                    initializer=initialize_progress_lock,
                    initargs=(progress_lock,),
                ))
                for _ in devices
            ]
            futures = {}
            for slot_index, (executor, device_name, device_jobs) in enumerate(zip(executors, devices, assignments)):
                for (model_name, dataset_name, prompt_init, selection_fraction, learning_rate,
                     tta_steps, seed, origin_only_job) in device_jobs:
                    future = executor.submit(
                        evaluate_job, serialized_args, model_name, dataset_name, prompt_init, seed,
                        selection_fraction, learning_rate, tta_steps, device_name,
                        overall.child_position(slot_index), seed_log_paths[seed], origin_only_job,
                    )
                    futures[future] = (
                        model_name, dataset_name, prompt_init, selection_fraction, learning_rate,
                        tta_steps, seed, device_name, origin_only_job,
                    )

            for future in as_completed(futures):
                try:
                    payload = future.result()
                except BaseException:
                    step_spec = futures[future][5]
                    step_count = len(step_spec) if isinstance(step_spec, (list, tuple)) else 1
                    overall.advance(step_count, failed=step_count, run_delta=1)
                    raise
                payload_items = [payload] if isinstance(payload, dict) else list(payload)
                for raw_item in payload_items:
                    result = Result(**raw_item)
                    results.append(result)
                    results.sort(key=lambda item: (
                        model_order[item.model], dataset_order[item.dataset],
                        prompt_order[item.prompt_init],
                        fraction_order[item.selection_fraction],
                        learning_rate_order[item.learning_rate],
                        tta_step_order[item.tta_steps], seed_order[item.seed]
                    ))
                    seed_results = [item for item in results if item.seed == result.seed]
                    write_results(seed_results, args.output_root / f"seed_{result.seed}")
                    mode_label = (
                        "Only origin" if result.only_origin else
                        f"count={result.selection_count}" if args.selection_count_mode else
                        f"fraction={result.selection_fraction:.2%}"
                    )
                    overall.write(
                        f"[RESULT] {result.device} prompt={result.prompt_init!r} {mode_label} lr={result.learning_rate:g} "
                        f"steps={result.tta_steps} "
                        f"seed={result.seed} {result.model} {result.dataset}: "
                        f"{result.correct_top1}/{result.samples} "
                        f"({100 * result.top1_accuracy:.4f}%)"
                    )
                overall.advance(len(payload_items), ok=len(payload_items), run_delta=1)

    summary_root = args.output_root / "summary"
    write_results(results, summary_root)
    averages = write_average_results(
        results, summary_root, args.models, args.datasets, args.selection_values,
        args.learning_rate_values, args.tta_step_values, args.prompt_init_values,
    )
    chart_data_path = write_selection_fraction_results(averages, summary_root)
    if args.plot["enabled"]:
        if args.plot.get("summary_auto_skip"):
            message = (
                "skipping automatic single-axis summary plot because multiple non-(LR, steps) "
                "ablation axes vary simultaneously; filter a 1D or LR×steps slice in "
                "configs/visualization/3_tpt_ablations_plots.yaml to plot"
            )
            logger.info(message)
            print(f"[INFO] {message}")
        else:
            if args.plot["kind"] == "lr_steps":
                generate_plots = importlib.import_module("3_plot_tpt_lr_steps_ablation").generate_plots
            else:
                generate_plots = importlib.import_module("3_plot_tpt_ablations").generate_plots

            plot_paths = generate_plots(
                args.plot["config"], data_path=chart_data_path,
                output_dir=(summary_root / "plots" / "lr_steps"
                            if args.plot["kind"] == "lr_steps"
                            else summary_root / "plots"),
            )
            logger.info("generated plots: %s", ", ".join(map(str, plot_paths)))
    logger.info("wrote seed-specific results under %s and summary to %s",
                args.output_root, summary_root)
    partition_summaries(args.output_root)
    writable(artifact_path(args.output_root / "COMPLETED.json")).write_text(json.dumps({"status": "complete"}) + "\n")
    print(f"[INFO] wrote seed-specific TPT results under {args.output_root}")


if __name__ == "__main__":
    main()
