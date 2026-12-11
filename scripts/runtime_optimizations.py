"""Shared hardware-portable runtime optimizations and reproducibility guards for TPT workflows."""

from __future__ import annotations

from collections import defaultdict
import math
import os
import random
from typing import Any, Callable, Sequence

# Cap default OpenMP / BLAS thread pools before heavy numerical libraries spawn per-core pools.
for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

try:
    from torchvision.transforms import v2 as _transforms_v2
except ImportError:  # pragma: no cover
    _transforms_v2 = None


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def configure_cpu_threads(num_threads: int = 2) -> None:
    """Limit per-process PyTorch intra-op CPU threads to prevent multi-GPU NUMA thrashing."""
    for env_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(env_var, "1")
    target = max(1, int(num_threads))
    try:
        if torch.get_num_threads() != target:
            torch.set_num_threads(target)
    except RuntimeError:
        pass


def dataloader_worker_init(_worker_id: int) -> None:
    """Keep each spawned DataLoader worker single-threaded and deterministically seeded."""
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def pil_to_uint8_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL Image to a contiguous [3, H, W] uint8 tensor without float expansion."""
    array = np.array(image, dtype=np.uint8, copy=True)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).contiguous()


class GPUViewAugmenter:
    """Optional GPU-side multi-view generator (torchvision.transforms.v2) for fast sweeps."""

    def __init__(self, resolution: int, views: int):
        if _transforms_v2 is None:
            raise RuntimeError("gpu_augment requires torchvision.transforms.v2")
        self.resolution = int(resolution)
        self.views = int(views)
        self.augment_one = _transforms_v2.Compose([
            _transforms_v2.RandomResizedCrop(self.resolution, antialias=True),
            _transforms_v2.RandomHorizontalFlip(),
            _transforms_v2.ToDtype(torch.float32, scale=True),
            _transforms_v2.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])

    def __call__(
        self,
        canonical_view: torch.Tensor,
        raw_uint8: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if canonical_view.ndim == 4:
            canonical_view = canonical_view.squeeze(0)
        if raw_uint8.ndim == 4:
            raw_uint8 = raw_uint8.squeeze(0)
        canonical = canonical_view.to(device=device, non_blocking=True)
        if self.views <= 1:
            out = canonical.unsqueeze(0)
        else:
            raw_gpu = raw_uint8.to(device=device, non_blocking=True)
            augmented = [self.augment_one(raw_gpu) for _ in range(self.views - 1)]
            out = torch.cat([canonical.unsqueeze(0), torch.stack(augmented, dim=0)], dim=0)
        return out.to(dtype=dtype) if dtype is not None else out


def unpack_views_batch(
    view_batch: Any,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
    gpu_augmenter: GPUViewAugmenter | None = None,
) -> torch.Tensor:
    """Transfer a single-image multi-view batch to device while preserving pinned-memory DMA.

    Supports:
    - Stacked tensor [1, V, C, H, W] or [V, C, H, W] (zero-copy squeeze keeps pin_memory intact).
    - GPU-augment tuple/list (canonical_tensor, raw_uint8_tensor) when gpu_augmenter is supplied.
    - Legacy list[Tensor] of per-view [1, C, H, W] tensors (backwards compatibility with test mocks).
    """
    if (
        gpu_augmenter is not None
        and isinstance(view_batch, (tuple, list))
        and len(view_batch) == 2
        and torch.is_tensor(view_batch[0])
        and torch.is_tensor(view_batch[1])
        and view_batch[1].dtype == torch.uint8
    ):
        return gpu_augmenter(view_batch[0], view_batch[1], device, dtype=dtype)

    if torch.is_tensor(view_batch):
        views = view_batch.squeeze(0) if view_batch.ndim == 5 and view_batch.shape[0] == 1 else view_batch
        return views.to(device=device, dtype=dtype, non_blocking=True)

    if isinstance(view_batch, (list, tuple)):
        stacked = torch.cat(list(view_batch), dim=0)
        return stacked.to(device=device, dtype=dtype, non_blocking=True)

    raise TypeError(f"Unsupported view batch payload type: {type(view_batch)!r}")


def validate_workers_per_gpu(value: Any, *, error_fn: Callable[[str], Any] | None = None) -> int:
    def fail(msg: str):
        if error_fn is not None:
            error_fn(msg)
        raise SystemExit(msg)

    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        fail("workers_per_gpu must be a positive integer")
    return value


def expand_device_slots(unique_devices: Sequence[str], workers_per_gpu: int = 1) -> list[str]:
    """Expand unique devices round-robin across slots so distinct GPUs fill before sharing a GPU."""
    wpg = validate_workers_per_gpu(workers_per_gpu)
    if wpg == 1:
        return list(unique_devices)
    return [device for _ in range(wpg) for device in unique_devices]


def validate_subset_and_limit(
    subset_ratio: Any,
    limit: Any,
    *,
    error_fn: Callable[[str], Any] | None = None,
) -> float | None:
    def fail(msg: str):
        if error_fn is not None:
            error_fn(msg)
        raise SystemExit(msg)

    if subset_ratio is None:
        return None
    if isinstance(subset_ratio, bool) or not isinstance(subset_ratio, (int, float)):
        fail("subset_ratio must be a float in (0, 1] or null")
    ratio = float(subset_ratio)
    if not math.isfinite(ratio) or not 0.0 < ratio <= 1.0:
        fail("subset_ratio must be finite and in (0, 1]")
    if limit is not None and ratio < 1.0:
        fail("Cannot set both limit and subset_ratio (< 1.0); use one or the other")
    return None if math.isclose(ratio, 1.0, rel_tol=0.0, abs_tol=1e-12) else ratio


def subset_ratio_tag(subset_ratio: float | None) -> str | None:
    if subset_ratio is None or subset_ratio >= 1.0:
        return None
    slug = f"{subset_ratio:g}".replace(".", "p")
    return f"subset{slug}"


def apply_subset_idea_guard(idea: str | None, subset_ratio: float | None) -> str | None:
    """Physically isolate quick-screening runs (< 1.0) under an explicit *_subset* idea directory."""
    tag = subset_ratio_tag(subset_ratio)
    if tag is None:
        return idea
    if not idea:
        return tag
    if tag in idea:
        return idea
    return f"{idea}_{tag}"


def stratified_subset_indices(
    samples: Sequence[tuple[Any, int]],
    subset_ratio: float | None,
    seed: int = 42,
) -> list[int] | None:
    """Deterministically sample subset_ratio of every class without perturbing global RNG state."""
    if subset_ratio is None or subset_ratio >= 1.0:
        return None
    if not 0.0 < subset_ratio <= 1.0:
        raise ValueError(f"subset_ratio must be in (0, 1], got {subset_ratio!r}")
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, item in enumerate(samples):
        label = int(item[1])
        by_label[label].append(idx)
    rng = random.Random(int(seed))
    chosen: list[int] = []
    for label in sorted(by_label):
        indices = by_label[label]
        take = max(1, min(len(indices), int(round(len(indices) * subset_ratio))))
        chosen.extend(rng.sample(indices, take))
    chosen.sort()
    return chosen
