#!/usr/bin/env python3
"""Export individual context token vectors and measure their changes and cosines."""

from __future__ import annotations

from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from overall_progress import OverallProgress


import argparse
import csv
import json
import shutil
import sys
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np
from tqdm import tqdm


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    """Raw (uncentered) vector cosines; zero-vector directions are undefined."""
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=-1)
    denominator = norms[..., :, None] * norms[..., None, :]
    return np.clip(np.divide(vectors @ vectors.swapaxes(-1, -2), denominator,
                             out=np.full_like(denominator, np.nan), where=denominator > 0), -1, 1)


def scalar(value):
    return float(value) if np.isfinite(value) else None


def export_tokens(task: Path, *, progress_position: int | None = None) -> dict:
    """Read saved matrices in bounded chunks; never run a model or mutate its inputs."""
    task = Path(task)
    initial = np.load(artifact_path(task / "initial_context.npy"), allow_pickle=False)
    adapted = np.load(artifact_path(task / "adapted_contexts.npy"), mmap_mode="r", allow_pickle=False)
    if initial.ndim != 2 or adapted.ndim != 3 or adapted.shape[1:] != initial.shape:
        raise ValueError(f"Incompatible prompt matrix shapes in {task}")
    if not np.isfinite(initial).all():
        raise ValueError("Initial context contains nonfinite values")
    sample_count, token_count, width = adapted.shape
    output = task / "predictions" / "token_vectors"
    output.mkdir(exist_ok=True)
    marker = artifact_path(output / "COMPLETED.json")
    marker.unlink(missing_ok=True)
    pairs = list(combinations(range(token_count), 2))
    before_cosine = cosine_matrix(initial)
    before_norm = np.linalg.norm(initial.astype(np.float64), axis=1)
    token_arrays = []
    for token in range(token_count):
        token_root = output / f"token_{token + 1:02d}"
        token_root.mkdir(exist_ok=True)
        np.save(writable(artifact_path(token_root / "initial.npy")), initial[token])
        token_arrays.append(np.lib.format.open_memmap(
            writable(artifact_path(token_root / "adapted.npy")), mode="w+", dtype=adapted.dtype, shape=(sample_count, width)))
    summaries = {scope: {"sum_abs_cosine": 0., "valid_pairs": 0, "max_abs_cosine": None}
                 for scope in ("after", "update")}
    try:
        with ExitStack() as stack:
            index = stack.enter_context((artifact_path(task / "adapted_context_samples.jsonl")).open(encoding="utf-8"))
            changes = csv.DictWriter(stack.enter_context((writable(artifact_path(output / "token_changes.csv"))).open(
                "w", encoding="utf-8", newline="")), fieldnames=[
                    "matrix_index", "sample_id", "token_index", "before_norm", "after_norm",
                    "update_norm", "relative_update_norm", "before_after_cosine"])
            pair_writer = csv.DictWriter(stack.enter_context((writable(artifact_path(output / "token_pair_cosines.csv"))).open(
                "w", encoding="utf-8", newline="")), fieldnames=[
                    "matrix_index", "sample_id", "token_i", "token_j", "before_cosine",
                    "after_cosine", "update_cosine"])
            changes.writeheader()
            pair_writer.writeheader()
            block_starts = range(0, sample_count, 256)
            block_iter = (
                tqdm(
                    block_starts,
                    total=len(block_starts),
                    desc=f"tokens {task.name}",
                    unit="chunk",
                    position=progress_position,
                    leave=(progress_position == 0),
                    disable=not sys.stderr.isatty(),
                )
                if progress_position is not None
                else block_starts
            )
            for start in block_iter:
                block = np.asarray(adapted[start:start + 256], dtype=np.float64)
                if not np.isfinite(block).all():
                    raise ValueError(f"Nonfinite adapted context near sample {start}")
                delta = block - initial.astype(np.float64)
                after_cosines, update_cosines = cosine_matrix(block), cosine_matrix(delta)
                after_norms = np.linalg.norm(block, axis=-1)
                update_norms = np.linalg.norm(delta, axis=-1)
                for token, array in enumerate(token_arrays):
                    array[start:start + len(block)] = adapted[start:start + len(block), token]
                for local in range(len(block)):
                    line = next(index, None)
                    if line is None:
                        raise ValueError("Index contains fewer samples than the adapted array")
                    sample = json.loads(line)
                    row = start + local
                    if sample["matrix_index"] != row:
                        raise ValueError(f"Index must cover every matrix row in order; got {sample}")
                    identity = {"matrix_index": row, "sample_id": sample["sample_id"]}
                    for token in range(token_count):
                        denominator = before_norm[token] * after_norms[local, token]
                        changes.writerow({**identity, "token_index": token + 1,
                            "before_norm": scalar(before_norm[token]),
                            "after_norm": scalar(after_norms[local, token]),
                            "update_norm": scalar(update_norms[local, token]),
                            "relative_update_norm": scalar(update_norms[local, token] / before_norm[token])
                                if before_norm[token] > 0 else None,
                            "before_after_cosine": scalar(np.clip(
                                np.dot(initial[token], block[local, token]) / denominator, -1, 1))
                                if denominator > 0 else None})
                    for i, j in pairs:
                        values = {"after": after_cosines[local, i, j], "update": update_cosines[local, i, j]}
                        pair_writer.writerow({**identity, "token_i": i + 1, "token_j": j + 1,
                            "before_cosine": scalar(before_cosine[i, j]),
                            **{f"{scope}_cosine": scalar(value) for scope, value in values.items()}})
                        for scope, value in values.items():
                            if np.isfinite(value):
                                summary = summaries[scope]
                                summary["sum_abs_cosine"] += abs(float(value))
                                summary["valid_pairs"] += 1
                                summary["max_abs_cosine"] = max(summary["max_abs_cosine"] or 0., abs(float(value)))
            if next(index, None) is not None:
                raise ValueError("Index contains more samples than the adapted array")
    finally:
        for array in token_arrays:
            array.flush()
    shutil.copyfile(artifact_path(task / "adapted_context_samples.jsonl"), artifact_path(output / "samples.jsonl"))
    for summary in summaries.values():
        total = summary.pop("sum_abs_cosine")
        summary["mean_abs_cosine"] = total / summary["valid_pairs"] if summary["valid_pairs"] else None
    initial_pairs = [abs(float(before_cosine[i, j])) for i, j in pairs if np.isfinite(before_cosine[i, j])]
    report = {"samples": sample_count, "tokens": token_count, "width": width,
              "token_numbering": "1-based context position; matrix_index is 0-based",
              "cosine_definition": "raw uncentered vectors; zero-vector cosine is null / blank",
              "update_definition": "adapted token minus initial token, computed in float64",
              "before_cosine_matrix": [[scalar(value) for value in row] for row in before_cosine],
              "before": {"mean_abs_cosine": float(np.mean(initial_pairs)) if initial_pairs else None,
                         "max_abs_cosine": max(initial_pairs, default=None)},
              **summaries}
    (writable(artifact_path(output / "summary.json"))).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    writable(marker).write_text(json.dumps({"samples": sample_count, "tokens": token_count}), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Completed task or run directory")
    args = parser.parse_args(argv)
    tasks = ([args.data_dir] if (artifact_path(args.data_dir / "adapted_contexts.npy")).is_file() else
             sorted(artifact_scope(path.parent) for path in args.data_dir.rglob("adapted_contexts.npy")))
    if not tasks:
        raise FileNotFoundError(f"No adapted_contexts.npy under {args.data_dir}")
    with OverallProgress(len(tasks), desc="Overall", unit="tasks") as overall:
        for task in tasks:
            if not (artifact_path(task / "COMPUTE_COMPLETED.json")).is_file():
                raise ValueError(f"Task is incomplete: {task}")
            overall.start_subtask()
            try:
                report = export_tokens(task, progress_position=overall.child_position(0))
            except BaseException:
                overall.advance(1, failed=1, finish_active=1)
                raise
            overall.write(f"[SUCCESS] {task / 'token_vectors'}: {report['samples']} samples, {report['tokens']} tokens")
            overall.advance(1, finish_active=1)


if __name__ == "__main__":
    main()
