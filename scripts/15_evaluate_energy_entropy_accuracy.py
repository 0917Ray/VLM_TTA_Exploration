#!/usr/bin/env python3
"""Experiment 18: Zero-Shot accuracy and sample counts across Normalized Energy and Entropy bins."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import hashlib
import importlib
from itertools import product
import json
import logging
import math
from pathlib import Path
from queue import Empty, Queue
import random
import shutil
import statistics
import subprocess
import sys
from threading import Event, Lock
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import yaml

from artifact_paths import artifact_path, writable
from output_summaries import export_rows
from overall_progress import OverallProgress
from task_outputs import complete_task_outputs

base = importlib.import_module('12_evaluate_delta_energy_and_entropy')
shared = base.shared
progress = base.progress
align_shared = importlib.import_module('6_evaluate_tpt_gradient_alignment')
plots = importlib.import_module('15_plot_energy_entropy_accuracy')

ROOT = Path(__file__).resolve().parents[1]
BINNED_METRICS = ('normalized_energy', 'entropy', 'normalized_entropy')
IDENTITY = ('dataset', 'model', 'bin_size', 'tau', 'seed')

DEFAULTS = {
    'data_root': 'data/raw',
    'class_index': 'configs/visualization/imagenet_class_index.json',
    'class_names': 'configs/evaluation/imagenet_classes_tpt.json',
    'model_root': 'models',
    'output_root': 'runs/15_energy_entropy_accuracy',
    'idea': None,
    'run_name': None,
    'datasets': ['imagenetv2', 'imagenet-a', 'imagenet-r', 'imagenet-sketch'],
    'models': ['RN50', 'ViT-B/16'],
    'bin_sizes': [0.1],
    'binned_metrics': list(BINNED_METRICS),
    'devices': ['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'],
    'seeds': [42],
    'tau': 1.0,
    'prompt_template': 'a photo of a {}.',
    'resolution': 224,
    'batch_size': 256,
    'num_workers': 4,
    'limit': None,
    'plot': {
        'enabled': True,
        'config': 'configs/visualization/15_energy_entropy_accuracy.yaml',
    },
}

DEFINITIONS = {
    'protocol': 'Pure CLIP zero-shot on canonical original center-crop view; no augmentation or adaptation',
    'logits': 'exp(CLIP logit_scale) * normalized_image_features @ normalized_text_features.T (FP32 inference, no AMP)',
    'energy': 'E_i = -tau * logsumexp(logits_i / tau) computed in FP64',
    'normalized_energy': 'Dataset-wide min-max normalization within each task: (E_i - E_min) / (E_max - E_min) in [0, 1]; null if E_max == E_min',
    'entropy': 'H_i = -sum_c p_{i,c} * ln(p_{i,c}), p_i = softmax(logits_i) in FP64 (natural log, unit nat, 0 ln 0 = 0, independent of tau)',
    'normalized_entropy': 'H_i / ln(K) in [0, 1], where K is the dataset candidate class count (200 for ImageNet-A/R, 1000 for V2/Sketch)',
    'binning': 'Left-closed right-open [a, b) for bins 0..M-2 and closed [a, b] on final bin M-1; empty bins retain accuracy=null',
    'std': 'Population standard deviation across valid images within a task (ddof=0)',
    'cross_seed': 'Mean across seeds and sample standard deviation across seeds (ddof=1; null for a single valid seed)',
}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _canonical_decimal(value: float) -> Decimal:
    if not _is_number(value):
        raise ValueError(f'Expected finite numeric value, got {value!r}')
    try:
        dec = Decimal(str(value)).normalize()
    except InvalidOperation as error:
        raise ValueError(f'Invalid decimal number {value!r}') from error
    return Decimal('0') if dec == 0 else dec


def bin_slug(bin_size: float) -> str:
    text = format(_canonical_decimal(bin_size), 'f')
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    return text.replace('.', 'p')


@torch.no_grad()
def compute_batch_scores(logits: torch.Tensor, tau: float = 1.0) -> dict[str, list]:
    """Compute FP64 raw Energy, raw Entropy, Normalized Entropy, and Top-1 prediction."""
    if logits.ndim != 2 or logits.shape[0] < 1 or logits.shape[1] < 2 or not torch.isfinite(logits).all():
        raise ValueError('Expected finite [batch >= 1, classes >= 2] logit tensor')
    if not _is_number(tau) or tau <= 0:
        raise ValueError('tau must be a finite positive number')

    z = logits.detach().double()
    num_classes = int(z.shape[-1])
    log_k = math.log(num_classes)

    probs = z.softmax(dim=-1)
    entropy = -torch.special.xlogy(probs, probs).sum(dim=-1)
    if ((entropy < -1e-10) | (entropy > log_k + 1e-10) | ~torch.isfinite(entropy)).any():
        raise ValueError('Computed entropy out of theoretical [0, ln K] bounds')
    entropy = entropy.clamp(0.0, log_k)
    normalized_entropy = (entropy / log_k).clamp(0.0, 1.0)
    energy = -float(tau) * (z / float(tau)).logsumexp(dim=-1)
    if not torch.isfinite(energy).all():
        raise ValueError('Non-finite Energy; check logits and tau')

    max_prob, pred_local = probs.max(dim=-1)
    return {
        'energy': energy.cpu().tolist(),
        'entropy': entropy.cpu().tolist(),
        'normalized_entropy': normalized_entropy.cpu().tolist(),
        'predicted_local_index': pred_local.cpu().tolist(),
        'max_probability': max_prob.cpu().tolist(),
    }


def attach_normalized_energy(records: list[dict]) -> tuple[float, float, bool]:
    """Attach task-wide min-max Normalized Energy in [0, 1] to every sample record."""
    if not records:
        raise ValueError('Cannot normalize Energy on empty record list')
    energies = [float(r['energy']) for r in records]
    if any(not math.isfinite(e) for e in energies):
        raise ValueError('Non-finite sample Energy encountered')
    e_min = min(energies)
    e_max = max(energies)
    span = e_max - e_min
    if span <= 0.0:
        for r in records:
            r['normalized_energy'] = None
            r['normalized_energy_undefined_reason'] = 'constant_energy'
        return e_min, e_max, True

    for r in records:
        val = (float(r['energy']) - e_min) / span
        val = min(1.0, max(0.0, val))
        r['normalized_energy'] = val
        r['normalized_energy_undefined_reason'] = None
    return e_min, e_max, False


def build_bins(metric: str, bin_size: float, candidate_classes: int) -> list[dict]:
    """Build exact decimal interval specifications for the given metric and bin width."""
    if metric not in BINNED_METRICS:
        raise ValueError(f'Unsupported binned metric: {metric}')
    if not _is_number(bin_size) or not 0.0 < float(bin_size) <= 1.0:
        raise ValueError('bin_size must be in (0, 1]')
    if not isinstance(candidate_classes, int) or isinstance(candidate_classes, bool) or candidate_classes < 2:
        raise ValueError('candidate_classes must be an integer >= 2')

    step = _canonical_decimal(float(bin_size))
    decimals = max(1, -step.as_tuple().exponent)

    if metric in ('normalized_energy', 'normalized_entropy'):
        domain_upper = Decimal('1')
        num_bins = max(1, int((domain_upper / step).to_integral_value(rounding=ROUND_CEILING)))
        clamp_upper = True
    else:
        h_max = Decimal(str(math.log(candidate_classes)))
        num_bins = max(1, int((h_max / step).to_integral_value(rounding=ROUND_CEILING)))
        domain_upper = num_bins * step
        clamp_upper = False

    bins = []
    for idx in range(num_bins):
        low_dec = idx * step
        high_dec = min(domain_upper, (idx + 1) * step) if clamp_upper else (idx + 1) * step
        low = float(low_dec)
        high = float(high_dec)
        center = float((low_dec + high_dec) / Decimal('2'))
        width = float(high_dec - low_dec)
        right_closed = (idx == num_bins - 1)
        bracket = ']' if right_closed else ')'
        label = f'[{low:.{decimals}f}, {high:.{decimals}f}{bracket}'
        bins.append({
            'metric': metric,
            'bin_index': idx,
            'bin_lower': low,
            'bin_upper': high,
            'bin_center': center,
            'bin_width': width,
            'right_closed': right_closed,
            'bin_label': label,
        })
    return bins


def summarize_bins(
    records: list[dict],
    bin_size: float,
    candidate_classes: int,
    binned_metrics: list[str] | tuple[str, ...] = BINNED_METRICS,
) -> list[dict]:
    """Assign each sample to its interval and compute per-bin counts and Zero-Shot accuracy."""
    if not records:
        raise ValueError('Cannot summarize bins on empty records')

    all_rows = []
    for metric in binned_metrics:
        bins = build_bins(metric, bin_size, candidate_classes)
        edges = [b['bin_lower'] for b in bins] + [bins[-1]['bin_upper']]
        num_bins = len(bins)
        counts = [0] * num_bins
        corrects = [0] * num_bins

        valid_samples = 0
        valid_correct = 0
        idx_field = f'{metric}_bin_index'
        lbl_field = f'{metric}_bin_label'

        for r in records:
            val = r.get(metric)
            if val is None:
                r[idx_field] = None
                r[lbl_field] = None
                continue
            val_f = float(val)
            if not math.isfinite(val_f):
                raise ValueError(f'Non-finite {metric} value: {val!r}')
            if val_f < edges[0] - 1e-12 or val_f > edges[-1] + 1e-12:
                raise ValueError(f'{metric} value {val_f} outside [{edges[0]}, {edges[-1]}]')
            clamped = min(edges[-1], max(edges[0], val_f))
            if clamped >= edges[-1]:
                b_idx = num_bins - 1
            else:
                b_idx = bisect_right(edges, clamped) - 1
                b_idx = min(num_bins - 1, max(0, b_idx))

            r[idx_field] = b_idx
            r[lbl_field] = bins[b_idx]['bin_label']
            counts[b_idx] += 1
            valid_samples += 1
            if bool(r['zero_shot_correct']):
                corrects[b_idx] += 1
                valid_correct += 1

        if sum(counts) != valid_samples or sum(corrects) != valid_correct:
            raise RuntimeError(f'Bin partition count mismatch for {metric}')

        for b_idx, spec in enumerate(bins):
            c_total = counts[b_idx]
            c_corr = corrects[b_idx]
            acc = (c_corr / c_total) if c_total > 0 else None
            all_rows.append({
                **spec,
                'total_samples': len(records),
                'total_valid_samples': valid_samples,
                'invalid_samples': len(records) - valid_samples,
                'sample_count': c_total,
                'sample_ratio': (c_total / valid_samples) if valid_samples > 0 else None,
                'correct_count': c_corr,
                'wrong_count': c_total - c_corr,
                'accuracy': acc,
                'accuracy_percent': (100.0 * acc) if acc is not None else None,
            })
    return all_rows


def summarize_task(records: list[dict], bin_rows: list[dict], candidate_classes: int) -> dict:
    """Compute overall Zero-Shot accuracy and task-level summary statistics."""
    total = len(records)
    correct = sum(1 for r in records if r['zero_shot_correct'])
    energies = [float(r['energy']) for r in records]
    entropies = [float(r['entropy']) for r in records]
    norm_entropies = [float(r['normalized_entropy']) for r in records]
    norm_energies = [float(r['normalized_energy']) for r in records if r['normalized_energy'] is not None]

    summary = {
        'candidate_classes': candidate_classes,
        'samples': total,
        'correct': correct,
        'wrong': total - correct,
        'zero_shot_top1': correct / total,
        'zero_shot_top1_percent': 100.0 * correct / total,
        'energy_min': min(energies),
        'energy_max': max(energies),
        'energy_mean': statistics.mean(energies),
        'energy_std': statistics.pstdev(energies),
        'normalized_energy_valid_count': len(norm_energies),
        'normalized_energy_invalid_count': total - len(norm_energies),
        'normalized_energy_mean': statistics.mean(norm_energies) if norm_energies else None,
        'normalized_energy_std': statistics.pstdev(norm_energies) if norm_energies else None,
        'entropy_min': min(entropies),
        'entropy_max': max(entropies),
        'entropy_theoretical_max': math.log(candidate_classes),
        'entropy_mean': statistics.mean(entropies),
        'entropy_std': statistics.pstdev(entropies),
        'normalized_entropy_min': min(norm_entropies),
        'normalized_entropy_max': max(norm_entropies),
        'normalized_entropy_mean': statistics.mean(norm_entropies),
        'normalized_entropy_std': statistics.pstdev(norm_entropies),
        'std_ddof': 0,
    }
    for metric in BINNED_METRICS:
        m_rows = [r for r in bin_rows if r['metric'] == metric]
        if m_rows:
            summary[f'{metric}_num_bins'] = len(m_rows)
            summary[f'{metric}_nonempty_bins'] = sum(1 for r in m_rows if r['sample_count'] > 0)
    return summary


def average_task_seeds(rows: list[dict], seeds: list[int]) -> list[dict]:
    keys = ('dataset', 'model', 'bin_size', 'tau', 'candidate_classes')
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for identity, group in grouped.items():
        if len(group) != len(seeds) or {r['seed'] for r in group} != set(seeds):
            raise ValueError('Missing or duplicate seed records in task summary')
        ordered = sorted(group, key=lambda r: seeds.index(r['seed']))
        rec = dict(zip(keys, identity))
        rec.update(
            seeds=list(seeds),
            seed_count=len(seeds),
            samples=ordered[0]['samples'],
            seed_std_ddof=1,
        )
        for field in (
            'zero_shot_top1',
            'zero_shot_top1_percent',
            'energy_mean',
            'energy_std',
            'normalized_energy_mean',
            'entropy_mean',
            'entropy_std',
            'normalized_entropy_mean',
            'normalized_entropy_std',
        ):
            vals = [r[field] for r in ordered if r.get(field) is not None]
            rec[f'{field}_valid_seed_count'] = len(vals)
            rec[f'{field}_across_seeds'] = statistics.mean(vals) if vals else None
            rec[f'{field}_seed_std'] = statistics.stdev(vals) if len(vals) > 1 else None
        output.append(rec)
    return output


def average_bin_seeds(rows: list[dict], seeds: list[int]) -> list[dict]:
    keys = (
        'dataset', 'model', 'bin_size', 'tau', 'candidate_classes',
        'metric', 'bin_index', 'bin_lower', 'bin_upper', 'bin_center',
        'bin_width', 'right_closed', 'bin_label',
    )
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for identity, group in grouped.items():
        if len(group) != len(seeds) or {r['seed'] for r in group} != set(seeds):
            raise ValueError('Missing or duplicate seed records in bin summary')
        ordered = sorted(group, key=lambda r: seeds.index(r['seed']))
        rec = dict(zip(keys, identity))
        counts = [r['sample_count'] for r in ordered]
        corrects = [r['correct_count'] for r in ordered]
        accs = [r['accuracy'] for r in ordered if r['accuracy'] is not None]
        pcts = [r['accuracy_percent'] for r in ordered if r['accuracy_percent'] is not None]
        ratios = [r['sample_ratio'] for r in ordered if r['sample_ratio'] is not None]
        rec.update(
            seeds=list(seeds),
            seed_count=len(seeds),
            sample_counts_by_seed=counts,
            sample_count_mean=statistics.mean(counts),
            sample_count_seed_std=statistics.stdev(counts) if len(counts) > 1 else None,
            correct_count_mean=statistics.mean(corrects),
            sample_ratio_mean=statistics.mean(ratios) if ratios else None,
            defined_accuracy_seed_count=len(accs),
            accuracy_across_seeds=statistics.mean(accs) if accs else None,
            accuracy_seed_std=statistics.stdev(accs) if len(accs) > 1 else None,
            accuracy_percent_across_seeds=statistics.mean(pcts) if pcts else None,
            accuracy_percent_seed_std=statistics.stdev(pcts) if len(pcts) > 1 else None,
            seed_std_ddof=1,
        )
        output.append(rec)
    return output


def write_tables(root: Path, name: str, rows: list[dict]) -> None:
    export_rows(Path(root) / 'metrics' / name, rows)


def parse_args(argv=None) -> tuple[argparse.Namespace, Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/evaluation/15_energy_entropy_accuracy.yaml')
    list_types = {
        'datasets': str,
        'models': str,
        'binned_metrics': str,
        'devices': str,
        'seeds': int,
    }
    int_keys = ('resolution', 'batch_size', 'num_workers', 'limit')

    for key in DEFAULTS:
        if key == 'bin_sizes':
            continue
        flag = '--' + key.replace('_', '-')
        if key == 'plot':
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif key in list_types:
            parser.add_argument(flag, nargs='+', type=list_types[key])
        else:
            kind = int if key in int_keys else (float if key == 'tau' else str)
            parser.add_argument(flag, type=kind)

    bin_group = parser.add_mutually_exclusive_group()
    bin_group.add_argument('--bin-sizes', nargs='+', type=float, help='One or more interval widths in (0, 1].')
    bin_group.add_argument('--bin-size', type=float, help='Single interval width in (0, 1].')

    cli = vars(parser.parse_args(argv))
    cli_bin_sizes = cli.pop('bin_sizes')
    cli_bin_size = cli.pop('bin_size')
    plot_override = cli.pop('plot')

    source = shared.resolve_project_path(cli.pop('config'))
    if not source.is_file():
        parser.error(f'Config file does not exist: {source}')
    raw_cfg = yaml.safe_load(source.read_text(encoding='utf-8'))
    if raw_cfg is None:
        raw_cfg = {}
    if not isinstance(raw_cfg, dict):
        parser.error('Config must be a YAML mapping')
    if 'bin_size' in raw_cfg and 'bin_sizes' in raw_cfg:
        parser.error('Config cannot specify both bin_size and bin_sizes')
    if 'bin_size' in raw_cfg:
        raw_cfg = {**raw_cfg, 'bin_sizes': [raw_cfg['bin_size']]}
        raw_cfg.pop('bin_size')

    unknown = set(raw_cfg) - set(DEFAULTS)
    if unknown:
        parser.error(f"Unknown config keys: {', '.join(sorted(unknown))}")

    values = {**DEFAULTS, **raw_cfg, **{k: v for k, v in cli.items() if v is not None}}
    if cli_bin_sizes is not None:
        values['bin_sizes'] = cli_bin_sizes
    elif cli_bin_size is not None:
        values['bin_sizes'] = [cli_bin_size]
    elif _is_number(values['bin_sizes']):
        values['bin_sizes'] = [float(values['bin_sizes'])]

    for key, kind in list_types.items():
        items = values[key]
        if (not isinstance(items, list) or not items or
                any(type(x) is not kind for x in items) or len(set(items)) != len(items)):
            parser.error(f'{key} must be a nonempty list of distinct {kind.__name__} values')

    raw_bins = values['bin_sizes']
    if not isinstance(raw_bins, list) or not raw_bins:
        parser.error('bin_sizes must be a nonempty list of numbers in (0, 1]')
    seen_bins = set()
    clean_bins = []
    for b in raw_bins:
        if not _is_number(b) or not 0.0 < float(b) <= 1.0:
            parser.error(f'Each bin_size must be a finite number in (0, 1], got {b!r}')
        dec = _canonical_decimal(float(b))
        if dec in seen_bins:
            parser.error(f'Duplicate bin_size in bin_sizes: {b!r}')
        seen_bins.add(dec)
        clean_bins.append(float(dec))
    values['bin_sizes'] = clean_bins

    if any(m not in BINNED_METRICS for m in values['binned_metrics']):
        parser.error(f'binned_metrics must choose from {list(BINNED_METRICS)}')
    for key, allowed in (('datasets', shared.DATASET_NAMES), ('models', shared.MODEL_FILES)):
        if any(x not in allowed for x in values[key]):
            parser.error(f'Unsupported {key}; choose from {list(allowed)}')
    if any(not 0 <= x < 2**32 for x in values['seeds']):
        parser.error('seeds must be integers in [0, 2**32)')

    for key in int_keys:
        x = values[key]
        if key == 'limit' and x is None:
            continue
        if type(x) is not int or x < (0 if key == 'num_workers' else 1):
            parser.error(f'Invalid {key}: {x!r}')

    if not _is_number(values['tau']) or float(values['tau']) <= 0:
        parser.error('tau must be a finite positive number')
    values['tau'] = float(values['tau'])

    tmpl = values['prompt_template']
    if not isinstance(tmpl, str) or not tmpl.strip() or '{}' not in tmpl:
        parser.error("prompt_template must be a nonempty string containing '{}'")
    try:
        formatted = tmpl.format('class_name')
    except (IndexError, KeyError, ValueError) as error:
        parser.error(f'Invalid prompt_template {tmpl!r}: {error}')
    if not formatted.strip():
        parser.error('prompt_template produced an empty prompt')

    for key in ('data_root', 'class_index', 'class_names', 'model_root', 'output_root'):
        if not isinstance(values[key], (str, Path)) or not str(values[key]).strip():
            parser.error(f'{key} must be a nonempty path')
        values[key] = shared.resolve_project_path(values[key])

    required = [values['class_index'], values['class_names']]
    required += [values['model_root'] / shared.MODEL_FILES[m] for m in values['models']]
    required += [values['data_root'] / d for d in values['datasets']]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        parser.error(f'Missing required inputs: {missing}')

    devices = []
    for name in values['devices']:
        shared.validate_device(name)
        dev = torch.device(name)
        if dev.type not in ('cpu', 'cuda'):
            parser.error('Only cpu and cuda devices are supported')
        devices.append('cpu' if dev.type == 'cpu' else f'cuda:{dev.index or 0}')
    if len(set(devices)) != len(devices):
        parser.error('Duplicate device aliases')
    values['devices'] = devices

    plot = values['plot']
    if not isinstance(plot, dict) or set(plot) - {'enabled', 'config'}:
        parser.error('plot accepts only enabled and config')
    plot = {**DEFAULTS['plot'], **plot}
    if plot_override is not None:
        plot['enabled'] = plot_override
    if type(plot['enabled']) is not bool or not isinstance(plot['config'], (str, Path)) or not str(plot['config']).strip():
        parser.error('plot.enabled must be boolean and plot.config a nonempty path')
    plot['config'] = shared.resolve_project_path(plot['config'])
    if plot['enabled']:
        loaded_plot_cfg = plots.load_config(plot['config'])
        missing_plot_metrics = set(loaded_plot_cfg['data']['metrics']) - set(values['binned_metrics'])
        if missing_plot_metrics:
            parser.error(
                f'Plot config requests metrics {sorted(missing_plot_metrics)} not enabled in binned_metrics {values["binned_metrics"]}'
            )
    values['plot'] = plot

    parent = values['output_root']
    for key in ('idea', 'run_name'):
        values[key] = shared.safe_component(values[key], key)
    if values['idea']:
        parent = parent / f"idea_{values['idea']}"
    run_id = values['run_name'] or datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    values['output_root'] = parent / f'run_{run_id}'
    return argparse.Namespace(**values), source


def build_tasks(args: argparse.Namespace) -> list[dict]:
    tasks = []
    for dataset, model, bin_size, seed in product(args.datasets, args.models, args.bin_sizes, args.seeds):
        root = (
            args.output_root
            / dataset
            / shared.slugify(model)
            / f'bin_{bin_slug(bin_size)}'
            / f'seed_{seed}'
        )
        tasks.append({
            'args': {**shared.json_ready(vars(args)), 'bin_size': bin_size},
            'dataset': dataset,
            'model': model,
            'bin_size': bin_size,
            'tau': args.tau,
            'seed': seed,
            'task_root': str(root),
        })
    return tasks


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def run_worker_process(config_path: Path, device: str, position: int, *, entrypoint: Path | None = None) -> None:
    """Run one isolated task worker process while owning terminal tqdm progress in the parent."""
    spec = json.loads(config_path.read_text(encoding='utf-8'))
    desc_full = (
        f"{device} {spec['dataset']} {spec['model']} "
        f"bin={spec['bin_size']:g} seed={spec['seed']}"
    )
    short_desc = f"{device} {spec['dataset']} {spec['model']} b={spec['bin_size']:g} s{spec['seed']}"
    interactive = sys.stderr.isatty()
    command = [
        sys.executable, '-u',
        str(entrypoint or Path(__file__).resolve()),
        '--task-config', str(config_path),
    ]
    bar = tqdm(
        total=None,
        desc=short_desc,
        position=position,
        leave=(position == 0),
        unit='image',
        dynamic_ncols=True,
        smoothing=0,
        disable=not interactive,
        bar_format=progress.PROGRESS_FORMAT,
    )
    last_console = time.monotonic()
    task_root = Path(spec['task_root'])
    log_path = writable(artifact_path(task_root / 'worker.log'))
    tail_lines = []
    try:
        with log_path.open('w', encoding='utf-8') as log_stream:
            with subprocess.Popen(
                command,
                env=align_shared.task_environment(device),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log_stream.write(line)
                    log_stream.flush()
                    if not line.startswith(progress.PROGRESS_PREFIX):
                        tail_lines.append(line.rstrip())
                        if len(tail_lines) > 25:
                            tail_lines.pop(0)
                        continue
                    event = json.loads(line[len(progress.PROGRESS_PREFIX):])
                    bar.total = event['total']
                    extra = progress.format_progress_metrics(event)
                    phase_suffix = '' if event['phase'] == 'computing' else f" [{event['phase']}]"
                    bar.set_description_str(short_desc + phase_suffix, refresh=False)
                    bar.set_postfix_str(extra, refresh=False)
                    bar.update(event['completed'] - bar.n)
                    now = time.monotonic()
                    if not interactive and (
                        event['completed'] in (0, event['total']) or now - last_console >= 15.0
                    ):
                        print(progress.progress_message(desc_full, event), flush=True)
                        last_console = now
                ret = proc.wait()
                if ret != 0:
                    excerpt = '\n'.join(tail_lines[-10:])
                    raise RuntimeError(
                        f'Worker failed (exit {ret}) for {desc_full}; log: {log_path}'
                        + (f'\n{excerpt}' if excerpt else '')
                    )
    finally:
        bar.close()


def evaluate_task(spec: dict) -> dict:
    args = argparse.Namespace(**spec['args'])
    root = Path(spec['task_root'])
    device = torch.device(spec['runtime_device'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)

    shared.set_seed(spec['seed'])
    np.random.seed(spec['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    import clip

    model_path = Path(args.model_root) / shared.MODEL_FILES[spec['model']]
    model, preprocess = clip.load(str(model_path), device=device, jit=False)
    model.float().eval().requires_grad_(False)
    if int(model.visual.input_resolution) != args.resolution:
        raise ValueError(
            f"Model resolution {model.visual.input_resolution} != configured resolution {args.resolution}"
        )

    full_dataset = shared.IdentifiedVariantDataset(
        Path(args.data_root) / spec['dataset'],
        spec['dataset'],
        shared.load_class_index(Path(args.class_index)),
        preprocess,
    )
    candidates = shared.candidate_class_indices(full_dataset, spec['dataset'])
    names = shared.load_class_names(Path(args.class_names))
    dataset = (
        full_dataset
        if args.limit is None
        else Subset(full_dataset, range(min(args.limit, len(full_dataset))))
    )

    prompts = [args.prompt_template.format(names[idx]) for idx in candidates]
    tokens = clip.tokenize(prompts).to(device)
    with torch.inference_mode():
        text_features = model.encode_text(tokens).float()
        text_features /= text_features.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp().float()

    loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(spec['seed']),
    )
    if args.num_workers > 0:
        loader_kwargs['multiprocessing_context'] = 'spawn'
    loader = DataLoader(dataset, **loader_kwargs)

    identity = {k: spec[k] for k in IDENTITY}
    records = []
    hits = 0
    completed = 0
    total = len(dataset)
    started = time.perf_counter()
    progress.report_progress(0, total, started, 'computing')

    for images, labels, sample_ids in loader:
        with torch.inference_mode():
            img_features = model.encode_image(images.to(device, non_blocking=(device.type == 'cuda'))).float()
            img_features /= img_features.norm(dim=-1, keepdim=True)
            logits = (logit_scale * (img_features @ text_features.T)).cpu()

        batch_scores = compute_batch_scores(logits, args.tau)
        label_list = labels.tolist()
        for idx_in_batch, (true_label, sample_id) in enumerate(zip(label_list, sample_ids)):
            local_pred = int(batch_scores['predicted_local_index'][idx_in_batch])
            pred_class = int(candidates[local_pred])
            is_correct = (pred_class == int(true_label))
            hits += int(is_correct)
            records.append({
                **identity,
                'sample_index': completed + idx_in_batch,
                'sample_id': sample_id,
                'evaluation_view': 'original',
                'true_label': int(true_label),
                'zero_shot_prediction': pred_class,
                'zero_shot_correct': is_correct,
                'max_probability': float(batch_scores['max_probability'][idx_in_batch]),
                'energy': float(batch_scores['energy'][idx_in_batch]),
                'normalized_energy': None,
                'normalized_energy_undefined_reason': None,
                'entropy': float(batch_scores['entropy'][idx_in_batch]),
                'normalized_entropy': float(batch_scores['normalized_entropy'][idx_in_batch]),
            })
        completed += len(label_list)
        progress.report_progress(
            completed,
            total,
            started,
            'saving' if completed == total else 'computing',
            zero_shot_top1=100.0 * hits / completed,
        )

    if not records:
        raise ValueError('No samples processed')

    e_min, e_max, constant_energy = attach_normalized_energy(records)
    bin_rows_core = summarize_bins(records, spec['bin_size'], len(candidates), args.binned_metrics)
    bin_rows = [{**identity, 'candidate_classes': len(candidates), **row} for row in bin_rows_core]

    jsonl_path = writable(root / 'predictions' / 'sample_metrics.jsonl')
    with jsonl_path.open('w', encoding='utf-8') as stream:
        for rec in records:
            stream.write(json.dumps(rec, allow_nan=False) + '\n')
    shared.atomic_write_json(root / 'predictions' / 'sample_metrics.json', records)
    shared.write_csv(root / 'predictions' / 'sample_metrics.csv', records)

    write_tables(root, 'bin_results', bin_rows)
    task_summary = {**identity, **summarize_task(records, bin_rows, len(candidates))}
    write_tables(root, 'results', [task_summary])

    result = {
        **task_summary,
        'binned_metrics': list(args.binned_metrics),
        'constant_energy': constant_energy,
        'energy_range': e_max - e_min,
        'task_root': str(root),
        'device': spec['device'],
        'prompt_template': args.prompt_template,
        'logit_scale': float(logit_scale.item()),
        'candidate_class_indices': candidates,
        'elapsed_minutes': (time.perf_counter() - started) / 60.0,
    }
    shared.atomic_write_json(artifact_path(root / 'task_result.json'), result)

    def plot_step():
        plot_cfg_path = Path(args.plot['config'])
        loaded_cfg = plots.load_config(plot_cfg_path)
        active_metrics = [m for m in loaded_cfg['data']['metrics'] if m in args.binned_metrics]
        if active_metrics != loaded_cfg['data']['metrics']:
            override_cfg = root / 'metadata' / 'effective_plot_config.yaml'
            loaded_cfg['data']['metrics'] = active_metrics
            shared.atomic_write_text(override_cfg, yaml.safe_dump(loaded_cfg, sort_keys=False))
            plot_cfg_path = override_cfg
        subtitle = (
            f"{spec['dataset']} | {spec['model']} | bin={spec['bin_size']:g} | "
            f"tau={args.tau:g} | N={len(records)}"
        )
        plots.make_bundle(
            root / 'metrics' / 'bin_results.csv',
            plot_cfg_path,
            root / 'plots',
            subtitle,
            overall_zero_shot_percent=result['zero_shot_top1_percent'],
            extra_metadata={
                'dataset': spec['dataset'],
                'model': spec['model'],
                'bin_size': spec['bin_size'],
                'tau': args.tau,
                'seed': spec['seed'],
                'candidate_classes': len(candidates),
            },
        )

    complete_task_outputs(root, plot_step if args.plot['enabled'] else None)
    return result


def write_incremental_dataset_summaries(
    run_root: Path,
    task_rows: list[dict],
    bin_rows: list[dict],
) -> None:
    by_ds_seed_tasks = {}
    for row in task_rows:
        by_ds_seed_tasks.setdefault((row['dataset'], row['seed']), []).append(row)
    for (dataset, seed), subset in by_ds_seed_tasks.items():
        write_tables(run_root / 'summary' / 'by_dataset' / dataset / f'seed_{seed}', 'results', subset)

    by_ds_seed_bins = {}
    for row in bin_rows:
        by_ds_seed_bins.setdefault((row['dataset'], row['seed']), []).append(row)
    for (dataset, seed), subset in by_ds_seed_bins.items():
        write_tables(run_root / 'summary' / 'by_dataset' / dataset / f'seed_{seed}', 'bin_results', subset)


def write_final_summaries(
    run_root: Path,
    specs: list[dict],
    task_rows: list[dict],
    bin_rows: list[dict],
    seeds: list[int],
) -> None:
    """Publish execution-level and combination-level summaries after all tasks succeed."""
    write_tables(run_root / 'summary', 'results', task_rows)
    avg_tasks = average_task_seeds(task_rows, seeds)
    write_tables(run_root / 'summary', 'average_results', avg_tasks)

    write_tables(run_root / 'summary', 'bin_results', bin_rows)
    avg_bins = average_bin_seeds(bin_rows, seeds)
    write_tables(run_root / 'summary', 'average_bin_results', avg_bins)

    combo_roots = {
        tuple(s[k] for k in IDENTITY): Path(s['task_root']).parent
        for s in specs
    }
    grouped_tasks = {}
    for row in task_rows:
        combo = combo_roots[tuple(row[k] for k in IDENTITY)]
        grouped_tasks.setdefault(combo, []).append(row)
    grouped_bins = {}
    for row in bin_rows:
        combo = combo_roots[tuple(row[k] for k in IDENTITY)]
        grouped_bins.setdefault(combo, []).append(row)

    for combo, t_subset in sorted(grouped_tasks.items()):
        b_subset = grouped_bins.get(combo, [])
        write_tables(combo / 'summary', 'results', t_subset)
        write_tables(combo / 'summary', 'average_results', average_task_seeds(t_subset, seeds))
        if b_subset:
            write_tables(combo / 'summary', 'bin_results', b_subset)
            write_tables(combo / 'summary', 'average_bin_results', average_bin_seeds(b_subset, seeds))
        sample_row = t_subset[0]
        combo_meta = {
            'parameters': {
                'dataset': sample_row['dataset'],
                'model': sample_row['model'],
                'bin_size': sample_row['bin_size'],
                'tau': sample_row['tau'],
            },
            'seed_ids': sorted(r['seed'] for r in t_subset),
            'source_summary': str((run_root / 'summary/metrics/results.json').resolve()),
        }
        shared.atomic_write_json(combo / 'metadata' / 'combination.json', combo_meta)

    report_lines = [
        '# Experiment 18: Energy & Entropy vs. Zero-Shot Accuracy Summary',
        '',
        f'- Completed tasks: `{len(specs)}`',
        f'- Configured seeds: `{seeds}` (`seed_std_ddof = 1`; `null` when `len(seeds) == 1`)',
        '- Canonical task-level tables: [`../metrics/results.md`](../metrics/results.md) and [`../metrics/average_results.md`](../metrics/average_results.md)',
        '- Canonical interval-level tables: [`../metrics/bin_results.md`](../metrics/bin_results.md) and [`../metrics/average_bin_results.md`](../metrics/average_bin_results.md)',
        '- Empty intervals (`sample_count = 0`) retain `accuracy = null` rather than substituting zero.',
        '',
    ]
    shared.atomic_write_text(run_root / 'summary' / 'reports' / 'summary.md', '\n'.join(report_lines))


def setup_run_logger(run_root: Path) -> logging.Logger:
    log_path = writable(artifact_path(run_root / 'run.log'))
    logger = logging.getLogger(f'exp18.{run_root.name}')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    handler = logging.FileHandler(log_path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(handler)
    logging.captureWarnings(True)
    warnings_logger = logging.getLogger('py.warnings')
    warnings_logger.handlers.clear()
    warnings_logger.propagate = False
    warnings_logger.addHandler(handler)
    return logger


def run_tasks(args: argparse.Namespace, specs: list[dict], *, task_runner=None, logger: logging.Logger | None = None) -> list[dict]:
    runner = task_runner or run_worker_process
    queue = Queue()
    for spec in specs:
        queue.put(spec)
    stop, lock = Event(), Lock()
    results, completed_task_rows, completed_bin_rows = [], [], []

    with OverallProgress(len(specs), desc="Overall", unit="tasks") as overall:
        def consume(device: str, position: int) -> None:
            child_pos = overall.child_position(position)
            while not stop.is_set():
                with base.gpu_lease(device, stop) as acquired:
                    if not acquired or stop.is_set():
                        return
                    try:
                        spec = queue.get_nowait()
                    except Empty:
                        return
                    root = Path(spec['task_root'])
                    root.mkdir(parents=True, exist_ok=False)
                    spec.update(
                        device=device,
                        runtime_device='cuda:0' if device.startswith('cuda') else 'cpu',
                    )
                    config_path = artifact_path(root / 'task_config.json')
                    shared.atomic_write_json(config_path, spec)
                    msg = (
                        f"{device}: {spec['dataset']} {spec['model']} "
                        f"bin_size={spec['bin_size']:g} seed={spec['seed']}"
                    )
                    overall.start_subtask()
                    overall.write(f'[INFO] {msg}')
                    if logger is not None:
                        logger.info('Dispatching %s -> %s', msg, root)
                    try:
                        runner(config_path, device, child_pos, entrypoint=Path(__file__).resolve())
                        if not artifact_path(root / 'COMPLETED.json').is_file():
                            raise RuntimeError(f'Task completion marker missing: {root}')
                        result = json.loads(artifact_path(root / 'task_result.json').read_text(encoding='utf-8'))
                        t_rows = json.loads((root / 'metrics' / 'results.json').read_text(encoding='utf-8'))
                        b_rows = json.loads((root / 'metrics' / 'bin_results.json').read_text(encoding='utf-8'))
                        with lock:
                            results.append(result)
                            completed_task_rows.extend(t_rows)
                            completed_bin_rows.extend(b_rows)
                            write_incremental_dataset_summaries(
                                args.output_root, completed_task_rows, completed_bin_rows
                            )
                            shared.atomic_write_json(artifact_path(args.output_root / 'task_results.json'), results)
                            shared.atomic_write_json(
                                artifact_path(args.output_root / 'RUN_STATUS.json'),
                                {
                                    'status': 'running',
                                    'expected_tasks': len(specs),
                                    'completed_tasks': len(results),
                                },
                            )
                            summary_line = (
                                f"[SUCCESS] {len(results)}/{len(specs)} | {device} | "
                                f"{spec['dataset']} {spec['model']} bin={spec['bin_size']:g} | "
                                f"Top-1={result['zero_shot_top1_percent']:.2f}% ({result['correct']}/{result['samples']})"
                            )
                            overall.write(summary_line)
                            if logger is not None:
                                logger.info(summary_line)
                        overall.advance(1, finish_active=1)
                    except BaseException as error:
                        stop.set()
                        fail_payload = {
                            'error': str(error),
                            'worker_log': str(artifact_path(root / 'worker.log')),
                        }
                        shared.atomic_write_json(artifact_path(root / 'FAILED.json'), fail_payload)
                        overall.write(f'[FAIL] {device} | {root}: {error}')
                        if logger is not None:
                            logger.exception('Task failed at %s', root)
                        overall.advance(1, failed=1, finish_active=1)
                        raise

        try:
            with ThreadPoolExecutor(max_workers=len(args.devices)) as executor:
                futures = [executor.submit(consume, dev, pos) for pos, dev in enumerate(args.devices)]
                for future in as_completed(futures):
                    future.result()
        except BaseException:
            stop.set()
            raise

    if len(results) != len(specs):
        raise RuntimeError(f'Only {len(results)}/{len(specs)} tasks completed')

    metric_order = {m: idx for idx, m in enumerate(BINNED_METRICS)}
    completed_task_rows.sort(key=lambda r: (
        args.datasets.index(r['dataset']),
        args.models.index(r['model']),
        args.bin_sizes.index(r['bin_size']),
        args.seeds.index(r['seed']),
    ))
    completed_bin_rows.sort(key=lambda r: (
        args.datasets.index(r['dataset']),
        args.models.index(r['model']),
        args.bin_sizes.index(r['bin_size']),
        args.seeds.index(r['seed']),
        metric_order[r['metric']],
        r['bin_index'],
    ))
    write_final_summaries(
        args.output_root, specs, completed_task_rows, completed_bin_rows, args.seeds
    )
    return results


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    worker_parser = argparse.ArgumentParser(add_help=False)
    worker_parser.add_argument('--task-config', type=Path)
    worker, remaining = worker_parser.parse_known_args(argv)
    if worker.task_config is not None:
        if remaining:
            worker_parser.error(f'Unexpected worker arguments: {remaining}')
        evaluate_task(json.loads(worker.task_config.read_text(encoding='utf-8')))
        return

    args, source = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=False)
    logger = setup_run_logger(args.output_root)

    if args.plot['enabled']:
        destination = artifact_path(args.output_root / 'plot_config.yaml')
        shutil.copy2(args.plot['config'], writable(destination))
        args.plot['config'] = destination

    specs = build_tasks(args)
    payload = {
        **shared.json_ready(vars(args)),
        'source_config': str(source),
        'command': argv,
        'definitions': DEFINITIONS,
        'scheduler': 'one independent (dataset, model, bin_size, seed) subprocess per GPU via shared queue and GPU UUID lock',
        'torch_version': str(torch.__version__),
        'cudnn_deterministic': True,
        'cudnn_benchmark': False,
        'source_sha256': {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, plots.__file__, base.__file__, shared.__file__, progress.__file__)
        },
    }
    shared.atomic_write_text(
        artifact_path(args.output_root / 'resolved_config.yaml'),
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
    )
    shared.atomic_write_json(artifact_path(args.output_root / 'task_plan.json'), specs)
    shared.atomic_write_json(
        artifact_path(args.output_root / 'RUN_STATUS.json'),
        {'status': 'running', 'expected_tasks': len(specs), 'completed_tasks': 0},
    )
    print(f'[INFO] Scheduling {len(specs)} tasks on {args.devices}; output: {args.output_root}', flush=True)
    logger.info('Scheduling %d tasks on %s; output: %s', len(specs), args.devices, args.output_root)

    try:
        results = run_tasks(args, specs, logger=logger)
        status = {'status': 'complete', 'expected_tasks': len(specs), 'completed_tasks': len(results)}
        shared.atomic_write_json(artifact_path(args.output_root / 'summary' / 'COMPLETED.json'), status)
        shared.atomic_write_json(artifact_path(args.output_root / 'COMPLETED.json'), status)
        shared.atomic_write_json(artifact_path(args.output_root / 'RUN_STATUS.json'), status)
        done_msg = (
            f"[SUCCESS] All {len(results)} tasks completed. "
            f"Summary: {args.output_root / 'summary/metrics/average_bin_results.md'}"
        )
        print(done_msg, flush=True)
        logger.info(done_msg)
    except BaseException as error:
        shared.atomic_write_json(
            artifact_path(args.output_root / 'FAILED.json'),
            {'status': 'failed', 'error': str(error)},
        )
        saved = artifact_path(args.output_root / 'task_results.json')
        count = len(json.loads(saved.read_text(encoding='utf-8'))) if saved.is_file() else 0
        shared.atomic_write_json(
            artifact_path(args.output_root / 'RUN_STATUS.json'),
            {'status': 'failed', 'expected_tasks': len(specs), 'completed_tasks': count, 'error': str(error)},
        )
        print(f"[FAIL] Run failed ({count}/{len(specs)} tasks completed). Log: {artifact_path(args.output_root / 'run.log')}", flush=True)
        logger.exception('Run failed')
        raise


if __name__ == '__main__':
    main()
