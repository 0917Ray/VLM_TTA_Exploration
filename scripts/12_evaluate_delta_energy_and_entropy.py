#!/usr/bin/env python3
"""Measure original-view Delta Energy and/or Entropy before and after episodic TPT."""
from __future__ import annotations

from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from output_summaries import partition_summaries
from overall_progress import OverallProgress
from runtime_optimizations import (
    GPUViewAugmenter,
    apply_subset_idea_guard,
    configure_cpu_threads,
    dataloader_worker_init,
    expand_device_slots,
    stratified_subset_indices,
    unpack_views_batch,
    validate_subset_and_limit,
    validate_workers_per_gpu,
)

configure_cpu_threads(2)


import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from datetime import datetime
import fcntl
import hashlib
import importlib
from itertools import product
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import statistics
import sys
import tempfile
from threading import Event, Lock
import time

import torch
from torch.utils.data import DataLoader, Subset
import yaml

shared = importlib.import_module('5_evaluate_tpt_transition_stats')
progress = importlib.import_module('10_evaluate_tpt_directional_curvature')
plots = importlib.import_module('12_plot_delta_energy_and_entropy')
ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    'data_root': 'data/raw', 'class_index': 'configs/visualization/imagenet_class_index.json',
    'class_names': 'configs/evaluation/imagenet_classes_tpt.json', 'model_root': 'models',
    'output_root': 'runs/12_delta_energy_and_entropy', 'idea': None, 'run_name': None,
    'datasets': ['imagenet-a'], 'models': ['ViT-B/16'],
    'devices': ['cuda:0'], 'workers_per_gpu': 1, 'seeds': [123], 'learning_rates': [0.003],
    'metrics': ['energy', 'entropy'],
    'views': 64, 'gpu_augment': False, 'selection_fraction': 0.1, 'weight_decay': 0.01,
    'prompt_init': 'a photo of a', 'resolution': 224, 'num_workers': 2,
    'print_frequency': 100, 'limit': None, 'subset_ratio': None, 'tau': 1.0, 'n': [1],
    'plot': {'enabled': True, 'config': 'configs/visualization/12_delta_energy_and_entropy.yaml'},
}
DEFINITION = {
    'E0': '-logsumexp(s / tau)',
    'Ec': '-logsumexp(s_with_rank_c_logit_set_to_zero / tau)',
    'E1': 'mean(Ec for only the top-n original logits); each rank independently zeroed; each Ec sums all K classes',
    'delta_energy': 'E1 - E0', 'logit_source': 'CLIP pre-softmax logits including exp(logit_scale)',
    'ranking': 'descending original logits, stable class order for ties; recomputed before/after TPT',
    'evaluation_view': 'original', 'variance': 'population variance across images, ddof=0',
}
ENTROPY_DEFINITION = {
    'p': 'softmax(s); original CLIP probabilities, no Energy temperature',
    'H0': '-sum(p * log(p)); natural logarithm, 0 log 0 = 0',
    'Hc': 'entropy(q), q[r_c]=0; q[i]=p[i]+p[r_c]/(K-1) for i != r_c',
    'H1': 'mean(Hc, c=1..n); each rank independently redistributed from original p',
    'delta_entropy': 'H1 - H0', 'ranking': DEFINITION['ranking'],
    'evaluation_view': 'original', 'variance': DEFINITION['variance'],
}


@torch.no_grad()
def compute_energy(logits: torch.Tensor, tau: float = 1.0, n: int = 1) -> dict:
    """Average only n Ec terms from the top-n logits; each Ec sums all K classes.

    Each selected class is zeroed independently, retaining its exp(0)=1 term.
    """
    if logits.ndim != 1 or not logits.numel() or not torch.isfinite(logits).all():
        raise ValueError('Expected one finite, nonempty class-logit vector')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    if type(n) is not int or not 1 <= n <= logits.numel():
        raise ValueError('n must be an integer between 1 and the number of classes')
    scaled = logits.double() / tau
    top_n_indices = torch.argsort(logits, descending=True, stable=True)[:n]
    e0 = -scaled.logsumexp(dim=0)
    ec = []
    for rank in top_n_indices:  # Outer mean has n terms, not K terms.
        modified = scaled.clone()
        modified[rank] = 0.0
        ec.append(-modified.logsumexp(dim=0))  # Inner sum still covers all K classes.
    values = torch.stack(ec)
    e1 = values.mean()
    if not torch.isfinite(torch.cat((e0[None], e1[None], values))).all():
        raise ValueError('Non-finite Energy; check logits and tau')
    return {'E0': e0.item(), 'E1': e1.item(), 'delta_energy': (e1 - e0).item(),
            'Ec': values.cpu().tolist(), 'top_class_indices': top_n_indices.cpu().tolist()}


@torch.no_grad()
def compute_entropy(logits: torch.Tensor, n: int = 1) -> dict:
    """Redistribute each ranked probability independently over the other K-1 classes."""
    if logits.ndim != 1 or logits.numel() < 2 or not torch.isfinite(logits).all():
        raise ValueError('Entropy requires one finite logit vector with at least two classes')
    if type(n) is not int or not 1 <= n <= logits.numel():
        raise ValueError('n must be an integer between 1 and the number of classes')
    probabilities = logits.double().softmax(dim=0)
    ranks = torch.argsort(logits, descending=True, stable=True)[:n]
    h0 = -torch.special.xlogy(probabilities, probabilities).sum()
    hc = []
    for rank in ranks:
        modified = probabilities + probabilities[rank] / (probabilities.numel() - 1)
        modified[rank] = 0.0
        hc.append(-torch.special.xlogy(modified, modified).sum())
    values = torch.stack(hc)
    h1 = values.mean()
    return {'H0': h0.item(), 'H1': h1.item(), 'delta_entropy': (h1 - h0).item(),
            'Hc': values.cpu().tolist(), 'top_class_indices': ranks.cpu().tolist()}


def compute_metrics(logits, metrics, tau=1.0, n=1):
    measured = {}
    for metric in metrics:
        if metric == 'energy':
            measured.update(compute_energy(logits, tau, n))
        elif metric == 'entropy':
            measured.update(compute_entropy(logits, n))
        else:
            raise ValueError(f'Unknown metric: {metric}')
    return measured


def summarize(records: list[dict], metrics=None) -> list[dict]:
    """Keep empty groups as null rather than inventing zero means/variances."""
    rows = []
    if metrics is None:
        metrics = [m for m in ('energy', 'entropy') if records and 'delta_' + m in records[0]['zero_shot']]
    for metric, (stage, groups) in product(metrics, (('zero_shot', ('all', 'correct', 'wrong')),
                          ('tpt', ('all', *shared.ACCURACY_TRANSITIONS)))):
        prefix = 'E' if metric == 'energy' else 'H'
        measurements = [('delta', 'delta_' + metric)]
        # Historical delta-only records remain readable; full records include both energies/entropies.
        measurements += [(q, prefix + q) for q in ('0', '1') if records and prefix + q in records[0][stage]]
        for (quantity, field), group in product(measurements, groups):
            subset = [r for r in records if group == 'all' or
                      (stage == 'zero_shot' and r['zero_shot_correct'] == (group == 'correct')) or
                      (stage == 'tpt' and r['accuracy_transition'] == group)]
            values = [r[stage][field] for r in subset]
            rows.append({'metric': metric, 'quantity': quantity, 'stage': stage, 'group': group, 'count': len(values),
                         'mean': statistics.mean(values) if values else None,
                         'variance': statistics.pvariance(values) if values else None,
                         'std': statistics.pstdev(values) if values else None,
                         'variance_ddof': 0})
    return rows


def write_tables(root: Path, name: str, rows: list[dict]) -> None:
    shared.atomic_write_json(artifact_path(root / (name + '.json')), rows)
    shared.write_csv(artifact_path(root / (name + '.csv')), rows)
    keys = list(rows[0]) if rows else []
    lines = ['Population variance: ddof=0 across images; empty group = null. Cross-seed std: ddof=1.', '',
             '| ' + ' | '.join(keys) + ' |', '| ' + ' | '.join(['---'] * len(keys)) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join(f'{row[k]:.6g}' if type(row[k]) is float else str(row[k]) for k in keys) + ' |')
    shared.atomic_write_text(artifact_path(root / (name + '.md')), '\n'.join(lines) + '\n')


def average_seeds(rows: list[dict], seeds: list[int], *, extra_keys=()) -> list[dict]:
    keys = ('model', 'dataset', 'learning_rate', 'tau', 'n', *extra_keys, 'metric', 'quantity', 'stage', 'group')
    grouped = {}
    for row in rows:
        normalized = {'metric': 'energy', 'quantity': 'delta',
                      'selection_key': 'default', 'selection_count': None,
                      'selection_criterion': 'low_entropy', 'mask_p': None, **row}
        grouped.setdefault(tuple(normalized[k] for k in keys), []).append(row)
    output = []
    for identity, group in grouped.items():
        if {r['seed'] for r in group} != set(seeds) or len(group) != len(seeds):
            raise ValueError('Missing or duplicate seed records')
        result = dict(zip(keys, identity))
        result.update(seeds=seeds, seed_count=len(seeds), counts=[r['count'] for r in group])
        for metric in ('mean', 'variance', 'std'):
            values = [r[metric] for r in group if r[metric] is not None]
            result[metric + '_defined_seed_count'] = len(values)
            result[metric + '_across_seeds'] = statistics.mean(values) if values else None
            result[metric + '_seed_std'] = statistics.stdev(values) if len(values) > 1 else None
        output.append(result)
    return output


def parse_args(argv=None, *, defaults=None, config_name='configs/evaluation/12_delta_energy_and_entropy.yaml',
               extra_list_types=None, validate_extra=None, description=None):
    defaults = DEFAULTS if defaults is None else defaults
    list_types = {'datasets': str, 'models': str, 'devices': str, 'seeds': int,
                  'learning_rates': float, 'n': int, 'metrics': str, **(extra_list_types or {})}
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument('--config', type=Path, default=ROOT / config_name)
    for key in defaults:
        if key in ('plot', 'gpu_augment'):
            parser.add_argument('--' + key.replace('_', '-'), action=argparse.BooleanOptionalAction, default=None)
        elif key in list_types:
            parser.add_argument('--' + key.replace('_', '-'), nargs='+',
                                type=list_types[key])
        else:
            kind = int if key in ('n', 'views', 'resolution', 'num_workers', 'print_frequency', 'limit', 'workers_per_gpu') else (
                float if key in ('tau', 'selection_fraction', 'weight_decay', 'subset_ratio') else str)
            parser.add_argument('--' + key.replace('_', '-'), type=kind)
    cli = vars(parser.parse_args(argv))
    source = shared.resolve_project_path(cli.pop('config'))
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) - set(defaults):
        parser.error('Config must be a mapping containing only supported keys')
    plot_override = cli.pop('plot')
    gpu_aug_override = cli.pop('gpu_augment', None)
    values = {**defaults, **config, **{k: v for k, v in cli.items() if v is not None}}
    if gpu_aug_override is not None:
        values['gpu_augment'] = gpu_aug_override
    if type(values['n']) is int:  # Existing single-n configs remain valid.
        values['n'] = [values['n']]
    for key in list_types:
        items = values[key]
        if not isinstance(items, list) or not items or any(isinstance(x, (dict, list)) for x in items) or len(set(items)) != len(items):
            parser.error(f'{key} must be a nonempty list without duplicates')
    if any(x not in ('energy', 'entropy') for x in values['metrics']):
        parser.error('metrics must select energy and/or entropy')
    if validate_extra is not None:
        validate_extra(values, parser)
    for key, allowed in (('datasets', shared.DATASET_NAMES), ('models', shared.MODEL_FILES)):
        if any(x not in allowed for x in values[key]):
            parser.error(f'Unsupported {key}; choose from {list(allowed)}')
    if any(type(x) is not int or not 0 <= x < 2**32 for x in values['seeds']):
        parser.error('seeds must be integers in [0, 2**32)')
    for key in ('views', 'resolution', 'num_workers', 'print_frequency', 'limit'):
        x = values[key]
        if key == 'limit' and x is None:
            continue
        if type(x) is not int or x < (0 if key == 'num_workers' else 1):
            parser.error(f'Invalid {key}')
    values['workers_per_gpu'] = validate_workers_per_gpu(values.get('workers_per_gpu', 1), error_fn=parser.error)
    if type(values.get('gpu_augment', False)) is not bool:
        parser.error('gpu_augment must be boolean')
    values['subset_ratio'] = validate_subset_and_limit(values.get('subset_ratio'), values['limit'], error_fn=parser.error)
    max_n = 200 if any(d in ('imagenet-a', 'imagenet-r') for d in values['datasets']) else 1000
    if any(type(n) is not int or not 1 <= n <= max_n for n in values['n']):
        parser.error(f'n must contain positive integers no greater than {max_n}')
    for key in ('tau', 'selection_fraction', 'weight_decay'):
        x = values[key]
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (key != 'weight_decay' and x == 0):
            parser.error(f'Invalid {key}')
    if values['selection_fraction'] > 1:
        parser.error('selection_fraction must be in (0, 1]')
    values['selection_count'] = max(1, int(values['views'] * values['selection_fraction']))
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values['learning_rates']):
        parser.error('learning_rates must be finite and non-negative')
    if not isinstance(values['prompt_init'], str) or not values['prompt_init'].strip():
        parser.error('prompt_init must be a nonempty string')
    for key in ('data_root', 'class_index', 'class_names', 'model_root', 'output_root'):
        values[key] = shared.resolve_project_path(values[key])
    required = [values['class_index'], values['class_names']]
    required += [values['model_root'] / shared.MODEL_FILES[m] for m in values['models']]
    required += [values['data_root'] / d for d in values['datasets']]
    if any(not p.exists() for p in required):
        parser.error(f'Missing input: {[str(p) for p in required if not p.exists()]}')
    devices = []
    for device in values['devices']:
        if not isinstance(device, str):
            parser.error('devices must contain strings')
        shared.validate_device(device)
        parsed = torch.device(device)
        if parsed.type not in ('cpu', 'cuda'):
            parser.error('Only CPU and CUDA are supported')
        devices.append('cuda:0' if device == 'cuda' else str(parsed))
    if len(set(devices)) != len(devices):
        parser.error('Duplicate device aliases')
    values['devices'] = devices
    plot = values['plot']
    if not isinstance(plot, dict) or set(plot) - {'enabled', 'config'}:
        parser.error('plot accepts enabled and config')
    plot = {**defaults['plot'], **plot}
    if plot_override is not None:
        plot['enabled'] = plot_override
    if type(plot['enabled']) is not bool:
        parser.error('plot.enabled must be boolean')
    plot['config'] = shared.resolve_project_path(plot['config'])
    if plot['enabled']:
        plots.load_config(plot['config'])
    values['plot'] = plot
    for key in ('idea', 'run_name'):
        values[key] = shared.safe_component(values[key], key)
    values['idea'] = apply_subset_idea_guard(values['idea'], values['subset_ratio'])
    parent = values['output_root']
    if values['idea']:
        parent /= 'idea_' + values['idea']
    values['output_root'] = parent / ('run_' + (values['run_name'] or datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    return argparse.Namespace(**values), source


def build_tasks(args):
    tasks = []
    for dataset, seed, n, model, rate in product(args.datasets, args.seeds, args.n, args.models, args.learning_rates):
        root = args.output_root / dataset / f'n_{n}'
        if len(args.models) * len(args.learning_rates) > 1:
            root /= f'{shared.slugify(model)}__lr_{shared.rate_slug(rate)}'
        root /= f'seed_{seed}'
        tasks.append({'args': {**shared.json_ready(vars(args)), 'n': n},
                      'model': model, 'dataset': dataset, 'learning_rate': rate, 'seed': seed,
                      'n': n, 'task_root': str(root),
                      **({'energy_definition': DEFINITION} if 'energy' in args.metrics else {}),
                      **({'entropy_definition': ENTROPY_DEFINITION} if 'entropy' in args.metrics else {})})
    return tasks


def write_summaries(run_root, rows, seeds, *, complete, averager=None):
    """Persist completed dataset/seed groups; publish final aggregates only on success."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row['dataset'], row['seed']), []).append(row)
    for (dataset, seed), subset in grouped.items():
        write_tables(run_root / 'summary' / 'by_dataset' / dataset / f'seed_{seed}', 'results', subset)
    if complete:
        write_tables(run_root / 'summary', 'results', rows)
        write_tables(run_root / 'summary', 'average_results', (averager or average_seeds)(rows, seeds))


@contextmanager
def gpu_lease(device, stop, workers_per_gpu: int = 1):
    """Coordinate Energy/Entropy invocations by GPU UUID across up to workers_per_gpu slots."""
    if not device.startswith('cuda'):
        yield True
        return
    gpu_uuid = str(torch.cuda.get_device_properties(torch.device(device)).uuid)
    directory = Path(tempfile.gettempdir()) / f'delta_energy_gpu_locks_{os.getuid()}'
    directory.mkdir(exist_ok=True)
    digest = hashlib.sha256(gpu_uuid.encode()).hexdigest()
    slot_count = max(1, int(workers_per_gpu))
    slot_paths = [
        directory / (f'{digest}.lock' if slot == 0 else f'{digest}_slot_{slot}.lock')
        for slot in range(slot_count)
    ]
    with ExitStack() as stack:
        handles = [stack.enter_context((writable(path)).open('a+')) for path in slot_paths]
        waiting = False
        acquired_handle = None
        while not stop.is_set():
            for handle in handles:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired_handle = handle
                    break
                except BlockingIOError:
                    continue
            if acquired_handle is not None:
                break
            if not waiting:
                print(f'[INFO] {device}: waiting for another Energy/Entropy task to release GPU', flush=True)
                waiting = True
            stop.wait(0.25)
        try:
            yield acquired_handle is not None
        finally:
            if acquired_handle is not None:
                fcntl.flock(acquired_handle, fcntl.LOCK_UN)


def group_specs_for_execution(args, specs, *, task_runner=None, entrypoint=None, result_writer=None, coalesce_key_fn=None):
    """Build GPU execution groups; coalesce multi-n siblings only when GPU adaptation is invariant to n."""
    if coalesce_key_fn is not None and len(getattr(args, 'n', [])) > 1:
        grouped_specs: dict[tuple, list[dict]] = {}
        for idx, spec in enumerate(specs):
            c_key = coalesce_key_fn(spec)
            if c_key is None:
                grouped_specs[('__single__', idx)] = [spec]
            else:
                grouped_specs.setdefault(('__coalesced__', c_key), []).append(spec)
        return list(grouped_specs.values())
    coalesce_n = (task_runner is None and entrypoint is None and result_writer is None and len(getattr(args, 'n', [])) > 1)
    if coalesce_n:
        grouped_specs = {}
        for spec in specs:
            g_key = (spec['dataset'], spec['seed'], spec['model'], spec['learning_rate'])
            grouped_specs.setdefault(g_key, []).append(spec)
        return list(grouped_specs.values())
    return [[spec] for spec in specs]


def run_tasks(args, specs, *, task_runner=None, entrypoint=None, summary_writer=None, result_writer=None, coalesce_key_fn=None):
    """Queue consumers per device slot; pure Experiment 12 and n-invariant Experiment 13 objectives coalesce multi-n siblings into 1 GPU pass."""
    runner = task_runner or progress.run_task_process
    summary_writer = summary_writer or write_summaries
    wpg = getattr(args, 'workers_per_gpu', 1)
    slot_devices = expand_device_slots(args.devices, wpg)
    work_groups = group_specs_for_execution(
        args, specs, task_runner=task_runner, entrypoint=entrypoint,
        result_writer=result_writer, coalesce_key_fn=coalesce_key_fn,
    )

    queue: Queue = Queue()
    for group in work_groups:
        queue.put(group)
    stop, summary_lock = Event(), Lock()
    completed_rows, results = [], []

    with OverallProgress(len(specs), desc="Overall", unit="tasks", total_runs=len(work_groups)) as overall:
        def consume(device, position):
            child_pos = overall.child_position(position)
            while not stop.is_set() and not queue.empty():
                with gpu_lease(device, stop, workers_per_gpu=wpg) as acquired:
                    if not acquired or stop.is_set():
                        return
                    try:
                        group = queue.get_nowait()
                    except Empty:
                        return
                    primary = group[0]
                    primary_root = Path(primary['task_root'])
                    runtime_dev = 'cuda:0' if device.startswith('cuda') else 'cpu'
                    prepared_siblings = []
                    for idx, item in enumerate(group):
                        item_root = Path(item['task_root'])
                        item_root.mkdir(parents=True, exist_ok=False)
                        item.update(device=device, runtime_device=runtime_dev)
                        if idx > 0:
                            shared.atomic_write_json(artifact_path(item_root / 'task_config.json'), item)
                            prepared_siblings.append(item)
                    if prepared_siblings:
                        primary_payload = {**primary, 'sibling_specs': prepared_siblings}
                    else:
                        primary_payload = primary
                    shared.atomic_write_json(artifact_path(primary_root / 'task_config.json'), primary_payload)
                    extra_info = []
                    if 'selection_key' in primary:
                        extra_info.append(f"{primary['selection_key']}(k={primary['selection_count']})")
                    if 'selection_criterion' in primary:
                        extra_info.append(f"selection={primary['selection_criterion']}")
                    if 'loss_function' in primary:
                        extra_info.append(f"{primary['loss_function']} lambda={primary['lambda_weight']}")
                    n_label = (
                        ','.join(str(item['n']) for item in group)
                        if len(group) > 1 else str(primary['n'])
                    )
                    overall.start_subtask(len(group))
                    overall.write(
                        f"[INFO] {device}: {primary['dataset']} seed={primary['seed']} n={n_label} "
                        f"{primary['model']} LR={primary['learning_rate']:g}"
                        + ((' | ' + ' | '.join(extra_info)) if extra_info else '')
                    )
                    try:
                        runner(artifact_path(primary_root / 'task_config.json'), device, child_pos,
                               entrypoint=Path(entrypoint or __file__).resolve())
                        group_results = []
                        group_rows = []
                        for item in group:
                            item_root = Path(item['task_root'])
                            group_results.append(json.loads((artifact_path(item_root / 'COMPLETED.json')).read_text()))
                            group_rows.extend(json.loads((artifact_path(item_root / 'results.json')).read_text()))
                        with summary_lock:
                            results.extend(group_results)
                            completed_rows.extend(group_rows)
                            summary_writer(args.output_root, completed_rows, args.seeds, complete=False)
                            if result_writer is not None:
                                result_writer(args.output_root, results, args.seeds, complete=False)
                            shared.atomic_write_json(artifact_path(args.output_root / 'task_results.json'), results)
                        overall.advance(len(group_results), ok=len(group_results), finish_active=len(group), run_delta=1)
                    except Exception as error:
                        stop.set()
                        for item in group:
                            item_root = Path(item['task_root'])
                            shared.atomic_write_json(
                                artifact_path(item_root / 'FAILED.json'),
                                {'error': str(error), 'worker_log': str(artifact_path(primary_root / 'worker.log'))},
                            )
                        overall.advance(len(group), ok=0, failed=len(group), finish_active=len(group), run_delta=1)
                        raise

        with ThreadPoolExecutor(max_workers=len(slot_devices)) as executor:
            futures = [executor.submit(consume, device, position) for position, device in enumerate(slot_devices)]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception:
                    stop.set()
                    raise
    if len(results) != len(specs):
        raise RuntimeError(f'Only {len(results)}/{len(specs)} tasks completed')
    selection_keys = [s['selection_key'] for s in getattr(args, 'selection_settings', [])]
    completed_rows.sort(key=lambda r: (
        args.datasets.index(r['dataset']),
        args.seeds.index(r['seed']),
        args.n.index(r['n']),
        args.models.index(r['model']),
        args.learning_rates.index(r['learning_rate']),
        selection_keys.index(r['selection_key'])
        if 'selection_key' in r and r['selection_key'] in selection_keys else 0,
        getattr(args, 'selection_criteria', []).index(r['selection_criterion'])
        if 'selection_criterion' in r and r['selection_criterion'] in getattr(args, 'selection_criteria', []) else 0,
        getattr(args, 'loss_functions', []).index(r['loss_function'])
        if 'loss_function' in r and r['loss_function'] in getattr(args, 'loss_functions', []) else 0,
        -1.0 if r.get('lambda_weight') is None else float(r['lambda_weight']),
        -1.0 if r.get('mask_p') is None else float(r['mask_p']),
    ))
    summary_writer(args.output_root, completed_rows, args.seeds, complete=True)
    if result_writer is not None:
        result_writer(args.output_root, results, args.seeds, complete=True)
    return results


def evaluate_task(spec, *, adaptation=None, identity_fields=(), result_writer=None):
    configure_cpu_threads(2)
    args = argparse.Namespace(**spec['args'])
    device = torch.device(spec['runtime_device'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    shared.set_seed(spec['seed'])
    import clip
    all_specs = [spec, *spec.get('sibling_specs', [])]
    use_gpu_augment = bool(getattr(args, 'gpu_augment', False) and args.views > 1)
    transform = shared.TPTTransform(args.resolution, args.views, True, gpu_augment=use_gpu_augment)
    gpu_augmenter = GPUViewAugmenter(args.resolution, args.views) if use_gpu_augment else None
    full = shared.IdentifiedVariantDataset(
        Path(args.data_root) / spec['dataset'],
        spec['dataset'],
        shared.load_class_index(Path(args.class_index)),
        transform,
    )
    candidates = shared.candidate_class_indices(full, spec['dataset'])
    names = shared.load_class_names(Path(args.class_names))
    subset_ratio = getattr(args, 'subset_ratio', None)
    if args.limit is not None:
        dataset = Subset(full, range(min(args.limit, len(full))))
    elif subset_ratio is not None and subset_ratio < 1.0 and hasattr(full, 'samples'):
        sub_indices = stratified_subset_indices(full.samples, subset_ratio, spec['seed'])
        dataset = Subset(full, sub_indices) if sub_indices is not None else full
    else:
        dataset = full
    model = shared.TPTClassifier(clip, Path(args.model_root) / shared.MODEL_FILES[spec['model']],
                                [names[i] for i in candidates], args.prompt_init, device).to(device).eval()
    if int(model.image_encoder.input_resolution) != args.resolution:
        raise ValueError('resolution does not match model')
    kwargs = dict(
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=bool(args.num_workers),
        worker_init_fn=dataloader_worker_init if args.num_workers else None,
        generator=torch.Generator().manual_seed(spec['seed']),
    )
    if args.num_workers:
        kwargs['multiprocessing_context'] = 'spawn'
    loader = DataLoader(dataset, **kwargs)
    scaler = shared.make_scaler(device)
    records_by_spec: list[list[dict]] = [[] for _ in all_specs]
    zero_shot_hits = 0
    tpt_hits = 0
    started = time.perf_counter()
    progress.report_progress(0, len(dataset), started, 'computing')
    with ExitStack() as stream_stack:
        streams = [
            stream_stack.enter_context(
                (writable(artifact_path(Path(item['task_root']) / 'sample_metrics.jsonl'))).open('w', encoding='utf-8', buffering=1)
            )
            for item in all_specs
        ]
        for index, (view_list, labels, sample_ids) in enumerate(loader):
            views = unpack_views_batch(view_list, device, gpu_augmenter=gpu_augmenter)
            with torch.no_grad():
                model.reset()
            with torch.no_grad(), shared.autocast_context(device):
                if hasattr(model, 'precompute_episode'):
                    model.precompute_episode(views)
                before = model(views[:1]).float()[0]
            if adaptation is None:
                _, selected, optimizer_entropy, _, retries = shared.tune_one_step(
                    model, views, spec['learning_rate'], args.selection_count, args.weight_decay, device, scaler)
                diagnostics = {'optimizer_entropy': optimizer_entropy, 'amp_retries': retries}
            else:
                selected, diagnostics = adaptation(model, views, spec, args, device, scaler)
            with torch.no_grad(), shared.autocast_context(device):
                after = model(views[:1]).float()[0]
            label = int(labels.item())
            zero_pred, tpt_pred = candidates[int(before.argmax())], candidates[int(after.argmax())]
            zero_correct, tpt_correct = (zero_pred == label), (tpt_pred == label)
            zero_shot_hits += int(zero_correct)
            tpt_hits += int(tpt_correct)
            selected_list = selected.cpu().tolist()
            transition = shared.accuracy_transition(zero_correct, tpt_correct)
            per_n_diag = diagnostics.get('_per_n_diagnostics', {})
            base_diag = {k: v for k, v in diagnostics.items() if k != '_per_n_diagnostics'}
            for spec_idx, item in enumerate(all_specs):
                item_n = int(item['args']['n'])
                item_diag = {**base_diag, **per_n_diag.get(item_n, {}), **per_n_diag.get(str(item_n), {})}
                record = {
                    'sample_index': index, 'sample_id': sample_ids[0],
                    'model': item['model'], 'dataset': item['dataset'], 'seed': item['seed'],
                    'learning_rate': item['learning_rate'], 'tau': args.tau, 'n': item_n,
                    **{key: item[key] for key in identity_fields},
                    'evaluation_view': 'original',
                    'true_label': label, 'zero_shot_prediction': zero_pred, 'tpt_prediction': tpt_pred,
                    'zero_shot_correct': zero_correct, 'tpt_correct': tpt_correct,
                    'accuracy_transition': transition,
                    'metrics': args.metrics,
                    'zero_shot': compute_metrics(before, args.metrics, args.tau, item_n),
                    'tpt': compute_metrics(after, args.metrics, args.tau, item_n),
                    'selected_view_indices': selected_list,
                    **item_diag,
                }
                records_by_spec[spec_idx].append(record)
                streams[spec_idx].write(json.dumps(record, allow_nan=False) + '\n')
            done = index + 1
            progress.report_progress(
                done, len(dataset), started,
                'saving' if done == len(dataset) else 'computing',
                top1=100.0 * tpt_hits / done,
                zero_shot_top1=100.0 * zero_shot_hits / done,
            )

    if not records_by_spec[0]:
        raise ValueError('No samples processed')
    elapsed_minutes = (time.perf_counter() - started) / 60
    logit_scale_val = float(model.logit_scale.exp())
    from task_outputs import complete_task_outputs
    finalized_results = []
    for item, records in zip(all_specs, records_by_spec):
        item_root = Path(item['task_root'])
        item_n = int(item['args']['n'])
        shared.atomic_write_json(artifact_path(item_root / 'sample_metrics.json'), records)
        flat = [{**{k: v for k, v in r.items() if k not in ('zero_shot', 'tpt')},
                 **{f'{stage}_{k}': v for stage in ('zero_shot', 'tpt') for k, v in r[stage].items()}}
                for r in records]
        shared.write_csv(artifact_path(item_root / 'sample_metrics.csv'), flat)
        identity = {k: item[k] for k in ('model', 'dataset', 'seed', 'learning_rate')}
        identity.update(tau=args.tau, n=item_n)
        identity.update({key: item[key] for key in identity_fields})
        rows = [{**identity, **row} for row in summarize(records, args.metrics)]
        write_tables(item_root, 'results', rows)
        res = {
            **identity, 'metrics': args.metrics, 'samples': len(records),
            'task_root': str(item_root), 'device': item['device'],
            'candidate_class_indices': candidates, 'logit_scale': logit_scale_val,
            'zero_shot_top1': statistics.mean(r['zero_shot_correct'] for r in records),
            'tpt_top1': statistics.mean(r['tpt_correct'] for r in records),
            'elapsed_minutes': elapsed_minutes,
        }
        if result_writer is not None:
            result_writer(item_root, records, res)
        shared.atomic_write_json(artifact_path(item_root / 'task_result.json'), res)

        def make_plot_fn(cur_item=item, cur_root=item_root, cur_n=item_n):
            def _plot():
                extra_title = []
                if 'selection_key' in cur_item:
                    extra_title.append(cur_item['selection_key'])
                if 'selection_criterion' in cur_item:
                    extra_title.append(f"selection={cur_item['selection_criterion']}")
                if 'loss_function' in cur_item:
                    extra_title.append(f"{cur_item['loss_function']} | lambda={cur_item['lambda_weight']}")
                plots.make_bundle(
                    artifact_path(cur_root / 'results.csv'), Path(args.plot['config']), cur_root / 'plots',
                    f"{cur_item['dataset']} | {cur_item['model']} | seed {cur_item['seed']} | LR {cur_item['learning_rate']:g} | τ={args.tau:g}, n={cur_n}"
                    + (('\n' + ' | '.join(extra_title)) if extra_title else ''),
                )
            return _plot

        complete_task_outputs(item_root, make_plot_fn() if args.plot['enabled'] else None)
        shared.atomic_write_json(artifact_path(item_root / 'COMPLETED.json'), res)
        finalized_results.append(res)
    return finalized_results[0]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    worker_parser = argparse.ArgumentParser(add_help=False)
    worker_parser.add_argument('--task-config', type=Path)
    worker, remaining = worker_parser.parse_known_args(argv)
    if worker.task_config:
        if remaining:
            worker_parser.error(f'Unexpected worker arguments: {remaining}')
        if worker.task_config.parent.name != 'metadata':
            os.environ['TTA_OUTPUT_LAYOUT'] = 'legacy'
        evaluate_task(json.loads(worker.task_config.read_text()))
        return
    args, source = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=False)
    if args.plot['enabled']:
        destination = artifact_path(args.output_root / 'plot_config.yaml')
        shutil.copy2(args.plot['config'], writable(destination))
        args.plot['config'] = destination
    payload = {**shared.json_ready(vars(args)), 'source_config': str(source), 'command': argv,
               **({'energy_definition': DEFINITION} if 'energy' in args.metrics else {}),
               **({'entropy_definition': ENTROPY_DEFINITION} if 'entropy' in args.metrics else {}),
               'summary_quantities': ['delta', '0', '1'],
               'tta_steps': 1, 'torch_version': str(torch.__version__),
               'output_layout': 'dataset/n/model_lr/seed/categories_v1', 'scheduler': 'shared_queue_one_task_per_gpu_with_uuid_lock',
               'source_sha256': {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                 for p in (__file__, shared.__file__, plots.__file__)}}
    shared.atomic_write_text(artifact_path(args.output_root / 'resolved_config.yaml'), yaml.safe_dump(payload, sort_keys=False))
    try:
        specs = build_tasks(args)
        shared.atomic_write_json(artifact_path(args.output_root / 'task_plan.json'), specs)
        print(f'[INFO] Scheduling {len(specs)} tasks across {len(args.devices)} devices', flush=True)
        task_results = run_tasks(args, specs)
        partition_summaries(args.output_root)
        shared.atomic_write_json(artifact_path(args.output_root / 'COMPLETED.json'), {'tasks': len(task_results), 'status': 'complete'})
        print(f'[SUCCESS] Delta Energy/Entropy results: {args.output_root}', flush=True)
    except Exception as error:
        shared.atomic_write_json(artifact_path(args.output_root / 'FAILED.json'), {'error': str(error)})
        raise


if __name__ == '__main__':
    main()
