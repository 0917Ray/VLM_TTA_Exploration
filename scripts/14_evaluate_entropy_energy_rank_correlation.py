#!/usr/bin/env python3
"""Compare entropy and energy rankings within each image's augmented view set."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import importlib
from itertools import product
import json
import math
from pathlib import Path
from queue import Empty, Queue
import random
import shutil
import statistics
import sys
from threading import Event, Lock
import time

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from artifact_paths import artifact_path, writable
from output_summaries import export_rows
from task_outputs import complete_task_outputs

base = importlib.import_module('12_evaluate_delta_energy_and_entropy')
shared = base.shared
progress = base.progress
plots = importlib.import_module('14_plot_entropy_energy_rank_correlation')
ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    'data_root': 'data/raw', 'class_index': 'configs/visualization/imagenet_class_index.json',
    'class_names': 'configs/evaluation/imagenet_classes_tpt.json', 'model_root': 'models',
    'output_root': 'runs/14_entropy_energy_rank_correlation', 'idea': None, 'run_name': None,
    'datasets': ['imagenet-a'], 'models': ['ViT-B/16'], 'devices': ['cuda:0'],
    'seeds': [42, 123], 'views': [16, 32, 64], 'tau': 1.0, 'prompt_init': 'a photo of a',
    'resolution': 224, 'inference_batch_size': 32, 'num_workers': 2,
    'print_frequency': 100, 'limit': None,
    'plot': {'enabled': True, 'config': 'configs/visualization/14_entropy_energy_rank_correlation.yaml'},
}
IDENTITY = ('dataset', 'model', 'views', 'tau', 'seed')
DEFINITIONS = {
    'protocol': 'Fixed zero-shot CLIP; no adaptation or view selection; all views participate',
    'logits': 'exp(CLIP logit_scale) * normalized image features @ normalized text features.T',
    'entropy': '-sum(p * ln(p)), p=softmax(logits); natural logarithm; independent of tau',
    'energy': '-tau * logsumexp(logits / tau)',
    'views': 'Total set size including canonical original at index 0; random resized crop + horizontal flip for others',
    'sorting': 'Ascending scores; stable view-index order for ties in exported permutations',
    'correlations': 'Compare paired per-view ranks, NOT sorted view-index permutations; average ranks for exact ties',
    'kendall_tau': 'Kendall tau-b, including tie correction',
    'spearman_rho': 'Pearson correlation of average ranks',
    'undefined': 'If either score vector is constant, both correlations are null; exclude nulls from statistics',
    'std': 'Population standard deviation across valid images, ddof=0',
    'cross_seed': 'Mean of per-seed means/stds and sample std across seeds (ddof=1, null for one valid seed)',
    'precision': 'CLIP forward in float32 without AMP; score and rank computation in float64',
}


@torch.no_grad()
def compute_view_rankings(logits, tau=1.0):
    """Return scores, ascending permutations, paired ranks and two correlations."""
    if (logits.ndim != 2 or logits.shape[0] < 2 or logits.shape[1] < 2 or
            not torch.isfinite(logits).all()):
        raise ValueError('Expected finite [views >= 2, classes >= 2] logits')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    z = logits.detach().double()
    p = z.softmax(dim=-1)
    entropy = -torch.special.xlogy(p, p).sum(dim=-1)
    energy = -tau * (z / tau).logsumexp(dim=-1)
    if not torch.isfinite(entropy).all() or not torch.isfinite(energy).all():
        raise ValueError('Non-finite entropy/energy; check logits and tau')
    h, e = entropy.cpu().numpy(), energy.cpu().numpy()
    h_rank, e_rank = rankdata(h, method='average'), rankdata(e, method='average')
    constant = bool(np.ptp(h) == 0 or np.ptp(e) == 0)
    kt = None if constant else float(kendalltau(h_rank, e_rank, variant='b').statistic)
    sr = None if constant else float(spearmanr(h_rank, e_rank).statistic)
    if any(x is not None and not math.isfinite(x) for x in (kt, sr)):
        raise ValueError('Unexpected non-finite rank correlation')
    return dict(entropy=h.tolist(), energy=e.tolist(),
                entropy_order=np.argsort(h, kind='stable').tolist(),
                energy_order=np.argsort(e, kind='stable').tolist(),
                entropy_ranks=h_rank.tolist(), energy_ranks=e_rank.tolist(),
                kendall_tau=kt, spearman_rho=sr,
                undefined_reason='constant_entropy_or_energy' if constant else None)


def summarize(records):
    rows = []
    for metric in plots.METRICS:
        values = [r[metric] for r in records if r[metric] is not None]
        rows.append(dict(metric=metric, count=len(records), valid_count=len(values),
                         invalid_count=len(records) - len(values),
                         mean=statistics.mean(values) if values else None,
                         std=statistics.pstdev(values) if values else None, std_ddof=0))
    return rows


def average_seeds(rows, seeds):
    keys = ('dataset', 'model', 'views', 'tau', 'metric')
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    output = []
    for identity, group in grouped.items():
        if len(group) != len(seeds) or {r['seed'] for r in group} != set(seeds):
            raise ValueError('Missing or duplicate seed results')
        ordered = sorted(group, key=lambda r: seeds.index(r['seed']))
        result = dict(zip(keys, identity))
        result.update(seeds=seeds, seed_count=len(seeds), expected_seed_count=len(seeds),
                      image_counts=[r['count'] for r in ordered],
                      valid_counts=[r['valid_count'] for r in ordered], seed_std_ddof=1)
        for metric in ('mean', 'std'):
            values = [r[metric] for r in ordered if r[metric] is not None]
            result[metric + '_valid_seed_count'] = len(values)
            result[metric + '_across_seeds'] = statistics.mean(values) if values else None
            result[metric + '_seed_std'] = statistics.stdev(values) if len(values) > 1 else None
        output.append(result)
    return output


def write_tables(root, name, rows):
    export_rows(Path(root) / 'metrics' / name, rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/evaluation/14_entropy_energy_rank_correlation.yaml')
    lists = {'datasets': str, 'models': str, 'devices': str, 'seeds': int, 'views': int}
    integers = ('resolution', 'inference_batch_size', 'num_workers', 'print_frequency', 'limit')
    for key in DEFAULTS:
        flag = '--' + key.replace('_', '-')
        if key == 'plot':
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif key in lists:
            parser.add_argument(flag, nargs='+', type=lists[key])
        else:
            parser.add_argument(flag, type=int if key in integers else float if key == 'tau' else str)
    cli = vars(parser.parse_args(argv))
    source = shared.resolve_project_path(cli.pop('config'))
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) - set(DEFAULTS):
        parser.error('Config must be a mapping containing only supported keys')
    plot_override = cli.pop('plot')
    values = {**DEFAULTS, **config, **{k: v for k, v in cli.items() if v is not None}}
    for key, kind in lists.items():
        items = values[key]
        if (not isinstance(items, list) or not items or any(type(x) is not kind for x in items) or
                len(set(items)) != len(items)):
            parser.error(f'{key} must be a nonempty list of distinct {kind.__name__} values')
    for key, allowed in (('datasets', shared.DATASET_NAMES), ('models', shared.MODEL_FILES)):
        if any(x not in allowed for x in values[key]):
            parser.error(f'Unsupported {key}; choose from {list(allowed)}')
    if any(not 0 <= x < 2**32 for x in values['seeds']):
        parser.error('seeds must be integers in [0, 2**32)')
    if any(x < 2 for x in values['views']):
        parser.error('views includes the original and must contain integers >= 2')
    for key in integers:
        x = values[key]
        if key == 'limit' and x is None:
            continue
        if type(x) is not int or x < (0 if key == 'num_workers' else 1):
            parser.error(f'Invalid {key}')
    tau = values['tau']
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        parser.error('tau must be finite and positive')
    if not isinstance(values['prompt_init'], str) or not values['prompt_init'].strip():
        parser.error('prompt_init must be a nonempty string')
    for key in ('data_root', 'class_index', 'class_names', 'model_root', 'output_root'):
        if not isinstance(values[key], str) or not values[key]:
            parser.error(f'{key} must be a nonempty path string')
        values[key] = shared.resolve_project_path(values[key])
    required = [values['class_index'], values['class_names']]
    required += [values['model_root'] / shared.MODEL_FILES[m] for m in values['models']]
    required += [values['data_root'] / d for d in values['datasets']]
    if any(not p.exists() for p in required):
        parser.error(f'Missing inputs: {[str(p) for p in required if not p.exists()]}')
    devices = []
    for name in values['devices']:
        shared.validate_device(name)
        device = torch.device(name)
        if device.type not in ('cpu', 'cuda'):
            parser.error('Only cpu and cuda devices are supported')
        devices.append('cpu' if device.type == 'cpu' else f'cuda:{device.index or 0}')
    if len(set(devices)) != len(devices):
        parser.error('Duplicate device aliases')
    values['devices'] = devices
    plot = values['plot']
    if not isinstance(plot, dict) or set(plot) - {'enabled', 'config'}:
        parser.error('plot accepts only enabled and config')
    plot = {**DEFAULTS['plot'], **plot}
    if plot_override is not None:
        plot['enabled'] = plot_override
    if type(plot['enabled']) is not bool or not isinstance(plot['config'], str):
        parser.error('plot.enabled must be boolean and plot.config a path string')
    plot['config'] = shared.resolve_project_path(plot['config'])
    if plot['enabled']:
        plots.load_config(plot['config'])
    values['plot'] = plot
    parent = values['output_root']
    for key in ('idea', 'run_name'):
        values[key] = shared.safe_component(values[key], key)
    if values['idea']:
        parent /= 'idea_' + values['idea']
    values['output_root'] = parent / ('run_' + (values['run_name'] or datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    return argparse.Namespace(**values), source


def build_tasks(args):
    tasks = []
    for dataset, views, model, seed in product(args.datasets, args.views, args.models, args.seeds):
        root = args.output_root / dataset / f'views_{views}' / shared.slugify(model) / f'seed_{seed}'
        tasks.append(dict(args={**shared.json_ready(vars(args)), 'views': views},
                          dataset=dataset, model=model, views=views, seed=seed, tau=args.tau,
                          task_root=str(root)))
    return tasks


def seed_worker(_):
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def evaluate_task(spec):
    args = argparse.Namespace(**spec['args'])
    root, device = Path(spec['task_root']), torch.device(spec['runtime_device'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    shared.set_seed(spec['seed'])
    np.random.seed(spec['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import clip
    full = shared.IdentifiedVariantDataset(Path(args.data_root) / spec['dataset'], spec['dataset'],
        shared.load_class_index(Path(args.class_index)), shared.TPTTransform(args.resolution, spec['views'], True))
    candidates = shared.candidate_class_indices(full, spec['dataset'])
    names = shared.load_class_names(Path(args.class_names))
    dataset = full if args.limit is None else Subset(full, range(min(args.limit, len(full))))
    model, _ = clip.load(str(Path(args.model_root) / shared.MODEL_FILES[spec['model']]), device=device, jit=False)
    model.float().eval().requires_grad_(False)
    if int(model.visual.input_resolution) != args.resolution:
        raise ValueError('resolution does not match model')
    prompt = args.prompt_init.replace('_', ' ').strip()
    tokens = clip.tokenize([f'{prompt} {names[i]}.' for i in candidates]).to(device)
    with torch.inference_mode():
        text = model.encode_text(tokens).float()
        text /= text.norm(dim=-1, keepdim=True)
        scale = model.logit_scale.exp()
    kwargs = dict(batch_size=1, shuffle=False, num_workers=args.num_workers,
                  pin_memory=device.type == 'cuda', persistent_workers=bool(args.num_workers),
                  worker_init_fn=seed_worker,
                  generator=torch.Generator().manual_seed(spec['seed']))
    if args.num_workers:
        kwargs['multiprocessing_context'] = 'spawn'
    loader = DataLoader(dataset, **kwargs)
    identity = {k: spec[k] for k in IDENTITY}
    records = []
    started = time.perf_counter()
    progress.report_progress(0, len(dataset), started, 'computing')
    path = writable(root / 'predictions' / 'view_metrics.jsonl')
    with path.open('w', encoding='utf-8', buffering=1) as stream:
        for index, (view_list, _, sample_ids) in enumerate(loader):
            views = (
                view_list.squeeze(0)
                if torch.is_tensor(view_list) and view_list.ndim == 5 and view_list.shape[0] == 1
                else view_list if torch.is_tensor(view_list)
                else torch.cat(list(view_list))
            )
            chunks = []
            with torch.inference_mode():
                for batch in views.split(args.inference_batch_size):
                    image = model.encode_image(batch.to(device, non_blocking=(device.type == 'cuda'))).float()
                    image /= image.norm(dim=-1, keepdim=True)
                    chunks.append((scale * image @ text.T).cpu())
            measured = compute_view_rankings(torch.cat(chunks), args.tau)
            sample = {**identity, 'sample_index': index, 'sample_id': sample_ids[0]}
            record = {**sample, **{k: measured[k] for k in ('kendall_tau', 'spearman_rho', 'undefined_reason')}}
            records.append(record)
            stream.write(json.dumps({**sample, 'original_view_index': 0, **measured}, allow_nan=False) + '\n')
            progress.report_progress(index + 1, len(dataset), started,
                                     'saving' if index + 1 == len(dataset) else 'computing')
    if not records:
        raise ValueError('No samples processed')
    write_tables(root, 'sample_scores', records)
    rows = [{**identity, **row} for row in summarize(records)]
    write_tables(root, 'results', rows)
    result = {**identity, 'samples': len(records), 'task_root': str(root), 'device': spec['device'],
              'candidate_class_indices': candidates, 'logit_scale': scale.item(),
              'elapsed_minutes': (time.perf_counter() - started) / 60, 'statistics': rows}
    shared.atomic_write_json(artifact_path(root / 'task_result.json'), result)
    def plot():
        plots.make_bundle(root / 'metrics/sample_scores.csv', Path(args.plot['config']), root / 'plots',
                          f"{spec['dataset']} | {spec['model']} | seed {spec['seed']}\nviews={spec['views']} | tau={args.tau:g}")
    complete_task_outputs(root, plot if args.plot['enabled'] else None)
    return result


def write_summaries(run, specs, rows, seeds):
    """Only called after every task completed successfully; retain all settings."""
    write_tables(run / 'summary', 'results', rows)
    averages = average_seeds(rows, seeds)
    write_tables(run / 'summary', 'average_results', averages)
    roots = {tuple(s[k] for k in IDENTITY): Path(s['task_root']).parent for s in specs}
    grouped = {}
    for row in rows:
        combination = roots[tuple(row[k] for k in IDENTITY)]
        grouped.setdefault(combination, []).append(row)
    for combination, subset in sorted(grouped.items()):
        write_tables(Path(combination) / 'summary', 'results', subset)
        write_tables(Path(combination) / 'summary', 'average_results', average_seeds(subset, seeds))


def run_tasks(args, specs, *, task_runner=None):
    runner = task_runner or progress.run_task_process
    queue = Queue()
    for spec in specs:
        queue.put(spec)
    stop, lock = Event(), Lock()
    results, completed_rows = [], []

    def consume(device, position):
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
                spec.update(device=device, runtime_device='cuda:0' if device.startswith('cuda') else 'cpu')
                config_path = artifact_path(root / 'task_config.json')
                shared.atomic_write_json(config_path, spec)
                print(f"[INFO] {device}: {spec['dataset']} {spec['model']} seed={spec['seed']} views={spec['views']}", flush=True)
                try:
                    runner(config_path, device, position, entrypoint=Path(__file__).resolve())
                    if not artifact_path(root / 'COMPLETED.json').is_file():
                        raise RuntimeError(f'Task completion marker missing: {root}')
                    result = json.loads(artifact_path(root / 'task_result.json').read_text())
                    rows = json.loads(artifact_path(root / 'results.json').read_text())
                    with lock:
                        results.append(result)
                        completed_rows.extend(rows)
                        shared.atomic_write_json(artifact_path(args.output_root / 'task_results.json'), results)
                        shared.atomic_write_json(artifact_path(args.output_root / 'RUN_STATUS.json'),
                            dict(status='running', expected_tasks=len(specs), completed_tasks=len(results)))
                        scores = ', '.join(f"{r['metric']}: mean={r['mean']}, std={r['std']}, valid={r['valid_count']}/{r['count']}" for r in rows)
                        print(f"[SUCCESS] {len(results)}/{len(specs)} | {device} | {root}\n  {scores}", flush=True)
                except BaseException as error:
                    stop.set()
                    shared.atomic_write_json(artifact_path(root / 'FAILED.json'),
                                             {'error': str(error), 'worker_log': str(artifact_path(root / 'worker.log'))})
                    raise

    try:
        with ThreadPoolExecutor(max_workers=len(args.devices)) as executor:
            futures = [executor.submit(consume, device, pos) for pos, device in enumerate(args.devices)]
            for future in as_completed(futures):
                future.result()
    except BaseException:
        stop.set()
        raise
    if len(results) != len(specs):
        raise RuntimeError(f'Only {len(results)}/{len(specs)} tasks completed')
    completed_rows.sort(key=lambda r: (args.datasets.index(r['dataset']), args.views.index(r['views']),
                                     args.models.index(r['model']), args.seeds.index(r['seed']), r['metric']))
    write_summaries(args.output_root, specs, completed_rows, args.seeds)
    return results


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    worker_parser = argparse.ArgumentParser(add_help=False)
    worker_parser.add_argument('--task-config', type=Path)
    worker, remaining = worker_parser.parse_known_args(argv)
    if worker.task_config:
        if remaining:
            worker_parser.error(f'Unexpected worker arguments: {remaining}')
        evaluate_task(json.loads(worker.task_config.read_text()))
        return
    args, source = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=False)
    if args.plot['enabled']:
        destination = artifact_path(args.output_root / 'plot_config.yaml')
        shutil.copy2(args.plot['config'], writable(destination))
        args.plot['config'] = destination
    specs = build_tasks(args)
    payload = {**shared.json_ready(vars(args)), 'source_config': str(source), 'command': argv,
               'definitions': DEFINITIONS, 'scheduler': 'one independent dataset/model/views/seed task per GPU, shared queue',
               'torch_version': str(torch.__version__), 'cudnn_deterministic': True, 'cudnn_benchmark': False,
               'reproducibility': 'Reset Python/NumPy/Torch and DataLoader worker RNGs per task; hardware/library differences may change ranks',
               'source_sha256': {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                 for p in (__file__, plots.__file__, base.__file__, shared.__file__, progress.__file__)}}
    shared.atomic_write_text(artifact_path(args.output_root / 'resolved_config.yaml'), yaml.safe_dump(payload, sort_keys=False))
    shared.atomic_write_json(artifact_path(args.output_root / 'task_plan.json'), specs)
    shared.atomic_write_json(artifact_path(args.output_root / 'RUN_STATUS.json'),
                             dict(status='running', expected_tasks=len(specs), completed_tasks=0))
    print(f'[INFO] Scheduling {len(specs)} tasks on {args.devices}; output: {args.output_root}', flush=True)
    try:
        results = run_tasks(args, specs)
        status = dict(status='complete', expected_tasks=len(specs), completed_tasks=len(results))
        shared.atomic_write_json(artifact_path(args.output_root / 'summary' / 'COMPLETED.json'), status)
        shared.atomic_write_json(artifact_path(args.output_root / 'COMPLETED.json'), status)
        shared.atomic_write_json(artifact_path(args.output_root / 'RUN_STATUS.json'), status)
        print(f'[SUCCESS] All {len(results)} tasks completed. Summary: {args.output_root / "summary/metrics/average_results.md"}', flush=True)
    except BaseException as error:
        shared.atomic_write_json(artifact_path(args.output_root / 'FAILED.json'), {'status': 'failed', 'error': str(error)})
        saved = artifact_path(args.output_root / 'task_results.json')
        count = len(json.loads(saved.read_text())) if saved.is_file() else 0
        shared.atomic_write_json(artifact_path(args.output_root / 'RUN_STATUS.json'),
                                 dict(status='failed', expected_tasks=len(specs), completed_tasks=count, error=str(error)))
        raise


if __name__ == '__main__':
    main()
