#!/usr/bin/env python3
"""Measure EM, supervised CE and predictions along the SAME one-step EM update."""
from __future__ import annotations

from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts
from output_summaries import partition_summaries


import argparse
from datetime import datetime
from functools import partial
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import yaml

base = importlib.import_module('10_evaluate_tpt_directional_curvature')
plots = importlib.import_module('11_plot_tpt_em_path')
from runtime_optimizations import configure_cpu_threads, dataloader_worker_init, unpack_views_batch

configure_cpu_threads(2)
ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {**base.DEFAULTS, 'output_root': 'runs/11_tpt_em_path', 'idea': 'EM_direction_EM_CE',
            'precision': 'float32', 'selection_fractions': False, 'selection_counts': True,
            'count_options': [1],
            'plot': {'enabled': True, 'config': 'configs/visualization/11_tpt_em_path.yaml'}}
METRICS = ('EM_loss', 'CE_loss', 'original_true_probability')
GROUP_KEYS = ('model', 'dataset', 'learning_rate', 'selection_key', 'precision', 'point', 'probe_step_size')


def parse_args(argv=None):
    args, config = base.parse_args(argv, defaults=DEFAULTS,
        default_config=ROOT / 'configs/evaluation/11_tpt_em_path.yaml', plot_loader=plots.load_config, description=__doc__)
    if set(args.losses) != {'EM', 'CE'}:
        raise SystemExit('Experiment 14 always measures both EM and CE; only EM defines the update direction')
    return args, config


@torch.no_grad()
def measure_logits(logits, target, candidates):
    """Measure losses and probabilities on exactly one canonical original view."""
    if logits.ndim != 2 or len(logits) != 1 or not torch.isfinite(logits).all():
        raise RuntimeError('Expected exactly one finite original-view logit row')
    log_p = logits.double().log_softmax(dim=-1)
    probability = log_p[0].exp()
    prediction = int(probability.argmax())
    result = {'EM_loss': float(base.em_loss(logits, target)),
              'CE_loss': float(base.ce_loss(logits, target)),
              'original_true_probability': float(probability[target]),
              'original_prediction': candidates[prediction],
              'original_correct': prediction == target,
              'original_confidence': float(probability[prediction])}
    if any(not math.isfinite(value) for value in result.values() if type(value) is float):
        raise RuntimeError('Non-finite point measurement')
    return result


def probe_em_path(parameter, em_objective, measure, center, learning_rate, weight_decay, step_sizes):
    """One EM backward/AdamW step. Probe exact snapshots, always restoring theta0."""
    theta0 = parameter.detach().clone()
    optimizer = torch.optim.AdamW([parameter], lr=learning_rate, weight_decay=weight_decay)
    try:
        optimizer.zero_grad(set_to_none=True)
        loss = em_objective()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite EM center loss')
        loss.backward()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError('Missing/non-finite EM gradient')
        gradient = parameter.grad.detach().clone()
        optimizer.step()
        theta_adamw = parameter.detach().clone()
        update = theta_adamw - theta0
        norm = float(update.double().norm())
        if not math.isfinite(norm):
            raise RuntimeError('Non-finite EM update')
        status = 'ok' if norm > 0 else 'zero_update'
        direction = update / norm if norm > 0 else None
        common = {'direction_loss': 'EM', 'direction_status': status,
                  'EM_gradient_norm': float(gradient.double().norm()), 'EM_update_norm': norm,
                  'EM_directional_derivative': float((gradient.double() * direction.double()).sum()) if norm > 0 else None}
        points = []

        def record(point, h, requested, metrics, distance, point_status='ok'):
            row = {**common, 'point': point, 'probe_step_size': h,
                   'requested_distance': requested, 'parameter_l2_distance': distance,
                   'point_status': point_status, **metrics}
            for key in METRICS:
                row[key + '_change'] = metrics[key] - center[key] if point_status == 'ok' else None
            for name in ('original',):
                row[f'{name}_prediction_changed'] = metrics[f'{name}_prediction'] != center[f'{name}_prediction'] if point_status == 'ok' else None
            points.append(row)

        record('center', None, 0.0, center, 0.0)
        with torch.no_grad():
            # Evaluate the actual saved optimizer result, not a reconstructed
            # theta0 + norm*u (which could introduce additional rounding).
            record('adamw', None, norm, measure(), norm)
            for h in step_sizes:
                for name, signed_h in (('probe_minus', -h), ('probe_plus', h)):
                    if direction is None:
                        record(name, h, signed_h, {key: None for key in center}, None, 'zero_update')
                        continue
                    parameter.copy_(theta0 + signed_h * direction)
                    distance = float((parameter - theta0).double().norm())
                    if distance == 0:
                        record(name, h, signed_h, {key: None for key in center}, distance, 'unresolved_probe')
                    else:
                        record(name, h, signed_h, measure(), distance)
        curves = []
        for h in step_sizes:
            pair = {row['point']: row for row in points if row['probe_step_size'] == h}
            valid = all(row['point_status'] == 'ok' for row in pair.values())
            curve = {**common, 'step_size': h}
            for loss_name in ('EM', 'CE'):
                key = loss_name + '_loss'
                plus, minus = pair['probe_plus'][key], pair['probe_minus'][key]
                second = math.fsum([plus, minus, -2 * center[key]]) if valid else None
                curvature = second / h**2 if valid else None
                slope = (plus - minus) / (2*h) if valid else None
                if valid and not all(math.isfinite(v) for v in (curvature, slope)):
                    raise RuntimeError('Non-finite directional curvature/slope')
                curve.update({f'{loss_name}_status': 'ok' if valid else status if status != 'ok' else 'unresolved_probe',
                              f'{loss_name}_curvature': curvature, f'{loss_name}_slope': slope,
                              f'{loss_name}_loss_zero': center[key], f'{loss_name}_loss_plus': plus,
                              f'{loss_name}_loss_minus': minus, f'{loss_name}_second_difference': second})
            curves.append(curve)
        return points, curves
    finally:
        with torch.no_grad():
            parameter.copy_(theta0)
        parameter.grad = None


def summarize(records):
    groups = {}
    for row in records:
        for group in ('all', 'initial_correct', 'initial_wrong'):
            if group != 'all' and row['initial_correct'] != (group == 'initial_correct'):
                continue
            key = tuple(row[key] for key in (*GROUP_KEYS, 'seed')) + (group,)
            groups.setdefault(key, []).append(row)
    summaries = []
    for key, rows in groups.items():
        result = dict(zip((*GROUP_KEYS, 'seed', 'initial_group'), key))
        valid = [row for row in rows if row['point_status'] == 'ok']
        result.update(samples=len(rows), valid_count=len(valid), invalid_count=len(rows)-len(valid),
                      selection_mode=rows[0]['selection_mode'], selection_value=rows[0]['selection_value'],
                      selection_count=rows[0]['selection_count'])
        for metric in METRICS:
            values = [row[metric+'_change'] for row in valid]
            result[metric+'_change_mean'] = float(np.mean(values)) if values else None
            result[metric+'_change_median'] = float(np.median(values)) if values else None
            result[metric+'_change_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        for name in ('original',):
            result[name+'_accuracy_before'] = float(np.mean([row[name+'_initial_correct'] for row in valid])) if valid else None
            result[name+'_accuracy'] = float(np.mean([row[name+'_correct'] for row in valid])) if valid else None
            result[name+'_corrected_count'] = sum(not row[name+'_initial_correct'] and row[name+'_correct'] for row in valid)
            result[name+'_harmed_count'] = sum(row[name+'_initial_correct'] and not row[name+'_correct'] for row in valid)
        for name, condition in (
            ('EM_decrease_ratio', lambda r: r['EM_loss_change'] < 0),
            ('CE_decrease_ratio', lambda r: r['CE_loss_change'] < 0),
            ('EM_down_CE_up_ratio', lambda r: r['EM_loss_change'] < 0 and r['CE_loss_change'] > 0)):
            result[name] = float(np.mean([condition(row) for row in valid])) if valid else None
        summaries.append(result)
    return summaries


def average_seeds(summaries, expected_seeds):
    groups = {}
    for row in summaries:
        key = tuple(row[k] for k in (*GROUP_KEYS, 'initial_group'))
        groups.setdefault(key, []).append(row)
    results = []
    for key, rows in groups.items():
        row = dict(zip((*GROUP_KEYS, 'initial_group'), key))
        row.update(expected_seeds=expected_seeds, completed_seeds=[r['seed'] for r in rows],
                   completed_seed_count=len(rows), expected_seed_count=len(expected_seeds),
                   sample_count=sum(r['samples'] for r in rows), valid_count=sum(r['valid_count'] for r in rows))
        metrics = [key for key in rows[0] if key.endswith(('_change_mean', '_accuracy', '_accuracy_before', '_ratio'))]
        for metric in metrics:
            values = [r[metric] for r in rows if r[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
            row[metric+'_seed_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            row[metric+'_valid_seed_count'] = len(values)
            row[metric+'_per_seed'] = {str(r['seed']): r[metric] for r in rows}
        results.append(row)
    return results


def write_tables(root, name, rows):
    base.atomic_write_json(artifact_path(root / (name+'.json')), rows)
    base.write_csv(artifact_path(root / (name+'.csv')), rows)
    columns = [key for key in (*GROUP_KEYS, 'seed', 'initial_group', 'valid_count', 'original_accuracy',
               'EM_loss_change_mean', 'CE_loss_change_mean', 'EM_down_CE_up_ratio') if rows and key in rows[0]]
    lines = ['# '+name, '', 'Per-seed std is over image changes (ddof=1); cross-seed metrics equally weight seed means.',
             'All evaluation losses, probabilities and predictions use the original view. Undefined statistics are null/blank.',
             '', '| '+' | '.join(columns)+' |', '| '+' | '.join('---' for _ in columns)+' |']
    for row in rows:
        lines.append('| '+' | '.join('n/a' if row[k] is None else f'{row[k]:.8g}' if type(row[k]) is float else str(row[k]) for k in columns)+' |')
    base.atomic_write_text(artifact_path(root / (name+'.md')), '\n'.join(lines)+'\n')
    if name == 'results':
        write_report(root, rows)


def write_report(root, summaries, population_note=''):
    """Human-readable paired outcomes; all groups use initial original predictions."""
    def number(value):
        return 'n/a' if value is None else f'{value:.6g}'
    def percent(value):
        return 'n/a' if value is None else f'{100*value:.2f}%'
    lines = ['# 同一 EM 更新方向：结果汇总', '', population_note, '',
             '每个 seed 单独报告；每张图像以自身 center 为基准。分组依据初始原图预测，更新后不重新分组。',
             '更新方向来自固定所选视图；所有评测 loss、概率、准确率和曲率均在原图上测量。',
             'Loss 变化为负、真实标签概率变化为正表示对应指标改善。比例分母是各组有效样本数。', '',
             '## Loss 与真实标签概率变化', '',
             '| 模型 / 数据集 / seed / LR / 选择 / 精度 | 点 / h | 初始组 | 有效 / 总数 | ΔEM 均值 | ΔCE 均值 | EM↓ | CE↓ | EM↓且CE↑ | Δp_y 原图均值 |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in summaries:
        if row['point'] == 'center':
            continue
        condition = ' / '.join(str(row[k]) for k in ('model','dataset','seed','learning_rate','selection_key','precision'))
        point = row['point'] + (f" / {row['probe_step_size']:g}" if row['probe_step_size'] is not None else '')
        values = [condition, point, row['initial_group'], f"{row['valid_count']} / {row['samples']}",
                  number(row['EM_loss_change_mean']), number(row['CE_loss_change_mean']),
                  percent(row['EM_decrease_ratio']), percent(row['CE_decrease_ratio']), percent(row['EM_down_CE_up_ratio']),
                  number(row['original_true_probability_change_mean'])]
        lines.append('| '+' | '.join(values)+' |')
    lines.extend(['', '## 分类变化', '',
                  '| 模型 / 数据集 / seed / LR / 选择 / 精度 | 点 / h | 初始组 | 有效数 | 原图准确率 前→后 | 原图纠正 / 损害 |',
                  '| --- | --- | --- | --- | --- | --- |'])
    for row in summaries:
        if row['point'] == 'center':
            continue
        condition = ' / '.join(str(row[k]) for k in ('model','dataset','seed','learning_rate','selection_key','precision'))
        point = row['point'] + (f" / {row['probe_step_size']:g}" if row['probe_step_size'] is not None else '')
        values = [condition, point, row['initial_group'], str(row['valid_count'])]
        for name in ('original',):
            values.extend([percent(row[name+'_accuracy_before'])+' → '+percent(row[name+'_accuracy']),
                           f"{row[name+'_corrected_count']} / {row[name+'_harmed_count']}"])
        lines.append('| '+' | '.join(values)+' |')
    lines.extend(['', '纠正=初始错误→更新后正确；损害=初始正确→更新后错误。',
                  'EM↓且CE↑说明熵下降与监督目标局部冲突；它本身不等于预测翻转，也不能单独证明全局 landscape 好坏。',
                  '小 probe 检查局部变化，实际 AdamW 点对应真实一步 TTA。二者参数距离不同，不能直接把变化幅度当作曲率比较。',
                  '逐样本概率、类别与绝对 loss 见 sample_points；EM 方向上的两种曲率见 curvature_results。',
                  '图与可独立重绘的数据、配置和脚本位于 plots/；多 seed 汇总见 average_results（seed 均值等权，单 seed 标准差为 null）。', ''])
    base.atomic_write_text(artifact_path(Path(root) / 'report.md'), '\n'.join(lines))


def write_statistics(root, points, curves, seeds, population_note=''):
    summaries = summarize(points)
    write_tables(root, 'results', summaries)
    write_tables(root, 'average_results', average_seeds(summaries, seeds))
    if population_note:
        write_report(root, summaries, population_note)
    curvature_summaries = [{**row, 'direction_loss': 'EM'} for row in base.summarize_records(curves, ['EM', 'CE'])]
    base.write_table_bundle(root, 'curvature_results', curvature_summaries)
    base.write_table_bundle(root, 'average_curvature_results',
        [{**row, 'direction_loss': 'EM'} for row in base.average_seed_summaries(curvature_summaries, seeds)])


def evaluate_task(spec):
    args = argparse.Namespace(**spec['args'])
    selection = spec['selection']
    model_name, dataset_name, seed = spec['model'], spec['dataset'], spec['seed']
    task_root = Path(spec['task_root'])
    device = torch.device(spec['runtime_device'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    base.set_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    import clip
    full = base.IdentifiedVariantDataset(Path(args.data_root) / dataset_name, dataset_name,
        base.load_class_index(Path(args.class_index)), base.TPTTransform(args.resolution, args.views, True))
    candidates = base.candidate_class_indices(full, dataset_name)
    target_map = {label: index for index, label in enumerate(candidates)}
    names = base.load_class_names(Path(args.class_names))
    dataset = full if args.limit is None else Subset(full, range(min(args.limit, len(full))))
    model = base.TPTClassifier(clip, Path(args.model_root) / base.MODEL_FILES[model_name],
                               [names[index] for index in candidates], args.prompt_init, device)
    base.configure_model_precision(model, args.precision)
    model.to(device)
    if int(model.image_encoder.input_resolution) != args.resolution:
        raise ValueError(f'{model_name} requires resolution {model.image_encoder.input_resolution}')
    kwargs = dict(batch_size=1, shuffle=False, num_workers=args.num_workers,
                  persistent_workers=args.num_workers > 0, pin_memory=device.type == 'cuda',
                  worker_init_fn=dataloader_worker_init if args.num_workers > 0 else None,
                  generator=torch.Generator().manual_seed(seed))
    if args.num_workers:
        kwargs['multiprocessing_context'] = 'spawn'
    loader = DataLoader(dataset, **kwargs)
    started = time.perf_counter()
    point_records, curve_records = [], []
    base.report_progress(0, len(dataset), started, 'computing')
    with (writable(artifact_path(task_root / 'sample_points.jsonl'))).open('w', encoding='utf-8', buffering=1) as point_stream, \
         (writable(artifact_path(task_root / 'sample_curvatures.jsonl'))).open('w', encoding='utf-8', buffering=1) as curve_stream:
        for index, (view_list, labels, sample_ids) in enumerate(loader):
            target = target_map[int(labels.item())]
            with torch.no_grad():
                model.reset()
                views = unpack_views_batch(view_list, device, dtype=model.clip_dtype)
                features = model.image_encoder(views)
                features = features / features.norm(dim=-1, keepdim=True)
                initial_logits = base.logits_from_features(model, features, args.class_batch_size)
                _, selected = base._shared.select_low_entropy_count(initial_logits, selection['selection_count'])
                evaluation_features = features[:1].detach()
                update_features = features[selected].detach()
                # Keep the original-view logit shape identical at center, probes
                # and the actual optimizer result to limit FP32 rounding differences.
                center = measure_logits(base.logits_from_features(model, evaluation_features, args.class_batch_size), target, candidates)
            identity = {'sample_index': index, 'sample_id': sample_ids[0],
                        'image_path': str((Path(args.data_root) / dataset_name / sample_ids[0]).resolve()),
                        'model': model_name, 'dataset': dataset_name, 'seed': seed,
                        'learning_rate': spec['learning_rate'], 'precision': args.precision, **selection,
                        'true_label': candidates[target], 'local_target': target,
                        'selected_view_indices': selected.cpu().tolist(),
                        'initial_prediction': center['original_prediction'], 'initial_correct': center['original_correct'],
                        'original_initial_correct': center['original_correct'],
                        'evaluation_view': 'original', 'update_objective_view': 'selected'}
            points, curves = probe_em_path(model.prompt_learner.ctx,
                lambda: base.em_loss(base.logits_from_features(model, update_features, args.class_batch_size), target),
                lambda: measure_logits(base.logits_from_features(model, evaluation_features, args.class_batch_size), target, candidates),
                center, spec['learning_rate'], args.weight_decay, args.step_sizes)
            for records, stream, observations in ((point_records, point_stream, points), (curve_records, curve_stream, curves)):
                for observation in observations:
                    record = {**identity, **observation}
                    records.append(record)
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
            base.report_progress(index+1, len(dataset), started, 'saving' if index+1 == len(dataset) else 'computing')
    if not point_records:
        raise RuntimeError('No images processed')
    for name, records in (('sample_points', point_records), ('sample_curvatures', curve_records)):
        base.atomic_write_json(artifact_path(task_root / (name+'.json')), records)
        base.write_csv(artifact_path(task_root / (name+'.csv')), records)
    write_statistics(task_root, point_records, curve_records, args.seeds)
    result = {key: identity[key] for key in ('model', 'dataset', 'seed', 'learning_rate', 'precision')}
    result.update(selection, samples=len(dataset), record_count=len(point_records), curvature_record_count=len(curve_records),
                  step_sizes=args.step_sizes, losses=['EM', 'CE'], direction_loss='EM', device=spec['device'],
                  evaluation_view='original', update_objective_view='selected',
                  sample_results=str(artifact_path(task_root / 'sample_points.json')), elapsed_minutes=(time.perf_counter()-started)/60)
    base.atomic_write_json(artifact_path(task_root / 'task_result.json'), result)
    base.atomic_write_json(artifact_path(task_root / 'COMPLETED.json'), {'status': 'complete', **result})
    return result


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
    args, source_config = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=False)
    if args.plot['enabled']:
        source_plot = args.plot['config']
        args.plot['config'] = artifact_path(args.output_root / 'em_path_plot_config.yaml')
        shutil.copy2(source_plot, writable(args.plot['config']))
    payload = {**base.json_ready(vars(args)), 'source_config': str(source_config), 'command': argv,
               'generated_at': datetime.now().astimezone().isoformat(), 'direction_loss': 'EM',
               'ce_definition': 'original_view_cross_entropy',
               'evaluation_view': 'original', 'update_objective_view': 'selected', 'tf32': False, 'torch_version': str(torch.__version__),
               'optimizer': {'name': 'AdamW', 'betas': [0.9, 0.999], 'eps': 1e-8},
               'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (Path(__file__), Path(base.__file__), Path(plots.__file__))}}
    base.atomic_write_text(artifact_path(args.output_root / 'resolved_config.yaml'), yaml.safe_dump(payload, sort_keys=False))
    try:
        results = base.run_jobs(args,
            task_runner=partial(base.run_task_process, entrypoint=Path(__file__).resolve()),
            plot_runner=partial(base.run_task_plot_process, entrypoint=Path(plots.__file__).resolve()))
        summaries, curvature_summaries = [], []
        for seed in args.seeds:
            seed_summaries = []
            seed_curvatures = []
            for result in results:
                if result['seed'] == seed:
                    seed_summaries.extend(json.loads((artifact_path(artifact_scope(Path(result['sample_results']).parent) / 'results.json')).read_text()))
                    seed_curvatures.extend(json.loads((artifact_path(artifact_scope(Path(result['sample_results']).parent) / 'curvature_results.json')).read_text()))
            write_tables(args.output_root / 'summary' / 'by_seed' / f'seed_{seed}', 'results', seed_summaries)
            summaries.extend(seed_summaries)
            base.write_table_bundle(args.output_root / 'summary' / 'by_seed' / f'seed_{seed}', 'curvature_results', seed_curvatures)
            curvature_summaries.extend(seed_curvatures)
        write_tables(args.output_root / 'summary', 'results', summaries)
        write_tables(args.output_root / 'summary', 'average_results', average_seeds(summaries, args.seeds))
        base.write_table_bundle(args.output_root / 'summary', 'curvature_results', curvature_summaries)
        base.write_table_bundle(args.output_root / 'summary', 'average_curvature_results',
            [{**row, 'direction_loss': 'EM'} for row in base.average_seed_summaries(curvature_summaries, args.seeds)])
        base.atomic_write_json(artifact_path(args.output_root / 'task_results.json'), results)
        files = []
        if args.plot['enabled']:
            try:
                files = plots.generate_run_plots(args.output_root, args.plot['config'])
                base.atomic_write_json(artifact_path(args.output_root / 'PLOTS_COMPLETED.json'), {'figure_files': len(files)})
            except Exception as error:
                base.atomic_write_json(artifact_path(args.output_root / 'PLOTS_FAILED.json'), {'error': str(error)})
                raise
        partition_summaries(args.output_root)
        base.atomic_write_json(artifact_path(args.output_root / 'COMPLETED.json'),
            {'status': 'complete', 'tasks': len(results), 'expected_tasks': len(args.models)*len(args.datasets)*len(args.learning_rates)*len(args.selection_settings)*len(args.seeds),
             'figure_files': len(files), 'plot_status': 'complete' if args.plot['enabled'] else 'disabled'})
        print(f'[SUCCESS] EM path results: {args.output_root}', flush=True)
    except Exception as error:
        if not (artifact_path(args.output_root / 'FAILED.json')).exists():
            base.atomic_write_json(artifact_path(args.output_root / 'FAILED.json'), {'error': str(error)})
        raise


if __name__ == '__main__':
    main()
