#!/usr/bin/env python3
"""Rebuild experiment 14 summaries/plots from saved data, without model inference."""
from __future__ import annotations

from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path

from tqdm import tqdm
import yaml

evaluation = importlib.import_module('11_evaluate_tpt_em_path')
plots = importlib.import_module('11_plot_tpt_em_path')
base = evaluation.base
IDENTITY = ('model', 'dataset', 'seed', 'learning_rate', 'precision')


def snapshot_records(path):
    """Read one immutable byte snapshot; only an unfinished final JSON line may be omitted."""
    payload = path.read_bytes()
    rows, truncated = [], False
    if path.suffix == '.json':
        rows = json.loads(payload)
    else:
        lines = payload.splitlines(keepends=True)
        for index, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines)-1 or line.endswith(b'\n'):
                    raise ValueError(f'Corrupt JSONL record: {path}:{index+1}')
                truncated = True
    return rows, {'path': str(path), 'sha256': hashlib.sha256(payload).hexdigest(),
                  'bytes': len(payload), 'truncated_final_line': truncated}


def recover_original_measurements(points, curves):
    """Derive original-view records from explicit legacy original losses, never selected losses."""
    if any('evaluation_view' in row for row in points + curves):
        raise ValueError('Legacy recovery requires legacy records without evaluation_view')
    by_sample = defaultdict(list)
    for row in points:
        by_sample[row['sample_index']].append(row)
    recovered_points, recovered_curves = [], []
    for rows in by_sample.values():
        centers = [r for r in rows if r['point'] == 'center']
        if len(centers) != 1:
            raise ValueError('Legacy recovery requires exactly one center per sample')
        center = centers[0]
        for row in rows:
            result = {**row, 'evaluation_view': 'original', 'update_objective_view': 'selected'}
            for loss in ('EM', 'CE'):
                key = loss + '_loss'
                original = 'original_' + key
                if original not in row or original not in center:
                    raise ValueError('Legacy recovery requires saved original_EM_loss and original_CE_loss')
                if row['point_status'] == 'ok':
                    if not math.isclose(row[key]-center[key], row[key+'_change'], rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError('Legacy point change does not match center')
                    if not all(type(v) in (int, float) and math.isfinite(v) for v in (row[original], center[original])):
                        raise ValueError('Legacy recovery requires finite original losses')
                result[key] = row[original]
                result[key+'_change'] = row[original]-center[original] if row['point_status'] == 'ok' else None
            recovered_points.append(result)
    for row in curves:
        rows = by_sample[row['sample_index']]
        center = next(r for r in rows if r['point'] == 'center')
        h = row['step_size']
        pair = {r['point']: r for r in rows if r['probe_step_size'] == h}
        if set(pair) != {'probe_plus', 'probe_minus'}:
            raise ValueError('Legacy recovery requires complete paired probes')
        valid = all(r['point_status'] == 'ok' for r in pair.values())
        result = {**row, 'evaluation_view': 'original', 'update_objective_view': 'selected'}
        for loss in ('EM', 'CE'):
            if (row[loss+'_status'] == 'ok') != valid:
                raise ValueError('Legacy curvature status mismatch')
            key = loss + '_loss'
            # Validate the stored selected-view curvature before deriving a different quantity.
            if valid:
                zero, plus, minus = center[key], pair['probe_plus'][key], pair['probe_minus'][key]
                second = math.fsum([plus, minus, -2*zero])
                expected = dict(loss_zero=zero, loss_plus=plus, loss_minus=minus,
                                second_difference=second, curvature=second/h**2, slope=(plus-minus)/(2*h))
                if any(not math.isclose(row[loss+'_'+k], v, rel_tol=1e-9, abs_tol=1e-10) for k,v in expected.items()):
                    raise ValueError('Legacy curvature does not match paired point measurements')
            original = 'original_' + key
            zero, plus, minus = center[original], pair['probe_plus'][original], pair['probe_minus'][original]
            second = math.fsum([plus, minus, -2*zero]) if valid else None
            values = dict(loss_zero=zero, loss_plus=plus, loss_minus=minus, second_difference=second,
                          curvature=second/h**2 if valid else None, slope=(plus-minus)/(2*h) if valid else None)
            result.update({loss+'_'+k:v for k,v in values.items()})
        recovered_curves.append(result)
    return recovered_points, recovered_curves


def load_task(task, allow_partial=False, recover_legacy_original_view=False):
    task = Path(task).resolve()
    completed = (artifact_path(task/'COMPLETED.json')).is_file()
    if not completed and not allow_partial:
        raise ValueError(f'Task has no computation completion marker: {task}. Use --allow-partial for a labeled snapshot.')
    spec = json.loads((artifact_path(task/'task_config.json')).read_text())
    expected = None
    if completed:
        info = json.loads((artifact_path(task/'task_result.json')).read_text())
        expected = info['samples']
    elif (artifact_path(task/'worker.log')).is_file():
        for line in (artifact_path(task/'worker.log')).read_text().splitlines():
            if line.startswith(base.PROGRESS_PREFIX):
                event = json.loads(line[len(base.PROGRESS_PREFIX):])
                expected = event['total']
    if type(expected) is not int or expected < 1:
        raise ValueError(f'Cannot establish expected sample count from task_result or progress log: {task}')
    sources, collections = [], []
    for name in ('sample_points', 'sample_curvatures'):
        path = artifact_path(task/(name + ('.json' if completed and (artifact_path(task/(name+'.json'))).is_file() else '.jsonl')))
        rows, source = snapshot_records(path)
        if source['truncated_final_line'] and not allow_partial:
            raise ValueError('Truncated final record in completed task')
        sources.append(source)
        collections.append(rows)
    points, curves = collections
    if recover_legacy_original_view:
        if allow_partial or not completed:
            raise ValueError('Legacy recovery requires completed tasks and cannot use --allow-partial')
        points, curves = recover_original_measurements(points, curves)
    h_values = [float(h) for h in spec['args']['step_sizes']]
    expected_points = {('center', None), ('adamw', None)} | {(p, h) for h in h_values for p in ('probe_minus','probe_plus')}
    point_groups, curve_groups = defaultdict(list), defaultdict(list)
    sample_ids = {}
    for rows, groups in ((points, point_groups), (curves, curve_groups)):
        for row in rows:
            if row.get('evaluation_view') != 'original':
                raise ValueError('Original-view evaluation required; use --recover-legacy-original-view '
                                 'if legacy records contain saved original losses')
            if any(row[k] != (spec['args']['precision'] if k == 'precision' else spec[k]) for k in IDENTITY) or any(row[k] != v for k,v in spec['selection'].items()) or row['direction_loss'] != 'EM':
                raise ValueError('Task identity mismatch in saved records')
            index = row['sample_index']
            if type(index) is not int or index < 0 or index >= expected:
                raise ValueError('Invalid sample index')
            if index in sample_ids and sample_ids[index] != row['sample_id']:
                raise ValueError('Sample identity mismatch between records')
            sample_ids[index] = row['sample_id']
            groups[index].append(row)
    if len(set(sample_ids.values())) != len(sample_ids):
        raise ValueError('Duplicate sample identity')
    plots.normalize(points)  # Reject duplicate point identities and nonfinite valid changes.
    retained = []
    indices = sorted(set(point_groups) | set(curve_groups))
    if indices != list(range(len(indices))):
        raise ValueError('Missing sample index inside saved prefix')
    for index in indices:
        p, c = point_groups[index], curve_groups[index]
        point_grid = {(r['point'],r['probe_step_size']) for r in p}
        curve_grid = {r['step_size'] for r in c}
        if len(c) != len(curve_grid):
            raise ValueError('Duplicate curvature identity')
        if point_grid != expected_points or curve_grid != set(h_values):
            if allow_partial and not completed and index == indices[-1] and point_grid <= expected_points and curve_grid <= set(h_values):
                break  # A writer may have been interrupted during the final sample.
            raise ValueError('Incomplete sample/point/curvature grid')
        center = next(r for r in p if r['point'] == 'center')
        for row in p:
            if row['initial_correct'] != center['original_correct']:
                raise ValueError('Initial group does not match center prediction')
            if row['point_status'] == 'ok':
                for metric in evaluation.METRICS:
                    if not math.isclose(row[metric]-center[metric], row[metric+'_change'], rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError('Point change does not match center')
        for row in c:
            h = row['step_size']
            pair = {r['point']:r for r in p if r['probe_step_size'] == h}
            valid = all(r['point_status'] == 'ok' for r in pair.values())
            for loss in ('EM','CE'):
                if (row[loss+'_status'] == 'ok') != valid:
                    raise ValueError('Curvature status mismatch')
                if valid:
                    zero, plus, minus = center[loss+'_loss'], pair['probe_plus'][loss+'_loss'], pair['probe_minus'][loss+'_loss']
                    expected_values = {'loss_zero':zero, 'loss_plus':plus, 'loss_minus':minus,
                        'second_difference':math.fsum([plus,minus,-2*zero]),
                        'curvature':math.fsum([plus,minus,-2*zero])/h**2, 'slope':(plus-minus)/(2*h)}
                    if any(not math.isclose(row[loss+'_'+key],value,rel_tol=1e-9,abs_tol=1e-10) for key,value in expected_values.items()):
                        raise ValueError('Curvature does not match paired point measurements')
        retained.append(index)
    if not retained:
        raise ValueError('No complete paired samples')
    if not allow_partial and len(retained) != expected:
        raise ValueError('Completed task sample count mismatch')
    if completed and (len(retained) != expected or len(points) != info['record_count'] or len(curves) != info['curvature_record_count']):
        raise ValueError('Completed task record count mismatch')
    points = [r for i in retained for r in point_groups[i]]
    curves = [r for i in retained for r in curve_groups[i]]
    label_counts = dict(Counter(str(r['true_label']) for r in points if r['point']=='center' and 'true_label' in r))
    return dict(task=task, spec=spec, points=points, curves=curves, samples=len(retained),
                expected_samples=expected, computation_completed=completed, sources=sources,
                label_counts=label_counts, omitted_tail_samples=len(indices)-len(retained))


def write_snapshot(root, points, curves, seeds, note, plot_config, make_plots, metadata):
    root.mkdir(parents=True, exist_ok=True)
    marker = artifact_path(root/'POSTPROCESS_COMPLETED.json')
    marker.unlink(missing_ok=True)
    for name, rows in (('sample_points',points),('sample_curvatures',curves)):
        base.atomic_write_json(artifact_path(root/(name+'.json')),rows)
        base.write_csv(artifact_path(root/(name+'.csv')),rows)
    evaluation.write_statistics(root,points,curves,seeds,note)
    files = []
    if make_plots:
        config = plots.load_config(plot_config)
        config['population_note'] = metadata['plot_population_note']
        saved_config = artifact_path(root/'em_path_plot_config.yaml')
        base.atomic_write_text(saved_config,yaml.safe_dump(config,sort_keys=False))
        files = plots.generate_plots(saved_config,root/'plots',points)
    base.atomic_write_json(marker, {**metadata, 'generated_at':datetime.now().astimezone().isoformat(),
        'figure_files':len(files),'plot_status':'complete' if make_plots else 'disabled'})
    return files


def postprocess(task=None, run=None, allow_partial=False, config=None, make_plots=True,
                recover_legacy_original_view=False):
    scope = Path(task or run).resolve()
    settings = yaml.safe_load((artifact_path((scope.parent.parent if task else scope)/'resolved_config.yaml')).read_text())
    config = Path(config or (evaluation.ROOT/'configs/visualization/11_tpt_em_path.yaml'
                            if recover_legacy_original_view else settings['plot']['config']))
    tasks = [scope] if task else [artifact_scope(p.parent) for p in sorted(task_artifacts(scope, 'task_config.json'))]
    loaded = [load_task(path,allow_partial,recover_legacy_original_view) for path in tasks]
    if not loaded:
        raise ValueError('No saved tasks')
    if run:
        expected_tasks = {(m,d,s,float(lr),sel['selection_key']) for m in settings['models'] for d in settings['datasets']
            for s in settings['seeds'] for lr in settings['learning_rates'] for sel in settings['selection_settings']}
        actual_tasks = {(item['spec']['model'],item['spec']['dataset'],item['spec']['seed'],float(item['spec']['learning_rate']),item['spec']['selection']['selection_key']) for item in loaded}
        if not actual_tasks <= expected_tasks or len(actual_tasks) != len(loaded) or (not allow_partial and actual_tasks != expected_tasks):
            raise ValueError('Saved tasks do not match resolved configuration')
    all_points, all_curves, files = [], [], []
    with tqdm(total=len(loaded)+(0 if task else len(settings['seeds'])+1),desc='EM path summaries / plots',unit='scope',
              bar_format='{desc}: {n_fmt}/{total_fmt} | Used {elapsed} | Left {remaining}') as progress:
        for item in loaded:
            count, total = item['samples'],item['expected_samples']
            partial = allow_partial
            note = (f'**部分结果：{count} / {total} 张。按数据集顺序取得的前缀样本，不是随机子集，不能代表整个数据集。**'
                    if partial else f'完整任务：{count} 张。')
            if item['label_counts']:
                note += f" 覆盖 {len(item['label_counts'])} 个类别；全局标签计数：{json.dumps(item['label_counts'],sort_keys=True)}。"
            metadata = {key:item[key] for key in ('samples','expected_samples','computation_completed','sources','omitted_tail_samples','label_counts')}
            metadata.update(status='partial' if partial else 'complete',source_task=str(item['task']),
                plot_population_note=f'PARTIAL: {count:,} / {total:,} images; ordered prefix, not dataset-wide' if partial else '')
            root = item['task']/'partial_summary' if partial else item['task']
            if recover_legacy_original_view:
                root = (scope/'original_view_summary'/item['task'].relative_to(scope) if run
                        else item['task']/'original_view_summary')
                note += '\n\n原图恢复结果：使用旧记录中显式保存的 original_EM_loss / original_CE_loss，重新计算变化与方向曲率；未重跑模型、未修改原始记录。'
                metadata.update(recovery='legacy_saved_original_losses', evaluation_view='original',
                                curvature_source='recomputed_from_saved_original_point_losses')
            files.extend(write_snapshot(root,item['points'],item['curves'],settings['seeds'],note,config,make_plots,metadata))
            all_points.extend(item['points'])
            all_curves.extend(item['curves'])
            progress.update()
        if run:
            root = scope/'original_view_summary' if recover_legacy_original_view else scope/'partial_summary' if allow_partial else scope
            metadata = dict(status='partial' if allow_partial else 'complete', source_run=str(scope),
                saved_tasks=len(loaded),expected_tasks=len(expected_tasks),image_seed_observations=sum(i['samples'] for i in loaded),
                tasks=[{key:i[key] for key in ('samples','expected_samples','sources','label_counts')} for i in loaded],
                plot_population_note='PARTIAL: completed prefixes only; not dataset-wide' if allow_partial else '')
            if allow_partial and len(loaded)==1:
                metadata['plot_population_note']=f"PARTIAL: {loaded[0]['samples']:,} / {loaded[0]['expected_samples']:,} images; ordered prefix"
            note = ('**部分结果，仅汇总已保存的完整配对样本，不代表整个数据集；没有创建原始运行的 COMPLETED 标记。**' if allow_partial else '完整任务网格。')
            if recover_legacy_original_view:
                note += '\n\n原图恢复结果：使用旧记录中显式保存的原图 loss，重新计算变化与方向曲率；保留原始计算及失败标记。'
                metadata.update(recovery='legacy_saved_original_losses', evaluation_view='original',
                                curvature_source='recomputed_from_saved_original_point_losses')
            note += f" 已保存任务 {len(loaded)} / {len(expected_tasks)}，图像×seed 观测 {sum(i['samples'] for i in loaded)}。"
            note += '\n\n' + '\n'.join(f"- {i['spec']['dataset']} / seed {i['spec']['seed']}: {i['samples']} / {i['expected_samples']} 张；覆盖 {len(i['label_counts'])} 个类别，全局标签计数 {json.dumps(i['label_counts'],sort_keys=True)}。" for i in loaded)
            for seed in settings['seeds']:
                p = [r for r in all_points if r['seed']==seed]
                c = [r for r in all_curves if r['seed']==seed]
                if p:
                    files.extend(write_snapshot(root/f'seed_{seed}'/'summary',p,c,settings['seeds'],note,config,make_plots,metadata))
                progress.update()
            files.extend(write_snapshot(root/'summary',all_points,all_curves,settings['seeds'],note,config,make_plots,metadata))
            progress.update()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--task-dir',type=Path)
    inputs.add_argument('--run-dir',type=Path)
    parser.add_argument('--allow-partial',action='store_true',help='Explicitly publish labeled snapshots under partial_summary; never mark computation complete')
    parser.add_argument('--config',type=Path,help='Plot YAML; defaults to run snapshot')
    parser.add_argument('--no-plot',action='store_true')
    parser.add_argument('--recover-legacy-original-view',action='store_true',
        help='Recover completed legacy records using saved original losses; write only under original_view_summary')
    args = parser.parse_args()
    files = postprocess(args.task_dir,args.run_dir,args.allow_partial,args.config,not args.no_plot,
                        args.recover_legacy_original_view)
    scope = 'original_view_summary' if args.recover_legacy_original_view else 'partial_summary' if args.allow_partial else 'completed tasks'
    print(f'[SUCCESS] Summaries and {len(files)} figure files saved; scope={scope}')


if __name__ == '__main__':
    main()
