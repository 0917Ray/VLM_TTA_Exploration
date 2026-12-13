#!/usr/bin/env python3
"""Summarize only completed experiment 16 tasks without resuming an interrupted run."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
from importlib import import_module
import json
import math
from pathlib import Path
import statistics

import yaml

from artifact_paths import read_artifact, writable
from output_summaries import export_rows

experiment = import_module('13_evaluate_tpt_loss_functions')
plots = experiment.accuracy_plots
KEYS = (*plots.GROUP_KEYS, 'selection_count', 'loss_function', 'lambda_weight')
AVG_KEYS = (*KEYS, 'mask_p')


def averages(rows, seeds):
    """Aggregate only methods with every requested seed; never fill missing seeds."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(k) for k in AVG_KEYS)].append(row)
    output = []
    for identity, group in grouped.items():
        actual = [r['seed'] for r in group]
        if len(actual) != len(set(actual)):
            raise ValueError('Duplicate completed seed for one method')
        if set(actual) != set(seeds):
            continue
        group.sort(key=lambda row: seeds.index(row['seed']))
        row = dict(zip(AVG_KEYS, identity))
        if row['mask_p'] is None and all('mask_p' not in r for r in group):
            row.pop('mask_p', None)
        row.update(seeds=seeds, seed_count=len(seeds), samples_per_seed=[r['samples'] for r in group])
        for metric in ('zero_shot_top1', 'tpt_top1', 'top1_gain'):
            values = [r[metric] for r in group]
            row[metric + '_mean'] = statistics.mean(values)
            row[metric + '_seed_std'] = statistics.stdev(values) if len(values) > 1 else None
        output.append(row)
    return output


def field_value(mapping, key):
    if key in mapping:
        return mapping[key]
    if 'args' in mapping and isinstance(mapping['args'], dict) and key in mapping['args']:
        return mapping['args'][key]
    if key == 'selection_key':
        return 'default'
    if key == 'selection_count':
        return None
    if key == 'selection_criterion':
        return experiment.DEFAULT_SELECTION_CRITERION
    if key == 'mask_p':
        return None
    raise KeyError(key)


def method(row):
    label = plots.ALL_LOSS_LABELS[row['loss_function']]
    parts = []
    if row['lambda_weight'] is not None:
        parts.append(f"λ={row['lambda_weight']:g}")
    if row.get('mask_p') is not None and row['loss_function'] in experiment.DELTA_ENERGY2_LOSSES:
        parts.append(f"p={experiment.format_mask_p_percent(row['mask_p'])}")
    return label + (f" ({', '.join(parts)})" if parts else '')


def summarize(run, output, config_path=None):
    run, output = Path(run).resolve(), Path(output).resolve()
    config_file = read_artifact(run / 'resolved_config.yaml')
    plan_file = read_artifact(run / 'task_plan.json')
    config = yaml.safe_load(config_file.read_text())
    plan = json.loads(plan_file.read_text())
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if not plan:
        raise ValueError('Task plan is empty')
    source_hashes = {}
    def remember(path):
        source_hashes[str(path.relative_to(run))] = hashlib.sha256(path.read_bytes()).hexdigest()
    remember(config_file)
    remember(plan_file)
    statuses, rows, metric_rows, completed_results = [], [], [], []
    missing_task_plots = []
    for spec in plan:
        relative = Path(spec['task_root']).relative_to(config['output_root'])
        task = run / relative
        marker = read_artifact(task / 'COMPLETED.json')
        status = 'completed' if marker.is_file() else (
            'computed_without_completion' if read_artifact(task / 'task_result.json').is_file() else
            'failed_or_interrupted' if read_artifact(task / 'FAILED.json').is_file() else
            'started_without_completion' if read_artifact(task / 'task_config.json').is_file() else 'not_started')
        identity = {k: field_value(spec, k) for k in (*AVG_KEYS, 'seed')}
        if identity['mask_p'] is None and 'mask_p' not in spec and 'mask_p' not in spec.get('args', {}):
            identity.pop('mask_p', None)
        statuses.append({**identity, 'status': status, 'task': str(relative)})
        if status != 'completed':
            continue
        remember(marker)
        result = json.loads(marker.read_text())
        if any(field_value(result, k) != v for k, v in identity.items()):
            raise ValueError(f'Completion identity disagrees with plan: {task}')
        row = experiment.accuracy_row(result)
        counts = result['accuracy_transition_counts']
        samples = result['samples']
        if samples <= 0 or sum(counts.values()) != samples:
            raise ValueError(f'Invalid completed sample counts: {task}')
        for name, correct in (('zero_shot_top1', counts['correct_to_correct'] + counts['correct_to_wrong']),
                              ('tpt_top1', counts['correct_to_correct'] + counts['wrong_to_correct'])):
            if not math.isclose(row[name], correct / samples, abs_tol=1e-12):
                raise ValueError(f'Accuracy disagrees with saved transitions: {task}')
        table = read_artifact(task / 'results.json')
        remember(table)
        measured = [{'selection_key': identity['selection_key'],
                     'selection_count': identity['selection_count'],
                     'selection_criterion': identity['selection_criterion'],
                     **({'mask_p': identity['mask_p']} if 'mask_p' in identity else {}), **r}
                    for r in json.loads(table.read_text())]
        if len(measured) != 24 * len(spec['args']['metrics']):
            raise ValueError(f'Missing completed measurement rows: {task}')
        if any(any(field_value(r, k) != v for k, v in identity.items()) for r in measured):
            raise ValueError(f'Measurement identity disagrees with plan: {task}')
        if any(r['count'] != samples for r in measured if r['group'] == 'all'):
            raise ValueError(f'Measurement sample count disagrees with result: {task}')
        rows.append(row)
        completed_results.append(result)
        metric_rows.extend(measured)
        expected = 6 * len(spec['args']['metrics'])
        if any(len(list((task / 'plots' / ext).glob('*.' + ext))) != expected for ext in ('png', 'pdf')):
            missing_task_plots.append((task, relative))
    if not rows:
        raise ValueError('No completed tasks to summarize')
    output.mkdir(parents=True)
    sel_rows = sorted((experiment.selection_summary_row(r) for r in completed_results), key=experiment._accuracy_sort_key)
    rank_rows = experiment.ranking_correlation_rows(completed_results)
    export_rows(output / 'metrics/task_status', statuses)
    export_rows(output / 'metrics/accuracy_results', rows)
    writable(output / 'metrics/accuracy_results.md').write_text(
        experiment.format_accuracy_markdown(
            rows, complete=False, planned_total=len(plan),
            selection_rows=sel_rows, ranking_rows=rank_rows or None,
        ),
        encoding='utf-8',
    )
    export_rows(output / 'metrics/selection_summary', sel_rows)
    writable(output / 'metrics/selection_summary.md').write_text(
        experiment.format_selection_summary_markdown(
            sel_rows, rank_rows or None, complete=False, planned_total=len(plan),
        ),
        encoding='utf-8',
    )
    if rank_rows:
        export_rows(output / 'metrics/selection_ranking_correlation', rank_rows)
        writable(output / 'metrics/selection_ranking_correlation.md').write_text(
            experiment.format_ranking_correlation_markdown(rank_rows, complete=False),
            encoding='utf-8',
        )
    export_rows(output / 'metrics/results', metric_rows)
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[(row['dataset'], row['seed'])].append(row)
    saved_style = read_artifact(run / 'accuracy_plot_config.yaml')
    style = plots.load_config(config_path or (saved_style if saved_style.is_file() else plots.DEFAULT_CONFIG))
    # Eleven bars per group (two lambdas across four combined objectives) need room for complete formula labels.
    max_bars = max(sum(all(r[k] == row[k] for k in plots.GROUP_KEYS) for r in group)
                   for group in by_seed.values() for row in group)
    style['figure']['figsize'][0] = max(style['figure']['figsize'][0], 1.55 * max_bars)
    style['axis']['x_tick_rotation'] = 12 if max_bars > 7 else style['axis']['x_tick_rotation']
    figure_files = []
    for (dataset, seed), group in by_seed.items():
        scope = output / 'by_dataset' / dataset / f'seed_{seed}'
        export_rows(scope / 'metrics/accuracy_results', group)
        writable(scope / 'metrics/accuracy_results.md').write_text(
            experiment.format_accuracy_markdown(group, complete=False),
            encoding='utf-8',
        )
        averaged = averages(group, [seed])
        data = scope / 'metrics/average_accuracy_results.json'
        export_rows(data.with_suffix(''), averaged)
        writable(scope / 'metrics/average_accuracy_results.md').write_text(
            experiment.format_average_accuracy_markdown(averaged, complete=False),
            encoding='utf-8',
        )
        current = json.loads(json.dumps(style))
        current['text']['title'] = f'{dataset} | seed={seed} | completed methods only (partial run)'
        style_file = scope / 'plots/loss_accuracy/style.json'
        writable(style_file).write_text(json.dumps(current, indent=2) + '\n')
        figure_files.extend(plots.make_bundle(data, style_file, style_file.parent))
    paired = averages(rows, config['seeds'])
    export_rows(output / 'metrics/average_accuracy_results', paired)
    writable(output / 'metrics/average_accuracy_results.md').write_text(
        experiment.format_average_accuracy_markdown(paired, complete=False),
        encoding='utf-8',
    )
    if paired:
        scope = output / 'plots/loss_accuracy'
        style['text']['title'] = ''
        style_file = scope / 'style.json'
        writable(style_file).write_text(json.dumps(style, indent=2) + '\n')
        figure_files.extend(plots.make_bundle(output / 'metrics/average_accuracy_results.json', style_file, scope))
    # Cross-seed measurement aggregates require the complete configured seed set too.
    measured_groups = defaultdict(list)
    for row in metric_rows:
        measured_groups[tuple(row.get(k) for k in (*AVG_KEYS, 'metric', 'quantity', 'stage', 'group'))].append(row)
    full_rows = [row for group in measured_groups.values()
                 if len(group) == len(config['seeds']) and {r['seed'] for r in group} == set(config['seeds'])
                 for row in group]
    export_rows(output / 'metrics/average_results', experiment.average_seeds(full_rows, config['seeds']))
    for task, relative in missing_task_plots:
        figure_files.extend(experiment.base.plots.make_bundle(
            read_artifact(task / 'results.csv'), read_artifact(run / 'plot_config.yaml'),
            output / 'task_plots' / relative / 'plots', str(relative)))

    def _group_identity(rec):
        sel_p = (
            experiment.validate_mask_p_scalar(rec['mask_p'])
            if rec.get('selection_criterion') in experiment.DELTA_ENERGY2_SELECTION_CRITERIA and rec.get('mask_p') is not None
            else -1.0
        )
        return (*(rec[k] for k in plots.GROUP_KEYS), sel_p, rec['seed'])

    planned_groups = defaultdict(list)
    for status in statuses:
        planned_groups[_group_identity(status)].append(status)
    comparison_groups = defaultdict(list)
    for row in rows:
        comparison_groups[_group_identity(row)].append(row)
    comparison_rows = []
    lines = ['# 提前终止实验：已完成任务汇总', '',
             f'来源：`{run.name}`；计划 {len(plan)} 个任务，完成 {len(rows)} 个，未完成 {len(plan)-len(rows)} 个。',
             '仅采用任务 COMPLETED 标记和完整结果；不纳入中断任务的部分图像。整次运行仍为未完成。', '',
             '准确率单位为 %，差值单位为百分点。同表固定数据集、seed、视图选择规模、筛选凭据、模型、n、LR、tau；λ 单独成行。',
             '跨 seed 图仅汇总配置中 seed 全部完成的方法；缺失方法不记为 0，也不跨 seed 替补。', '',
             '## 已完成结果中的最高准确率', '',
             '下表在同一数据集、seed 内，从已完成的视图选择规模/筛选凭据/n/λ 中选取最高准确率；是已观察配置的描述，未平均不同配置。', '',
             '| 数据集 | seed | 视图规模 | 筛选凭据 | Loss | n | 最终准确率 (%) | 同组 entropy (%) | 差值 (pp) |',
             '| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for (dataset, seed), group in sorted(by_seed.items()):
        best = max(group, key=lambda row: row['tpt_top1'])
        baseline = next((r['tpt_top1'] for r in group if r['loss_function'] == 'entropy'
                         and all(r[k] == best[k] for k in plots.GROUP_KEYS)), None)
        baseline_text = 'n/a' if baseline is None else f'{baseline*100:.4f}'
        gain_text = 'n/a' if baseline is None else f'{(best["tpt_top1"]-baseline)*100:+.4f}'
        lines.append(f'| {dataset} | {seed} | {best["selection_key"]} | {best["selection_criterion"]} | {method(best)} | {best["n"]} | '
                     f'{best["tpt_top1"]*100:.4f} | {baseline_text} | {gain_text} |')
    lines += ['', '## 同数据集、同 seed、同视图规模、同筛选凭据、同 n 的方法比较', '']
    for identity, group in sorted(comparison_groups.items()):
        dataset, model, lr, tau, n, selection_key, selection_criterion, sel_p, seed = identity
        crit_disp = (
            f'{selection_criterion} (p={experiment.format_mask_p_percent(sel_p)})'
            if sel_p > 0 else selection_criterion
        )
        baseline = next((r['tpt_top1'] for r in group if r['loss_function'] == 'entropy'), None)
        if len({(r['samples'], r['zero_shot_top1']) for r in group}) != 1:
            raise ValueError('Unpaired sample counts or zero-shot baselines')
        ranked = sorted(group, key=lambda row: -row['tpt_top1'])
        missing = [s for s in planned_groups[identity] if s['status'] != 'completed']
        lines += [f'### {dataset} / seed {seed} / {selection_key} / selection={crit_disp} / n={n} / {model} / LR={lr:g} / τ={tau:g}', '',
                  f'已完成 {len(group)}/{len(planned_groups[identity])}；每任务 {group[0]["samples"]:,} 张图；'
                  f'zero-shot = {group[0]["zero_shot_top1"]*100:.4f}%。', '',
                  '| 排名 | Loss | 最终准确率 (%) | 相对 zero-shot (pp) | 相对 entropy (pp) |',
                  '| --- | --- | ---: | ---: | ---: |']
        for position, row in enumerate(ranked, 1):
            delta = None if baseline is None else (row['tpt_top1']-baseline)*100
            comparison_rows.append({**row, 'rank_in_completed_group': position,
                                    'tpt_top1_percent': row['tpt_top1']*100,
                                    'gain_over_zero_shot_pp': row['top1_gain']*100,
                                    'gain_over_entropy_pp': delta, 'completed_methods': len(group),
                                    'planned_methods': len(planned_groups[identity])})
            lines.append(f'| {position} | {method(row)} | {row["tpt_top1"]*100:.4f} | '
                         f'{row["top1_gain"]*100:+.4f} | ' + ('n/a' if delta is None else f'{delta:+.4f}') + ' |')
        if missing:
            lines += ['', '本组缺失：' + '、'.join(method(s) for s in missing) + '。']
        lines += ['']
    lines += ['## 跨 seed 比较（仅 seed 齐全的方法）', '',
              '| 数据集 | 视图规模 | 筛选凭据 | n | Loss | 均值 (%) | 样本标准差 (pp, ddof=1) | seeds |',
              '| --- | --- | --- | ---: | --- | ---: | ---: | --- |']
    for row in sorted(paired, key=lambda r: (r['dataset'], r['selection_key'], r['selection_criterion'], r['n'], -r['tpt_top1_mean'])):
        sd = row['tpt_top1_seed_std']
        lines.append(f'| {row["dataset"]} | {row["selection_key"]} | {row["selection_criterion"]} | {row["n"]} | {method(row)} | {row["tpt_top1_mean"]*100:.4f} | '
                     + ('n/a' if sd is None else f'{sd*100:.4f}') + f' | {row["seeds"]} |')
    lines += ['', '## 完成范围', '', '| 数据集 | 视图规模 | 筛选凭据 | seed | n | 完成/计划 |', '| --- | --- | --- | ---: | ---: | ---: |']
    for identity, group in sorted(planned_groups.items()):
        dataset, model, lr, tau, n, selection_key, selection_criterion, sel_p, seed = identity
        crit_disp = (
            f'{selection_criterion} (p={experiment.format_mask_p_percent(sel_p)})'
            if sel_p > 0 else selection_criterion
        )
        lines.append(f'| {dataset} ({model}, LR={lr:g}, τ={tau:g}) | {selection_key} | {crit_disp} | {seed} | {n} | '
                     f'{sum(s["status"]=="completed" for s in group)}/{len(group)} |')
    lines += ['', '## 文件索引', '',
              '- `metrics/accuracy_comparison.*`：各 seed 方法排名、相对 entropy / zero-shot 的差值。',
              '- `metrics/task_status.*`：所有计划任务状态；缺失任务明确列出。',
              '- `metrics/results.*`、`average_results.*`：已完成任务 Energy/Entropy 统计与 seed 齐全的汇总。',
              '- `by_dataset/<dataset>/seed_<seed>/plots/loss_accuracy/`：同 seed 准确率对比图及独立重绘包。',
              '- `plots/loss_accuracy/`：相同配置下、seed 齐全的方法准确率均值 ± 样本标准差。',
              '- 原任务的 `plots/` 保留 E₀/E₁/ΔE/H₀/H₁/ΔH 分组图；缺图时补在本目录 `task_plots/`。', '',
              '只对已完成配置进行描述性比较；缺失方法不能判定优劣，小幅准确率差异不能视为显著性结论。', '']
    export_rows(output / 'metrics/accuracy_comparison', comparison_rows)
    writable(output / 'reports/summary.md').write_text('\n'.join(lines), encoding='utf-8')
    unchanged = all(hashlib.sha256((run/path).read_bytes()).hexdigest() == digest
                    for path, digest in source_hashes.items())
    if not unchanged:
        raise RuntimeError('Source metadata or results changed during summarization')
    report = dict(status='partial', source_run=str(run), planned_tasks=len(plan), completed_tasks=len(rows),
                  unfinished_tasks=len(plan)-len(rows), paired_method_groups=len(paired),
                  comparison_groups=len(comparison_groups), new_figure_files=len(figure_files),
                  existing_task_figure_files=sum(12*len(s['args']['metrics']) for s in plan
                      if any(r['task'] == str(Path(s['task_root']).relative_to(config['output_root']))
                             and r['status']=='completed' for r in statuses)),
                  missing_task_plot_bundles=len(missing_task_plots), source_files_unchanged=unchanged,
                  source_sha256=source_hashes, source_run_completed_marker=read_artifact(run/'COMPLETED.json').is_file(),
                  generated_at=datetime.now().astimezone().isoformat())
    writable(output / 'metadata/PARTIAL_SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--config', type=Path, help='Accuracy plotting style YAML/JSON')
    args = parser.parse_args()
    output = args.output_dir or args.run_dir / 'partial_summary'
    report = summarize(args.run_dir, output, args.config)
    print(f'[SUCCESS] Partial summary: {report["completed_tasks"]}/{report["planned_tasks"]} tasks; '
          f'{report["new_figure_files"]} figure files; {output}')


if __name__ == '__main__':
    main()
