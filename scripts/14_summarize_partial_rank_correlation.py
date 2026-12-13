#!/usr/bin/env python3
"""Summarize completed tasks of an interrupted experiment 14 run in dataset -> model -> views -> seed order."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

exp14 = import_module('14_evaluate_entropy_energy_rank_correlation')

IDENTITY = ('dataset', 'model', 'views', 'tau', 'seed')
GROUP_KEYS = ('dataset', 'model', 'views', 'tau', 'metric', 'criterion_a', 'criterion_b', 'pair')
METRIC_NAMES = ('kendall_tau', 'spearman_rho')
METRIC_LABELS = {
    'kendall_tau': 'Kendall tau-b',
    'spearman_rho': 'Spearman rho',
}


def _field(mapping, key, default=None):
    if key in mapping:
        return mapping[key]
    if 'args' in mapping and key in mapping['args']:
        return mapping['args'][key]
    if default is not None:
        return default
    raise KeyError(key)


def _normalize_row(row):
    c_a = row.get('criterion_a', 'low_entropy')
    c_b = row.get('criterion_b', 'low_energy')
    return {
        'criterion_a': c_a,
        'criterion_b': c_b,
        'pair': row.get('pair', exp14.pair_key(c_a, c_b)),
        **row,
    }


def _fmt_num(val, digits=4):
    return 'n/a' if val is None else f'{val:.{digits}f}'


def _fmt_pm(mean, sd, digits=4):
    if mean is None:
        return 'n/a'
    if sd is None:
        return f'{mean:.{digits}f} (SD n/a)'
    return f'{mean:.{digits}f} ± {sd:.{digits}f}'


def _fmt_signed(val, digits=4):
    return 'n/a' if val is None else f'{val:+.{digits}f}'


def aggregate_seed_groups(rows, expected_seeds, *, require_full_seeds):
    """Aggregate per-seed metric rows across seeds without mixing settings or filling missing seeds."""
    grouped = defaultdict(list)
    for row in rows:
        norm = _normalize_row(row)
        grouped[tuple(norm[k] for k in GROUP_KEYS)].append(norm)
    output = []
    expected_set = set(expected_seeds)
    for identity, group in grouped.items():
        actual_seeds = [r['seed'] for r in group]
        if len(actual_seeds) != len(set(actual_seeds)):
            raise ValueError(f'Duplicate completed seed in group {identity}')
        if not set(actual_seeds) <= expected_set:
            raise ValueError(f'Unexpected seed outside configured seeds in group {identity}')
        is_full = len(group) == len(expected_seeds) and set(actual_seeds) == expected_set
        if require_full_seeds and not is_full:
            continue
        ordered = sorted(group, key=lambda r: expected_seeds.index(r['seed']))
        seeds_present = [r['seed'] for r in ordered]
        missing_seeds = [s for s in expected_seeds if s not in set(seeds_present)]
        result = dict(zip(GROUP_KEYS, identity))
        if not require_full_seeds:
            result['seed_completeness'] = 'full' if is_full else 'partial'
        result.update(
            seeds=seeds_present,
            seed_count=len(seeds_present),
            expected_seed_count=len(expected_seeds),
        )
        if not require_full_seeds:
            result['missing_seeds'] = missing_seeds
        result.update(
            image_counts=[r['count'] for r in ordered],
            valid_counts=[r['valid_count'] for r in ordered],
            seed_std_ddof=1,
        )
        for stat_key in ('mean', 'std'):
            values = [r[stat_key] for r in ordered if r[stat_key] is not None]
            result[stat_key + '_valid_seed_count'] = len(values)
            result[stat_key + '_across_seeds'] = statistics.mean(values) if values else None
            result[stat_key + '_seed_std'] = statistics.stdev(values) if len(values) > 1 else None
        output.append(result)
    return output


def _paired_chart_rows(avg_rows, *, group_fn, group_col, ordered_models, target_pair=None):
    """Keep only groups whose full-seed model set is complete for grouped bar plotting (single pair)."""
    if not avg_rows:
        return [], []
    if target_pair is None:
        pairs = list(dict.fromkeys(r['pair'] for r in avg_rows))
        target_pair = pairs[0]
    filtered = [r for r in avg_rows if r['pair'] == target_pair]
    if not filtered:
        return [], []
    present_models = [m for m in ordered_models if any(r['model'] == m for r in filtered)]
    if not present_models:
        return [], []
    by_metric_group = defaultdict(dict)
    for row in filtered:
        by_metric_group[(row['metric'], group_fn(row))][row['model']] = row
    valid_groups_per_metric = defaultdict(set)
    dropped = []
    for (metric, g_label), model_map in by_metric_group.items():
        if set(model_map) == set(present_models):
            valid_groups_per_metric[metric].add(g_label)
        else:
            dropped.append((metric, g_label, sorted(model_map)))
    common_groups = (
        set.intersection(*(valid_groups_per_metric[m] for m in METRIC_NAMES if m in valid_groups_per_metric))
        if valid_groups_per_metric else set()
    )
    chart_rows = []
    for row in filtered:
        g_label = group_fn(row)
        if g_label in common_groups and row['model'] in present_models:
            chart_rows.append({
                group_col: g_label,
                'dataset': row['dataset'],
                'model': row['model'],
                'views': row['views'],
                'tau': row['tau'],
                'pair': row['pair'],
                'metric': row['metric'],
                'seeds': row['seeds'],
                'seed_count': row['seed_count'],
                'expected_seed_count': row['expected_seed_count'],
                'mean_across_seeds': row['mean_across_seeds'],
                'mean_seed_std': row['mean_seed_std'],
                'std_across_seeds': row['std_across_seeds'],
                'std_seed_std': row['std_seed_std'],
            })
    return chart_rows, dropped


def _build_views_report(views_val, config, criteria, statuses, rows, full_avg, avail_avg, has_plots):
    datasets = config['datasets']
    models = config['models']
    seeds = config['seeds']
    tau = config['tau']
    n_val = config.get('n', 1)
    pairs = exp14.criterion_pairs(criteria)
    completed_count = sum(s['status'] == 'completed' for s in statuses)
    partial_combos = [r for r in avail_avg if r['seed_completeness'] == 'partial']

    lines = [
        f'# Views = {views_val} 已完成任务汇总（提前终止运行）',
        '',
        f'- 来源运行：`{Path(config["output_root"]).name}`（固定 `views = {views_val}`，`tau = {tau:g}`，`n = {n_val}`，筛选准则 `{criteria}`，配置 seeds = `{seeds}`）',
        f'- 任务进度：计划 **{len(statuses)}** 个任务，已完成 **{completed_count}** 个，未完成 **{len(statuses) - completed_count}** 个。',
        '- 总结顺序：先数据集，再模型，再随机种子，最后跨随机种子平均。',
        '',
        '## 1. 各数据集与模型完成情况',
        '',
        '| 数据集 | 模型 | 已完成 seeds | 缺失 seeds | 完成/计划 | 状态说明 |',
        '| --- | --- | --- | --- | ---: | --- |',
    ]
    status_by_combo = defaultdict(list)
    for s in statuses:
        status_by_combo[(s['dataset'], s['model'])].append(s)
    for dataset in datasets:
        for model in models:
            group = status_by_combo[(dataset, model)]
            if not group:
                continue
            done_seeds = [s['seed'] for s in group if s['status'] == 'completed']
            miss_items = [f"{s['seed']} ({s['status']})" for s in group if s['status'] != 'completed']
            note = '全部 seed 已完成' if len(done_seeds) == len(group) else ('部分 seed 已完成' if done_seeds else '尚无完成任务')
            lines.append(
                f'| {dataset} | {model} | {done_seeds if done_seeds else "—"} | '
                f'{", ".join(miss_items) if miss_items else "—"} | {len(done_seeds)}/{len(group)} | {note} |'
            )

    lines += [
        '',
        f'## 2. 跨 seed 汇总（仅全部 {len(seeds)} 个 seed 齐备的组合）',
        '',
    ]
    if full_avg:
        avg_lookup = {(r['dataset'], r['model'], r['metric'], r['criterion_a'], r['criterion_b']): r for r in full_avg}
        for metric in METRIC_NAMES:
            lines += [
                f'### {METRIC_LABELS[metric]} (`{metric}`)',
                '',
                '| 数据集 | 模型 | 筛选准则配对 | 有效/总原图数 | 跨 seed 均值 ± 样本 SD | 图间总体 SD 均值 ± 样本 SD | seeds |',
                '| --- | --- | --- | ---: | ---: | ---: | --- |',
            ]
            for dataset in datasets:
                for model in models:
                    for ca, cb in pairs:
                        r = avg_lookup.get((dataset, model, metric, ca, cb))
                        if not r:
                            continue
                        lbl = f'{exp14.criterion_label(ca)} vs {exp14.criterion_label(cb)}'
                        lines.append(
                            f'| {dataset} | {model} | {lbl} | {r["valid_counts"][0]:,} / {r["image_counts"][0]:,} | '
                            f'{_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} | '
                            f'{_fmt_pm(r["std_across_seeds"], r["std_seed_std"])} | {r["seeds"]} |'
                        )
            lines.append('')
    else:
        lines += ['当前 `views` 下暂无全部配置 seed 齐备的组合。', '']

    if partial_combos:
        lines += [
            '## 3. 部分 seed 完成的组合（仅供参考，未混入上方完整跨 seed 表）',
            '',
            '| 数据集 | 模型 | 筛选准则配对 | 指标 | 已完成 seeds | 缺失 seeds | 已完成 seed 均值 ± 样本 SD |',
            '| --- | --- | --- | --- | --- | --- | ---: |',
        ]
        for r in partial_combos:
            lbl = f'{exp14.criterion_label(r["criterion_a"])} vs {exp14.criterion_label(r["criterion_b"])}'
            lines.append(
                f'| {r["dataset"]} | {r["model"]} | {lbl} | {r["metric"]} | '
                f'{r["seeds"]} ({r["seed_count"]}/{r["expected_seed_count"]}) | '
                f'{r["missing_seeds"]} | {_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} |'
            )
        lines.append('')

    sec_num = 4 if partial_combos else 3
    lines += [
        f'## {sec_num}. 单任务（逐 seed）明细',
        '',
        '| 数据集 | 模型 | seed | 筛选准则配对 | 有效/总原图数 | Kendall tau-b (mean ± img SD) | Spearman rho (mean ± img SD) |',
        '| --- | --- | ---: | --- | ---: | ---: | ---: |',
    ]
    by_task = defaultdict(dict)
    for r in rows:
        by_task[(r['dataset'], r['model'], r['seed'], r['criterion_a'], r['criterion_b'])][r['metric']] = r
    for dataset in datasets:
        for model in models:
            for seed in seeds:
                for ca, cb in pairs:
                    pair_map = by_task.get((dataset, model, seed, ca, cb))
                    if not pair_map:
                        continue
                    kt, sr = pair_map['kendall_tau'], pair_map['spearman_rho']
                    lbl = f'{exp14.criterion_label(ca)} vs {exp14.criterion_label(cb)}'
                    lines.append(
                        f'| {dataset} | {model} | {seed} | {lbl} | {kt["valid_count"]:,} / {kt["count"]:,} | '
                        f'{_fmt_num(kt["mean"])} ± {_fmt_num(kt["std"])} | {_fmt_num(sr["mean"])} ± {_fmt_num(sr["std"])} |'
                    )
    lines.append('')
    return '\n'.join(lines)


def _build_dataset_report(dataset, config, criteria, statuses, rows, full_avg, avail_avg, has_plots):
    views_list = config['views']
    models = config['models']
    seeds = config['seeds']
    tau = config['tau']
    n_val = config.get('n', 1)
    pairs = exp14.criterion_pairs(criteria)
    completed_count = sum(s['status'] == 'completed' for s in statuses)
    all_done = completed_count == len(statuses)
    partial_combos = [r for r in avail_avg if r['seed_completeness'] == 'partial']

    lines = [
        f'# 数据集 `{dataset}` 已完成任务汇总（提前终止运行）',
        '',
        f'- 来源运行：`{Path(config["output_root"]).name}`（固定数据集 `{dataset}`，`tau = {tau:g}`，`n = {n_val}`，筛选准则 `{criteria}`，配置 seeds = `{seeds}`）',
        f'- 数据集任务进度：计划 **{len(statuses)}** 个任务，已完成 **{completed_count}** 个，未完成 **{len(statuses) - completed_count}** 个'
        + ('（**本数据集计划任务已 100% 全部完成**）。' if all_done else '（**本数据集存在未完成任务**）。'),
        '- 总结顺序：先模型，再增广样本数 (`views`)，再随机种子 (`seed`)，最后跨随机种子平均。',
        '',
        '## 1. 各模型与 Views 数完成情况',
        '',
        '| 模型 | views | 已完成 seeds | 缺失 seeds | 完成/计划 | 状态说明 |',
        '| --- | ---: | --- | --- | ---: | --- |',
    ]
    status_by_combo = defaultdict(list)
    for s in statuses:
        status_by_combo[(s['model'], s['views'])].append(s)
    for model in models:
        for v in views_list:
            group = status_by_combo[(model, v)]
            if not group:
                continue
            done_seeds = [s['seed'] for s in group if s['status'] == 'completed']
            miss_items = [f"{s['seed']} ({s['status']})" for s in group if s['status'] != 'completed']
            note = '全部 seed 已完成' if len(done_seeds) == len(group) else ('部分 seed 已完成' if done_seeds else '尚无完成任务')
            lines.append(
                f'| {model} | {v} | {done_seeds if done_seeds else "—"} | '
                f'{", ".join(miss_items) if miss_items else "—"} | {len(done_seeds)}/{len(group)} | {note} |'
            )

    lines += [
        '',
        f'## 2. 跨 seed 汇总（按 模型 → Views 数 排序，仅全部 {len(seeds)} 个 seed 齐备）',
        '',
    ]
    if full_avg:
        avg_lookup = {(r['model'], r['views'], r['metric'], r['criterion_a'], r['criterion_b']): r for r in full_avg}
        for metric in METRIC_NAMES:
            lines += [
                f'### {METRIC_LABELS[metric]} (`{metric}`)',
                '',
                '| 模型 | views | 筛选准则配对 | 跨 seed 均值 ± 样本 SD | 图间总体 SD 均值 ± 样本 SD | seeds |',
                '| --- | ---: | --- | ---: | ---: | --- |',
            ]
            for model in models:
                for v in views_list:
                    for ca, cb in pairs:
                        r = avg_lookup.get((model, v, metric, ca, cb))
                        if not r:
                            continue
                        lbl = f'{exp14.criterion_label(ca)} vs {exp14.criterion_label(cb)}'
                        lines.append(
                            f'| {model} | {v} | {lbl} | {_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} | '
                            f'{_fmt_pm(r["std_across_seeds"], r["std_seed_std"])} | {r["seeds"]} |'
                        )
            lines.append('')
    else:
        lines += ['当前数据集暂无全部配置 seed 齐备的组合。', '']

    if partial_combos:
        lines += [
            '## 3. 部分 seed 完成的组合（仅供参考，未混入上方完整跨 seed 表）',
            '',
            '| 模型 | views | 筛选准则配对 | 指标 | 已完成 seeds | 缺失 seeds | 已完成 seed 均值 ± 样本 SD |',
            '| --- | ---: | --- | --- | --- | --- | ---: |',
        ]
        for r in partial_combos:
            lbl = f'{exp14.criterion_label(r["criterion_a"])} vs {exp14.criterion_label(r["criterion_b"])}'
            lines.append(
                f'| {r["model"]} | {r["views"]} | {lbl} | {r["metric"]} | '
                f'{r["seeds"]} ({r["seed_count"]}/{r["expected_seed_count"]}) | '
                f'{r["missing_seeds"]} | {_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} |'
            )
        lines.append('')

    sec_num = 4 if partial_combos else 3
    lines += [
        f'## {sec_num}. 单任务（逐 seed）明细（按 模型 → Views → Seed 排序）',
        '',
        '| 模型 | views | seed | 筛选准则配对 | 有效/总原图数 | Kendall tau-b (mean ± img SD) | Spearman rho (mean ± img SD) |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: |',
    ]
    by_task = defaultdict(dict)
    for r in rows:
        by_task[(r['model'], r['views'], r['seed'], r['criterion_a'], r['criterion_b'])][r['metric']] = r
    for model in models:
        for v in views_list:
            for seed in seeds:
                for ca, cb in pairs:
                    pair_map = by_task.get((model, v, seed, ca, cb))
                    if not pair_map:
                        continue
                    kt, sr = pair_map['kendall_tau'], pair_map['spearman_rho']
                    lbl = f'{exp14.criterion_label(ca)} vs {exp14.criterion_label(cb)}'
                    lines.append(
                        f'| {model} | {v} | {seed} | {lbl} | {kt["valid_count"]:,} / {kt["count"]:,} | '
                        f'{_fmt_num(kt["mean"])} ± {_fmt_num(kt["std"])} | {_fmt_num(sr["mean"])} ± {_fmt_num(sr["std"])} |'
                    )
    lines.append('')
    return '\n'.join(lines)


def _build_master_report(run, config, criteria, references, statuses, rows, full_avg, avail_avg,
                         avg_matrix_rows, views_scopes, dataset_scopes, has_matrix_plots, has_ref_plots):
    datasets = config['datasets']
    views_list = config['views']
    models = config['models']
    seeds = config['seeds']
    tau = config['tau']
    n_values = exp14.required_n_values(criteria)
    completed_tasks = sum(s['status'] == 'completed' for s in statuses)
    status_counts = Counter(s['status'] for s in statuses)

    header = [
        '# 实验 14 提前终止汇总报告（顺序：数据集 → 模型 → 增广样本数 → 随机种子 → 跨种子平均）',
        '',
        f'- 来源运行：`{run.name}`（完整路径：`{run}`）',
        f'- 总体进度：计划 **{len(statuses)}** 个任务，已完成 **{completed_tasks}** 个，未完成 **{len(statuses) - completed_tasks}** 个'
        f'（`failed_or_interrupted`: {status_counts.get("failed_or_interrupted", 0)}, '
        f'`computed_without_completion`: {status_counts.get("computed_without_completion", 0)}, '
        f'`started_without_completion`: {status_counts.get("started_without_completion", 0)}, '
        f'`not_started`: {status_counts.get("not_started", 0)}）。',
        f'- 筛选准则：`{criteria}`，`tau = {tau:g}`，`n = {n_values}`。',
        '- 完整性原则：仅采纳具备任务级 `metadata/COMPLETED.json` 的完整任务，绝不读取中断任务的部分 `view_metrics.jsonl`。',
        '',
    ]
    body = exp14.render_summary_markdown(
        title='已完成任务分层结果与跨随机种子平均',
        datasets=datasets,
        models=models,
        views_list=views_list,
        seeds=seeds,
        selection_criteria=criteria,
        tau=tau,
        n_values=n_values,
        per_seed_rows=rows,
        avg_rows=full_avg,
        avg_matrix_rows=avg_matrix_rows,
        plot_rel_prefix='../plots_correlation_matrix',
        ref_plot_rel_prefix='../plots_reference_correlations',
        references=references,
        has_plots=has_matrix_plots,
        has_ref_plots=has_ref_plots,
        single_scope=len({(r['dataset'], r['model'], r['views']) for r in full_avg}) == 1,
    )
    partial_combos = [r for r in avail_avg if r['seed_completeness'] == 'partial']
    extra = []
    if partial_combos:
        extra += [
            '',
            '## 3. 部分 seed 完成的组合（仅供参考，未混入完整跨 seed 平均）',
            '',
            '| 数据集 | 模型 | views | 筛选准则配对 | 指标 | 已完成 seeds | 缺失 seeds | 已完成 seed 均值 ± SD |',
            '| --- | --- | ---: | --- | --- | --- | --- | ---: |',
        ]
        for r in partial_combos:
            lbl = f'{exp14.criterion_label(r["criterion_a"])} vs {exp14.criterion_label(r["criterion_b"])}'
            extra.append(
                f'| {r["dataset"]} | {r["model"]} | {r["views"]} | {lbl} | {r["metric"]} | '
                f'{r["seeds"]} ({r["seed_count"]}/{r["expected_seed_count"]}) | '
                f'{r["missing_seeds"]} | {_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} |'
            )
    return '\n'.join(header) + '\n' + body + '\n' + '\n'.join(extra) + '\n'


def summarize(run_dir, output_dir=None, *, plot=True, plot_config=None, matrix_plot_config=None):
    run = Path(run_dir).resolve()
    output = Path(output_dir).resolve() if output_dir is not None else (run / 'partial_summary')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')

    config_file = read_artifact(run / 'resolved_config.yaml')
    plan_file = read_artifact(run / 'task_plan.json')
    if not config_file.is_file() or not plan_file.is_file():
        raise FileNotFoundError(f'Missing resolved_config.yaml or task_plan.json in {run}')
    config = yaml.safe_load(config_file.read_text(encoding='utf-8'))
    plan = json.loads(plan_file.read_text(encoding='utf-8'))
    if not plan:
        raise ValueError('Task plan is empty')

    source_hashes = {}

    def remember(path):
        source_hashes[str(path.relative_to(run))] = hashlib.sha256(path.read_bytes()).hexdigest()

    remember(config_file)
    remember(plan_file)

    configured_output_root = Path(config['output_root'])
    datasets = config['datasets']
    views_list = config['views']
    models = config['models']
    seeds = config['seeds']
    raw_criteria = list(config.get('selection_criteria') or ['low_entropy', 'low_energy'])
    cfg_n = config.get('n', 1)
    cfg_mask_p = config.get('mask_p', 0.1)
    criteria = exp14.resolve_selection_criteria(raw_criteria, n=cfg_n, mask_p=cfg_mask_p)
    expected_pairs = exp14.criterion_pairs(criteria)

    statuses = []
    completed_rows = []
    dataset_sample_counts = {}
    missing_task_plots = []

    for spec in plan:
        relative = Path(spec['task_root']).relative_to(configured_output_root)
        task = run / relative
        marker = read_artifact(task / 'COMPLETED.json')
        result_file = read_artifact(task / 'task_result.json')
        failed_file = read_artifact(task / 'FAILED.json')
        cfg_file = read_artifact(task / 'task_config.json')
        status = (
            'completed' if marker.is_file() else
            'computed_without_completion' if result_file.is_file() else
            'failed_or_interrupted' if failed_file.is_file() else
            'started_without_completion' if cfg_file.is_file() else
            'not_started'
        )
        identity = {k: _field(spec, k) for k in IDENTITY}
        status_row = {**identity, 'status': status, 'samples': None, 'task': str(relative)}
        if status != 'completed':
            statuses.append(status_row)
            continue

        if not result_file.is_file():
            raise ValueError(f'Completed task missing task_result.json: {task}')
        table_file = read_artifact(task / 'results.json')
        if not table_file.is_file():
            raise ValueError(f'Completed task missing metrics/results.json: {task}')

        remember(marker)
        remember(result_file)
        remember(table_file)

        task_result = json.loads(result_file.read_text(encoding='utf-8'))
        if any(_field(task_result, k) != v for k, v in identity.items()):
            raise ValueError(f'Task result identity disagrees with plan: {task}')
        samples = task_result.get('samples')
        if type(samples) is not int or samples <= 0:
            raise ValueError(f'Invalid sample count in completed task: {task}')
        prev_samples = dataset_sample_counts.setdefault(identity['dataset'], samples)
        if prev_samples != samples:
            raise ValueError(f'Inconsistent sample count across tasks for dataset {identity["dataset"]}')
        status_row['samples'] = samples
        statuses.append(status_row)

        raw_measured_rows = json.loads(table_file.read_text(encoding='utf-8'))
        measured_rows = [_normalize_row(r) for r in raw_measured_rows]
        expected_row_count = len(METRIC_NAMES) * len(expected_pairs)
        if len(measured_rows) != expected_row_count or {r.get('metric') for r in measured_rows} != set(METRIC_NAMES):
            raise ValueError(f'Unexpected metric rows in {table_file}')
        if 'statistics' in task_result and task_result['statistics'] != raw_measured_rows:
            raise ValueError(f'task_result statistics disagree with metrics/results.json: {task}')
        for r in measured_rows:
            if any(r.get(k) != v for k, v in identity.items()):
                raise ValueError(f'Metric row identity disagrees with plan: {task}')
            if r['count'] != samples or r['valid_count'] + r['invalid_count'] != samples or r['valid_count'] < 0:
                raise ValueError(f'Invalid sample/valid counts in metric row: {task}')
            if r['valid_count'] == 0:
                if r['mean'] is not None or r['std'] is not None:
                    raise ValueError(f'Expected null mean/std when valid_count==0: {task}')
            else:
                if (type(r['mean']) not in (int, float) or not math.isfinite(r['mean']) or
                        not -1.000000001 <= r['mean'] <= 1.000000001):
                    raise ValueError(f'Out-of-range mean in {task}')
                if type(r['std']) not in (int, float) or not math.isfinite(r['std']) or r['std'] < 0:
                    raise ValueError(f'Invalid std in {task}')
        completed_rows.extend(measured_rows)

        if config.get('plot', {}).get('enabled', False):
            dist_dir = (task / 'plots/distributions') if (task / 'plots/distributions').is_dir() else (task / 'plots')
            if any(len(list((dist_dir / ext).glob('*.' + ext))) != expected_row_count for ext in ('png', 'pdf')):
                missing_task_plots.append((task, relative, spec))

    if not completed_rows:
        raise ValueError('No completed tasks to summarize')

    completed_rows = exp14.sort_rows(completed_rows, datasets, models, views_list, seeds, criteria)
    statuses.sort(key=lambda s: (
        datasets.index(s['dataset']),
        models.index(s['model']),
        views_list.index(s['views']),
        seeds.index(s['seed']),
    ))

    summary_plotter = import_module('14_plot_rank_correlation_summary') if plot else None
    matrix_plotter = import_module('14_plot_correlation_matrix') if plot else None
    reference_plotter = import_module('14_plot_reference_correlations') if plot else None
    task_plotter = import_module('14_plot_entropy_energy_rank_correlation') if (plot and missing_task_plots) else None
    if summary_plotter is not None and plot_config is not None:
        summary_plotter.load_config(plot_config)
    if matrix_plotter is not None and matrix_plot_config is not None:
        matrix_plotter.load_config(matrix_plot_config)

    output.mkdir(parents=True, exist_ok=False)
    figure_files = []

    full_avg = exp14.sort_avg_rows(
        aggregate_seed_groups(completed_rows, seeds, require_full_seeds=True),
        datasets, models, views_list, criteria,
    )
    avail_avg = exp14.sort_avg_rows(
        aggregate_seed_groups(completed_rows, seeds, require_full_seeds=False),
        datasets, models, views_list, criteria,
    )

    avg_matrix_rows = []
    for ds in datasets:
        for mdl in models:
            for v in views_list:
                combo = [r for r in full_avg if r['dataset'] == ds and r['model'] == mdl and r['views'] == v]
                if not combo:
                    continue
                c_id = f'{ds}__{exp14.shared.slugify(mdl)}__views_{v}'
                c_title = f'{ds} | {mdl} | views={v} | mean over {len(seeds)} seeds'
                avg_matrix_rows.extend(exp14.build_matrix_rows(
                    combo, criteria, is_average=True,
                    scope_id=c_id, scope_title=c_title,
                    seed_label=f'mean({len(seeds)} seeds)',
                ))

    export_rows(output / 'metrics/task_status', statuses)
    export_rows(output / 'metrics/results', completed_rows)
    export_rows(output / 'metrics/average_results', full_avg)
    export_rows(output / 'metrics/available_seed_averages', avail_avg)
    if avg_matrix_rows:
        export_rows(output / 'metrics/average_matrix_results', avg_matrix_rows)

    references = exp14.active_reference_criteria(criteria, config.get('reference_criteria'))
    for ref in references:
        export_rows(output / f'metrics/vs_{ref}_results',
                    exp14.extract_reference_rows(completed_rows, criteria, ref, is_average=False))
        export_rows(output / f'metrics/vs_{ref}_average_results',
                    exp14.extract_reference_rows(full_avg, criteria, ref, is_average=True))

    has_matrix_plots = False
    if matrix_plotter is not None and avg_matrix_rows:
        figs = matrix_plotter.make_bundle(
            avg_matrix_rows,
            output / 'plots_correlation_matrix',
            overview_title='Cross-Seed Mean Rank Correlation Matrix (Completed Full-Seed Combinations)',
            source=str((output / 'metrics/average_matrix_results.csv').resolve()),
            config_path=matrix_plot_config,
        )
        figure_files.extend(str(Path('plots_correlation_matrix') / f) for f in figs)
        has_matrix_plots = True

    has_ref_plots = False
    ref_plot_rows = exp14.build_reference_plot_rows(full_avg, criteria, references, seeds) if (references and full_avg) else []
    if reference_plotter is not None and ref_plot_rows:
        figs = reference_plotter.make_bundle(
            ref_plot_rows,
            output / 'plots_reference_correlations',
            source=str((output / 'metrics/average_results.csv').resolve()),
        )
        figure_files.extend(str(Path('plots_reference_correlations') / f) for f in figs)
        has_ref_plots = True

    if summary_plotter is not None:
        root_chart_rows, _ = _paired_chart_rows(
            full_avg,
            group_fn=lambda r: f"{r['dataset']}\n(views={r['views']})",
            group_col='group_label',
            ordered_models=models,
        )
        if root_chart_rows:
            figs = summary_plotter.make_bundle(
                root_chart_rows,
                output / 'plots',
                title=f'{run.name} | Completed full-seed ({len(seeds)}/{len(seeds)}) combinations (partial run)',
                xlabel='Dataset and view-set size',
                group_column='group_label',
                series_column='model',
                filename_suffix='_overall_comparison',
                source=str((output / 'metrics/average_results.csv').resolve()),
                config_path=plot_config,
            )
            figure_files.extend(str(Path('plots') / f) for f in figs)

    # 1. Per-views summaries
    views_scopes = {}
    for v in views_list:
        v_statuses = [s for s in statuses if s['views'] == v]
        v_rows = [r for r in completed_rows if r['views'] == v]
        if not v_rows:
            continue
        scope = output / 'by_views' / f'views_{v}'
        v_full = [r for r in full_avg if r['views'] == v]
        v_avail = [r for r in avail_avg if r['views'] == v]
        export_rows(scope / 'metrics/task_status', v_statuses)
        export_rows(scope / 'metrics/results', v_rows)
        export_rows(scope / 'metrics/average_results', v_full)
        export_rows(scope / 'metrics/available_seed_averages', v_avail)

        v_has_plots = False
        if summary_plotter is not None:
            v_chart_rows, _ = _paired_chart_rows(
                v_full,
                group_fn=lambda r: r['dataset'],
                group_col='dataset',
                ordered_models=models,
            )
            if v_chart_rows:
                figs = summary_plotter.make_bundle(
                    v_chart_rows,
                    scope / 'plots',
                    title=f'views = {v} | Full-seed ({len(seeds)}/{len(seeds)}) rank correlation by dataset & model',
                    xlabel='Dataset',
                    group_column='dataset',
                    series_column='model',
                    filename_suffix='_by_dataset_and_model',
                    source=str((scope / 'metrics/average_results.csv').resolve()),
                    config_path=plot_config,
                )
                figure_files.extend(str(Path('by_views') / f'views_{v}' / 'plots' / f) for f in figs)
                v_has_plots = True

        writable(scope / 'reports/summary.md').write_text(
            _build_views_report(v, config, criteria, v_statuses, v_rows, v_full, v_avail, v_has_plots),
            encoding='utf-8',
        )
        planned_combos = len({(s['dataset'], s['model']) for s in v_statuses})
        full_combos = len({(r['dataset'], r['model']) for r in v_full})
        partial_combos = len({(r['dataset'], r['model']) for r in v_avail if r['seed_completeness'] == 'partial'})
        done_tasks = sum(s['status'] == 'completed' for s in v_statuses)
        v_meta = {
            'status': 'complete' if done_tasks == len(v_statuses) else 'partial',
            'scope': 'views',
            'views': v,
            'planned_tasks': len(v_statuses),
            'completed_tasks': done_tasks,
            'unfinished_tasks': len(v_statuses) - done_tasks,
            'planned_combinations': planned_combos,
            'full_seed_combinations': full_combos,
            'partial_seed_combinations': partial_combos,
            'completed_datasets': [d for d in datasets if any(r['dataset'] == d for r in v_rows)],
            'missing_datasets': [d for d in datasets if not any(r['dataset'] == d for r in v_rows)],
        }
        writable(scope / 'metadata/PARTIAL_SUMMARY.json').write_text(json.dumps(v_meta, indent=2) + '\n', encoding='utf-8')
        views_scopes[v] = v_meta

    # 2. Per-dataset summaries
    dataset_scopes = {}
    for ds in datasets:
        d_statuses = [s for s in statuses if s['dataset'] == ds]
        d_rows = [r for r in completed_rows if r['dataset'] == ds]
        if not d_rows:
            continue
        scope = output / 'by_dataset' / ds
        d_full = [r for r in full_avg if r['dataset'] == ds]
        d_avail = [r for r in avail_avg if r['dataset'] == ds]
        export_rows(scope / 'metrics/task_status', d_statuses)
        export_rows(scope / 'metrics/results', d_rows)
        export_rows(scope / 'metrics/average_results', d_full)
        export_rows(scope / 'metrics/available_seed_averages', d_avail)

        d_has_plots = False
        if summary_plotter is not None:
            d_chart_rows, _ = _paired_chart_rows(
                d_full,
                group_fn=lambda r: f"views={r['views']}",
                group_col='views_label',
                ordered_models=models,
            )
            if d_chart_rows:
                figs = summary_plotter.make_bundle(
                    d_chart_rows,
                    scope / 'plots',
                    title=f'{ds} | Full-seed ({len(seeds)}/{len(seeds)}) rank correlation by views & model',
                    xlabel='Number of augmented views (including canonical original)',
                    group_column='views_label',
                    series_column='model',
                    filename_suffix='_by_views_and_model',
                    source=str((scope / 'metrics/average_results.csv').resolve()),
                    config_path=plot_config,
                )
                figure_files.extend(str(Path('by_dataset') / ds / 'plots' / f) for f in figs)
                d_has_plots = True

        writable(scope / 'reports/summary.md').write_text(
            _build_dataset_report(ds, config, criteria, d_statuses, d_rows, d_full, d_avail, d_has_plots),
            encoding='utf-8',
        )
        planned_combos = len({(s['model'], s['views']) for s in d_statuses})
        full_combos = len({(r['model'], r['views']) for r in d_full})
        partial_combos = len({(r['model'], r['views']) for r in d_avail if r['seed_completeness'] == 'partial'})
        done_tasks = sum(s['status'] == 'completed' for s in d_statuses)
        d_meta = {
            'status': 'complete' if done_tasks == len(d_statuses) else 'partial',
            'dataset_complete': done_tasks == len(d_statuses),
            'scope': 'dataset',
            'dataset': ds,
            'samples_per_task': dataset_sample_counts[ds],
            'planned_tasks': len(d_statuses),
            'completed_tasks': done_tasks,
            'unfinished_tasks': len(d_statuses) - done_tasks,
            'planned_combinations': planned_combos,
            'full_seed_combinations': full_combos,
            'partial_seed_combinations': partial_combos,
            'completed_views': [v for v in views_list if any(r['views'] == v for r in d_rows)],
        }
        writable(scope / 'metadata/PARTIAL_SUMMARY.json').write_text(json.dumps(d_meta, indent=2) + '\n', encoding='utf-8')
        dataset_scopes[ds] = d_meta

    if task_plotter is not None and missing_task_plots:
        saved_task_plot_cfg = read_artifact(run / 'plot_config.yaml')
        fallback_cfg = saved_task_plot_cfg if saved_task_plot_cfg.is_file() else (
            Path(__file__).resolve().parents[1] / 'configs/visualization/14_entropy_energy_rank_correlation.yaml'
        )
        for task, relative, spec in missing_task_plots:
            scores_csv = read_artifact(task / 'metrics/sample_scores.csv')
            if scores_csv.is_file():
                figs = task_plotter.make_bundle(
                    scores_csv,
                    fallback_cfg,
                    output / 'task_plots' / relative / 'plots',
                    f"{spec['dataset']} | {spec['model']} | views={spec['views']} | seed {spec['seed']}\ntau={spec['tau']:g}",
                )
                figure_files.extend(str(Path('task_plots') / relative / 'plots' / f) for f in figs)

    writable(output / 'reports/summary.md').write_text(
        _build_master_report(
            run, config, criteria, references, statuses, completed_rows, full_avg, avail_avg,
            avg_matrix_rows, views_scopes, dataset_scopes, has_matrix_plots, has_ref_plots,
        ),
        encoding='utf-8',
    )
    if references and full_avg:
        writable(output / 'reports/reference_correlations.md').write_text(
            exp14.render_reference_correlations_markdown(
                title='实验 14 提前终止专项报告：Low Entropy / Low Energy 与其余全部筛选准则的相关性',
                datasets=datasets,
                models=models,
                views_list=views_list,
                seeds=seeds,
                selection_criteria=criteria,
                references=references,
                tau=config['tau'],
                n_values=exp14.required_n_values(criteria),
                per_seed_rows=completed_rows,
                avg_rows=full_avg,
                ref_plot_rel_prefix='../plots_reference_correlations',
                has_ref_plots=has_ref_plots,
                single_scope=len({(r['dataset'], r['model'], r['views']) for r in full_avg}) == 1,
            ) + '\n',
            encoding='utf-8',
        )

    unchanged = all(
        hashlib.sha256((run / rel_path).read_bytes()).hexdigest() == digest
        for rel_path, digest in source_hashes.items()
    )
    if not unchanged:
        raise RuntimeError('Source metadata or completed task files changed during summarization')

    planned_combinations = len({(s['dataset'], s['model'], s['views']) for s in statuses})
    full_combinations = len({(r['dataset'], r['model'], r['views']) for r in full_avg})
    partial_combinations = len({(r['dataset'], r['model'], r['views']) for r in avail_avg if r['seed_completeness'] == 'partial'})
    completed_tasks = sum(s['status'] == 'completed' for s in statuses)

    report = {
        'status': 'partial',
        'source_run': str(run),
        'selection_criteria': criteria,
        'planned_tasks': len(statuses),
        'completed_tasks': completed_tasks,
        'unfinished_tasks': len(statuses) - completed_tasks,
        'task_status_counts': dict(Counter(s['status'] for s in statuses)),
        'planned_combinations': planned_combinations,
        'full_seed_combinations': full_combinations,
        'partial_seed_combinations': partial_combinations,
        'views_summarized': list(views_scopes),
        'datasets_summarized': list(dataset_scopes),
        'unstarted_datasets': [d for d in datasets if d not in dataset_scopes],
        'new_figure_files': len(figure_files),
        'missing_task_plot_bundles': len(missing_task_plots),
        'source_files_unchanged': unchanged,
        'source_run_completed_marker': read_artifact(run / 'COMPLETED.json').is_file(),
        'source_sha256': source_hashes,
        'generated_at': datetime.now().astimezone().isoformat(),
    }
    writable(output / 'metadata/PARTIAL_SUMMARY.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='Interrupted experiment 14 run directory')
    parser.add_argument('--output-dir', type=Path, help='Destination directory (defaults to <run-dir>/partial_summary)')
    parser.add_argument('--plot', action=argparse.BooleanOptionalAction, default=True,
                        help='Generate comparison and correlation-matrix plot bundles (default: enabled)')
    parser.add_argument('--plot-config', type=Path, help='Optional YAML style config for summary bar charts')
    parser.add_argument('--matrix-plot-config', type=Path, help='Optional YAML style config for correlation matrices')
    args = parser.parse_args(argv)
    report = summarize(
        args.run_dir, args.output_dir,
        plot=args.plot, plot_config=args.plot_config, matrix_plot_config=args.matrix_plot_config,
    )
    target = Path(args.output_dir).resolve() if args.output_dir else (Path(args.run_dir).resolve() / 'partial_summary')
    print(
        f'[SUCCESS] Partial summary: {report["completed_tasks"]}/{report["planned_tasks"]} tasks '
        f'(views={report["views_summarized"]}, datasets={report["datasets_summarized"]}); '
        f'{report["new_figure_files"]} figure files; {target}'
    )


if __name__ == '__main__':
    main()
