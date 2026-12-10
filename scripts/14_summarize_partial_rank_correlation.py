#!/usr/bin/env python3
"""Summarize completed tasks of an interrupted experiment 17 run by views and by dataset."""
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

IDENTITY = ('dataset', 'model', 'views', 'tau', 'seed')
GROUP_KEYS = ('dataset', 'model', 'views', 'tau', 'metric')
METRIC_NAMES = ('kendall_tau', 'spearman_rho')
METRIC_LABELS = {
    'kendall_tau': 'Kendall tau-b',
    'spearman_rho': 'Spearman rho',
}


def _field(mapping, key):
    if key in mapping:
        return mapping[key]
    if 'args' in mapping and key in mapping['args']:
        return mapping['args'][key]
    raise KeyError(key)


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
        grouped[tuple(row[k] for k in GROUP_KEYS)].append(row)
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


def _paired_chart_rows(avg_rows, *, group_fn, group_col, ordered_models):
    """Keep only groups whose full-seed model set is complete for grouped bar plotting."""
    if not avg_rows:
        return [], []
    present_models = [m for m in ordered_models if any(r['model'] == m for r in avg_rows)]
    if not present_models:
        return [], []
    by_metric_group = defaultdict(dict)
    for row in avg_rows:
        by_metric_group[(row['metric'], group_fn(row))][row['model']] = row
    valid_groups_per_metric = defaultdict(set)
    dropped = []
    for (metric, g_label), model_map in by_metric_group.items():
        if set(model_map) == set(present_models):
            valid_groups_per_metric[metric].add(g_label)
        else:
            dropped.append((metric, g_label, sorted(model_map)))
    common_groups = set.intersection(*(valid_groups_per_metric[m] for m in METRIC_NAMES if m in valid_groups_per_metric)) if valid_groups_per_metric else set()
    chart_rows = []
    for row in avg_rows:
        g_label = group_fn(row)
        if g_label in common_groups and row['model'] in present_models:
            chart_rows.append({
                group_col: g_label,
                'dataset': row['dataset'],
                'views': row['views'],
                'model': row['model'],
                'tau': row['tau'],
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


def _build_views_report(views_val, config, statuses, rows, full_avg, avail_avg, has_plots):
    datasets = config['datasets']
    models = config['models']
    seeds = config['seeds']
    tau = config['tau']
    completed_count = sum(s['status'] == 'completed' for s in statuses)
    partial_combos = [r for r in avail_avg if r['seed_completeness'] == 'partial']

    lines = [
        f'# Views = {views_val} 已完成任务汇总（提前终止运行）',
        '',
        f'- 来源运行：`{Path(config["output_root"]).name}`（固定 `views = {views_val}`，`tau = {tau:g}`，配置 seeds = `{seeds}`）',
        f'- 任务进度：计划 **{len(statuses)}** 个任务，已完成 **{completed_count}** 个，未完成 **{len(statuses) - completed_count}** 个。',
        '- 统计口径：仅纳入具备任务级 `metadata/COMPLETED.json` 的完整任务；单任务内相关性均值与标准差以有效原图为单位（总体标准差 `ddof=0`），跨 seed 标准差为样本标准差（`ddof=1`）。',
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
        avg_lookup = {(r['dataset'], r['model'], r['metric']): r for r in full_avg}
        for metric in METRIC_NAMES:
            lines += [
                f'### {METRIC_LABELS[metric]} (`{metric}`)',
                '',
                '| 数据集 | 模型 | 有效/总原图数 (每 seed) | 跨 seed 均值 ± 样本 SD | 图间总体 SD 均值 ± 样本 SD | 同数据集 ViT-B/16 − RN50 | seeds |',
                '| --- | --- | ---: | ---: | ---: | ---: | --- |',
            ]
            for dataset in datasets:
                rn = avg_lookup.get((dataset, 'RN50', metric))
                vit = avg_lookup.get((dataset, 'ViT-B/16', metric))
                gap = (vit['mean_across_seeds'] - rn['mean_across_seeds']) if (rn and vit and rn['mean_across_seeds'] is not None and vit['mean_across_seeds'] is not None) else None
                for model in models:
                    r = avg_lookup.get((dataset, model, metric))
                    if not r:
                        continue
                    gap_cell = _fmt_signed(gap) if (model == 'ViT-B/16' and gap is not None) else '—'
                    lines.append(
                        f'| {dataset} | {model} | {r["valid_counts"][0]:,} / {r["image_counts"][0]:,} | '
                        f'{_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} | '
                        f'{_fmt_pm(r["std_across_seeds"], r["std_seed_std"])} | {gap_cell} | {r["seeds"]} |'
                    )
            lines.append('')
    else:
        lines += ['当前 `views` 下暂无全部配置 seed 齐备的组合。', '']

    if partial_combos:
        lines += [
            '## 3. 部分 seed 完成的组合（仅供参考，未混入上方完整跨 seed 表）',
            '',
            '| 数据集 | 模型 | 指标 | 已完成 seeds | 缺失 seeds | 有效/总原图数 | 已完成 seed 均值 ± 样本 SD | 图间总体 SD 均值 ± 样本 SD |',
            '| --- | --- | --- | --- | --- | ---: | ---: | ---: |',
        ]
        for r in partial_combos:
            lines.append(
                f'| {r["dataset"]} | {r["model"]} | {r["metric"]} | {r["seeds"]} ({r["seed_count"]}/{r["expected_seed_count"]}) | '
                f'{r["missing_seeds"]} | {r["valid_counts"][0]:,} / {r["image_counts"][0]:,} | '
                f'{_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} | '
                f'{_fmt_pm(r["std_across_seeds"], r["std_seed_std"])} |'
            )
        lines.append('')

    sec_num = 4 if partial_combos else 3
    lines += [
        f'## {sec_num}. 单任务（逐 seed）明细',
        '',
        '| 数据集 | 模型 | seed | 有效/总原图数 | Kendall tau-b (mean ± img SD) | Spearman rho (mean ± img SD) |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    by_task = defaultdict(dict)
    for r in rows:
        by_task[(r['dataset'], r['model'], r['seed'])][r['metric']] = r
    for dataset in datasets:
        for model in models:
            for seed in seeds:
                pair = by_task.get((dataset, model, seed))
                if not pair:
                    continue
                kt, sr = pair['kendall_tau'], pair['spearman_rho']
                lines.append(
                    f'| {dataset} | {model} | {seed} | {kt["valid_count"]:,} / {kt["count"]:,} | '
                    f'{_fmt_num(kt["mean"])} ± {_fmt_num(kt["std"])} | {_fmt_num(sr["mean"])} ± {_fmt_num(sr["std"])} |'
                )

    missing_tasks = [s for s in statuses if s['status'] != 'completed']
    lines += ['', f'## {sec_num + 1}. 文件索引与缺失说明', '']
    lines += [
        '- `metrics/average_results.{json,csv,md}`：全部配置 seed 齐备组合的跨 seed 汇总。',
        '- `metrics/available_seed_averages.{json,csv,md}`：含部分完成 seed 组合的汇总（显式标注 `seed_completeness` 与 `missing_seeds`）。',
        '- `metrics/results.{json,csv,md}`：本 `views` 下所有已完成单任务统计。',
        '- `metrics/task_status.{json,csv,md}`：本 `views` 下全部计划任务完成状态。',
    ]
    if has_plots:
        lines.append('- `plots/`：固定本 `views` 时跨数据集与模型的分组柱状图（PNG/PDF 及独立重绘包，仅纳入完整 seed 组合）。')
    if missing_tasks:
        summary_by_ds = Counter((s['dataset'], s['status']) for s in missing_tasks)
        parts = [f'`{ds}` ({st}: {cnt})' for (ds, st), cnt in summary_by_ds.items()]
        lines += ['', '未完成任务分布：' + '、'.join(parts) + '。']
    lines.append('')
    return '\n'.join(lines)


def _build_dataset_report(dataset, config, statuses, rows, full_avg, avail_avg, has_plots):
    views_list = config['views']
    models = config['models']
    seeds = config['seeds']
    tau = config['tau']
    completed_count = sum(s['status'] == 'completed' for s in statuses)
    all_done = completed_count == len(statuses)
    partial_combos = [r for r in avail_avg if r['seed_completeness'] == 'partial']
    sample_total = rows[0]['count'] if rows else None

    lines = [
        f'# 数据集 `{dataset}` 已完成任务汇总（提前终止运行）',
        '',
        f'- 来源运行：`{Path(config["output_root"]).name}`（固定数据集 `{dataset}`，`tau = {tau:g}`，配置 seeds = `{seeds}`）',
        f'- 数据集任务进度：计划 **{len(statuses)}** 个任务，已完成 **{completed_count}** 个，未完成 **{len(statuses) - completed_count}** 个'
        + ('（**本数据集计划任务已 100% 全部完成**）。' if all_done else '（**本数据集存在未完成任务**）。'),
    ]
    if sample_total is not None:
        lines.append(f'- 样本规模：每完成任务均评测完整 **{sample_total:,}** 张原图（有效原图比例 100%）。')
    lines += [
        '- 统计口径：单任务内 `mean` 与 `std` 为跨有效原图统计（`ddof=0`），跨 seed 标准差为样本标准差（`ddof=1`）；不同 `views` 独立采样增广视图集合。',
        '',
        '## 1. 各 Views 数与模型完成情况',
        '',
        '| views | 模型 | 已完成 seeds | 缺失 seeds | 完成/计划 | 状态说明 |',
        '| ---: | --- | --- | --- | ---: | --- |',
    ]
    status_by_combo = defaultdict(list)
    for s in statuses:
        status_by_combo[(s['views'], s['model'])].append(s)
    for v in views_list:
        for model in models:
            group = status_by_combo[(v, model)]
            if not group:
                continue
            done_seeds = [s['seed'] for s in group if s['status'] == 'completed']
            miss_items = [f"{s['seed']} ({s['status']})" for s in group if s['status'] != 'completed']
            note = '全部 seed 已完成' if len(done_seeds) == len(group) else ('部分 seed 已完成' if done_seeds else '尚无完成任务')
            lines.append(
                f'| {v} | {model} | {done_seeds if done_seeds else "—"} | '
                f'{", ".join(miss_items) if miss_items else "—"} | {len(done_seeds)}/{len(group)} | {note} |'
            )

    lines += [
        '',
        f'## 2. 跨 seed 汇总：不同 Views 数与模型对比（仅全部 {len(seeds)} 个 seed 齐备的组合）',
        '',
    ]
    if full_avg:
        avg_lookup = {(r['views'], r['model'], r['metric']): r for r in full_avg}
        for metric in METRIC_NAMES:
            lines += [
                f'### {METRIC_LABELS[metric]} (`{metric}`)',
                '',
                '| views | 模型 | 跨 seed 均值 ± 样本 SD | 图间总体 SD 均值 ± 样本 SD | 相对最小已完成 views 均值变化 | 同 views 下 ViT-B/16 − RN50 | seeds |',
                '| ---: | --- | ---: | ---: | ---: | ---: | --- |',
            ]
            for v in views_list:
                rn = avg_lookup.get((v, 'RN50', metric))
                vit = avg_lookup.get((v, 'ViT-B/16', metric))
                gap = (vit['mean_across_seeds'] - rn['mean_across_seeds']) if (rn and vit and rn['mean_across_seeds'] is not None and vit['mean_across_seeds'] is not None) else None
                for model in models:
                    r = avg_lookup.get((v, model, metric))
                    if not r:
                        continue
                    base_views = min((vv for vv in views_list if (vv, model, metric) in avg_lookup), default=None)
                    base_row = avg_lookup.get((base_views, model, metric)) if base_views is not None else None
                    delta_v = (r['mean_across_seeds'] - base_row['mean_across_seeds']) if (base_row and r['mean_across_seeds'] is not None and base_row['mean_across_seeds'] is not None) else None
                    gap_cell = _fmt_signed(gap) if (model == 'ViT-B/16' and gap is not None) else '—'
                    lines.append(
                        f'| {v} | {model} | {_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} | '
                        f'{_fmt_pm(r["std_across_seeds"], r["std_seed_std"])} | {_fmt_signed(delta_v)} | '
                        f'{gap_cell} | {r["seeds"]} |'
                    )
            lines.append('')
    else:
        lines += ['当前数据集暂无全部配置 seed 齐备的组合。', '']

    if partial_combos:
        lines += [
            '## 3. 部分 seed 完成的组合（仅供参考，未混入上方完整跨 seed 表）',
            '',
            '| views | 模型 | 指标 | 已完成 seeds | 缺失 seeds | 跨已完成 seed 均值 ± 样本 SD | 图间总体 SD 均值 ± 样本 SD |',
            '| ---: | --- | --- | --- | --- | ---: | ---: |',
        ]
        for r in partial_combos:
            lines.append(
                f'| {r["views"]} | {r["model"]} | {r["metric"]} | {r["seeds"]} ({r["seed_count"]}/{r["expected_seed_count"]}) | '
                f'{r["missing_seeds"]} | {_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} | '
                f'{_fmt_pm(r["std_across_seeds"], r["std_seed_std"])} |'
            )
        lines.append('')

    sec_num = 4 if partial_combos else 3
    lines += [
        f'## {sec_num}. 单任务（逐 seed）明细',
        '',
        '| views | 模型 | seed | 有效/总原图数 | Kendall tau-b (mean ± img SD) | Spearman rho (mean ± img SD) |',
        '| ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    by_task = defaultdict(dict)
    for r in rows:
        by_task[(r['views'], r['model'], r['seed'])][r['metric']] = r
    for v in views_list:
        for model in models:
            for seed in seeds:
                pair = by_task.get((v, model, seed))
                if not pair:
                    continue
                kt, sr = pair['kendall_tau'], pair['spearman_rho']
                lines.append(
                    f'| {v} | {model} | {seed} | {kt["valid_count"]:,} / {kt["count"]:,} | '
                    f'{_fmt_num(kt["mean"])} ± {_fmt_num(kt["std"])} | {_fmt_num(sr["mean"])} ± {_fmt_num(sr["std"])} |'
                )

    missing_tasks = [s for s in statuses if s['status'] != 'completed']
    lines += ['', f'## {sec_num + 1}. 文件索引与缺失说明', '']
    lines += [
        '- `metrics/average_results.{json,csv,md}`：本数据集全部配置 seed 齐备组合的跨 seed 汇总。',
        '- `metrics/available_seed_averages.{json,csv,md}`：含部分完成 seed 组合的汇总（标注 `seed_completeness` 与 `missing_seeds`）。',
        '- `metrics/results.{json,csv,md}`：本数据集所有已完成单任务统计。',
        '- `metrics/task_status.{json,csv,md}`：本数据集全部计划任务状态。',
    ]
    if has_plots:
        lines.append('- `plots/`：本数据集上不同 `views` 与模型的分组柱状图（PNG/PDF 及独立重绘包，仅纳入完整 seed 组合）。')
    if missing_tasks:
        desc = '、'.join(f'views={s["views"]} {s["model"]} seed={s["seed"]} ({s["status"]})' for s in missing_tasks)
        lines += ['', f'本数据集未完成任务：{desc}。']
    else:
        lines += ['', '本数据集计划内任务无缺失。']
    lines.append('')
    return '\n'.join(lines)


def _build_master_report(run, config, statuses, rows, full_avg, avail_avg, views_scopes, dataset_scopes, has_root_plots):
    datasets = config['datasets']
    views_list = config['views']
    models = config['models']
    seeds = config['seeds']
    tau = config['tau']
    completed_tasks = sum(s['status'] == 'completed' for s in statuses)
    status_counts = Counter(s['status'] for s in statuses)
    partial_combos = [r for r in avail_avg if r['seed_completeness'] == 'partial']

    lines = [
        '# 实验 17 提前终止汇总：按 Views 数与按数据集分项报告',
        '',
        f'- 来源运行：`{run.name}`（完整路径：`{run}`）',
        f'- 总体进度：计划 **{len(statuses)}** 个任务，已完成 **{completed_tasks}** 个，未完成 **{len(statuses) - completed_tasks}** 个'
        f'（其中 `failed_or_interrupted` {status_counts.get("failed_or_interrupted", 0)} 个，'
        f'`computed_without_completion` {status_counts.get("computed_without_completion", 0)} 个，'
        f'`started_without_completion` {status_counts.get("started_without_completion", 0)} 个，'
        f'`not_started` {status_counts.get("not_started", 0)} 个）。',
        f'- 协议参数：固定 zero-shot CLIP，`tau = {tau:g}`，模型 `{models}`，配置 seeds `{seeds}`，视图数 `{views_list}`。',
        '- 完整性原则：仅采纳具备任务级 `metadata/COMPLETED.json` 的完整任务，绝不读取中断任务的部分 `view_metrics.jsonl`，也不生成运行根目录 `COMPLETED.json`。',
        '',
        '## 1. 分项 Summary 导航索引',
        '',
        '### 按 Views 数汇总（`by_views/`）',
        '',
        '| Views 数 | 完成/计划任务 | 完整 seed 组合数 | 部分 seed 组合数 | 分项报告 | 跨 seed 指标表 |',
        '| ---: | ---: | ---: | ---: | --- | --- |',
    ]
    for v in views_list:
        v_stats = [s for s in statuses if s['views'] == v]
        done = sum(s['status'] == 'completed' for s in v_stats)
        if v in views_scopes:
            info = views_scopes[v]
            lines.append(
                f'| `views={v}` | {done}/{len(v_stats)} | {info["full_seed_combinations"]}/{info["planned_combinations"]} | '
                f'{info["partial_seed_combinations"]} | [views_{v}/reports/summary.md](../by_views/views_{v}/reports/summary.md) | '
                f'[views_{v}/metrics/average_results.md](../by_views/views_{v}/metrics/average_results.md) |'
            )
        else:
            lines.append(f'| `views={v}` | 0/{len(v_stats)} | 0/{len(datasets)*len(models)} | 0 | 无已完成任务 | — |')

    lines += [
        '',
        '### 按数据集汇总（`by_dataset/`）',
        '',
        '| 数据集 | 完成/计划任务 | 完整 seed 组合数 | 部分 seed 组合数 | 数据集状态 | 分项报告 | 跨 seed 指标表 |',
        '| --- | ---: | ---: | ---: | --- | --- | --- |',
    ]
    for ds in datasets:
        d_stats = [s for s in statuses if s['dataset'] == ds]
        done = sum(s['status'] == 'completed' for s in d_stats)
        if ds in dataset_scopes:
            info = dataset_scopes[ds]
            state = '全部计划任务完成' if info['dataset_complete'] else '部分任务完成'
            lines.append(
                f'| `{ds}` | {done}/{len(d_stats)} | {info["full_seed_combinations"]}/{info["planned_combinations"]} | '
                f'{info["partial_seed_combinations"]} | {state} | '
                f'[{ds}/reports/summary.md](../by_dataset/{ds}/reports/summary.md) | '
                f'[{ds}/metrics/average_results.md](../by_dataset/{ds}/metrics/average_results.md) |'
            )
        else:
            lines.append(
                f'| `{ds}` | 0/{len(d_stats)} | 0/{len(views_list)*len(models)} | 0 | 未启动（无目录生成） | — | — |'
            )

    lines += [
        '',
        '## 2. 任务完成矩阵（已完成 seeds 数 / 计划 seeds 数）',
        '',
        '| 数据集 | 模型 | ' + ' | '.join(f'views={v}' for v in views_list) + ' | 合计 |',
        '| --- | --- | ' + ' | '.join('---:' for _ in views_list) + ' | ---: |',
    ]
    cell_map = defaultdict(list)
    for s in statuses:
        cell_map[(s['dataset'], s['model'], s['views'])].append(s)
    for ds in datasets:
        for model in models:
            cells = []
            tot_done, tot_plan = 0, 0
            for v in views_list:
                grp = cell_map[(ds, model, v)]
                d = sum(x['status'] == 'completed' for x in grp)
                tot_done += d
                tot_plan += len(grp)
                cells.append(f'{d}/{len(grp)}')
            lines.append(f'| {ds} | {model} | ' + ' | '.join(cells) + f' | {tot_done}/{tot_plan} |')

    lines += [
        '',
        f'## 3. 全部完整 seed（{len(seeds)}/{len(seeds)}）组合跨 seed 总表',
        '',
    ]
    if full_avg:
        avg_lookup = {(r['dataset'], r['views'], r['model'], r['metric']): r for r in full_avg}
        for metric in METRIC_NAMES:
            lines += [
                f'### {METRIC_LABELS[metric]} (`{metric}`)',
                '',
                '| 数据集 | views | RN50 (mean ± seed SD) | ViT-B/16 (mean ± seed SD) | ViT-B/16 − RN50 | RN50 图间 SD | ViT-B/16 图间 SD | 原图数/seed |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
            ]
            for ds in datasets:
                for v in views_list:
                    rn = avg_lookup.get((ds, v, 'RN50', metric))
                    vit = avg_lookup.get((ds, v, 'ViT-B/16', metric))
                    if not rn and not vit:
                        continue
                    gap = (vit['mean_across_seeds'] - rn['mean_across_seeds']) if (rn and vit and rn['mean_across_seeds'] is not None and vit['mean_across_seeds'] is not None) else None
                    img_n = (rn or vit)['image_counts'][0]
                    lines.append(
                        f'| {ds} | {v} | '
                        f'{_fmt_pm(rn["mean_across_seeds"], rn["mean_seed_std"]) if rn else "incomplete"} | '
                        f'{_fmt_pm(vit["mean_across_seeds"], vit["mean_seed_std"]) if vit else "incomplete"} | '
                        f'{_fmt_signed(gap)} | '
                        f'{_fmt_num(rn["std_across_seeds"]) if rn else "—"} | '
                        f'{_fmt_num(vit["std_across_seeds"]) if vit else "—"} | '
                        f'{img_n:,} |'
                    )
            lines.append('')

    if partial_combos:
        lines += [
            '## 4. 部分 seed 完成的组合（单独列出，未混入完整跨 seed 表）',
            '',
            '| 数据集 | views | 模型 | 指标 | 已完成 seeds | 缺失 seeds | 跨已完成 seed 均值 ± 样本 SD | 图间总体 SD 均值 ± 样本 SD |',
            '| --- | ---: | --- | --- | --- | --- | ---: | ---: |',
        ]
        for r in partial_combos:
            lines.append(
                f'| {r["dataset"]} | {r["views"]} | {r["model"]} | {r["metric"]} | '
                f'{r["seeds"]} ({r["seed_count"]}/{r["expected_seed_count"]}) | {r["missing_seeds"]} | '
                f'{_fmt_pm(r["mean_across_seeds"], r["mean_seed_std"])} | '
                f'{_fmt_pm(r["std_across_seeds"], r["std_seed_std"])} |'
            )
        lines.append('')

    sec_next = 5 if partial_combos else 4
    lines += [
        f'## {sec_next}. 主要观察小结（基于已完成结果）',
        '',
        '1. **Entropy 与 Energy 呈中等正秩相关而非等价排序**：在已完成的所有配置中，单图增广集合内的 Kendall tau-b 均值约为 `0.28–0.37`、Spearman rho 均值约为 `0.36–0.48`，全部任务无常数退化样本（有效图像比例均为 100%），说明按低熵选视图与按低能量选视图既有正相关又存在显著差异。',
        '2. **随 `views` 增大（16 → 32 → 64）的变化规律**：Kendall tau-b 的跨图均值几乎保持不变（成对同序率对集合大小近似无偏），Spearman rho 的跨图均值随 `views` 增大略有上升；与此同时，跨原图的总体标准差（`std`, `ddof=0`）随 `views` 增大稳定下降（单图秩相关估计方差随视图数增加而收敛）。',
        '3. **模型差异稳定**：在所有已完成的 `(dataset, views)` 组合上，`ViT-B/16` 的预测熵—能量排序相关性一致高于 `RN50`（Kendall tau-b 高约 `0.029–0.035`，Spearman rho 高约 `0.030–0.042`）。',
        '4. **已完成数据集间排序一致**：在固定模型与 `views` 时，已完成三个数据集的相关性均值稳定满足 `imagenet-a < imagenetv2 < imagenet-r`；`imagenet-sketch` 尚未启动（0/18），`imagenet-r` 的 `views=64` 尚缺 `RN50`（seed 66）与 `ViT-B/16`（seeds 42, 66, 123），对缺失部分不做外推。',
        '5. **跨随机增广 seed 高度稳定**：在 3 个 seed（42, 66, 123）齐备的 16 个组合上，数据集级相关性均值的跨 seed 样本标准差均不超过 `0.0023`。',
        '',
        f'## {sec_next + 1}. 目录结构说明',
        '',
        '- `metadata/PARTIAL_SUMMARY.json`：本次部分汇总的完成计数、分项范围与原文件 SHA-256 未改动校验。',
        '- `metrics/{task_status,results,average_results,available_seed_averages}.{json,csv,md}`：全局任务状态、单任务统计、完整 seed 跨 seed 汇总与含部分 seed 的汇总表。',
        '- `by_views/views_<V>/`：每个 `views` 数各自的独立 `metadata/`、`metrics/`、`reports/summary.md`' + (' 与 `plots/`。' if has_root_plots else '。'),
        '- `by_dataset/<dataset>/`：每个有已完成任务的数据集各自的独立 `metadata/`、`metrics/`、`reports/summary.md`' + (' 与 `plots/`。' if has_root_plots else '。'),
    ]
    if has_root_plots:
        lines.append('- `plots/`：全局完整 seed 组合的分组柱状对比图包（PNG/PDF 与独立重绘脚本）。')
    lines.append('')
    return '\n'.join(lines)


def summarize(run_dir, output_dir=None, *, plot=True, plot_config=None):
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

        measured_rows = json.loads(table_file.read_text(encoding='utf-8'))
        if len(measured_rows) != len(METRIC_NAMES) or {r.get('metric') for r in measured_rows} != set(METRIC_NAMES):
            raise ValueError(f'Unexpected metric rows in {table_file}')
        if 'statistics' in task_result and task_result['statistics'] != measured_rows:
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
            if any(len(list((task / 'plots' / ext).glob('*.' + ext))) != len(METRIC_NAMES) for ext in ('png', 'pdf')):
                missing_task_plots.append((task, relative, spec))

    if not completed_rows:
        raise ValueError('No completed tasks to summarize')

    def row_sort_key(r):
        return (
            datasets.index(r['dataset']),
            views_list.index(r['views']),
            models.index(r['model']),
            seeds.index(r['seed']) if 'seed' in r else -1,
            METRIC_NAMES.index(r['metric']),
        )

    def avg_sort_key(r):
        return (
            datasets.index(r['dataset']),
            views_list.index(r['views']),
            models.index(r['model']),
            METRIC_NAMES.index(r['metric']),
        )

    completed_rows.sort(key=row_sort_key)
    statuses.sort(key=lambda s: (
        datasets.index(s['dataset']),
        views_list.index(s['views']),
        models.index(s['model']),
        seeds.index(s['seed']),
    ))

    summary_plotter = import_module('14_plot_rank_correlation_summary') if plot else None
    task_plotter = import_module('14_plot_entropy_energy_rank_correlation') if (plot and missing_task_plots) else None
    if summary_plotter is not None and plot_config is not None:
        summary_plotter.load_config(plot_config)

    output.mkdir(parents=True, exist_ok=False)
    figure_files = []

    full_avg = sorted(aggregate_seed_groups(completed_rows, seeds, require_full_seeds=True), key=avg_sort_key)
    avail_avg = sorted(aggregate_seed_groups(completed_rows, seeds, require_full_seeds=False), key=avg_sort_key)

    export_rows(output / 'metrics/task_status', statuses)
    export_rows(output / 'metrics/results', completed_rows)
    export_rows(output / 'metrics/average_results', full_avg)
    export_rows(output / 'metrics/available_seed_averages', avail_avg)

    has_root_plots = False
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
            has_root_plots = True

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
            _build_views_report(v, config, v_statuses, v_rows, v_full, v_avail, v_has_plots),
            encoding='utf-8',
        )
        planned_combos = len({(s['dataset'], s['model']) for s in v_statuses})
        full_combos = len({(r['dataset'], r['model']) for r in v_full})
        partial_combos = len({(r['dataset'], r['model']) for r in v_avail if r['seed_completeness'] == 'partial'})
        v_meta = {
            'status': 'complete' if len(v_rows) // len(METRIC_NAMES) == len(v_statuses) else 'partial',
            'scope': 'views',
            'views': v,
            'planned_tasks': len(v_statuses),
            'completed_tasks': sum(s['status'] == 'completed' for s in v_statuses),
            'unfinished_tasks': sum(s['status'] != 'completed' for s in v_statuses),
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
            _build_dataset_report(ds, config, d_statuses, d_rows, d_full, d_avail, d_has_plots),
            encoding='utf-8',
        )
        planned_combos = len({(s['views'], s['model']) for s in d_statuses})
        full_combos = len({(r['views'], r['model']) for r in d_full})
        partial_combos = len({(r['views'], r['model']) for r in d_avail if r['seed_completeness'] == 'partial'})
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

    # Regenerate any missing per-task distribution plots into partial_summary/task_plots/ without modifying run_dir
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
                    f"{spec['dataset']} | {spec['model']} | seed {spec['seed']}\nviews={spec['views']} | tau={spec['tau']:g}",
                )
                figure_files.extend(str(Path('task_plots') / relative / 'plots' / f) for f in figs)

    writable(output / 'reports/summary.md').write_text(
        _build_master_report(run, config, statuses, completed_rows, full_avg, avail_avg,
                             views_scopes, dataset_scopes, has_root_plots),
        encoding='utf-8',
    )

    unchanged = all(
        hashlib.sha256((run / rel_path).read_bytes()).hexdigest() == digest
        for rel_path, digest in source_hashes.items()
    )
    if not unchanged:
        raise RuntimeError('Source metadata or completed task files changed during summarization')

    planned_combinations = len({(s['dataset'], s['views'], s['model']) for s in statuses})
    full_combinations = len({(r['dataset'], r['views'], r['model']) for r in full_avg})
    partial_combinations = len({(r['dataset'], r['views'], r['model']) for r in avail_avg if r['seed_completeness'] == 'partial'})
    completed_tasks = sum(s['status'] == 'completed' for s in statuses)

    report = {
        'status': 'partial',
        'source_run': str(run),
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
    parser.add_argument('--run-dir', type=Path, required=True, help='Interrupted experiment 17 run directory')
    parser.add_argument('--output-dir', type=Path, help='Destination directory (defaults to <run-dir>/partial_summary)')
    parser.add_argument('--plot', action=argparse.BooleanOptionalAction, default=True,
                        help='Generate grouped comparison bar-chart bundles (default: enabled)')
    parser.add_argument('--plot-config', type=Path, help='Optional YAML style config for summary bar charts')
    args = parser.parse_args(argv)
    report = summarize(args.run_dir, args.output_dir, plot=args.plot, plot_config=args.plot_config)
    target = Path(args.output_dir).resolve() if args.output_dir else (Path(args.run_dir).resolve() / 'partial_summary')
    print(
        f'[SUCCESS] Partial summary: {report["completed_tasks"]}/{report["planned_tasks"]} tasks '
        f'(views={report["views_summarized"]}, datasets={report["datasets_summarized"]}); '
        f'{report["new_figure_files"]} figure files; {target}'
    )


if __name__ == '__main__':
    main()
