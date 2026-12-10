#!/usr/bin/env python3
"""Plot saved changes along an EM update; standalone, without torch or CLIP."""
from __future__ import annotations

# Output path helpers are embedded to keep this replot bundle standalone.
"""Shared output contract; inputs and experiment statistics are unaffected.

Plot entrypoints embed these small helpers so saved plotting code stays portable.
"""
from publication_style import chart_csv_output
from publication_style import (PUBLICATION_DEFAULTS, publication_config,
                               save_publication_figure, copy_plot_asset)

from pathlib import Path

CATEGORIES = frozenset({'metadata', 'logs', 'metrics', 'reports', 'predictions',
                        'checkpoints', 'plots', 'cache'})


def artifact_path(path):
    """Classify an artifact at its owning scope, without creating directories."""
    import os
    path = Path(path)
    # An already-running legacy scheduler can still launch new child processes.
    # Its worker CLI explicitly sets this mode until that execution is closed.
    if os.environ.get('TTA_OUTPUT_LAYOUT') == 'legacy':
        return path
    if path.parent.name in CATEGORIES:
        return path
    # Bundles and retained arrays are already owned by their purpose directory.
    if any(part in CATEGORIES for part in path.parent.parts):
        return path
    name = path.name
    if name.endswith('.log'):
        category = 'logs'
    elif name in {'report.md', 'summary.md', 'overview.md'}:
        category = 'reports'
    elif name in {'probe_state.pt', 'probe_state.pt.tmp'}:
        category = 'checkpoints'
    elif (name.startswith(('sample_', 'target_sample_', 'ce_probe_gradient_', 'ce_probe_right_'))
          or name in {'initial_context.npy', 'adapted_contexts.npy', 'adapted_context_samples.jsonl',
                      'ce_probe_sample_records.json'}):
        category = 'predictions'
    elif (name.endswith(('.yaml', '.yml')) or 'config' in name or 'manifest' in name
          or path.stem.upper() == path.stem or name in {'provenance.json', 'task_assignments.json',
              'task_plan.json', 'task_results.json', 'task_result.json', 'delta_energy_rebuild.json',
              'audit_checks.json', 'migration_report.json', 'delta_direction_audit.json'}):
        category = 'metadata'
    else:
        category = 'metrics'
    return path.parent / category / name


def writable(path):
    """Prepare only the directory needed by this particular writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_artifact(path):
    """Read a categorized result or an explicitly flat, movable plot bundle."""
    path = Path(path)
    canonical = artifact_path(path)
    return canonical if canonical.is_file() else path


def artifact_scope(path):
    """Return the owning task/summary rather than its category directory."""
    path = Path(path)
    return path.parent if path.name in CATEGORIES - {'plots'} else path


def task_seed_root(seed_root, task):
    """Convert a scheduler's seed handle into combination/seed ownership."""
    seed_root = Path(seed_root)
    return seed_root.parent / task / seed_root.name


def task_artifacts(root, filename):
    """Discover task records in the current layout or explicit legacy layout.

    Never include plot snapshots, summaries, or derived recovery copies.
    """
    root = Path(root)
    current = [p for p in root.rglob(filename)
               if p.parent.name == 'metadata' and p.parent.parent.name.startswith('seed_')
               and not any(x in {'partial_summary', 'original_view_summary', 'summary', 'plots', '.plot_history'}
                           for x in p.relative_to(root).parts)]
    legacy = list(root.glob('seed_*/*/' + filename))
    return sorted(set(current + legacy))


def new_execution(parent):
    """Allocate a fresh execution; never replace an earlier run implicitly."""
    from datetime import datetime
    path = Path(parent) / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    path.mkdir(parents=True, exist_ok=False)
    return path


def latest_execution(parent):
    """Choose the most recently modified saved execution, including legacy runs."""
    parent = Path(parent)
    runs = [p for p in parent.glob('run_*') if (p / 'summary/metrics').is_dir()]
    if not runs:
        return parent  # Explicit flat historical inputs remain readable.
    return max(runs, key=lambda p: p.stat().st_mtime_ns)


import argparse
import copy
import csv
import json
import math
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
METRIC_LABELS = {'EM_loss_change': 'Original-view EM loss change', 'CE_loss_change': 'Original-view CE loss change',
                 'original_true_probability_change': 'Original-view true-label probability change'}
DEFAULTS = {"publication": dict(PUBLICATION_DEFAULTS), 'data': {'distribution': None}, 'population_note': '', 'points': ['probe_plus', 'adamw'],
            'metrics': list(METRIC_LABELS), 'figure': {'figsize': [15, 4.8], 'dpi': 300},
            'histogram': {'bins': 40, 'x_quantile_limits': [0.005, 0.995]},
            'colors': {'negative': '#971B49', 'positive': '#9BBEC0'},
            'output': {'png': True, 'pdf': True}}
IDENTITY = ('model', 'dataset', 'learning_rate', 'selection_key', 'precision', 'point', 'probe_step_size')
GROUPS = {'all': 'All', 'initial_correct': 'Initial Correct', 'initial_wrong': 'Initial Wrong'}


def figure_output_path(path: Path) -> Path:
    """Keep PNG/PDF in sibling format folders, including portable redraw bundles."""
    path = Path(path)
    root = path.parent.parent if path.parent.name in {"png", "pdf"} else path.parent
    destination = root / path.suffix.lower().lstrip(".") / path.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


@publication_config
def load_config(path):
    def merge(base, override):
        if not isinstance(override, dict) or set(override)-set(base):
            raise ValueError('Unknown or malformed EM path plot configuration')
        return {key: merge(value, override[key]) if isinstance(value, dict) and key in override else override.get(key, value)
                for key, value in base.items()}
    config = merge(copy.deepcopy(DEFAULTS), yaml.safe_load(Path(path).read_text()) or {})
    if not isinstance(config['population_note'], str):
        raise ValueError('population_note must be text')
    for key, allowed in (('points', {'center', 'probe_minus', 'probe_plus', 'adamw'}), ('metrics', set(METRIC_LABELS))):
        values = config[key]
        if not isinstance(values, list) or not values or any(v not in allowed for v in values) or len(set(values)) != len(values):
            raise ValueError(f'Invalid {key}')
    hist = config['histogram']
    if type(hist['bins']) is not int or hist['bins'] < 1:
        raise ValueError('bins must be a positive integer')
    q = hist['x_quantile_limits']
    if not isinstance(q, list) or len(q) != 2 or not 0 <= q[0] < q[1] <= 1:
        raise ValueError('Invalid quantile limits')
    if any(type(v) is not bool for v in config['output'].values()) or not any(config['output'].values()):
        raise ValueError('Enable png and/or pdf with booleans')
    if len(config['figure']['figsize']) != 2 or any(not math.isfinite(v) or v <= 0 for v in config['figure']['figsize']) or config['figure']['dpi'] <= 0:
        raise ValueError('figsize and dpi must be positive')
    from matplotlib.colors import is_color_like
    if any(not is_color_like(v) for v in config['colors'].values()):
        raise ValueError('Invalid plot colors')
    return config


def normalize(records):
    result, seen = [], set()
    for source in records:
        if source.get('evaluation_view') != 'original':
            raise ValueError('Original-view evaluation required; for legacy records with saved original losses, '
                             'use 11_summarize_tpt_em_path.py --recover-legacy-original-view')
        row = {key: source[key] for key in ('sample_id', 'model', 'dataset', 'selection_key', 'precision', 'point', 'point_status')}
        row['evaluation_view'] = 'original'
        row['seed'] = int(source['seed'])
        row['learning_rate'] = float(source['learning_rate'])
        row['probe_step_size'] = None if source['probe_step_size'] in (None, '') else float(source['probe_step_size'])
        correct = source['initial_correct']
        if correct not in (True, False, 'True', 'False', 'true', 'false'):
            raise ValueError('Invalid initial_correct')
        row['initial_correct'] = correct in (True, 'True', 'true')
        if row['point_status'] not in ('ok', 'zero_update', 'unresolved_probe') or row['point'] not in ('center', 'probe_minus', 'probe_plus', 'adamw'):
            raise ValueError('Invalid point/status')
        for metric in METRIC_LABELS:
            value = source[metric]
            value = None if value in (None, '') else float(value)
            if row['point_status'] == 'ok' and (value is None or not math.isfinite(value)):
                raise ValueError('Valid points require finite changes')
            row[metric] = value if row['point_status'] == 'ok' else None
        key = tuple(row[k] for k in (*IDENTITY, 'seed', 'sample_id'))
        if key in seen:
            raise ValueError('Duplicate point identity')
        seen.add(key)
        result.append(row)
    if not result:
        raise ValueError('No saved EM path points')
    return result


def read_records(path):
    path = Path(path)
    if path.suffix == '.json':
        return normalize(json.loads(path.read_text()))
    if path.suffix == '.csv':
        with path.open(newline='', encoding='utf-8') as stream:
            return normalize(list(csv.DictReader(stream)))
    raise ValueError('Use saved JSON or CSV point records')


def read_task(task):
    task = Path(task)
    if not (artifact_path(task/'COMPLETED.json')).is_file():
        raise ValueError('Task has no computation completion marker')
    info = json.loads((artifact_path(task/'task_result.json')).read_text())
    rows = read_records(artifact_path(task/'sample_points.json'))
    expected_points = {('center', None), ('adamw', None)} | {(p, float(h)) for h in info['step_sizes'] for p in ('probe_minus', 'probe_plus')}
    by_sample = {}
    for row in rows:
        if any(row[k] != info[k] for k in ('model', 'dataset', 'seed', 'learning_rate', 'precision', 'selection_key')):
            raise ValueError('Task identity mismatch')
        by_sample.setdefault(row['sample_id'], set()).add((row['point'], row['probe_step_size']))
    if len(rows) != info['record_count'] or len(by_sample) != info['samples'] or any(points != expected_points for points in by_sample.values()):
        raise ValueError('Incomplete sample/point grid')
    return rows


def generate_plots(config_path, output_dir, records):
    config_path, output_dir = Path(config_path).resolve(), Path(output_dir).resolve()
    config = load_config(config_path)
    rows = normalize(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not (config_path.parent == output_dir and (output_dir / "point_metrics.csv").is_file()):
        with chart_csv_output(writable(output_dir/'point_metrics.csv')) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    bundled = copy.deepcopy(config)
    bundled['data']['distribution'] = 'point_metrics.csv'
    (writable(output_dir/'plot_config.yaml')).write_text(yaml.safe_dump(bundled, sort_keys=False))
    if Path(__file__).resolve() != output_dir/Path(__file__).name:
        copy_plot_asset(__file__, output_dir/Path(__file__).name)
    groups = {}
    for row in rows:
        if row['point'] in config['points']:
            groups.setdefault(tuple(row[k] for k in IDENTITY), []).append(row)
    paths, populations = [], []
    for identity, group_rows in groups.items():
        info = dict(zip(IDENTITY, identity))
        slug = re.sub(r'[^a-z0-9_-]', '-', info['model'].lower())
        h = info['probe_step_size']
        h_label = f"__h_{repr(h).replace('.', 'p')}" if h is not None else ''
        directory = output_dir/f"{slug}__{info['dataset']}__lr_{repr(info['learning_rate']).replace('.', 'p')}__{info['selection_key']}__{info['precision']}__{info['point']}{h_label}"
        directory.mkdir(parents=True, exist_ok=True)
        for metric in config['metrics']:
            values = np.array([r[metric] for r in group_rows if r['point_status'] == 'ok'])
            if len(values):
                low, high = np.quantile(values, config['histogram']['x_quantile_limits'])
                pad = (high-low)*.05 if high > low else max(abs(low)*.05, 1e-6)
                low, high = min(low-pad, 0.), max(high+pad, 0.)
            else:
                low, high = -1., 1.
            edges = np.unique(np.append(np.linspace(low, high, config['histogram']['bins']+1), 0.))
            fig, axes = plt.subplots(1, 3, figsize=config['figure']['figsize'])
            for axis, (group, label) in zip(axes, GROUPS.items()):
                population = [r for r in group_rows if group == 'all' or r['initial_correct'] == (group == 'initial_correct')]
                v = np.array([r[metric] for r in population if r['point_status'] == 'ok'])
                if len(v):
                    counts, _ = np.histogram(v, edges)
                    density = counts / (len(v)*np.diff(edges))
                    colors = [config['colors']['negative' if right <= 0 else 'positive'] for right in edges[1:]]
                    axis.bar(edges[:-1], density, width=np.diff(edges), align='edge', color=colors, alpha=0.52)
                    stats = f'n={len(v):,}  − {np.mean(v<0):.1%}  + {np.mean(v>0):.1%}  zero {np.mean(v==0):.1%}'
                    note = f'invalid {len(population)-len(v)}; outside view {np.mean((v<edges[0])|(v>edges[-1])):.1%}'
                else:
                    stats, note = 'n=0', f'invalid/missing {len(population)}'
                    axis.text(.5,.5,'No valid points',transform=axis.transAxes,ha='center')
                axis.text(.01,1.04,stats,transform=axis.transAxes,fontsize=8.5,fontweight='bold')
                axis.text(.01,.97,note,transform=axis.transAxes,fontsize=7.5,va='top')
                axis.set(title=label, xlabel=METRIC_LABELS[metric], ylabel='Density', xlim=(edges[0],edges[-1]))
                axis.set_title(label,pad=28)
                axis.set_ylim(bottom=0)
                axis.axvline(0,linestyle=':',color='#283236',linewidth=1)
                axis.xaxis.set_major_locator(MaxNLocator(5))
                axis.ticklabel_format(axis='both',style='sci',scilimits=(-3,4),useMathText=True)
                axis.tick_params(labelsize=8)
                axis.set_axisbelow(True)
                axis.grid(axis='y',linestyle='--',alpha=.35)
                for spine in axis.spines.values():
                    spine.set_linewidth(1.8)
            fig.canvas.draw()
            for axis in axes:
                offset = axis.yaxis.get_major_formatter().get_offset()
                if offset:
                    axis.set_ylabel('Density ('+offset+')')
                axis.yaxis.get_offset_text().set_visible(False)
            title = f"Same EM update direction: {METRIC_LABELS[metric]}\n{info['model']} · {info['dataset']} · LR={info['learning_rate']:g} · {info['selection_key']} · {info['point']} · h={h} · {info['precision']}"
            if config['population_note']:
                title += '\n' + config['population_note']
            fig.suptitle(title,fontsize=12)
            fig.tight_layout(rect=[0,0,1,.94])
            try:
                for extension, enabled in config['output'].items():
                    if enabled:
                        path=figure_output_path(directory/(metric+'.'+extension))
                        save_publication_figure(fig, path,dpi=config['figure']['dpi'],bbox_inches='tight', config=config)
                        paths.append(path)
            finally:
                plt.close(fig)
        populations.append({**info,'seeds':sorted({r['seed'] for r in group_rows}),'image_seed_observations':len(group_rows)})
    (writable(output_dir/'plot_manifest.json')).write_text(json.dumps({'groups':populations,'population_note':config['population_note'],'definition':'Point minus center, SAME EM update; density normalized by all valid observations, including clipped tails.',
        'figure_files':[str(p.relative_to(output_dir)) for p in paths]},indent=2)+'\n')
    return paths


def generate_task_plots(task, config):
    task = Path(task).resolve()
    (artifact_path(task/'PLOTS_COMPLETED.json')).unlink(missing_ok=True)
    try:
        paths = generate_plots(config, task/'plots', read_task(task))
        (writable(artifact_path(task/'PLOTS_COMPLETED.json'))).write_text(json.dumps({'scope':'task','figure_files':len(paths)})+'\n')
        (artifact_path(task/'PLOTS_FAILED.json')).unlink(missing_ok=True)
        return paths
    except Exception as error:
        (writable(artifact_path(task/'PLOTS_FAILED.json'))).write_text(json.dumps({'error':str(error)})+'\n')
        raise


def generate_run_plots(run, config):
    run = Path(run).resolve()
    rows = [row for result in sorted(task_artifacts(run, 'task_result.json')) for row in read_task(artifact_scope(result.parent))]
    settings=yaml.safe_load((artifact_path(run/'resolved_config.yaml')).read_text())
    expected={(m,d,float(lr),s,sel['selection_key']) for m in settings['models'] for d in settings['datasets']
              for lr in settings['learning_rates'] for s in settings['seeds'] for sel in settings['selection_settings']}
    if {(r['model'],r['dataset'],r['learning_rate'],r['seed'],r['selection_key']) for r in rows} != expected:
        raise ValueError('Saved tasks do not match resolved configuration')
    paths=[]
    for seed in sorted({r['seed'] for r in rows}):
        paths.extend(generate_plots(config, run/'summary/by_seed'/f'seed_{seed}'/'plots', [r for r in rows if r['seed']==seed]))
    paths.extend(generate_plots(config, run/'summary/plots', rows))
    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('plot_config.yaml') if Path(__file__).with_name('plot_config.yaml').is_file() else ROOT/'configs/visualization/11_tpt_em_path.yaml')
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument('--task-dir',type=Path)
    inputs.add_argument('--run-dir',type=Path)
    inputs.add_argument('--distribution',type=Path)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.task_dir or args.run_dir:
        if args.output_dir:
            parser.error('Task/run modes choose their own plots directories')
        files=generate_task_plots(args.task_dir,args.config) if args.task_dir else generate_run_plots(args.run_dir,args.config)
        if args.run_dir:
            (writable(artifact_path(args.run_dir/'PLOTS_COMPLETED.json'))).write_text(json.dumps({'figure_files':len(files)})+'\n')
            (artifact_path(args.run_dir/'PLOTS_FAILED.json')).unlink(missing_ok=True)
    else:
        config=load_config(args.config)
        configured=args.distribution or config['data']['distribution']
        if not configured:
            parser.error('Provide --task-dir, --run-dir or --distribution')
        path=Path(configured)
        if not args.distribution and not path.is_absolute():
            path=args.config.resolve().parent/path
        files=generate_plots(args.config,args.output_dir or args.config.resolve().parent,read_records(path))
    print(f'[SUCCESS] generated {len(files)} EM path figure files')


if __name__=='__main__':
    main()
