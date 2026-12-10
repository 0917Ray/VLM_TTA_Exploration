#!/usr/bin/env python3
"""Standalone Delta Energy/Entropy bar charts; no model or evaluation imports required."""
from __future__ import annotations

# Output path helpers are embedded to keep this replot bundle standalone.
"""Shared output contract; inputs and experiment statistics are unaffected.

Plot entrypoints embed these small helpers so saved plotting code stays portable.
"""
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
              'task_plan.json', 'task_results.json', 'task_result.json', 'delta_energy_rebuild.json', 'delta_energy_and_entropy_rebuild.json',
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
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import yaml

DEFAULTS = {"publication": dict(PUBLICATION_DEFAULTS),
    'data': {'input': 'chart_data.csv', 'source': None},
    'figure': {'figsize': [9.0, 5.4], 'dpi': 160},
    'bars': {'width': 0.58, 'face_alpha': 0.52, 'edge_alpha': 0.95, 'edge_width': 2.0,
             'colors': ['#9BBEC0', '#4C79A2', '#CC95A1', '#80587E', '#971B49']},
    'errorbar': {'metric': 'variance', 'color': '#283236', 'linewidth': 1.1, 'capsize': 4.0},
    'axis': {'fontsize': 11, 'x_tick_rotation': 0, 'grid_alpha': 0.22},
    'spines': {'linewidth': 2.5},
    'text': {'title': '', 'ylabel': None,
             'ylabels': {'energy': 'Delta Energy (E1 − E0)', 'entropy': 'Delta Entropy (H1 − H0)',
                         'energy_0': 'Energy 0 (E0)', 'energy_1': 'Energy 1 (E1)',
                         'entropy_0': 'Entropy 0 (H0)', 'entropy_1': 'Entropy 1 (H1)'},
             'value_labels': True, 'format': '.3f'},
    'output': {'directory': '.', 'formats': ['png', 'pdf'], 'dpi': 300, 'transparent': True},
}
GROUPS = {'zero_shot': ['all', 'correct', 'wrong'],
          'tpt': ['all', 'correct_to_correct', 'correct_to_wrong', 'wrong_to_wrong', 'wrong_to_correct']}
LABELS = {'all': 'All', 'correct': 'Correct', 'wrong': 'Wrong',
          'correct_to_correct': 'Correct → Correct', 'correct_to_wrong': 'Correct → Wrong',
          'wrong_to_wrong': 'Wrong → Wrong', 'wrong_to_correct': 'Wrong → Correct'}


@publication_config
def load_config(path: Path) -> dict:
    loaded = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(loaded, dict) or set(loaded) - set(DEFAULTS):
        raise ValueError('Invalid plot config sections')
    config = {}
    for key, defaults in DEFAULTS.items():
        override = loaded.get(key, {})
        if not isinstance(override, dict) or set(override) - set(defaults):
            raise ValueError(f'Unknown plot options in {key}')
        config[key] = {**defaults, **override}
    ylabels = config['text']['ylabels']
    if not isinstance(ylabels, dict) or set(ylabels) - set(DEFAULTS['text']['ylabels']) or any(not isinstance(v, str) for v in ylabels.values()):
        raise ValueError('text.ylabels must map supported measurement names to label strings')
    config['text']['ylabels'] = {**DEFAULTS['text']['ylabels'], **ylabels}
    if config['errorbar']['metric'] not in ('variance', 'std'):
        raise ValueError('errorbar.metric must be variance or std')
    if not config['output']['formats'] or set(config['output']['formats']) - {'png', 'pdf'}:
        raise ValueError('output.formats must contain png and/or pdf')
    return config


def figure_output_path(path: Path) -> Path:
    parent = path.parent.parent if path.parent.name in ('png', 'pdf') else path.parent
    result = parent / path.suffix.lstrip('.') / path.name
    result.parent.mkdir(parents=True, exist_ok=True)
    return result


def generate_plots(config_path: Path, data_path: Path | None = None, output_dir: Path | None = None):
    config_path = config_path.resolve()
    config = load_config(config_path)
    data_path = data_path or config_path.parent / config['data']['input']
    output_dir = output_dir or config_path.parent / config['output']['directory']
    with data_path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.setdefault('metric', 'energy')  # Historical Energy chart tables.
        row.setdefault('quantity', 'delta')  # Historical delta-only summary tables.
    metrics = list(dict.fromkeys(r['metric'] for r in rows))
    if not metrics or set(metrics) - {'energy', 'entropy'}:
        raise ValueError('Expected energy and/or entropy summary rows')
    measurements = list(dict.fromkeys((r['metric'], r['quantity']) for r in rows))
    if any(q not in ('delta', '0', '1') for _, q in measurements):
        raise ValueError('quantity must be delta, 0 or 1')
    if len(rows) != 8 * len(measurements) or len({(r['metric'], r['quantity'], r['stage'], r['group']) for r in rows}) != len(rows):
        raise ValueError('Expected one task: three zero-shot and five TPT rows per measurement')
    files = []
    for metric_name, quantity in measurements:
        measurement = f'delta_{metric_name}' if quantity == 'delta' else f'{metric_name}_{quantity}'
        label_key = metric_name if quantity == 'delta' else measurement
        for stage, groups in GROUPS.items():
            indexed = {r['group']: r for r in rows if r['stage'] == stage and r['metric'] == metric_name and r['quantity'] == quantity}
            if set(indexed) != set(groups):
                raise ValueError(f'Missing or unknown groups in {stage}')
            fig, axis = plt.subplots(figsize=config['figure']['figsize'], dpi=config['figure']['dpi'])
            extents = [0.0]
            for index, group in enumerate(groups):
                row = indexed[group]
                count = int(row['count'])
                if count == 0:
                    if any(row[k] not in ('', 'None') for k in ('mean', 'variance', 'std')):
                        raise ValueError('Empty groups must have null statistics')
                    axis.annotate('n=0\nundefined', (index, 0), xytext=(0, 5), textcoords='offset points',
                                  ha='center', va='bottom', fontsize=9, color='#777777')
                    continue
                value, error = float(row['mean']), float(row[config['errorbar']['metric']])
                if count < 0 or not np.isfinite([value, error]).all() or error < 0:
                    raise ValueError('Invalid bar value or error')
                color = config['bars']['colors'][index % len(config['bars']['colors'])]
                axis.bar(index, value, width=config['bars']['width'],
                         facecolor=to_rgba(color, config['bars']['face_alpha']),
                         edgecolor=to_rgba(color, config['bars']['edge_alpha']),
                         linewidth=config['bars']['edge_width'], yerr=error,
                         error_kw={'ecolor': config['errorbar']['color'],
                                   'elinewidth': config['errorbar']['linewidth'],
                                   'capsize': config['errorbar']['capsize']}, zorder=3)
                extents.extend([value - error, value + error])
                if config['text']['value_labels']:
                    axis.annotate(format(value, config['text']['format']) + f'\nn={count}',
                                  (index, value + error), xytext=(0, 5), textcoords='offset points',
                                  ha='center', va='bottom', fontsize=9)
            low, high = min(extents), max(extents)
            span = max(high - low, 1.0)
            axis.set_ylim(low - 0.08 * span, high + 0.25 * span)
            axis.set_xlim(-0.6, len(groups) - 0.4)
            axis.set_xticks(range(len(groups)), [LABELS[g].replace(' → ', '\n→ ') for g in groups],
                            rotation=config['axis']['x_tick_rotation'])
            axis.tick_params(labelsize=config['axis']['fontsize'])
            metric = config['errorbar']['metric']
            axis.set_ylabel((config['text']['ylabel'] or config['text']['ylabels'][label_key]) + f' (mean ± {metric}, ddof=0)', fontsize=config['axis']['fontsize'])
            title = 'CLIP zero-shot' if stage == 'zero_shot' else 'After TPT'
            axis.set_title(title + ('\n' + config['text']['title'] if config['text']['title'] else ''))
            axis.axhline(0, color='#555555', linewidth=0.8)
            axis.set_axisbelow(True)
            axis.grid(axis='y', linestyle='--', alpha=config['axis']['grid_alpha'])
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(config['spines']['linewidth'])
                spine.set_color('#283236')
            fig.tight_layout()
            for extension in config['output']['formats']:
                path = figure_output_path(output_dir / f'{stage}_{measurement}.{extension}')
                save_publication_figure(fig, path, dpi=config['output']['dpi'], transparent=config['output']['transparent'], bbox_inches='tight', config=config)
                files.append(path)
            plt.close(fig)
    return files


def make_bundle(data_path: Path, config_path: Path, output_dir: Path, title: str = ''):
    output_dir.mkdir(parents=True, exist_ok=True)
    copy_plot_asset(data_path, output_dir / 'chart_data.csv')
    config = load_config(config_path)
    config['data'] = {'input': 'chart_data.csv', 'source': str(data_path.resolve())}
    config['text']['title'] = title or config['text']['title']
    config['output']['directory'] = '.'
    saved_config = output_dir / 'plot_config.json'
    writable(saved_config).write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    copy_plot_asset(Path(__file__).resolve(), output_dir / 'plot_delta_energy_and_entropy.py')
    return generate_plots(saved_config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parent / 'plot_config.json')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    files = generate_plots(args.config, args.data, args.output_dir)
    print(f'[SUCCESS] Saved {len(files)} figure files')


if __name__ == '__main__':
    main()
