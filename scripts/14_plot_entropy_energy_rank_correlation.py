#!/usr/bin/env python3
"""Draw per-pair rank-correlation histograms following the scientific bar/distribution style."""
from __future__ import annotations

from publication_style import (
    PUBLICATION_DEFAULTS,
    copy_plot_asset,
    publication_config,
    save_publication_figure,
)

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import is_color_like, to_rgba
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(
    publication=dict(PUBLICATION_DEFAULTS),
    figsize=[7.2, 4.6],
    dpi=300,
    bins=40,
    color='#971B49',
    alpha=0.52,
    edge_alpha=0.95,
    edge_width=1.5,
    rwidth=0.86,
    spine_width=2.5,
    spine_color='#283236',
    text_color='#182024',
    grid_color='#DCE3E5',
    grid_alpha=0.8,
    minor_grid_alpha=0.28,
    fontsize=12,
    title=None,
    transparent=True,
)
METRICS = {'kendall_tau': 'Kendall tau-b', 'spearman_rho': "Spearman's rank correlation"}
CRITERION_LABELS = {
    'low_entropy': 'Low Entropy',
    'low_energy': 'Low Energy',
    'high_delta_energy': r'High $\Delta$Energy',
    'high_entropy': 'High Entropy',
    'high_energy': 'High Energy',
    'low_delta_energy': r'Low $\Delta$Energy',
    'high_delta_energy2': r'High $\Delta$Energy$_2$',
    'low_delta_energy2': r'Low $\Delta$Energy$_2$',
}


DELTA_ENERGY_RE = re.compile(r'^(high|low)_delta_energy_n([1-9]\d*)$')
DELTA_ENERGY2_RE = re.compile(r'^(high|low)_delta_energy2_p(\d+(?:p\d+)?)$')


def _criterion_display(c: str) -> str:
    if c in CRITERION_LABELS:
        return CRITERION_LABELS[c]
    match = DELTA_ENERGY_RE.match(c)
    if match:
        direction, n_str = match.groups()
        prefix = 'High' if direction == 'high' else 'Low'
        return rf'{prefix} $\Delta$Energy (n={n_str})'
    match2 = DELTA_ENERGY2_RE.match(c)
    if match2:
        direction, p_slug = match2.groups()
        prefix = 'High' if direction == 'high' else 'Low'
        pct = round(float(p_slug.replace('p', '.')) * 100.0, 4)
        return rf'{prefix} $\Delta$Energy$_2$ (p={pct:g}%)'
    return c.replace('_', ' ').title()


def _pair_display(c_a: str, c_b: str) -> str:
    return f'{_criterion_display(c_a)} vs {_criterion_display(c_b)}'


@publication_config
def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) - set(DEFAULTS):
        raise ValueError('Plot config must be a mapping with supported keys')
    config = {**DEFAULTS, **config}
    if type(config['bins']) is not int or config['bins'] < 1:
        raise ValueError('bins must be a positive integer')
    for key in ('dpi', 'fontsize', 'spine_width'):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if type(config['edge_width']) not in (int, float) or not math.isfinite(config['edge_width']) or config['edge_width'] < 0:
        raise ValueError('edge_width must be finite and non-negative')
    for key in ('alpha', 'edge_alpha', 'grid_alpha', 'minor_grid_alpha'):
        if type(config[key]) not in (int, float) or not 0 <= config[key] <= 1:
            raise ValueError(f'{key} must be in [0, 1]')
    if type(config['rwidth']) not in (int, float) or not 0 < config['rwidth'] <= 1:
        raise ValueError('rwidth must be in (0, 1]')
    if (not isinstance(config['figsize'], list) or len(config['figsize']) != 2 or
            any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in config['figsize'])):
        raise ValueError('figsize must contain two finite positive numbers')
    if config['title'] is not None and not isinstance(config['title'], str):
        raise ValueError('title must be a string or null')
    if type(config['transparent']) is not bool:
        raise ValueError('transparent must be a boolean')
    for key in ('color', 'spine_color', 'text_color', 'grid_color'):
        if not is_color_like(config[key]):
            raise ValueError(f'Invalid {key}')
    return config


def _rc_style(config):
    bg = 'none' if config['transparent'] else 'white'
    fs = config['fontsize']
    return {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': fs,
        'mathtext.fontset': 'stixsans',
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': bg,
        'axes.facecolor': bg,
        'savefig.facecolor': bg,
        'savefig.edgecolor': bg,
        'axes.linewidth': config['spine_width'],
        'axes.edgecolor': config['spine_color'],
        'axes.labelcolor': config['text_color'],
        'axes.titlecolor': config['text_color'],
        'axes.labelsize': fs,
        'axes.titlesize': fs + 1,
        'axes.titleweight': 'regular',
        'axes.axisbelow': True,
        'axes.spines.top': True,
        'axes.spines.right': True,
        'axes.spines.bottom': True,
        'axes.spines.left': True,
        'xtick.labelsize': max(fs - 1, 8),
        'ytick.labelsize': max(fs - 1, 8),
        'xtick.color': config['spine_color'],
        'ytick.color': config['spine_color'],
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': False,
        'ytick.right': True,
        'xtick.major.size': 4.2,
        'xtick.major.width': 1.1,
        'ytick.major.size': 4.2,
        'ytick.major.width': 1.1,
        'ytick.minor.size': 2.2,
        'ytick.minor.width': 0.8,
    }


def _group_records_by_pair(records):
    """Group sample_scores rows by criterion pair; preserve legacy single-pair schema."""
    has_pairs = bool(records) and ('criterion_a' in records[0] and 'criterion_b' in records[0])
    if not has_pairs:
        return [(None, None, None, records)]
    grouped = {}
    order = []
    for row in records:
        c_a = row.get('criterion_a') or 'low_entropy'
        c_b = row.get('criterion_b') or 'low_energy'
        pair = row.get('pair') or f'{c_a}__vs__{c_b}'
        key = (c_a, c_b, pair)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)
    return [(c_a, c_b, pair, grouped[(c_a, c_b, pair)]) for (c_a, c_b, pair) in order]


def draw_bundle(directory):
    directory = Path(directory).resolve()
    config = load_config(directory / 'plot_config.yaml')
    metadata = json.loads((directory / 'plot_metadata.json').read_text(encoding='utf-8'))
    with (directory / 'sample_scores.csv').open(newline='', encoding='utf-8') as stream:
        records = list(csv.DictReader(stream))
    groups = _group_records_by_pair(records)
    multi_pair = len(groups) > 1

    figures = []
    summaries = {}
    pair_summaries = {}
    face_rgba = to_rgba(config['color'], config['alpha'])
    edge_rgba = to_rgba(config['color'], config['edge_alpha'])

    for c_a, c_b, pair, subset in groups:
        pair_stats = {}
        for metric, label in METRICS.items():
            values = [float(row[metric]) for row in subset if row[metric] not in ('', 'null', 'None')]
            if any(not math.isfinite(x) or not -1.000000001 <= x <= 1.000000001 for x in values):
                raise ValueError(f'Invalid saved correlation: {metric}')
            mean = statistics.mean(values) if values else None
            std = statistics.pstdev(values) if values else None
            stat_dict = dict(
                count=len(subset),
                valid_count=len(values),
                invalid_count=len(subset) - len(values),
                mean=mean,
                std=std,
                std_ddof=0,
            )
            pair_stats[metric] = stat_dict
            if not multi_pair:
                summaries[metric] = stat_dict

            with plt.rc_context(_rc_style(config)):
                fig, ax = plt.subplots(figsize=config['figsize'])
                edges = np.linspace(-1.0, 1.0, config['bins'] + 1)
                counts, _ = np.histogram(values, bins=edges)
                widths = np.diff(edges) * config['rwidth']
                centers = edges[:-1] + np.diff(edges) / 2.0
                ax.bar(
                    centers,
                    counts,
                    width=widths,
                    color=face_rgba,
                    edgecolor=edge_rgba,
                    linewidth=config['edge_width'],
                    zorder=3,
                )
                max_count = int(counts.max()) if len(counts) else 0
                ax.set_ylim(0, max(max_count * 1.18, 1.0))
                ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
                ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
                ax.grid(
                    True, which='major', axis='y', color=config['grid_color'],
                    linestyle='--', linewidth=0.75, alpha=config['grid_alpha'],
                )
                ax.grid(
                    True, which='minor', axis='y', color=config['grid_color'],
                    linestyle='--', linewidth=0.45, alpha=config['minor_grid_alpha'],
                )
                ax.grid(False, axis='x')

                if values:
                    ax.axvline(mean, color=config['spine_color'], linestyle='--', linewidth=1.6, alpha=0.9, zorder=4)
                annotation = (f'mean = {mean:.4f}\nstd = {std:.4f}' if values else 'mean = n/a\nstd = n/a')
                annotation += f'\nvalid = {len(values)} / {len(subset)}'
                ax.text(
                    0.03, 0.955, annotation,
                    transform=ax.transAxes,
                    va='top',
                    ha='left',
                    fontsize=max(config['fontsize'] - 1.5, 8.5),
                    color=config['text_color'],
                    bbox=dict(facecolor='white', alpha=0.86, edgecolor='none', boxstyle='round,pad=0.3'),
                    zorder=5,
                )
                base_title = metadata.get('title', '') if config['title'] is None else config['title']
                if c_a and c_b and base_title:
                    title = f'{_pair_display(c_a, c_b)}\n{base_title}'
                elif c_a and c_b and config['title'] is None:
                    title = _pair_display(c_a, c_b)
                else:
                    title = base_title
                ax.set(xlabel=label, ylabel='Number of original images', xlim=(-1.04, 1.04))
                if title:
                    ax.set_title(title, pad=8)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(config['spine_width'])
                    spine.set_edgecolor(config['spine_color'])
                fig.tight_layout()
                stem = f'{metric}__{pair}_distribution' if multi_pair else f'{metric}_distribution'
                for fmt in ('png', 'pdf'):
                    target = directory / fmt / f'{stem}.{fmt}'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    save_publication_figure(
                        fig, target, dpi=config['dpi'], bbox_inches='tight', pad_inches=0.04,
                        transparent=config['transparent'], config=config,
                    )
                    figures.append(str(target.relative_to(directory)))
                plt.close(fig)
        if pair is not None:
            pair_summaries[pair] = pair_stats

    manifest = {
        'figures': figures,
        'statistics': summaries if not multi_pair else pair_summaries,
        'std_definition': 'Population std over valid images, ddof=0',
    }
    if pair_summaries:
        manifest['pair_statistics'] = pair_summaries
    (directory / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    return figures


def make_bundle(source, config, directory, title):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for origin, name in ((Path(source), 'sample_scores.csv'), (Path(config), 'plot_config.yaml'),
                         (Path(__file__), 'plot_rank_correlation.py')):
        destination = directory / name
        if origin.resolve() != destination.resolve():
            copy_plot_asset(origin, destination)
    (directory / 'plot_metadata.json').write_text(json.dumps({'title': title}) + '\n', encoding='utf-8')
    return draw_bundle(directory)


def redraw_run_tasks(run_dir, config_path):
    run_dir = Path(run_dir).resolve()
    config_path = Path(config_path).resolve()
    load_config(config_path)
    bundles = []
    for marker in sorted(run_dir.rglob('COMPLETED.json')):
        if marker.parent.name != 'metadata' or not marker.parent.parent.name.startswith('seed_'):
            continue
        task_root = marker.parent.parent
        for candidate in (task_root / 'plots/distributions', task_root / 'plots'):
            if (candidate / 'sample_scores.csv').is_file():
                bundles.append(candidate)
                break
    if not bundles:
        raise ValueError(f'No completed task plot bundles found in {run_dir}')
    total_figures = 0
    for bundle in bundles:
        for origin, name in ((config_path, 'plot_config.yaml'), (Path(__file__), 'plot_rank_correlation.py')):
            destination = bundle / name
            if origin.resolve() != destination.resolve():
                copy_plot_asset(origin, destination)
        total_figures += len(draw_bundle(bundle))
    run_plot_cfg = run_dir / 'metadata/plot_config.yaml'
    if run_plot_cfg.is_file() and config_path != run_plot_cfg.resolve():
        copy_plot_asset(config_path, run_plot_cfg)
    return len(bundles), total_figures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Redraw a saved plots directory')
    parser.add_argument('--run-dir', type=Path, help='Batch-redraw all completed task plot bundles in a run')
    parser.add_argument('--scores', type=Path, help='Task metrics/sample_scores.csv')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/visualization/14_entropy_energy_rank_correlation.yaml')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--title', default='View-selection rank correlation agreement')
    args = parser.parse_args(argv)
    if args.run_dir:
        if args.bundle or args.scores or args.output_dir:
            parser.error('--run-dir cannot be combined with --bundle, --scores, or --output-dir')
        count, figures = redraw_run_tasks(args.run_dir, args.config)
        print(f'[SUCCESS] Redrew {count} completed task plot bundles ({figures} figure files) in {args.run_dir}')
    elif args.bundle:
        if args.scores or args.output_dir:
            parser.error('--bundle cannot be combined with --scores or --output-dir')
        draw_bundle(args.bundle)
    else:
        if not args.scores or not args.output_dir:
            parser.error('Provide --run-dir, --bundle, or both --scores and --output-dir')
        make_bundle(args.scores, args.config, args.output_dir, args.title)


if __name__ == '__main__':
    main()
