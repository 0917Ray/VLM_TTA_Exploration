#!/usr/bin/env python3
"""Draw two rank-correlation histograms following the scientific bar/distribution style."""
from __future__ import annotations

from publication_style import (PUBLICATION_DEFAULTS, publication_config,
                               save_publication_figure, copy_plot_asset)

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import is_color_like, to_rgba
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(publication=dict(PUBLICATION_DEFAULTS),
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


def draw_bundle(directory):
    directory = Path(directory).resolve()
    config = load_config(directory / 'plot_config.yaml')
    metadata = json.loads((directory / 'plot_metadata.json').read_text(encoding='utf-8'))
    with (directory / 'sample_scores.csv').open(newline='', encoding='utf-8') as stream:
        records = list(csv.DictReader(stream))
    figures, summaries = [], {}
    face_rgba = to_rgba(config['color'], config['alpha'])
    edge_rgba = to_rgba(config['color'], config['edge_alpha'])

    for metric, label in METRICS.items():
        values = [float(row[metric]) for row in records if row[metric] not in ('', 'null', 'None')]
        if any(not math.isfinite(x) or not -1.000000001 <= x <= 1.000000001 for x in values):
            raise ValueError(f'Invalid saved correlation: {metric}')
        mean = statistics.mean(values) if values else None
        std = statistics.pstdev(values) if values else None
        summaries[metric] = dict(count=len(records), valid_count=len(values),
                                 invalid_count=len(records) - len(values), mean=mean, std=std, std_ddof=0)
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
            ax.grid(True, which='major', axis='y', color=config['grid_color'],
                    linestyle='--', linewidth=0.75, alpha=config['grid_alpha'])
            ax.grid(True, which='minor', axis='y', color=config['grid_color'],
                    linestyle='--', linewidth=0.45, alpha=config['minor_grid_alpha'])
            ax.grid(False, axis='x')

            if values:
                ax.axvline(mean, color=config['spine_color'], linestyle='--', linewidth=1.6, alpha=0.9, zorder=4)
            annotation = (f'mean = {mean:.4f}\nstd = {std:.4f}' if values else 'mean = n/a\nstd = n/a')
            annotation += f'\nvalid = {len(values)} / {len(records)}'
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
            title = metadata['title'] if config['title'] is None else config['title']
            ax.set(xlabel=label, ylabel='Number of original images', xlim=(-1.04, 1.04))
            if title:
                ax.set_title(title, pad=8)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(config['spine_width'])
                spine.set_edgecolor(config['spine_color'])
            fig.tight_layout()
            for fmt in ('png', 'pdf'):
                target = directory / fmt / f'{metric}_distribution.{fmt}'
                target.parent.mkdir(parents=True, exist_ok=True)
                save_publication_figure(fig, target, dpi=config['dpi'], bbox_inches='tight', pad_inches=0.04,
                            transparent=config['transparent'], config=config)
                figures.append(str(target.relative_to(directory)))
            plt.close(fig)
    (directory / 'manifest.json').write_text(json.dumps(
        {'figures': figures, 'statistics': summaries, 'std_definition': 'Population std over valid images, ddof=0'},
        indent=2, allow_nan=False) + '\n', encoding='utf-8')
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
    bundles = sorted(
        p.parent.parent / 'plots'
        for p in run_dir.rglob('COMPLETED.json')
        if p.parent.name == 'metadata' and p.parent.parent.name.startswith('seed_')
        and (p.parent.parent / 'plots/sample_scores.csv').is_file()
    )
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
    parser.add_argument('--title', default='Entropy / Energy view-ranking agreement')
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
