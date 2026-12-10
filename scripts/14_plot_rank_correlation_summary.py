#!/usr/bin/env python3
"""Draw grouped rank-correlation comparison bar charts following the plot-bar-charts skill."""
from __future__ import annotations

from publication_style import chart_csv_output
from publication_style import (PUBLICATION_DEFAULTS, publication_config,
                               save_publication_figure, copy_plot_asset)

import argparse
import csv
import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import is_color_like, to_rgba
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/visualization/14_rank_correlation_summary.yaml'
METRICS = {
    'kendall_tau': 'Mean Kendall tau-b across images',
    'spearman_rho': "Mean Spearman's rank correlation across images",
}
SKILL_PALETTE = ['#9BBEC0', '#4C79A2', '#CC95A1', '#80587E', '#971B49', '#BE8747', '#7FB1B1']

DEFAULTS = {"publication": dict(PUBLICATION_DEFAULTS),
    'data': {
        'input': 'chart_data.csv',
        'source': '',
        'group_column': 'group_label',
        'series_column': 'model',
        'error_definition': 'sample standard deviation across seeds (ddof=1); blank for one seed',
    },
    'figure': {'figsize': [7.4, 4.6], 'dpi': 140},
    'font': {
        'family': 'sans-serif',
        'sans_serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'size': 12,
        'title_size': 13,
        'label_size': 12,
        'tick_size': 11,
        'legend_size': 10.5,
    },
    'colors': {
        'dark': '#182024',
        'axis': '#283236',
        'grid': '#DCE3E5',
    },
    'bars': {
        'group_width': 0.74,
        'face_alpha': 0.52,
        'edge_alpha': 0.95,
        'edge_width': 2.0,
        'colors': list(SKILL_PALETTE),
    },
    'errorbar': {
        'enabled': True,
        'color': '#283236',
        'alpha': 0.82,
        'linewidth': 1.05,
        'capsize': 3.2,
        'capthick': 1.05,
    },
    'value_labels': {'enabled': True, 'format': '.4f', 'fontsize': 9.5, 'offset_fraction': 0.035},
    'axis': {
        'target_y_ticks': 6,
        'y_minor_subdivisions': 2,
        'x_tick_rotation': 0,
        'zero_baseline': True,
        'ylim': None,
        'headroom': 0.28,
    },
    'grid': {
        'major_alpha': 0.80,
        'minor_alpha': 0.28,
        'major_width': 0.75,
        'minor_width': 0.45,
        'linestyle': '--',
    },
    'spines': {'top': True, 'right': True, 'linewidth': 2.5, 'color': '#283236'},
    'legend': {'enabled': True, 'loc': 'upper center', 'frameon': False},
    'text': {'title': None, 'xlabel': None},
    'output': {'formats': ['png', 'pdf'], 'dpi': 300, 'transparent': True, 'filename_suffix': '_comparison'},
}


def _is_num(value):
    return type(value) in (int, float) and math.isfinite(value)


@publication_config
def load_config(path=None):
    loaded = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(loaded, dict) or set(loaded) - set(DEFAULTS):
            raise ValueError('Summary plot config must be a mapping with supported sections')
    config = {}
    for section, defaults in DEFAULTS.items():
        override = loaded.get(section, {})
        if not isinstance(override, dict) or set(override) - set(defaults):
            raise ValueError(f'Unknown options in summary plot config section: {section}')
        config[section] = {**defaults, **override}

    figsize = config['figure']['figsize']
    if not isinstance(figsize, list) or len(figsize) != 2 or any(not _is_num(x) or x <= 0 for x in figsize):
        raise ValueError('figure.figsize must contain two finite positive numbers')
    if not _is_num(config['figure']['dpi']) or config['figure']['dpi'] <= 0:
        raise ValueError('figure.dpi must be finite and positive')

    font = config['font']
    if not isinstance(font['family'], str) or not font['family']:
        raise ValueError('font.family must be a nonempty string')
    if not isinstance(font['sans_serif'], list) or not font['sans_serif'] or any(not isinstance(s, str) for s in font['sans_serif']):
        raise ValueError('font.sans_serif must be a nonempty list of font names')
    for key in ('size', 'title_size', 'label_size', 'tick_size', 'legend_size'):
        if not _is_num(font[key]) or font[key] <= 0:
            raise ValueError(f'font.{key} must be finite and positive')

    for key in ('dark', 'axis', 'grid'):
        if not is_color_like(config['colors'][key]):
            raise ValueError(f'colors.{key} must be a valid color')

    bars = config['bars']
    if not _is_num(bars['group_width']) or not 0 < bars['group_width'] <= 0.95:
        raise ValueError('bars.group_width must be in (0, 0.95]')
    for key in ('face_alpha', 'edge_alpha'):
        if not _is_num(bars[key]) or not 0 <= bars[key] <= 1:
            raise ValueError(f'bars.{key} must be in [0, 1]')
    if not _is_num(bars['edge_width']) or bars['edge_width'] < 0:
        raise ValueError('bars.edge_width must be non-negative')
    if not isinstance(bars['colors'], list) or not bars['colors'] or any(not is_color_like(c) for c in bars['colors']):
        raise ValueError('bars.colors must be a nonempty list of valid colors')

    err = config['errorbar']
    if type(err['enabled']) is not bool or not is_color_like(err['color']):
        raise ValueError('Invalid errorbar.enabled or errorbar.color')
    if not _is_num(err['alpha']) or not 0 <= err['alpha'] <= 1:
        raise ValueError('errorbar.alpha must be in [0, 1]')
    for key in ('linewidth', 'capsize', 'capthick'):
        if not _is_num(err[key]) or err[key] < 0:
            raise ValueError(f'errorbar.{key} must be non-negative')

    vl = config['value_labels']
    if type(vl['enabled']) is not bool or not isinstance(vl['format'], str) or not vl['format']:
        raise ValueError('Invalid value_labels.enabled or value_labels.format')
    if not _is_num(vl['fontsize']) or vl['fontsize'] <= 0 or not _is_num(vl['offset_fraction']) or vl['offset_fraction'] < 0:
        raise ValueError('Invalid value_labels.fontsize or value_labels.offset_fraction')

    axis = config['axis']
    for key in ('target_y_ticks', 'y_minor_subdivisions'):
        if type(axis[key]) is not int or axis[key] < 1:
            raise ValueError(f'axis.{key} must be a positive integer')
    if not _is_num(axis['x_tick_rotation']) or type(axis['zero_baseline']) is not bool:
        raise ValueError('Invalid axis.x_tick_rotation or axis.zero_baseline')
    if not _is_num(axis['headroom']) or axis['headroom'] < 0:
        raise ValueError('axis.headroom must be non-negative')
    if axis['ylim'] is not None:
        if (not isinstance(axis['ylim'], list) or len(axis['ylim']) != 2 or
                any(not _is_num(x) for x in axis['ylim']) or axis['ylim'][0] >= axis['ylim'][1]):
            raise ValueError('axis.ylim must be null or [ymin, ymax] with ymin < ymax')

    grid = config['grid']
    for key in ('major_alpha', 'minor_alpha'):
        if not _is_num(grid[key]) or not 0 <= grid[key] <= 1:
            raise ValueError(f'grid.{key} must be in [0, 1]')
    for key in ('major_width', 'minor_width'):
        if not _is_num(grid[key]) or grid[key] < 0:
            raise ValueError(f'grid.{key} must be non-negative')
    if not isinstance(grid['linestyle'], str) or not grid['linestyle']:
        raise ValueError('grid.linestyle must be a nonempty string')

    spines = config['spines']
    if type(spines['top']) is not bool or type(spines['right']) is not bool:
        raise ValueError('spines.top and spines.right must be booleans')
    if not _is_num(spines['linewidth']) or spines['linewidth'] < 0 or not is_color_like(spines['color']):
        raise ValueError('Invalid spines.linewidth or spines.color')

    legend = config['legend']
    if type(legend['enabled']) is not bool or type(legend['frameon']) is not bool or not isinstance(legend['loc'], str):
        raise ValueError('Invalid legend configuration')

    for key in ('title', 'xlabel'):
        if config['text'][key] is not None and not isinstance(config['text'][key], str):
            raise ValueError(f'text.{key} must be string or null')

    out = config['output']
    if not isinstance(out['formats'], list) or not out['formats'] or set(out['formats']) - {'png', 'pdf'}:
        raise ValueError('output.formats must be a nonempty subset of [png, pdf]')
    if not _is_num(out['dpi']) or out['dpi'] <= 0 or type(out['transparent']) is not bool:
        raise ValueError('Invalid output.dpi or output.transparent')
    if not isinstance(out['filename_suffix'], str):
        raise ValueError('output.filename_suffix must be a string')
    for key in ('input', 'source', 'group_column', 'series_column', 'error_definition'):
        if not isinstance(config['data'][key], str) or (key != 'source' and not config['data'][key]):
            raise ValueError(f'data.{key} must be a nonempty string')
    return config


def _rc_style(config):
    font = config['font']
    colors = config['colors']
    spines = config['spines']
    bg = 'none' if config['output']['transparent'] else 'white'
    return {
        'font.family': font['family'],
        'font.sans-serif': font['sans_serif'],
        'font.size': font['size'],
        'mathtext.fontset': 'stixsans',
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'figure.dpi': config['figure']['dpi'],
        'figure.facecolor': bg,
        'axes.facecolor': bg,
        'savefig.facecolor': bg,
        'savefig.edgecolor': bg,
        'axes.linewidth': spines['linewidth'],
        'axes.edgecolor': spines['color'],
        'axes.labelcolor': colors['dark'],
        'axes.titlecolor': colors['dark'],
        'axes.labelsize': font['label_size'],
        'axes.titlesize': font['title_size'],
        'axes.titleweight': 'regular',
        'axes.axisbelow': True,
        'axes.spines.top': spines['top'],
        'axes.spines.right': spines['right'],
        'axes.spines.bottom': True,
        'axes.spines.left': True,
        'xtick.labelsize': font['tick_size'],
        'ytick.labelsize': font['tick_size'],
        'xtick.color': colors['axis'],
        'ytick.color': colors['axis'],
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': False,
        'ytick.right': True,
        'xtick.major.size': 0,
        'ytick.major.size': 4.2,
        'ytick.major.width': 1.1,
        'ytick.minor.size': 2.2,
        'ytick.minor.width': 0.8,
        'legend.fontsize': font['legend_size'],
        'legend.frameon': config['legend']['frameon'],
        'legend.handlelength': 1.4,
        'legend.handletextpad': 0.5,
        'legend.labelspacing': 0.35,
    }


def draw_bundle(directory):
    directory = Path(directory).resolve()
    config = load_config(directory / 'plot_config.yaml')
    metadata_path = directory / 'plot_metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.is_file() else {}
    data_path = directory / config['data']['input']
    with data_path.open(newline='', encoding='utf-8') as stream:
        raw_rows = list(csv.DictReader(stream))
    if not raw_rows:
        raise ValueError(f'No chart rows in {data_path}')

    group_col = config['data']['group_column']
    series_col = config['data']['series_column']
    by_metric = {}
    for row in raw_rows:
        metric = row.get('metric', '')
        if metric not in METRICS:
            raise ValueError(f'Unsupported metric in chart data: {metric!r}')
        group = row.get(group_col, '')
        series = row.get(series_col, '')
        if not group or not series:
            raise ValueError(f'Missing {group_col} or {series_col} in chart data')
        val_raw = row.get('mean_across_seeds', '')
        if val_raw in ('', 'null', 'None'):
            raise ValueError(f'Missing mean_across_seeds for ({metric}, {group}, {series})')
        val = float(val_raw)
        if not math.isfinite(val) or not -1.000000001 <= val <= 1.000000001:
            raise ValueError(f'Invalid mean_across_seeds={val} for ({metric}, {group}, {series})')
        err_raw = row.get('mean_seed_std', '')
        err = None if err_raw in ('', 'null', 'None') else float(err_raw)
        if err is not None and (not math.isfinite(err) or err < 0):
            raise ValueError(f'Invalid mean_seed_std={err} for ({metric}, {group}, {series})')
        bucket = by_metric.setdefault(metric, {'groups': [], 'series': [], 'cells': {}})
        if group not in bucket['groups']:
            bucket['groups'].append(group)
        if series not in bucket['series']:
            bucket['series'].append(series)
        if (group, series) in bucket['cells']:
            raise ValueError(f'Duplicate chart cell: ({metric}, {group}, {series})')
        bucket['cells'][(group, series)] = (val, err, int(row.get('seed_count', 0) or 0))

    figures = []
    for metric in METRICS:
        if metric not in by_metric:
            continue
        bucket = by_metric[metric]
        groups, series_list, cells = bucket['groups'], bucket['series'], bucket['cells']
        missing = [(g, s) for g in groups for s in series_list if (g, s) not in cells]
        if missing:
            raise ValueError(f'Incomplete grouped bar combinations for {metric}: {missing}')

        width_scale = max(config['figure']['figsize'][0], 1.25 * len(groups) + 2.2)
        figsize = [width_scale, config['figure']['figsize'][1]]
        with plt.rc_context(_rc_style(config)):
            fig, ax = plt.subplots(figsize=figsize)
            x = np.arange(len(groups), dtype=float)
            n_series = len(series_list)
            total_width = config['bars']['group_width']
            bar_width = total_width / n_series
            offsets = (np.arange(n_series, dtype=float) - (n_series - 1) / 2.0) * bar_width
            palette = config['bars']['colors']

            all_vals = [cells[(g, s)][0] for g in groups for s in series_list]
            all_errs = [cells[(g, s)][1] or 0.0 for g in groups for s in series_list]
            y_low = min(v - e for v, e in zip(all_vals, all_errs))
            y_high = max(v + e for v, e in zip(all_vals, all_errs))
            lower = 0.0 if (config['axis']['zero_baseline'] and y_low >= 0) else (y_low - 0.06 * max(y_high - y_low, 0.1))
            data_span = max(y_high - lower, 0.1)

            err_cfg = config['errorbar']
            err_kw = {
                'ecolor': to_rgba(err_cfg['color'], err_cfg['alpha']),
                'elinewidth': err_cfg['linewidth'],
                'capsize': err_cfg['capsize'],
                'capthick': err_cfg['capthick'],
            }

            texts = []
            for idx, series in enumerate(series_list):
                base_color = palette[idx % len(palette)]
                face = to_rgba(base_color, config['bars']['face_alpha'])
                edge = to_rgba(base_color, config['bars']['edge_alpha'])
                vals = [cells[(g, series)][0] for g in groups]
                errs = [cells[(g, series)][1] for g in groups]
                pos = x + offsets[idx]
                rects = ax.bar(
                    pos,
                    vals,
                    width=bar_width * 0.80,
                    label=series,
                    color=face,
                    edgecolor=edge,
                    linewidth=config['bars']['edge_width'],
                    zorder=3,
                )
                if err_cfg['enabled']:
                    for px, v, e in zip(pos, vals, errs):
                        if e is not None:
                            ax.errorbar(px, v, yerr=e, fmt='none', zorder=4, **err_kw)
                if config['value_labels']['enabled']:
                    offset = config['value_labels']['offset_fraction'] * data_span
                    for rect, v, e in zip(rects, vals, errs):
                        pad = e or 0.0
                        y_pos = (v + pad + offset) if v >= 0 else (v - pad - offset)
                        va = 'bottom' if v >= 0 else 'top'
                        txt = ax.text(
                            rect.get_x() + rect.get_width() / 2.0,
                            y_pos,
                            format(v, config['value_labels']['format']),
                            ha='center',
                            va=va,
                            fontsize=config['value_labels']['fontsize'],
                            color=config['colors']['dark'],
                            clip_on=False,
                        )
                        texts.append(txt)

            if config['axis']['ylim'] is not None:
                ax.set_ylim(config['axis']['ylim'])
            else:
                upper = y_high + config['axis']['headroom'] * data_span
                ax.set_ylim(lower, upper)

            ax.yaxis.set_major_locator(
                mticker.MaxNLocator(
                    nbins=config['axis']['target_y_ticks'],
                    steps=[1, 2, 2.5, 5, 10],
                    min_n_ticks=4,
                )
            )
            ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(config['axis']['y_minor_subdivisions']))
            grid_cfg = config['grid']
            ax.grid(True, which='major', axis='y', color=config['colors']['grid'],
                    linestyle=grid_cfg['linestyle'], linewidth=grid_cfg['major_width'], alpha=grid_cfg['major_alpha'])
            ax.grid(True, which='minor', axis='y', color=config['colors']['grid'],
                    linestyle=grid_cfg['linestyle'], linewidth=grid_cfg['minor_width'], alpha=grid_cfg['minor_alpha'])
            ax.grid(False, axis='x')

            if y_low < 0 < y_high:
                ax.axhline(0.0, color=config['colors']['axis'], linewidth=1.0, linestyle='-', zorder=2)

            ax.set_xticks(x)
            ax.set_xticklabels(groups, rotation=config['axis']['x_tick_rotation'],
                               ha='right' if config['axis']['x_tick_rotation'] else 'center')
            xlabel = config['text']['xlabel'] if config['text']['xlabel'] is not None else metadata.get('xlabel', '')
            title = config['text']['title'] if config['text']['title'] is not None else metadata.get('title', '')
            if xlabel:
                ax.set_xlabel(xlabel)
            ax.set_ylabel(METRICS[metric])
            if title:
                ax.set_title(title, pad=10)

            for name, spine in ax.spines.items():
                spine.set_visible(config['spines'].get(name, True))
                spine.set_linewidth(config['spines']['linewidth'])
                spine.set_edgecolor(config['spines']['color'])

            if config['legend']['enabled'] and len(series_list) > 1:
                ax.legend(
                    loc=config['legend']['loc'],
                    ncol=min(len(series_list), 4),
                    columnspacing=1.3,
                )

            fig.tight_layout()
            suffix = config['output']['filename_suffix']
            for fmt in config['output']['formats']:
                target = directory / fmt / f'{metric}{suffix}.{fmt}'
                target.parent.mkdir(parents=True, exist_ok=True)
                save_publication_figure(fig, target, dpi=config['output']['dpi'], bbox_inches='tight', pad_inches=0.04,
                            transparent=config['output']['transparent'], config=config)
                figures.append(str(target.relative_to(directory)))
            plt.close(fig)

    (directory / 'manifest.json').write_text(
        json.dumps({
            'figures': figures,
            'rows': len(raw_rows),
            'error_definition': config['data']['error_definition'],
            'source': config['data']['source'],
        }, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    return figures


def make_bundle(chart_rows, directory, *, title, xlabel, group_column, series_column='model',
                filename_suffix='_comparison', source='', config_path=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path or (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None))
    config['data']['input'] = 'chart_data.csv'
    config['data']['source'] = str(source)
    config['data']['group_column'] = group_column
    config['data']['series_column'] = series_column
    config['output']['filename_suffix'] = filename_suffix
    n_groups = len({row.get(group_column) for row in chart_rows})
    if n_groups >= 5 and config['axis']['x_tick_rotation'] == 0:
        config['axis']['x_tick_rotation'] = 20

    columns = list(dict.fromkeys(k for row in chart_rows for k in row))
    with chart_csv_output(directory / 'chart_data.csv') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else ('' if v is None else v)
             for k, v in row.items()}
            for row in chart_rows
        )
    (directory / 'plot_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (directory / 'plot_metadata.json').write_text(
        json.dumps({'title': title, 'xlabel': xlabel}, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    script_dest = directory / 'plot_rank_correlation_summary.py'
    if Path(__file__).resolve() != script_dest.resolve():
        copy_plot_asset(Path(__file__), script_dest)
    return draw_bundle(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Redraw an existing summary plots bundle directory')
    parser.add_argument('--data', type=Path, help='CSV containing chart_data rows')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    parser.add_argument('--output-dir', type=Path, help='Target bundle directory when using --data')
    parser.add_argument('--title', default='Entropy / Energy Rank Correlation Comparison')
    parser.add_argument('--xlabel', default='')
    parser.add_argument('--group-column', default='group_label')
    parser.add_argument('--series-column', default='model')
    parser.add_argument('--filename-suffix', default='_comparison')
    args = parser.parse_args(argv)
    if args.bundle:
        if args.data or args.output_dir:
            parser.error('--bundle cannot be combined with --data or --output-dir')
        draw_bundle(args.bundle)
    else:
        if not args.data or not args.output_dir:
            parser.error('Provide --bundle, or both --data and --output-dir')
        with args.data.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        make_bundle(
            rows,
            args.output_dir,
            title=args.title,
            xlabel=args.xlabel,
            group_column=args.group_column,
            series_column=args.series_column,
            filename_suffix=args.filename_suffix,
            source=str(args.data.resolve()),
            config_path=args.config,
        )


if __name__ == '__main__':
    main()
