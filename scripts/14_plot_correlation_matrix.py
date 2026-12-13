#!/usr/bin/env python3
"""Draw rounded-porcelain-tile rank-correlation matrix heatmaps (Luojia x CityU style)."""
from __future__ import annotations

from publication_style import (
    PUBLICATION_DEFAULTS,
    chart_csv_output,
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

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import LinearSegmentedColormap, is_color_like
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/visualization/14_correlation_matrix.yaml'

METRICS = {
    'kendall_tau': r'Kendall $\tau_b$',
    'spearman_rho': r'Spearman $\rho$',
}
DEFAULT_LABELS = {
    'low_entropy': 'Low Entropy',
    'low_energy': 'Low Energy',
    'high_delta_energy': r'High $\Delta$Energy',
    'high_entropy': 'High Entropy',
    'high_energy': 'High Energy',
    'low_delta_energy': r'Low $\Delta$Energy',
    'high_delta_energy2': r'High $\Delta$Energy$_2$',
    'low_delta_energy2': r'Low $\Delta$Energy$_2$',
}

DEFAULTS = {
    'publication': dict(PUBLICATION_DEFAULTS),
    'data': {
        'input': 'matrix_data.csv',
        'source': '',
    },
    'figure': {
        'figsize': [6.0, 5.2],
        'panel_size': [4.3, 4.0],
        'dpi': 140,
    },
    'font': {
        'family': 'sans-serif',
        'sans_serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'size': 11.5,
        'title_size': 12.5,
        'panel_title_size': 10.5,
        'label_size': 11.5,
        'tick_size': 10.5,
        'annotation_size': 11.0,
        'panel_annotation_size': 9.0,
        'colorbar_label_size': 11.0,
    },
    'colors': {
        'dark': '#161E22',
        'axis': '#283236',
        'bad': '#E6EBEC',
    },
    'heatmap': {
        'cmap_colors': ['#004E51', '#9BBEC0', '#FFFFFF', '#CC95A1', '#971B49'],
        'vmin': -1.0,
        'vmax': 1.0,
        'value_format': '.3f',
        'std_format': '.3f',
        'show_std': True,
        'colorbar_ticks': [-1.0, -0.5, 0.0, 0.5, 1.0],
    },
    'labels': dict(DEFAULT_LABELS),
    'overview': {
        'enabled': True,
        'max_panels': 24,
    },
    'text': {
        'title': None,
        'subtitle': None,
    },
    'output': {
        'formats': ['png', 'pdf'],
        'dpi': 300,
        'transparent': True,
    },
}


def _is_num(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _parse_optional_float(raw):
    if raw is None or raw in ('', 'null', 'None', 'n/a'):
        return None
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f'Non-finite numeric value: {raw!r}')
    return val


@publication_config
def load_config(path=None):
    loaded = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(loaded, dict) or set(loaded) - set(DEFAULTS):
            raise ValueError('Correlation matrix plot config must be a mapping with supported sections')
    config = {}
    for section, defaults in DEFAULTS.items():
        override = loaded.get(section, {})
        if not isinstance(override, dict):
            raise ValueError(f'Config section {section} must be a mapping')
        if section != 'labels' and set(override) - set(defaults):
            raise ValueError(f'Unknown options in correlation matrix config section: {section}')
        config[section] = {**defaults, **override}

    for key in ('figsize', 'panel_size'):
        pair = config['figure'][key]
        if not isinstance(pair, list) or len(pair) != 2 or any(not _is_num(x) or x <= 0 for x in pair):
            raise ValueError(f'figure.{key} must contain two finite positive numbers')
    if not _is_num(config['figure']['dpi']) or config['figure']['dpi'] <= 0:
        raise ValueError('figure.dpi must be finite and positive')

    font = config['font']
    if not isinstance(font['family'], str) or not font['family']:
        raise ValueError('font.family must be a nonempty string')
    if not isinstance(font['sans_serif'], list) or not font['sans_serif'] or any(not isinstance(s, str) for s in font['sans_serif']):
        raise ValueError('font.sans_serif must be a nonempty list of font names')
    for key in ('size', 'title_size', 'panel_title_size', 'label_size', 'tick_size',
                'annotation_size', 'panel_annotation_size', 'colorbar_label_size'):
        if not _is_num(font[key]) or font[key] <= 0:
            raise ValueError(f'font.{key} must be finite and positive')

    for key in ('dark', 'axis', 'bad'):
        if not is_color_like(config['colors'][key]):
            raise ValueError(f'colors.{key} must be a valid color')

    heat = config['heatmap']
    if (not isinstance(heat['cmap_colors'], list) or len(heat['cmap_colors']) < 2 or
            any(not is_color_like(c) for c in heat['cmap_colors'])):
        raise ValueError('heatmap.cmap_colors must contain at least two valid colors')
    if not _is_num(heat['vmin']) or not _is_num(heat['vmax']) or heat['vmin'] >= heat['vmax']:
        raise ValueError('heatmap.vmin and heatmap.vmax must be finite numbers with vmin < vmax')
    for key in ('value_format', 'std_format'):
        if not isinstance(heat[key], str) or not heat[key]:
            raise ValueError(f'heatmap.{key} must be a nonempty format string')
    if type(heat['show_std']) is not bool:
        raise ValueError('heatmap.show_std must be a boolean')
    if (not isinstance(heat['colorbar_ticks'], list) or
            any(not _is_num(t) for t in heat['colorbar_ticks'])):
        raise ValueError('heatmap.colorbar_ticks must be a list of finite numbers')

    ov = config['overview']
    if type(ov['enabled']) is not bool or type(ov['max_panels']) is not int or ov['max_panels'] < 1:
        raise ValueError('Invalid overview settings')

    for key in ('title', 'subtitle'):
        if config['text'][key] is not None and not isinstance(config['text'][key], str):
            raise ValueError(f'text.{key} must be string or null')

    out = config['output']
    if not isinstance(out['formats'], list) or not out['formats'] or set(out['formats']) - {'png', 'pdf'}:
        raise ValueError('output.formats must be a nonempty subset of [png, pdf]')
    if not _is_num(out['dpi']) or out['dpi'] <= 0 or type(out['transparent']) is not bool:
        raise ValueError('Invalid output.dpi or output.transparent')
    for key in ('input', 'source'):
        if not isinstance(config['data'][key], str) or (key == 'input' and not config['data'][key]):
            raise ValueError(f'data.{key} must be a string')
    return config


def _rc_style(config):
    font = config['font']
    colors = config['colors']
    pub = config['publication']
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
        'axes.linewidth': pub['spine_width'],
        'axes.edgecolor': pub['frame_color'],
        'axes.labelcolor': colors['dark'],
        'axes.titlecolor': colors['dark'],
        'axes.labelsize': font['label_size'],
        'axes.titlesize': font['title_size'],
        'axes.titleweight': 'regular',
        'xtick.labelsize': font['tick_size'],
        'ytick.labelsize': font['tick_size'],
        'xtick.color': colors['axis'],
        'ytick.color': colors['axis'],
    }


DELTA_ENERGY_RE = re.compile(r'^(high|low)_delta_energy_n([1-9]\d*)$')
DELTA_ENERGY2_RE = re.compile(r'^(high|low)_delta_energy2_p(\d+(?:p\d+)?)$')


def _format_p_percent(p_slug: str) -> str:
    pct = round(float(p_slug.replace('p', '.')) * 100.0, 4)
    return f'{pct:g}%'


def _display_label(criterion: str, config: dict, *, multiline: bool = False) -> str:
    if criterion in config['labels']:
        label = str(config['labels'][criterion])
    else:
        match = DELTA_ENERGY_RE.match(criterion)
        if match:
            direction, n_str = match.groups()
            prefix = 'High' if direction == 'high' else 'Low'
            if multiline:
                return rf'{prefix} $\Delta$Energy' + f'\n(n={n_str})'
            return rf'{prefix} $\Delta$Energy (n={n_str})'
        match2 = DELTA_ENERGY2_RE.match(criterion)
        if match2:
            direction, p_slug = match2.groups()
            prefix = 'High' if direction == 'high' else 'Low'
            pct_str = _format_p_percent(p_slug)
            if multiline:
                return rf'{prefix} $\Delta$Energy$_2$' + f'\n(p={pct_str})'
            return rf'{prefix} $\Delta$Energy$_2$ (p={pct_str})'
        label = criterion.replace('_', ' ').title()
    if multiline and ' ' in label and '\n' not in label:
        parts = label.split(' ', 1)
        return parts[0] + '\n' + parts[1]
    return label


def _build_cmap(config: dict):
    cmap = LinearSegmentedColormap.from_list('luojia_cityu_porcelain', config['heatmap']['cmap_colors'])
    cmap.set_bad(config['colors']['bad'])
    return cmap


def _draw_matrix_on_axis(ax, criteria, cells, config, *, annotation_size, show_xlabels=True, show_ylabels=True):
    m = len(criteria)
    heat = config['heatmap']
    matrix = np.full((m, m), np.nan, dtype=float)
    for i, ca in enumerate(criteria):
        for j, cb in enumerate(criteria):
            cell = cells.get((ca, cb))
            if cell is not None and cell['value'] is not None:
                matrix[i, j] = cell['value']
    cmap = _build_cmap(config)
    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        cmap=cmap,
        vmin=heat['vmin'],
        vmax=heat['vmax'],
        aspect='equal',
        interpolation='nearest',
    )
    scale = 1.0 if m <= 3 else max(0.76, 3.3 / m)
    fs = annotation_size * scale
    for i, ca in enumerate(criteria):
        for j, cb in enumerate(criteria):
            cell = cells.get((ca, cb))
            val = None if cell is None else cell['value']
            std = None if cell is None else cell['std']
            if val is None:
                text = 'N/A'
            elif i == j:
                text = format(val, heat['value_format'])
            elif heat['show_std'] and std is not None:
                text = f"{format(val, heat['value_format'])}\n±{format(std, heat['std_format'])}"
            else:
                text = format(val, heat['value_format'])
            ax.text(
                j, i, text,
                ha='center', va='center',
                fontsize=fs,
                fontweight='bold',
                color=config['colors']['dark'],
                zorder=4,
            )
    ax.set_xlim(-0.54, m - 0.46)
    ax.set_ylim(m - 0.46, -0.54)
    ax.set_xticks(range(m))
    ax.set_yticks(range(m))
    if show_xlabels:
        xlabels = [_display_label(c, config, multiline=(m <= 4)) for c in criteria]
        rotation = 0 if m <= 4 else 25
        ax.set_xticklabels(xlabels, rotation=rotation, ha='right' if rotation else 'center')
    else:
        ax.set_xticklabels([])
    if show_ylabels:
        ax.set_yticklabels([_display_label(c, config, multiline=False) for c in criteria])
    else:
        ax.set_yticklabels([])
    ax.set_aspect('equal')
    return image


def _load_scopes(raw_rows):
    """Group matrix CSV rows into ordered (scope_id, metric) buckets preserving file order."""
    scopes = {}
    scope_order = []
    for row in raw_rows:
        scope_id = row.get('scope_id') or 'matrix'
        metric = row.get('metric', '')
        if metric not in METRICS:
            raise ValueError(f'Unsupported metric in matrix data: {metric!r}')
        ca = row.get('criterion_a', '')
        cb = row.get('criterion_b', '')
        if not ca or not cb:
            raise ValueError('Missing criterion_a or criterion_b in matrix data')
        val = _parse_optional_float(row.get('value'))
        if val is not None and not -1.000000001 <= val <= 1.000000001:
            raise ValueError(f'Out-of-range correlation value={val} for ({scope_id}, {metric}, {ca}, {cb})')
        std = _parse_optional_float(row.get('std'))
        if std is not None and std < 0:
            raise ValueError(f'Negative std={std} for ({scope_id}, {metric}, {ca}, {cb})')
        key = (scope_id, metric)
        if key not in scopes:
            scopes[key] = {
                'scope_id': scope_id,
                'metric': metric,
                'scope_title': row.get('scope_title', ''),
                'dataset': row.get('dataset', ''),
                'model': row.get('model', ''),
                'views': row.get('views', ''),
                'seed_label': row.get('seed_label', ''),
                'std_kind': row.get('std_kind', ''),
                'criteria': [],
                'cells': {},
            }
            scope_order.append(key)
        bucket = scopes[key]
        if ca not in bucket['criteria']:
            bucket['criteria'].append(ca)
        if cb not in bucket['criteria']:
            bucket['criteria'].append(cb)
        if (ca, cb) in bucket['cells']:
            raise ValueError(f'Duplicate matrix cell: ({scope_id}, {metric}, {ca}, {cb})')
        bucket['cells'][(ca, cb)] = {
            'value': val,
            'std': std,
            'std_kind': row.get('std_kind', ''),
        }
    return [scopes[k] for k in scope_order]


def draw_bundle(directory):
    directory = Path(directory).resolve()
    config = load_config(directory / 'plot_config.yaml')
    meta_path = directory / 'plot_metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
    data_path = directory / config['data']['input']
    with data_path.open(newline='', encoding='utf-8') as stream:
        raw_rows = list(csv.DictReader(stream))
    if not raw_rows:
        raise ValueError(f'No matrix rows in {data_path}')

    buckets = _load_scopes(raw_rows)
    single_scope_ids = list(dict.fromkeys(b['scope_id'] for b in buckets))
    single_scope = len(single_scope_ids) == 1
    figures = []

    for bucket in buckets:
        criteria = bucket['criteria']
        metric = bucket['metric']
        m = len(criteria)
        base_w, base_h = config['figure']['figsize']
        figsize = [max(base_w, 1.35 * m + 2.0), max(base_h, 1.25 * m + 1.4)]
        with plt.rc_context(_rc_style(config)):
            fig, ax = plt.subplots(figsize=figsize)
            image = _draw_matrix_on_axis(
                ax, criteria, bucket['cells'], config,
                annotation_size=config['font']['annotation_size'],
            )
            divider = make_axes_locatable(ax)
            cax = divider.append_axes('right', size='6.2%', pad=0.14)
            cbar = fig.colorbar(image, cax=cax)
            cax.set_label('<colorbar>')
            cbar.set_ticks(config['heatmap']['colorbar_ticks'])
            cbar.set_label(METRICS[metric], fontsize=config['font']['colorbar_label_size'])

            title = config['text']['title']
            if title is None:
                title = bucket['scope_title'] or metadata.get('title', '')
                if title:
                    title = f"{title}\n{METRICS[metric]} Rank Correlation Matrix"
                else:
                    title = f"{METRICS[metric]} Rank Correlation Matrix"
            subtitle = config['text']['subtitle']
            if subtitle is None and bucket['std_kind'] and config['heatmap']['show_std']:
                subtitle = bucket['std_kind']
            if title:
                full_title = f"{title}  ({subtitle})" if subtitle and '\n' in title else (
                    f"{title}\n{subtitle}" if subtitle else title
                )
                ax.set_title(full_title, pad=10)

            fig.tight_layout()
            stem = f"{metric}_correlation_matrix" if single_scope else f"{bucket['scope_id']}__{metric}_correlation_matrix"
            for fmt in config['output']['formats']:
                target = directory / fmt / f'{stem}.{fmt}'
                target.parent.mkdir(parents=True, exist_ok=True)
                save_publication_figure(
                    fig, target,
                    dpi=config['output']['dpi'],
                    bbox_inches='tight',
                    pad_inches=0.06,
                    transparent=config['output']['transparent'],
                    config=config,
                )
                figures.append(str(target.relative_to(directory)))
            plt.close(fig)

    # Multi-panel overview grid per metric (ordered strictly by dataset -> model -> views)
    if config['overview']['enabled'] and not single_scope:
        by_metric = {}
        for bucket in buckets:
            by_metric.setdefault(bucket['metric'], []).append(bucket)
        for metric, m_buckets in by_metric.items():
            if not (2 <= len(m_buckets) <= config['overview']['max_panels']):
                continue
            row_keys = list(dict.fromkeys((b['dataset'], b['model']) for b in m_buckets))
            col_keys = list(dict.fromkeys(b['views'] for b in m_buckets))
            grid_map = {(b['dataset'], b['model'], b['views']): b for b in m_buckets}
            structured_grid = (
                all(b['dataset'] and b['model'] and b['views'] for b in m_buckets)
                and len(grid_map) == len(m_buckets)
                and len(row_keys) * len(col_keys) <= config['overview']['max_panels']
            )
            if structured_grid:
                n_rows, n_cols = len(row_keys), len(col_keys)
            else:
                n_cols = min(3, len(m_buckets))
                n_rows = math.ceil(len(m_buckets) / n_cols)

            max_m = max(len(b['criteria']) for b in m_buckets)
            pw, ph = config['figure']['panel_size']
            pw = max(pw, 0.95 * max_m + 1.4)
            ph = max(ph, 0.90 * max_m + 1.2)
            fig_w = pw * n_cols + 1.6
            fig_h = ph * n_rows + 1.0
            with plt.rc_context(_rc_style(config)):
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
                last_image = None
                for r_idx in range(n_rows):
                    for c_idx in range(n_cols):
                        ax = axes[r_idx, c_idx]
                        if structured_grid:
                            ds, mdl = row_keys[r_idx]
                            vw = col_keys[c_idx]
                            bucket = grid_map.get((ds, mdl, vw))
                        else:
                            flat = r_idx * n_cols + c_idx
                            bucket = m_buckets[flat] if flat < len(m_buckets) else None
                        if bucket is None:
                            ax.axis('off')
                            continue
                        last_image = _draw_matrix_on_axis(
                            ax, bucket['criteria'], bucket['cells'], config,
                            annotation_size=config['font']['panel_annotation_size'],
                            show_xlabels=(not structured_grid or r_idx == n_rows - 1),
                            show_ylabels=(not structured_grid or c_idx == 0),
                        )
                        panel_title = (
                            f"{bucket['dataset']} | {bucket['model']} | views={bucket['views']}"
                            if structured_grid else (bucket['scope_title'] or bucket['scope_id'])
                        )
                        ax.set_title(panel_title, fontsize=config['font']['panel_title_size'], pad=7)

                top_margin = max(0.82, 1.0 - 1.05 / fig_h)
                fig.subplots_adjust(left=0.14, right=0.87, top=top_margin, bottom=0.06, hspace=0.28, wspace=0.14)
                if last_image is not None:
                    cax = fig.add_axes([0.895, 0.10, 0.024, top_margin - 0.14])
                    cbar = fig.colorbar(last_image, cax=cax)
                    cax.set_label('<colorbar>')
                    cbar.set_ticks(config['heatmap']['colorbar_ticks'])
                    cbar.set_label(METRICS[metric], fontsize=config['font']['colorbar_label_size'])
                base_ov = metadata.get('overview_title') or 'Cross-Seed Mean Rank Correlation Matrix'
                ov_title = f"{base_ov} — {METRICS[metric]}"
                fig.suptitle(ov_title, fontsize=config['font']['title_size'] + 0.5, y=min(0.992, top_margin + 0.72 / fig_h))

                for fmt in config['output']['formats']:
                    target = directory / fmt / f'overview__{metric}_correlation_matrix.{fmt}'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    save_publication_figure(
                        fig, target,
                        dpi=config['output']['dpi'],
                        bbox_inches='tight',
                        pad_inches=0.08,
                        transparent=config['output']['transparent'],
                        config=config,
                    )
                    figures.append(str(target.relative_to(directory)))
                plt.close(fig)

    (directory / 'manifest.json').write_text(
        json.dumps({
            'figures': figures,
            'scopes': single_scope_ids,
            'rows': len(raw_rows),
            'source': config['data']['source'],
        }, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    return figures


def make_bundle(matrix_rows, directory, *, title='', overview_title='', source='', config_path=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path or (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None))
    config['data']['input'] = 'matrix_data.csv'
    config['data']['source'] = str(source)

    columns = list(dict.fromkeys(k for row in matrix_rows for k in row))
    with chart_csv_output(directory / 'matrix_data.csv') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {k: '' if v is None else v for k, v in row.items()}
            for row in matrix_rows
        )
    (directory / 'plot_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
    (directory / 'plot_metadata.json').write_text(
        json.dumps({'title': title, 'overview_title': overview_title}, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    script_dest = directory / 'plot_correlation_matrix.py'
    if Path(__file__).resolve() != script_dest.resolve():
        copy_plot_asset(Path(__file__), script_dest)
    return draw_bundle(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Redraw an existing correlation-matrix plot bundle')
    parser.add_argument('--data', type=Path, help='CSV containing matrix_data rows')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    parser.add_argument('--output-dir', type=Path, help='Target bundle directory when using --data')
    parser.add_argument('--title', default='')
    parser.add_argument('--overview-title', default='')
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
            overview_title=args.overview_title,
            source=str(args.data.resolve()),
            config_path=args.config,
        )


if __name__ == '__main__':
    main()
