#!/usr/bin/env python3
"""Plot binned Zero-Shot accuracy and sample counts for Normalized Energy and Entropy.

Produces a self-contained, portable replot bundle under ``<bundle_dir>/`` with:
- ``chart_data.csv`` (full-precision per-bin statistics)
- ``plot_config.yaml`` (editable style and series configuration, config-relative paths)
- ``plot_metadata.json`` (provenance and summary metadata)
- ``plot_energy_entropy_accuracy.py`` (standalone redraw script with zero repo dependencies)
- ``png/*.png`` and ``pdf/*.pdf`` (matching basenames per figure)
"""
from __future__ import annotations

from publication_style import (PUBLICATION_DEFAULTS, publication_config,
                               save_publication_figure, copy_plot_asset)

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import is_color_like, to_rgba
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import yaml

METRIC_SPECS = {
    'normalized_energy': {
        'xlabel': 'Normalized Energy Interval',
        'continuous_xlabel': 'Normalized Energy',
        'short_title': 'Normalized Energy',
    },
    'entropy': {
        'xlabel': 'Entropy H (nat) Interval',
        'continuous_xlabel': 'Entropy H (nat)',
        'short_title': 'Entropy H (nat)',
    },
    'normalized_entropy': {
        'xlabel': 'Normalized Entropy (H / ln K) Interval',
        'continuous_xlabel': 'Normalized Entropy (H / ln K)',
        'short_title': 'Normalized Entropy (H / ln K)',
    },
}

CHART_KINDS = ('accuracy', 'sample_count', 'accuracy_with_counts')

REQUIRED_COLUMNS = (
    'metric',
    'bin_index',
    'bin_lower',
    'bin_upper',
    'bin_center',
    'bin_label',
    'sample_count',
    'correct_count',
    'accuracy',
    'accuracy_percent',
)

DEFAULT_CONFIG = {"publication": dict(PUBLICATION_DEFAULTS),
    'data': {
        'input': 'chart_data.csv',
        'source': '',
        'metrics': ['normalized_energy', 'entropy', 'normalized_entropy'],
        'charts': ['accuracy', 'sample_count', 'accuracy_with_counts'],
    },
    'figure': {
        'figsize': [8.6, 4.8],
        'auto_width': True,
        'per_bin_width': 0.28,
        'max_width': 22.0,
        'dpi': 300,
        'transparent': True,
    },
    'font': {
        'family': 'sans-serif',
        'sans_serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'size': 11.5,
        'title_size': 12.5,
        'label_size': 11.5,
        'tick_size': 10.0,
        'legend_size': 10.0,
    },
    'colors': {
        'normalized_energy': '#4C79A2',
        'entropy': '#9BBEC0',
        'normalized_entropy': '#971B49',
        'dark': '#182024',
        'axis': '#283236',
        'grid': '#DCE3E5',
        'reference': '#283236',
        'empty_text': '#6E747C',
    },
    'bars': {
        'bar_width': 0.72,
        'dense_bar_width': 0.84,
        'face_alpha': 0.52,
        'edge_alpha': 0.95,
        'edge_width': 2.0,
        'dense_edge_width': 1.15,
        'dense_threshold': 25,
    },
    'value_labels': {
        'enabled': True,
        'accuracy_format': '{:.1f}%',
        'count_format': '{:d}',
        'fontsize': 9.0,
        'dense_fontsize': 7.5,
        'show_zero_counts': False,
    },
    'count_labels': {
        'format': 'n={count}',
        'compact_format': 'n={count}',
        'compact_threshold': 45,
        'fontsize': 8.8,
        'dense_fontsize': 7.2,
        'inside_min_height': 15.0,
        'dense_inside_min_height': 26.0,
        'show_empty_bins': True,
        'empty_max_bins': 15,
        'pill_alpha': 0.58,
    },
    'reference_line': {
        'enabled': True,
        'linestyle': '--',
        'linewidth': 1.35,
        'alpha': 0.78,
        'label_prefix': 'Overall Zero-Shot',
    },
    'axis': {
        'accuracy_ylabel': 'Zero-Shot Top-1 Accuracy (%)',
        'count_ylabel': 'Number of Samples',
        'zero_baseline': True,
        'accuracy_headroom': 20.0,
        'count_headroom_ratio': 0.20,
        'target_y_ticks': 6,
        'y_minor_subdivisions': 2,
        'max_categorical_ticks': 20,
        'target_continuous_x_ticks': 10,
        'x_tick_rotation': 0,
        'medium_x_tick_rotation': 35,
    },
    'grid': {
        'enabled': True,
        'major_alpha': 0.80,
        'minor_alpha': 0.28,
        'major_width': 0.75,
        'minor_width': 0.45,
        'linestyle': '--',
    },
    'spines': {
        'top': True,
        'right': True,
        'bottom': True,
        'left': True,
        'linewidth': 2.5,
    },
    'legend': {
        'enabled': True,
        'loc': 'upper right',
        'frameon': True,
        'framealpha': 0.82,
    },
    'text': {
        'title': None,
    },
    'output': {
        'bundle_dir': '.',
        'formats': ['png', 'pdf'],
    },
}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode='w', dir=path.parent, prefix=path.name + '.', suffix='.tmp',
        encoding='utf-8', delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _deep_merge(defaults: dict, overrides: dict, prefix: str = '') -> dict:
    if not isinstance(overrides, dict):
        raise ValueError(f'{prefix or "config"} must be a mapping')
    unknown = set(overrides) - set(defaults)
    if unknown:
        key = sorted(unknown)[0]
        full = f'{prefix}.{key}' if prefix else key
        raise ValueError(f'Unknown config key: {full}')
    merged = {}
    for key, default_val in defaults.items():
        full = f'{prefix}.{key}' if prefix else key
        if key not in overrides:
            merged[key] = json.loads(json.dumps(default_val))
        elif isinstance(default_val, dict):
            if not isinstance(overrides[key], dict):
                raise ValueError(f'{full} must be a mapping')
            merged[key] = _deep_merge(default_val, overrides[key], full)
        else:
            merged[key] = overrides[key]
    return merged


def validate_config(raw: dict) -> dict:
    config = _deep_merge(DEFAULT_CONFIG, raw)

    data = config['data']
    for key in ('input', 'source'):
        if not isinstance(data[key], str) or (key == 'input' and not data[key].strip()):
            raise ValueError(f'data.{key} must be a valid string')
    if (not isinstance(data['metrics'], list) or not data['metrics'] or
            any(not isinstance(m, str) or m not in METRIC_SPECS for m in data['metrics']) or
            len(set(data['metrics'])) != len(data['metrics'])):
        raise ValueError(f'data.metrics must be a nonempty unique subset of {list(METRIC_SPECS)}')
    if (not isinstance(data['charts'], list) or not data['charts'] or
            any(not isinstance(c, str) or c not in CHART_KINDS for c in data['charts']) or
            len(set(data['charts'])) != len(data['charts'])):
        raise ValueError(f'data.charts must be a nonempty unique subset of {list(CHART_KINDS)}')

    fig = config['figure']
    if (not isinstance(fig['figsize'], list) or len(fig['figsize']) != 2 or
            any(not _is_number(x) or x <= 0 for x in fig['figsize'])):
        raise ValueError('figure.figsize must be two positive finite numbers')
    for key in ('auto_width', 'transparent'):
        if not isinstance(fig[key], bool):
            raise ValueError(f'figure.{key} must be a boolean')
    for key in ('per_bin_width', 'max_width', 'dpi'):
        if not _is_number(fig[key]) or fig[key] <= 0:
            raise ValueError(f'figure.{key} must be a positive finite number')
    if fig['max_width'] < fig['figsize'][0]:
        raise ValueError('figure.max_width must be >= figure.figsize[0]')

    font = config['font']
    if not isinstance(font['family'], str) or not font['family'].strip():
        raise ValueError('font.family must be a nonempty string')
    if (not isinstance(font['sans_serif'], list) or not font['sans_serif'] or
            any(not isinstance(s, str) or not s.strip() for s in font['sans_serif'])):
        raise ValueError('font.sans_serif must be a nonempty list of font names')
    for key in ('size', 'title_size', 'label_size', 'tick_size', 'legend_size'):
        if not _is_number(font[key]) or font[key] <= 0:
            raise ValueError(f'font.{key} must be a positive finite number')

    for key, color in config['colors'].items():
        if not isinstance(color, str) or not is_color_like(color):
            raise ValueError(f'colors.{key} must be a valid Matplotlib color')

    bars = config['bars']
    for key in ('bar_width', 'dense_bar_width'):
        if not _is_number(bars[key]) or not 0 < bars[key] <= 1:
            raise ValueError(f'bars.{key} must be in (0, 1]')
    for key in ('face_alpha', 'edge_alpha'):
        if not _is_number(bars[key]) or not 0 <= bars[key] <= 1:
            raise ValueError(f'bars.{key} must be in [0, 1]')
    for key in ('edge_width', 'dense_edge_width'):
        if not _is_number(bars[key]) or bars[key] < 0:
            raise ValueError(f'bars.{key} must be finite and non-negative')
    if not _is_int(bars['dense_threshold']) or bars['dense_threshold'] < 1:
        raise ValueError('bars.dense_threshold must be a positive integer')

    vlabels = config['value_labels']
    for key in ('enabled', 'show_zero_counts'):
        if not isinstance(vlabels[key], bool):
            raise ValueError(f'value_labels.{key} must be a boolean')
    for key in ('accuracy_format', 'count_format'):
        if not isinstance(vlabels[key], str) or not vlabels[key]:
            raise ValueError(f'value_labels.{key} must be a nonempty format string')
    for key in ('fontsize', 'dense_fontsize'):
        if not _is_number(vlabels[key]) or vlabels[key] <= 0:
            raise ValueError(f'value_labels.{key} must be positive')

    clabels = config['count_labels']
    for key in ('format', 'compact_format'):
        if not isinstance(clabels[key], str) or '{count' not in clabels[key]:
            raise ValueError(f'count_labels.{key} must contain {{count}} placeholder')
    for key in ('compact_threshold', 'empty_max_bins'):
        if not _is_int(clabels[key]) or clabels[key] < 1:
            raise ValueError(f'count_labels.{key} must be a positive integer')
    for key in ('fontsize', 'dense_fontsize', 'inside_min_height', 'dense_inside_min_height'):
        if not _is_number(clabels[key]) or clabels[key] <= 0:
            raise ValueError(f'count_labels.{key} must be positive')
    if not isinstance(clabels['show_empty_bins'], bool):
        raise ValueError('count_labels.show_empty_bins must be a boolean')
    if not _is_number(clabels['pill_alpha']) or not 0 <= clabels['pill_alpha'] <= 1:
        raise ValueError('count_labels.pill_alpha must be in [0, 1]')

    ref = config['reference_line']
    if not isinstance(ref['enabled'], bool):
        raise ValueError('reference_line.enabled must be a boolean')
    if not isinstance(ref['linestyle'], str) or not ref['linestyle']:
        raise ValueError('reference_line.linestyle must be a nonempty string')
    if not _is_number(ref['linewidth']) or ref['linewidth'] <= 0:
        raise ValueError('reference_line.linewidth must be positive')
    if not _is_number(ref['alpha']) or not 0 <= ref['alpha'] <= 1:
        raise ValueError('reference_line.alpha must be in [0, 1]')
    if not isinstance(ref['label_prefix'], str) or not ref['label_prefix'].strip():
        raise ValueError('reference_line.label_prefix must be a nonempty string')

    axis = config['axis']
    for key in ('accuracy_ylabel', 'count_ylabel'):
        if not isinstance(axis[key], str) or not axis[key].strip():
            raise ValueError(f'axis.{key} must be a nonempty string')
    if not isinstance(axis['zero_baseline'], bool):
        raise ValueError('axis.zero_baseline must be a boolean')
    for key in ('accuracy_headroom', 'count_headroom_ratio'):
        if not _is_number(axis[key]) or axis[key] < 0:
            raise ValueError(f'axis.{key} must be finite and non-negative')
    for key in ('target_y_ticks', 'y_minor_subdivisions', 'max_categorical_ticks', 'target_continuous_x_ticks'):
        if not _is_int(axis[key]) or axis[key] < 1:
            raise ValueError(f'axis.{key} must be a positive integer')
    for key in ('x_tick_rotation', 'medium_x_tick_rotation'):
        if not _is_number(axis[key]) or not -90 <= axis[key] <= 90:
            raise ValueError(f'axis.{key} must be in [-90, 90]')

    grid = config['grid']
    if not isinstance(grid['enabled'], bool):
        raise ValueError('grid.enabled must be a boolean')
    for key in ('major_alpha', 'minor_alpha'):
        if not _is_number(grid[key]) or not 0 <= grid[key] <= 1:
            raise ValueError(f'grid.{key} must be in [0, 1]')
    for key in ('major_width', 'minor_width'):
        if not _is_number(grid[key]) or grid[key] <= 0:
            raise ValueError(f'grid.{key} must be positive')
    if not isinstance(grid['linestyle'], str) or not grid['linestyle']:
        raise ValueError('grid.linestyle must be a nonempty string')

    spines = config['spines']
    for key in ('top', 'right', 'bottom', 'left'):
        if not isinstance(spines[key], bool):
            raise ValueError(f'spines.{key} must be a boolean')
    if not _is_number(spines['linewidth']) or spines['linewidth'] <= 0:
        raise ValueError('spines.linewidth must be positive')

    legend = config['legend']
    for key in ('enabled', 'frameon'):
        if not isinstance(legend[key], bool):
            raise ValueError(f'legend.{key} must be a boolean')
    if not isinstance(legend['loc'], str) or not legend['loc'].strip():
        raise ValueError('legend.loc must be a nonempty string')
    if not _is_number(legend['framealpha']) or not 0 <= legend['framealpha'] <= 1:
        raise ValueError('legend.framealpha must be in [0, 1]')

    if config['text']['title'] is not None and not isinstance(config['text']['title'], str):
        raise ValueError('text.title must be a string or null')

    out = config['output']
    if not isinstance(out['bundle_dir'], str) or not out['bundle_dir'].strip():
        raise ValueError('output.bundle_dir must be a nonempty string')
    if (not isinstance(out['formats'], list) or not out['formats'] or
            any(f not in ('png', 'pdf') for f in out['formats']) or
            len(set(out['formats'])) != len(out['formats'])):
        raise ValueError("output.formats must be a nonempty unique subset of ['png', 'pdf']")

    return config


@publication_config
def load_config(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Plot config file does not exist: {path}')
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('Plot config must be a YAML/JSON mapping')
    return validate_config(raw)


def load_chart_rows(csv_path: Path) -> list[dict]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f'Chart data CSV does not exist: {csv_path}')
    with csv_path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f'Empty CSV header: {csv_path}')
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f'Chart data CSV missing columns {missing}: {csv_path}')
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError(f'Chart data CSV contains no rows: {csv_path}')

    parsed = []
    seen = set()
    for line_no, row in enumerate(raw_rows, start=2):
        metric = (row.get('metric') or '').strip()
        if metric not in METRIC_SPECS:
            raise ValueError(f'Unsupported metric {metric!r} at line {line_no}')
        try:
            bin_index = int(row['bin_index'])
            bin_lower = float(row['bin_lower'])
            bin_upper = float(row['bin_upper'])
            bin_center = float(row['bin_center'])
            sample_count = int(row['sample_count'])
            correct_count = int(row['correct_count'])
        except (TypeError, ValueError) as error:
            raise ValueError(f'Malformed numeric field at line {line_no}: {error}') from error
        if not all(math.isfinite(v) for v in (bin_lower, bin_upper, bin_center)) or bin_upper <= bin_lower:
            raise ValueError(f'Invalid bin bounds [{bin_lower}, {bin_upper}] at line {line_no}')
        if bin_index < 0 or sample_count < 0 or correct_count < 0 or correct_count > sample_count:
            raise ValueError(f'Invalid counts at line {line_no}: sample={sample_count}, correct={correct_count}')
        key = (metric, bin_index)
        if key in seen:
            raise ValueError(f'Duplicate (metric, bin_index) {key} at line {line_no}')
        seen.add(key)

        acc_raw = (row.get('accuracy') or '').strip()
        pct_raw = (row.get('accuracy_percent') or '').strip()
        if sample_count == 0:
            if acc_raw not in ('', 'null', 'None') or pct_raw not in ('', 'null', 'None'):
                raise ValueError(f'Empty bin must have blank/null accuracy at line {line_no}')
            accuracy = None
            accuracy_percent = None
        else:
            if acc_raw in ('', 'null', 'None') or pct_raw in ('', 'null', 'None'):
                raise ValueError(f'Non-empty bin missing accuracy at line {line_no}')
            accuracy = float(acc_raw)
            accuracy_percent = float(pct_raw)
            if (not math.isfinite(accuracy) or not math.isfinite(accuracy_percent) or
                    not -1e-9 <= accuracy <= 1.0 + 1e-9 or not -1e-7 <= accuracy_percent <= 100.0 + 1e-7):
                raise ValueError(f'Out-of-range accuracy at line {line_no}: {accuracy_percent}')

        parsed.append({
            **row,
            'metric': metric,
            'bin_index': bin_index,
            'bin_lower': bin_lower,
            'bin_upper': bin_upper,
            'bin_center': bin_center,
            'bin_label': (row.get('bin_label') or '').strip() or f'[{bin_lower:g}, {bin_upper:g})',
            'sample_count': sample_count,
            'correct_count': correct_count,
            'accuracy': accuracy,
            'accuracy_percent': accuracy_percent,
        })
    return parsed


def _rc_style(config: dict) -> dict:
    bg = 'none' if config['figure']['transparent'] else 'white'
    font = config['font']
    spines = config['spines']
    colors = config['colors']
    return {
        'font.family': font['family'],
        'font.sans-serif': font['sans_serif'],
        'font.size': font['size'],
        'mathtext.fontset': 'stixsans',
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': bg,
        'axes.facecolor': bg,
        'savefig.facecolor': bg,
        'savefig.edgecolor': bg,
        'axes.linewidth': spines['linewidth'],
        'axes.edgecolor': colors['axis'],
        'axes.labelcolor': colors['dark'],
        'axes.titlecolor': colors['dark'],
        'axes.labelsize': font['label_size'],
        'axes.titlesize': font['title_size'],
        'axes.titleweight': 'regular',
        'axes.axisbelow': True,
        'axes.spines.top': spines['top'],
        'axes.spines.right': spines['right'],
        'axes.spines.bottom': spines['bottom'],
        'axes.spines.left': spines['left'],
        'xtick.labelsize': font['tick_size'],
        'ytick.labelsize': font['tick_size'],
        'xtick.color': colors['axis'],
        'ytick.color': colors['axis'],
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


def _compute_figsize(config: dict, num_bins: int) -> tuple[float, float]:
    base_w, base_h = float(config['figure']['figsize'][0]), float(config['figure']['figsize'][1])
    if not config['figure']['auto_width'] or num_bins <= 12:
        return (base_w, base_h)
    scaled_w = max(base_w, 2.6 + num_bins * float(config['figure']['per_bin_width']))
    return (min(float(config['figure']['max_width']), scaled_w), base_h)


def _apply_grid(ax, config: dict) -> None:
    grid = config['grid']
    if not grid['enabled']:
        ax.grid(False)
        return
    ax.grid(True, which='major', axis='y', color=config['colors']['grid'],
            linestyle=grid['linestyle'], linewidth=grid['major_width'], alpha=grid['major_alpha'])
    ax.grid(True, which='minor', axis='y', color=config['colors']['grid'],
            linestyle=grid['linestyle'], linewidth=grid['minor_width'], alpha=grid['minor_alpha'])
    ax.grid(False, axis='x')


def _configure_x_axis(ax, rows: list[dict], metric: str, config: dict) -> tuple[np.ndarray, np.ndarray]:
    num_bins = len(rows)
    axis_cfg = config['axis']
    bars_cfg = config['bars']
    dense = num_bins > bars_cfg['dense_threshold']
    rel_width = bars_cfg['dense_bar_width'] if dense else bars_cfg['bar_width']

    if num_bins <= axis_cfg['max_categorical_ticks']:
        x_positions = np.arange(num_bins, dtype=float)
        widths = np.full(num_bins, rel_width, dtype=float)
        labels = [r['bin_label'] for r in rows]
        rotation = axis_cfg['x_tick_rotation'] if num_bins <= 10 else axis_cfg['medium_x_tick_rotation']
        ha = 'center' if rotation == 0 else 'right'
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=rotation, ha=ha)
        ax.set_xlim(-0.65, num_bins - 0.35)
        ax.set_xlabel(METRIC_SPECS[metric]['xlabel'])
    else:
        lowers = np.array([r['bin_lower'] for r in rows], dtype=float)
        uppers = np.array([r['bin_upper'] for r in rows], dtype=float)
        x_positions = (lowers + uppers) * 0.5
        widths = (uppers - lowers) * rel_width
        span = float(uppers[-1] - lowers[0])
        pad = max(span * 0.015, float(widths[0]) * 0.35)
        ax.set_xlim(float(lowers[0]) - pad, float(uppers[-1]) + pad)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(
            nbins=axis_cfg['target_continuous_x_ticks'],
            steps=[1, 2, 2.5, 5, 10],
        ))
        ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
        ax.set_xlabel(f"{METRIC_SPECS[metric]['continuous_xlabel']} (bin width = {uppers[0] - lowers[0]:g})")
    return x_positions, widths


def _render_single_chart(
    rows: list[dict],
    metric: str,
    chart_kind: str,
    config: dict,
    subtitle: str | None,
    overall_accuracy_percent: float | None,
):
    num_bins = len(rows)
    dense = num_bins > config['bars']['dense_threshold']
    figsize = _compute_figsize(config, num_bins)
    base_color = config['colors'][metric]
    face_rgba = to_rgba(base_color, config['bars']['face_alpha'])
    edge_rgba = to_rgba(base_color, config['bars']['edge_alpha'])
    edge_width = config['bars']['dense_edge_width'] if dense else config['bars']['edge_width']

    with plt.rc_context(_rc_style(config)):
        fig, ax = plt.subplots(figsize=figsize)
        x_pos, widths = _configure_x_axis(ax, rows, metric, config)

        if chart_kind == 'sample_count':
            counts = np.array([r['sample_count'] for r in rows], dtype=float)
            ax.bar(
                x_pos, counts, width=widths, color=face_rgba,
                edgecolor=edge_rgba, linewidth=edge_width, zorder=3,
            )
            max_count = int(counts.max()) if len(counts) else 0
            upper_y = max(max_count * (1.0 + config['axis']['count_headroom_ratio']), 1.0)
            ax.set_ylim(0.0 if config['axis']['zero_baseline'] else None, upper_y)
            ax.yaxis.set_major_locator(mticker.MaxNLocator(
                nbins=config['axis']['target_y_ticks'], integer=True, min_n_ticks=4
            ))
            ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(config['axis']['y_minor_subdivisions']))
            ax.set_ylabel(config['axis']['count_ylabel'])
            _apply_grid(ax, config)

            if config['value_labels']['enabled']:
                v_fs = config['value_labels']['dense_fontsize'] if dense else config['value_labels']['fontsize']
                rot = 90 if num_bins > 14 else 0
                y_offset = upper_y * (0.018 if rot == 90 else 0.014)
                for xi, r in zip(x_pos, rows):
                    c = r['sample_count']
                    if c == 0 and not config['value_labels']['show_zero_counts']:
                        continue
                    label_text = config['value_labels']['count_format'].format(c)
                    ax.text(
                        xi, c + y_offset, label_text,
                        ha='center', va='bottom', rotation=rot,
                        fontsize=v_fs, color=config['colors']['dark'], zorder=5,
                    )
            kind_title = f"{METRIC_SPECS[metric]['short_title']}: Sample Count by Interval"

        else:
            non_empty_idx = [i for i, r in enumerate(rows) if r['sample_count'] > 0]
            if non_empty_idx:
                bx = x_pos[non_empty_idx]
                bw = widths[non_empty_idx]
                by = np.array([rows[i]['accuracy_percent'] for i in non_empty_idx], dtype=float)
                ax.bar(
                    bx, by, width=bw, color=face_rgba,
                    edgecolor=edge_rgba, linewidth=edge_width, zorder=3,
                )

            extra_headroom = config['axis']['accuracy_headroom']
            if num_bins > 14:
                extra_headroom = max(extra_headroom, 23.0)
            upper_y = 100.0 + extra_headroom
            ax.set_ylim(0.0 if config['axis']['zero_baseline'] else None, upper_y)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.yaxis.set_minor_locator(mticker.MultipleLocator(10))
            ax.set_ylabel(config['axis']['accuracy_ylabel'])
            _apply_grid(ax, config)

            ref_cfg = config['reference_line']
            if ref_cfg['enabled'] and overall_accuracy_percent is not None:
                ax.axhline(
                    overall_accuracy_percent,
                    color=config['colors']['reference'],
                    linestyle=ref_cfg['linestyle'],
                    linewidth=ref_cfg['linewidth'],
                    alpha=ref_cfg['alpha'],
                    zorder=4,
                    label=f"{ref_cfg['label_prefix']}: {overall_accuracy_percent:.2f}%",
                )
                if config['legend']['enabled']:
                    ax.legend(
                        loc=config['legend']['loc'],
                        frameon=config['legend']['frameon'],
                        framealpha=config['legend']['framealpha'],
                        edgecolor='none',
                        fontsize=config['font']['legend_size'],
                    )

            vlabels = config['value_labels']
            clabels = config['count_labels']
            v_fs = vlabels['dense_fontsize'] if dense else vlabels['fontsize']
            c_fs = clabels['dense_fontsize'] if dense else clabels['fontsize']
            rot = 90 if num_bins > 14 else 0
            pill_bbox = {
                'boxstyle': 'round,pad=0.16',
                'facecolor': (1.0, 1.0, 1.0, clabels['pill_alpha']),
                'edgecolor': 'none',
            }

            if chart_kind == 'accuracy':
                if vlabels['enabled']:
                    for i in non_empty_idx:
                        acc = rows[i]['accuracy_percent']
                        txt = vlabels['accuracy_format'].format(acc)
                        ax.text(
                            x_pos[i], acc + (1.6 if rot == 90 else 1.3), txt,
                            ha='center', va='bottom', rotation=rot,
                            fontsize=v_fs, color=config['colors']['dark'], zorder=5,
                        )
                kind_title = f"{METRIC_SPECS[metric]['short_title']}: Zero-Shot Accuracy by Interval"

            else:
                compact = num_bins > clabels['compact_threshold']
                c_fmt = clabels['compact_format'] if compact else clabels['format']
                min_inside = clabels['dense_inside_min_height'] if rot == 90 else clabels['inside_min_height']

                for i, r in enumerate(rows):
                    cnt = r['sample_count']
                    if cnt == 0:
                        if clabels['show_empty_bins'] and num_bins <= clabels['empty_max_bins']:
                            ax.text(
                                x_pos[i], 2.0, c_fmt.format(count=0),
                                ha='center', va='bottom', rotation=rot,
                                fontsize=max(c_fs - 0.5, 6.5),
                                color=config['colors']['empty_text'], zorder=5,
                            )
                        continue

                    acc = r['accuracy_percent']
                    cnt_txt = c_fmt.format(count=cnt)
                    acc_txt = vlabels['accuracy_format'].format(acc)

                    if acc >= min_inside:
                        ax.text(
                            x_pos[i], acc * 0.5, cnt_txt,
                            ha='center', va='center', rotation=rot,
                            fontsize=c_fs, fontweight='medium',
                            color=config['colors']['dark'], bbox=pill_bbox, zorder=5,
                        )
                        if vlabels['enabled']:
                            ax.text(
                                x_pos[i], acc + (1.6 if rot == 90 else 1.3), acc_txt,
                                ha='center', va='bottom', rotation=rot,
                                fontsize=v_fs, color=config['colors']['dark'], zorder=5,
                            )
                    else:
                        if rot == 90:
                            combined = f'{acc_txt} ({cnt_txt})' if vlabels['enabled'] else cnt_txt
                            ax.text(
                                x_pos[i], acc + 1.6, combined,
                                ha='center', va='bottom', rotation=90,
                                fontsize=c_fs, color=config['colors']['dark'], zorder=5,
                            )
                        else:
                            ax.text(
                                x_pos[i], acc + 1.2, cnt_txt,
                                ha='center', va='bottom', rotation=0,
                                fontsize=c_fs, fontweight='medium',
                                color=config['colors']['dark'], bbox=pill_bbox, zorder=5,
                            )
                            if vlabels['enabled']:
                                ax.text(
                                    x_pos[i], acc + 7.2, acc_txt,
                                    ha='center', va='bottom', rotation=0,
                                    fontsize=v_fs, color=config['colors']['dark'], zorder=5,
                                )

                kind_title = f"{METRIC_SPECS[metric]['short_title']}: Accuracy with Bin Sample Counts"

        full_title = config['text']['title'] or kind_title
        if subtitle:
            full_title = f'{full_title}\n{subtitle}'
        ax.set_title(full_title, pad=8)
        fig.tight_layout()
        return fig


def render_from_config(config_path: Path, output_dir: Path | None = None) -> dict:
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    base_dir = config_path.parent

    data_path = Path(config['data']['input'])
    if not data_path.is_absolute():
        data_path = (base_dir / data_path).resolve()
    rows = load_chart_rows(data_path)

    if output_dir is not None:
        dest_root = Path(output_dir).resolve()
    else:
        bundle_rel = Path(config['output']['bundle_dir'])
        dest_root = bundle_rel.resolve() if bundle_rel.is_absolute() else (base_dir / bundle_rel).resolve()

    metadata_path = base_dir / 'plot_metadata.json'
    metadata = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))

    subtitle = metadata.get('subtitle')
    overall_acc_pct = metadata.get('overall_zero_shot_percent')
    if overall_acc_pct is None:
        first_metric = config['data']['metrics'][0]
        m_rows = [r for r in rows if r['metric'] == first_metric]
        total_s = sum(r['sample_count'] for r in m_rows)
        total_c = sum(r['correct_count'] for r in m_rows)
        if total_s > 0:
            overall_acc_pct = 100.0 * total_c / total_s

    by_metric = {}
    for row in rows:
        by_metric.setdefault(row['metric'], []).append(row)
    for metric_rows in by_metric.values():
        metric_rows.sort(key=lambda r: r['bin_index'])

    exported_files = []
    summaries = {}
    formats = config['output']['formats']
    for fmt in formats:
        (dest_root / fmt).mkdir(parents=True, exist_ok=True)

    for metric in config['data']['metrics']:
        if metric not in by_metric:
            raise ValueError(f'Metric {metric!r} requested in config.data.metrics is absent from {data_path}')
        m_rows = by_metric[metric]
        total_samples = sum(r['sample_count'] for r in m_rows)
        total_correct = sum(r['correct_count'] for r in m_rows)
        non_empty = sum(1 for r in m_rows if r['sample_count'] > 0)
        summaries[metric] = {
            'num_bins': len(m_rows),
            'nonempty_bins': non_empty,
            'empty_bins': len(m_rows) - non_empty,
            'total_samples': total_samples,
            'total_correct': total_correct,
            'overall_accuracy_percent': (100.0 * total_correct / total_samples) if total_samples > 0 else None,
        }
        for chart_kind in config['data']['charts']:
            stem = f'{metric}_{chart_kind}'
            fig = _render_single_chart(m_rows, metric, chart_kind, config, subtitle, overall_acc_pct)
            try:
                for fmt in formats:
                    out_file = dest_root / fmt / f'{stem}.{fmt}'
                    save_publication_figure(
                        fig, out_file,
                        dpi=config['figure']['dpi'],
                        transparent=config['figure']['transparent'],
                        bbox_inches='tight',
                        pad_inches=0.05,
                     config=config)
                    exported_files.append(str(out_file.relative_to(dest_root)))
            finally:
                plt.close(fig)

    manifest = {
        'config': str(config_path.name if dest_root == base_dir else config_path),
        'data_input': str(data_path.name if data_path.parent == dest_root else data_path),
        'source_metrics': config['data']['source'],
        'formats': formats,
        'files': exported_files,
        'summaries': summaries,
    }
    _atomic_write_text(dest_root / 'manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    return manifest


def make_bundle(
    source_csv: Path,
    config_path: Path,
    bundle_dir: Path,
    subtitle: str | None = None,
    *,
    overall_zero_shot_percent: float | None = None,
    extra_metadata: dict | None = None,
) -> dict:
    """Create a movable replot bundle at ``bundle_dir`` and render all configured charts."""
    source_csv = Path(source_csv).resolve()
    config_path = Path(config_path).resolve()
    bundle_dir = Path(bundle_dir).resolve()
    config = load_config(config_path)
    load_chart_rows(source_csv)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    chart_csv = bundle_dir / 'chart_data.csv'
    if source_csv != chart_csv:
        copy_plot_asset(source_csv, chart_csv)

    snapshot = json.loads(json.dumps(config))
    snapshot['data']['input'] = 'chart_data.csv'
    snapshot['data']['source'] = str(source_csv)
    snapshot['output']['bundle_dir'] = '.'
    bundle_config = bundle_dir / 'plot_config.yaml'
    _atomic_write_text(bundle_config, yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True))

    metadata = {
        'source_csv': str(source_csv),
        'source_plot_config': str(config_path),
        'subtitle': subtitle,
        'overall_zero_shot_percent': overall_zero_shot_percent,
        **(extra_metadata or {}),
    }
    _atomic_write_text(
        bundle_dir / 'plot_metadata.json',
        json.dumps(metadata, indent=2, ensure_ascii=False) + '\n',
    )

    script_dest = bundle_dir / 'plot_energy_entropy_accuracy.py'
    this_script = Path(__file__).resolve()
    if this_script != script_dest:
        copy_plot_asset(this_script, script_dest)

    return render_from_config(bundle_config, output_dir=bundle_dir)


def redraw_run(run_dir: Path, config_path: Path) -> list[Path]:
    """Batch-refresh all completed task bundles inside an execution directory."""
    run_dir = Path(run_dir).resolve()
    config_path = Path(config_path).resolve()
    load_config(config_path)
    refreshed = []
    for completed in sorted(run_dir.rglob('COMPUTE_COMPLETED.json')):
        if completed.parent.name != 'metadata':
            continue
        task_root = completed.parent.parent
        if any(part in {'summary', 'partial_summary', 'plots'} for part in task_root.relative_to(run_dir).parts):
            continue
        bin_csv = task_root / 'metrics' / 'bin_results.csv'
        if not bin_csv.is_file():
            continue
        subtitle = None
        overall_pct = None
        task_res_path = task_root / 'metadata' / 'task_result.json'
        if task_res_path.is_file():
            res = json.loads(task_res_path.read_text(encoding='utf-8'))
            subtitle = (
                f"{res['dataset']} | {res['model']} | bin={res['bin_size']:g} | "
                f"tau={res['tau']:g} | N={res['samples']}"
            )
            overall_pct = res.get('zero_shot_top1_percent')
        make_bundle(
            bin_csv, config_path, task_root / 'plots', subtitle,
            overall_zero_shot_percent=overall_pct,
        )
        refreshed.append(task_root / 'plots')
    if not refreshed:
        raise FileNotFoundError(f'No completed task bin_results.csv found under {run_dir}')
    return refreshed


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--bundle', type=Path, help='Existing plots/ bundle directory to redraw.')
    mode.add_argument('--data', type=Path, help='Path to bin_results.csv or chart_data.csv to build/redraw a bundle.')
    mode.add_argument('--run-dir', type=Path, help='Refresh plots/ for all completed tasks under an execution root.')
    parser.add_argument('--config', type=Path, help='Plot YAML/JSON config path.')
    parser.add_argument('--output-dir', type=Path, help='Destination directory for rendered bundle or figures.')
    parser.add_argument('--subtitle', type=str, default=None, help='Optional subtitle line for --data mode.')
    parser.add_argument('--overall-accuracy', type=float, default=None,
                        help='Optional overall Zero-Shot accuracy percent (0..100) for --data mode.')
    args = parser.parse_args(argv)

    if args.run_dir is not None:
        if args.config is None:
            default_cfg = Path(__file__).resolve().parents[1] / 'configs/visualization/15_energy_entropy_accuracy.yaml'
            cfg = default_cfg
        else:
            cfg = args.config
        refreshed = redraw_run(args.run_dir, cfg)
        print(f'[SUCCESS] Refreshed {len(refreshed)} task plot bundles under {args.run_dir.resolve()}', flush=True)
        return

    if args.data is not None:
        cfg = args.config
        if cfg is None:
            cfg = Path(__file__).resolve().parents[1] / 'configs/visualization/15_energy_entropy_accuracy.yaml'
        out = args.output_dir or (args.data.resolve().parent / 'plots')
        manifest = make_bundle(
            args.data, cfg, out, args.subtitle,
            overall_zero_shot_percent=args.overall_accuracy,
        )
        print(f"[SUCCESS] Wrote {len(manifest['files'])} figure files to {Path(out).resolve()}", flush=True)
        return

    if args.bundle is not None:
        bundle_dir = args.bundle.resolve()
        cfg = args.config.resolve() if args.config is not None else (bundle_dir / 'plot_config.yaml')
        manifest = render_from_config(cfg, output_dir=args.output_dir)
        target = (args.output_dir or bundle_dir).resolve()
        print(f"[SUCCESS] Redrew {len(manifest['files'])} figure files in {target}", flush=True)
        return

    default_local_cfg = Path(__file__).resolve().parent / 'plot_config.yaml'
    cfg = args.config.resolve() if args.config is not None else default_local_cfg
    if not cfg.is_file():
        parser.error('Provide --bundle, --data, --run-dir, or --config (or run inside a saved plots/ bundle).')
    manifest = render_from_config(cfg, output_dir=args.output_dir)
    target = (args.output_dir or cfg.parent).resolve()
    print(f"[SUCCESS] Redrew {len(manifest['files'])} figure files in {target}", flush=True)


if __name__ == '__main__':
    main()
