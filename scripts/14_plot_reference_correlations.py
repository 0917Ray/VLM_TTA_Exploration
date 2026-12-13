#!/usr/bin/env python3
"""Draw reference-criterion correlation charts (e.g. Low Entropy / Low Energy vs all other criteria)."""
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
from matplotlib.colors import LinearSegmentedColormap, is_color_like, to_rgba
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/visualization/14_reference_correlations.yaml'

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
DELTA_ENERGY_RE = re.compile(r'^(high|low)_delta_energy_n([1-9]\d*)$')
DELTA_ENERGY2_RE = re.compile(r'^(high|low)_delta_energy2_p(\d+(?:p\d+)?)$')


def _format_p_percent(p_slug: str) -> str:
    pct = round(float(p_slug.replace('p', '.')) * 100.0, 4)
    return f'{pct:g}%'

DEFAULTS = {
    'publication': dict(PUBLICATION_DEFAULTS),
    'data': {
        'input': 'reference_data.csv',
        'source': '',
    },
    'figure': {
        'bar_figsize': [8.2, 4.8],
        'heatmap_cell_size': 0.96,
        'dpi': 140,
    },
    'font': {
        'family': 'sans-serif',
        'sans_serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'size': 11.5,
        'title_size': 12.5,
        'label_size': 11.5,
        'tick_size': 10.5,
        'legend_size': 10.5,
        'value_label_size': 9.2,
        'heatmap_annotation_size': 9.0,
        'colorbar_label_size': 11.0,
    },
    'colors': {
        'dark': '#161E22',
        'axis': '#283236',
        'grid': '#DCE3E5',
        'bad': '#E6EBEC',
    },
    'bars': {
        'group_width': 0.74,
        'single_width': 0.58,
        'face_alpha': 0.52,
        'edge_alpha': 0.95,
        'edge_width': 1.85,
        'base_color': '#9BBEC0',
        'highlight_color': '#971B49',
        'highlight_best': True,
        'series_colors': ['#9BBEC0', '#971B49', '#4C79A2', '#80587E', '#CC95A1', '#BE8747'],
    },
    'errorbar': {
        'enabled': True,
        'color': '#283236',
        'alpha': 0.85,
        'linewidth': 1.05,
        'capsize': 3.0,
        'capthick': 1.05,
    },
    'value_labels': {
        'enabled': True,
        'format': '.3f',
        'offset_fraction': 0.032,
    },
    'heatmap': {
        'enabled': True,
        'orientation': 'horizontal',
        'cmap_colors': ['#004E51', '#9BBEC0', '#FFFFFF', '#CC95A1', '#971B49'],
        'vmin': -1.0,
        'vmax': 1.0,
        'value_format': '.3f',
        'std_format': '.3f',
        'show_std': True,
        'colorbar_ticks': [-1.0, -0.5, 0.0, 0.5, 1.0],
    },
    'labels': dict(DEFAULT_LABELS),
    'text': {
        'title': None,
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


def _slugify(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-') or 'item'


@publication_config
def load_config(path=None):
    loaded = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(loaded, dict) or set(loaded) - set(DEFAULTS):
            raise ValueError('Reference correlation plot config must be a mapping with supported sections')
    config = {}
    for section, defaults in DEFAULTS.items():
        override = loaded.get(section, {})
        if not isinstance(override, dict):
            raise ValueError(f'Config section {section} must be a mapping')
        if section != 'labels' and set(override) - set(defaults):
            raise ValueError(f'Unknown options in reference correlation config section: {section}')
        config[section] = {**defaults, **override}

    bar_figsize = config['figure']['bar_figsize']
    if not isinstance(bar_figsize, list) or len(bar_figsize) != 2 or any(not _is_num(x) or x <= 0 for x in bar_figsize):
        raise ValueError('figure.bar_figsize must contain two finite positive numbers')
    for key in ('heatmap_cell_size', 'dpi'):
        if not _is_num(config['figure'][key]) or config['figure'][key] <= 0:
            raise ValueError(f'figure.{key} must be finite and positive')

    font = config['font']
    if not isinstance(font['family'], str) or not font['family']:
        raise ValueError('font.family must be a nonempty string')
    if not isinstance(font['sans_serif'], list) or not font['sans_serif'] or any(not isinstance(s, str) for s in font['sans_serif']):
        raise ValueError('font.sans_serif must be a nonempty list of font names')
    for key in ('size', 'title_size', 'label_size', 'tick_size', 'legend_size',
                'value_label_size', 'heatmap_annotation_size', 'colorbar_label_size'):
        if not _is_num(font[key]) or font[key] <= 0:
            raise ValueError(f'font.{key} must be finite and positive')

    for key in ('dark', 'axis', 'grid', 'bad'):
        if not is_color_like(config['colors'][key]):
            raise ValueError(f'colors.{key} must be a valid color')

    bars = config['bars']
    if not _is_num(bars['group_width']) or not 0 < bars['group_width'] <= 0.95:
        raise ValueError('bars.group_width must be in (0, 0.95]')
    if not _is_num(bars['single_width']) or not 0 < bars['single_width'] <= 0.95:
        raise ValueError('bars.single_width must be in (0, 0.95]')
    for key in ('face_alpha', 'edge_alpha'):
        if not _is_num(bars[key]) or not 0 <= bars[key] <= 1:
            raise ValueError(f'bars.{key} must be in [0, 1]')
    if not _is_num(bars['edge_width']) or bars['edge_width'] < 0:
        raise ValueError('bars.edge_width must be non-negative')
    for key in ('base_color', 'highlight_color'):
        if not is_color_like(bars[key]):
            raise ValueError(f'bars.{key} must be a valid color')
    if type(bars['highlight_best']) is not bool:
        raise ValueError('bars.highlight_best must be a boolean')
    if not isinstance(bars['series_colors'], list) or not bars['series_colors'] or any(not is_color_like(c) for c in bars['series_colors']):
        raise ValueError('bars.series_colors must be a nonempty list of valid colors')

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
    if not _is_num(vl['offset_fraction']) or vl['offset_fraction'] < 0:
        raise ValueError('value_labels.offset_fraction must be non-negative')

    heat = config['heatmap']
    if type(heat['enabled']) is not bool or type(heat['show_std']) is not bool:
        raise ValueError('heatmap.enabled and heatmap.show_std must be booleans')
    if heat['orientation'] not in ('horizontal', 'vertical'):
        raise ValueError("heatmap.orientation must be 'horizontal' or 'vertical'")
    if (not isinstance(heat['cmap_colors'], list) or len(heat['cmap_colors']) < 2 or
            any(not is_color_like(c) for c in heat['cmap_colors'])):
        raise ValueError('heatmap.cmap_colors must contain at least two valid colors')
    if not _is_num(heat['vmin']) or not _is_num(heat['vmax']) or heat['vmin'] >= heat['vmax']:
        raise ValueError('heatmap.vmin and heatmap.vmax must satisfy vmin < vmax')
    for key in ('value_format', 'std_format'):
        if not isinstance(heat[key], str) or not heat[key]:
            raise ValueError(f'heatmap.{key} must be a nonempty format string')
    if not isinstance(heat['colorbar_ticks'], list) or any(not _is_num(t) for t in heat['colorbar_ticks']):
        raise ValueError('heatmap.colorbar_ticks must be a list of finite numbers')

    if config['text']['title'] is not None and not isinstance(config['text']['title'], str):
        raise ValueError('text.title must be string or null')

    out = config['output']
    if not isinstance(out['formats'], list) or not out['formats'] or set(out['formats']) - {'png', 'pdf'}:
        raise ValueError('output.formats must be a nonempty subset of [png, pdf]')
    if not _is_num(out['dpi']) or out['dpi'] <= 0 or type(out['transparent']) is not bool:
        raise ValueError('Invalid output.dpi or output.transparent')
    for key in ('input', 'source'):
        if not isinstance(config['data'][key], str) or (key == 'input' and not config['data'][key]):
            raise ValueError(f'data.{key} must be a string')
    return config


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
        'axes.axisbelow': True,
        'xtick.labelsize': font['tick_size'],
        'ytick.labelsize': font['tick_size'],
        'xtick.color': colors['axis'],
        'ytick.color': colors['axis'],
        'legend.fontsize': font['legend_size'],
        'legend.frameon': False,
    }


def _save_fig(fig, directory: Path, stem: str, config: dict) -> list[str]:
    saved = []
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
        saved.append(str(target.relative_to(directory)))
    return saved


def _draw_overview_heatmap(
    ref_crit: str,
    metric: str,
    records: list[dict],
    config: dict,
    directory: Path,
    *,
    stem: str | None = None,
    fixed_views: str | None = None,
) -> list[str]:
    """Draw rounded-porcelain-tile overview heatmap (horizontal: criteria x combos; vertical: combos x criteria)."""
    combo_keys = list(dict.fromkeys((r['dataset'], r['model'], r['views']) for r in records))
    other_criteria = list(dict.fromkeys(r['other_criterion'] for r in records))
    if len(combo_keys) < 2 or not other_criteria:
        return []
    cells = {(r['dataset'], r['model'], r['views'], r['other_criterion']): r for r in records}
    heat = config['heatmap']
    horizontal = heat['orientation'] == 'horizontal'

    if horizontal:
        n_rows, n_cols = len(other_criteria), len(combo_keys)
    else:
        n_rows, n_cols = len(combo_keys), len(other_criteria)

    matrix = np.full((n_rows, n_cols), np.nan, dtype=float)
    cell_grid = [[None for _ in range(n_cols)] for _ in range(n_rows)]
    for c_idx, (ds, mdl, vw) in enumerate(combo_keys):
        for o_idx, oc in enumerate(other_criteria):
            r_i, c_j = (o_idx, c_idx) if horizontal else (c_idx, o_idx)
            rec = cells.get((ds, mdl, vw, oc))
            cell_grid[r_i][c_j] = rec
            if rec is not None and rec['value'] is not None:
                matrix[r_i, c_j] = rec['value']

    cs = config['figure']['heatmap_cell_size']
    if horizontal:
        fig_w = max(7.6, n_cols * cs + 3.4)
        fig_h = max(4.2, n_rows * cs + 2.6)
    else:
        fig_w = max(6.8, n_cols * cs + 3.8)
        fig_h = max(4.2, n_rows * cs + 1.8)
    cmap = LinearSegmentedColormap.from_list('luojia_cityu_porcelain', heat['cmap_colors'])
    cmap.set_bad(config['colors']['bad'])

    with plt.rc_context(_rc_style(config)):
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        image = ax.imshow(
            np.ma.masked_invalid(matrix),
            cmap=cmap,
            vmin=heat['vmin'],
            vmax=heat['vmax'],
            aspect='equal',
            interpolation='nearest',
        )
        fs = config['font']['heatmap_annotation_size']
        for i in range(n_rows):
            for j in range(n_cols):
                rec = cell_grid[i][j]
                val = None if rec is None else rec['value']
                std = None if rec is None else rec['std']
                if val is None:
                    text = 'N/A'
                elif heat['show_std'] and std is not None:
                    text = f"{format(val, heat['value_format'])}\n±{format(std, heat['std_format'])}"
                else:
                    text = format(val, heat['value_format'])
                ax.text(
                    j, i, text,
                    ha='center', va='center',
                    fontsize=fs, fontweight='bold',
                    color=config['colors']['dark'], zorder=4,
                )

        ax.set_xlim(-0.54, n_cols - 0.46)
        ax.set_ylim(n_rows - 0.46, -0.54)
        ax.set_xticks(range(n_cols))
        ax.set_yticks(range(n_rows))
        if horizontal:
            xlabels = [
                f'{ds} | {mdl}' if fixed_views is not None else f'{ds} | {mdl} | v={vw}'
                for ds, mdl, vw in combo_keys
            ]
            ax.set_xticklabels(xlabels, rotation=35, ha='right', rotation_mode='anchor')
            ax.set_yticklabels([_display_label(c, config, multiline=False) for c in other_criteria])
        else:
            xlabels = [_display_label(c, config, multiline=(n_cols <= 4)) for c in other_criteria]
            rot = 0 if n_cols <= 4 else 24
            ax.set_xticklabels(xlabels, rotation=rot, ha='right' if rot else 'center')
            ax.set_yticklabels([
                f'{ds} | {mdl}' if fixed_views is not None else f'{ds} | {mdl} | views={vw}'
                for ds, mdl, vw in combo_keys
            ])
        ax.set_aspect('equal')

        divider = make_axes_locatable(ax)
        cax = divider.append_axes('right', size=0.28, pad=0.18)
        cbar = fig.colorbar(image, cax=cax)
        cax.set_label('<colorbar>')
        cbar.set_ticks(heat['colorbar_ticks'])
        cbar.set_label(METRICS[metric], fontsize=config['font']['colorbar_label_size'])

        ref_lbl = _display_label(ref_crit, config, multiline=False)
        std_kind = next((r['std_kind'] for r in records if r.get('std_kind')), '')
        subtitle = f' ({std_kind})' if (std_kind and heat['show_std']) else ''
        views_tag = f' (views={fixed_views})' if fixed_views is not None else ''
        title = config['text']['title'] or (
            f'{ref_lbl} vs All Other Selection Criteria{views_tag}\n'
            f'Cross-Seed Mean {METRICS[metric]}{subtitle}'
        )
        ax.set_title(title, pad=10)
        fig.tight_layout()
        out_stem = stem or f'vs_{ref_crit}__overview__{metric}_heatmap'
        saved = _save_fig(fig, directory, out_stem, config)
        plt.close(fig)
    return saved


def _draw_bar_chart(
    ref_crit: str,
    metric: str,
    records: list[dict],
    config: dict,
    directory: Path,
    *,
    stem: str,
    title_prefix: str,
) -> list[str]:
    """Draw single-series or views-grouped bar chart for ref_crit vs all other criteria."""
    other_criteria = list(dict.fromkeys(r['other_criterion'] for r in records))
    series_vals = list(dict.fromkeys(r['views'] for r in records))
    if not other_criteria or not series_vals:
        return []
    cells = {(r['other_criterion'], r['views']): r for r in records}
    n_groups = len(other_criteria)
    n_series = len(series_vals)
    base_w, base_h = config['figure']['bar_figsize']
    fig_w = max(base_w, 1.12 * n_groups + 2.0)

    valid_vals = [r['value'] for r in records if r['value'] is not None]
    if not valid_vals:
        return []
    valid_errs = [r['std'] or 0.0 for r in records if r['value'] is not None]
    y_low = min(v - e for v, e in zip(valid_vals, valid_errs))
    y_high = max(v + e for v, e in zip(valid_vals, valid_errs))
    lower = 0.0 if y_low >= 0 else max(-1.05, y_low - 0.10 * max(y_high - y_low, 0.2))
    data_span = max(y_high - lower, 0.15)
    upper = min(1.18, y_high + 0.22 * data_span) if y_high <= 1.0 else (y_high + 0.22 * data_span)
    if n_series > 1:
        upper = min(1.24, y_high + 0.28 * data_span) if y_high <= 1.0 else (y_high + 0.28 * data_span)

    bars_cfg = config['bars']
    err_cfg = config['errorbar']
    vl_cfg = config['value_labels']
    err_kw = {
        'ecolor': to_rgba(err_cfg['color'], err_cfg['alpha']),
        'elinewidth': err_cfg['linewidth'],
        'capsize': err_cfg['capsize'],
        'capthick': err_cfg['capthick'],
    }

    with plt.rc_context(_rc_style(config)):
        fig, ax = plt.subplots(figsize=(fig_w, base_h))
        x = np.arange(n_groups, dtype=float)
        if n_series == 1:
            vw = series_vals[0]
            vals = [cells[(oc, vw)]['value'] if (oc, vw) in cells and cells[(oc, vw)]['value'] is not None else np.nan
                    for oc in other_criteria]
            errs = [cells[(oc, vw)]['std'] if (oc, vw) in cells else None for oc in other_criteria]
            best_val = max(v for v in vals if math.isfinite(v))
            colors = [
                to_rgba(
                    bars_cfg['highlight_color']
                    if (bars_cfg['highlight_best'] and math.isfinite(v) and math.isclose(v, best_val, abs_tol=1e-9))
                    else bars_cfg['base_color'],
                    bars_cfg['face_alpha'],
                )
                for v in vals
            ]
            rects = ax.bar(
                x, np.nan_to_num(vals, nan=0.0),
                width=bars_cfg['single_width'],
                color=colors,
                edgecolor=to_rgba(config['colors']['dark'], bars_cfg['edge_alpha']),
                linewidth=bars_cfg['edge_width'],
                zorder=3,
            )
            for rect, v, e in zip(rects, vals, errs):
                if not math.isfinite(v):
                    rect.set_visible(False)
                    continue
                center = rect.get_x() + rect.get_width() / 2.0
                if err_cfg['enabled'] and e is not None:
                    ax.errorbar(center, v, yerr=e, fmt='none', zorder=4, **err_kw)
                if vl_cfg['enabled']:
                    pad = (e or 0.0) + vl_cfg['offset_fraction'] * data_span
                    y_pos = (v + pad) if v >= 0 else (v - pad)
                    ax.text(
                        center, y_pos, format(v, vl_cfg['format']),
                        ha='center', va='bottom' if v >= 0 else 'top',
                        fontsize=config['font']['value_label_size'],
                        color=config['colors']['dark'], clip_on=False,
                    )
        else:
            palette = bars_cfg['series_colors']
            bar_width = bars_cfg['group_width'] / n_series
            offsets = (np.arange(n_series, dtype=float) - (n_series - 1) / 2.0) * bar_width
            for idx, vw in enumerate(series_vals):
                base_color = palette[idx % len(palette)]
                vals = [cells[(oc, vw)]['value'] if (oc, vw) in cells and cells[(oc, vw)]['value'] is not None else np.nan
                        for oc in other_criteria]
                errs = [cells[(oc, vw)]['std'] if (oc, vw) in cells else None for oc in other_criteria]
                pos = x + offsets[idx]
                rects = ax.bar(
                    pos, np.nan_to_num(vals, nan=0.0),
                    width=bar_width * 0.84,
                    label=f'views={vw}',
                    color=to_rgba(base_color, bars_cfg['face_alpha']),
                    edgecolor=to_rgba(base_color, bars_cfg['edge_alpha']),
                    linewidth=bars_cfg['edge_width'],
                    zorder=3,
                )
                for px, rect, v, e in zip(pos, rects, vals, errs):
                    if not math.isfinite(v):
                        rect.set_visible(False)
                        continue
                    if err_cfg['enabled'] and e is not None:
                        ax.errorbar(px, v, yerr=e, fmt='none', zorder=4, **err_kw)
                    if vl_cfg['enabled']:
                        pad = (e or 0.0) + vl_cfg['offset_fraction'] * data_span
                        y_pos = (v + pad) if v >= 0 else (v - pad)
                        ax.text(
                            px, y_pos, format(v, vl_cfg['format']),
                            ha='center', va='bottom' if v >= 0 else 'top',
                            fontsize=max(7.8, config['font']['value_label_size'] - (0.6 if n_series >= 2 and n_groups >= 6 else 0.0)),
                            color=config['colors']['dark'], clip_on=False,
                        )

        ax.set_ylim(lower, upper)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
        ax.grid(True, which='major', axis='y', color=config['colors']['grid'],
                linestyle='--', linewidth=0.75, alpha=config['publication']['grid_alpha'])
        ax.grid(False, axis='x')
        if lower < 0 < upper:
            ax.axhline(0.0, color=config['colors']['axis'], linewidth=1.0, linestyle='-', zorder=2)

        ax.set_xticks(x)
        xlabels = [_display_label(c, config, multiline=(n_groups <= 5)) for c in other_criteria]
        rot = 0 if n_groups <= 5 else 20
        ax.set_xticklabels(xlabels, rotation=rot, ha='right' if rot else 'center')
        ref_lbl = _display_label(ref_crit, config, multiline=False)
        ax.set_xlabel('Compared selection criterion')
        ax.set_ylabel(f'{METRICS[metric]} vs {ref_lbl}')

        title = config['text']['title'] or f'{title_prefix}\n{ref_lbl} vs All Other Criteria ({METRICS[metric]})'
        ax.set_title(title, pad=10)
        if n_series > 1:
            ax.legend(loc='upper center', ncol=min(n_series, 4), columnspacing=1.4)

        fig.tight_layout()
        saved = _save_fig(fig, directory, stem, config)
        plt.close(fig)
    return saved


def draw_bundle(directory):
    directory = Path(directory).resolve()
    config = load_config(directory / 'plot_config.yaml')
    meta_path = directory / 'plot_metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
    data_path = directory / config['data']['input']
    with data_path.open(newline='', encoding='utf-8') as stream:
        raw_rows = list(csv.DictReader(stream))
    if not raw_rows:
        raise ValueError(f'No reference correlation rows in {data_path}')

    parsed = []
    for row in raw_rows:
        metric = row.get('metric', '')
        if metric not in METRICS:
            raise ValueError(f'Unsupported metric in reference data: {metric!r}')
        ref = row.get('reference_criterion', '')
        other = row.get('other_criterion', '')
        if not ref or not other:
            raise ValueError('Missing reference_criterion or other_criterion')
        val = _parse_optional_float(row.get('value'))
        if val is not None and not -1.000000001 <= val <= 1.000000001:
            raise ValueError(f'Out-of-range correlation value={val}')
        std = _parse_optional_float(row.get('std'))
        if std is not None and std < 0:
            raise ValueError(f'Negative std={std}')
        parsed.append({
            'dataset': row.get('dataset', ''),
            'model': row.get('model', ''),
            'views': str(row.get('views', '')),
            'seed_label': row.get('seed_label', ''),
            'metric': metric,
            'reference_criterion': ref,
            'other_criterion': other,
            'value': val,
            'std': std,
            'std_kind': row.get('std_kind', ''),
        })

    ref_order = list(dict.fromkeys(r['reference_criterion'] for r in parsed))
    metric_order = [m for m in METRICS if any(r['metric'] == m for r in parsed)]
    combos = list(dict.fromkeys((r['dataset'], r['model'], r['views']) for r in parsed))
    single_combo = len(combos) == 1
    figures = []

    for ref in ref_order:
        for metric in metric_order:
            subset = [r for r in parsed if r['reference_criterion'] == ref and r['metric'] == metric]
            if not subset:
                continue
            if config['heatmap']['enabled'] and len(combos) >= 2:
                figures.extend(_draw_overview_heatmap(ref, metric, subset, config, directory))
                distinct_views = list(dict.fromkeys(r['views'] for r in subset if r['views']))
                if len(distinct_views) >= 2:
                    for vw in distinct_views:
                        vw_subset = [r for r in subset if r['views'] == vw]
                        vw_combos = list(dict.fromkeys((r['dataset'], r['model'], r['views']) for r in vw_subset))
                        if len(vw_combos) >= 2:
                            figures.extend(_draw_overview_heatmap(
                                ref, metric, vw_subset, config, directory,
                                stem=f'vs_{ref}__views_{vw}__{metric}_heatmap',
                                fixed_views=vw,
                            ))

            if single_combo:
                ds, mdl, vw = combos[0]
                seed_lbl = subset[0]['seed_label']
                prefix = metadata.get('title') or f'{ds} | {mdl} | views={vw}' + (f' | {seed_lbl}' if seed_lbl else '')
                figures.extend(_draw_bar_chart(
                    ref, metric, subset, config, directory,
                    stem=f'vs_{ref}__{metric}_bar',
                    title_prefix=prefix,
                ))
            else:
                dm_pairs = list(dict.fromkeys((r['dataset'], r['model']) for r in subset))
                for ds, mdl in dm_pairs:
                    dm_rows = [r for r in subset if r['dataset'] == ds and r['model'] == mdl]
                    seed_lbl = dm_rows[0]['seed_label']
                    prefix = f'{ds} | {mdl}' + (f' | {seed_lbl}' if seed_lbl else '')
                    stem = f'{ds}__{_slugify(mdl)}__vs_{ref}__{metric}_bar'
                    figures.extend(_draw_bar_chart(
                        ref, metric, dm_rows, config, directory,
                        stem=stem,
                        title_prefix=prefix,
                    ))

    (directory / 'manifest.json').write_text(
        json.dumps({
            'figures': figures,
            'references': ref_order,
            'rows': len(parsed),
            'source': config['data']['source'],
        }, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    return figures


def make_bundle(reference_rows, directory, *, title='', source='', config_path=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path or (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None))
    config['data']['input'] = 'reference_data.csv'
    config['data']['source'] = str(source)

    columns = list(dict.fromkeys(k for row in reference_rows for k in row))
    with chart_csv_output(directory / 'reference_data.csv') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {k: '' if v is None else v for k, v in row.items()}
            for row in reference_rows
        )
    (directory / 'plot_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8')
    (directory / 'plot_metadata.json').write_text(
        json.dumps({'title': title}, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    script_dest = directory / 'plot_reference_correlations.py'
    if Path(__file__).resolve() != script_dest.resolve():
        copy_plot_asset(Path(__file__), script_dest)
    return draw_bundle(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, help='Redraw an existing reference-correlation plot bundle')
    parser.add_argument('--data', type=Path, help='CSV containing reference_data rows')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    parser.add_argument('--output-dir', type=Path, help='Target bundle directory when using --data')
    parser.add_argument('--title', default='')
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
            source=str(args.data.resolve()),
            config_path=args.config,
        )


if __name__ == '__main__':
    main()
