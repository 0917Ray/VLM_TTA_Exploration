#!/usr/bin/env python3
"""Plot experiment 16 final accuracy comparisons; copied bundles run independently."""
from __future__ import annotations

from publication_style import chart_csv_output
from publication_style import (PUBLICATION_DEFAULTS, publication_config,
                               save_publication_figure, copy_plot_asset)

import argparse
import csv
import json
import math
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs/visualization/13_tpt_loss_accuracy.yaml'
GROUP_KEYS = ('dataset', 'model', 'learning_rate', 'tau', 'n', 'selection_key', 'selection_criterion')
SELECTION_LABELS = {
    'low_entropy': 'low entropy',
    'low_energy': 'low energy',
    'high_delta_energy': 'high delta energy',
    'low_delta_energy2': 'low delta energy 2',
    'high_delta_energy2': 'high delta energy 2',
    'high_entropy': 'high entropy',
    'high_energy': 'high energy',
}
SHORT_SELECTION_LABELS = {
    'low_entropy': 'low H',
    'low_energy': 'low E',
    'high_delta_energy': 'high ΔE',
    'low_delta_energy2': 'low ΔE₂',
    'high_delta_energy2': 'high ΔE₂',
    'high_entropy': 'high H',
    'high_energy': 'high E',
}
DELTA_ENERGY2_SELECTION_CRITERIA = ('low_delta_energy2', 'high_delta_energy2')
DELTA_ENERGY2_SELECTION_RE = re.compile(r'^(low|high)_delta_energy2_p(\d+(?:p\d+)?)$')
DELTA_ENERGY2_LOSSES = (
    'delta_energy2',
    'entropy_plus_delta_energy2',
    'neg_delta_energy2',
    'entropy_minus_delta_energy2',
    'entropy_plus_exp_neg_delta_energy2',
)
LOSS_LABELS = {
    'entropy': 'H',
    'entropy_minus_delta_energy': 'H − λΔE',
    'entropy_plus_exp_neg_delta_energy': 'H + λ exp(−ΔE)',
    'neg_delta_energy': '−ΔE',
    'energy': 'E',
    'entropy_plus_energy': 'H + λE',
    'entropy_plus_exp_energy': 'H + λ exp(E)',
    'delta_energy2': 'ΔE₂',
    'entropy_plus_delta_energy2': 'H + λΔE₂',
    'neg_delta_energy2': '−ΔE₂',
    'entropy_minus_delta_energy2': 'H − λΔE₂',
    'entropy_plus_exp_neg_delta_energy2': 'H + λ exp(−ΔE₂)',
}
SHORT_LOSS_LABELS = {
    'entropy': 'H',
    'entropy_minus_delta_energy': 'H−λΔE',
    'entropy_plus_exp_neg_delta_energy': 'H+λe^−ΔE',
    'neg_delta_energy': '−ΔE',
    'energy': 'E',
    'entropy_plus_energy': 'H+λE',
    'entropy_plus_exp_energy': 'H+λe^E',
    'delta_energy2': 'ΔE₂',
    'entropy_plus_delta_energy2': 'H+λΔE₂',
    'neg_delta_energy2': '−ΔE₂',
    'entropy_minus_delta_energy2': 'H−λΔE₂',
    'entropy_plus_exp_neg_delta_energy2': 'H+λe^−ΔE₂',
}
LEGACY_LOSS_LABELS = {
    'entropy_plus_delta_energy': 'H + λΔE',
    'entropy_plus_exp_delta_energy': 'H + λ exp(ΔE)',
    'delta_energy': 'ΔE',
    'entropy_minus_energy': 'H − λE',
    'entropy_minus_exp_energy': 'H − λ exp(E)',
}
LEGACY_SHORT_LOSS_LABELS = {
    'entropy_plus_delta_energy': 'H+λΔE',
    'entropy_plus_exp_delta_energy': 'H+λe^ΔE',
    'delta_energy': 'ΔE',
    'entropy_minus_energy': 'H−λE',
    'entropy_minus_exp_energy': 'H−λe^E',
}
ALL_LOSS_LABELS = {**LOSS_LABELS, **LEGACY_LOSS_LABELS}
ALL_SHORT_LOSS_LABELS = {**SHORT_LOSS_LABELS, **LEGACY_SHORT_LOSS_LABELS}
DEFAULTS = {"publication": {**PUBLICATION_DEFAULTS, "best_star": True},
    'data': {'input': 'chart_data.csv', 'source': '', 'units': 'percent',
             'error': 'sample standard deviation across seeds (ddof=1); blank for one seed'},
    'figure': {'figsize': [12., 6.], 'dpi': 160},
    'bars': {'width': .58, 'face_alpha': 0.52, 'edge_alpha': .95, 'edge_width': 2.,
             'color_mode': 'highlight_max',
             'highlight_color': '#971B49',
             'base_face_color': '#9BBEC0',
             'base_edge_color': '#182024',
             'colors': ['#4C79A2', '#9BBEC0', '#971B49', '#80587E', '#BE8747', '#7FB1B1', '#CC95A1', '#92989F', '#6E747C']},
    'combined': {'enabled': True, 'modes': ['loss', 'selection_criterion'], 'group_by': None,
                 'figsize': [14.4, 6.6], 'group_width': .80,
                 'bar_gap': .86, 'sublabel_fontsize': 8.8,
                 'colors': ['#4C79A2', '#971B49', '#004E51', '#9BBEC0', '#BE8747'],
                 'value_labels': True, 'value_fontsize': 8.8, 'legend_ncol': 5},
    'errorbar': {'enabled': True, 'color': '#283236', 'linewidth': 1.1, 'capsize': 4.},
    'axis': {'fontsize': 11, 'x_tick_rotation': 0, 'grid_alpha': .22, 'ylim': None},
    'spines': {'linewidth': 2.5},
    'baseline': {'enabled': True, 'color': '#555555', 'linestyle': '--', 'linewidth': 1.3},
    'text': {'title': '', 'ylabel': 'Final TPT top-1 accuracy (%)', 'value_labels': True, 'format': '.2f'},
    'output': {'directory': '.', 'formats': ['png', 'pdf'], 'dpi': 300, 'transparent': True},
}


@publication_config
def load_config(path):
    loaded = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(loaded, dict) or set(loaded) - set(DEFAULTS):
        raise ValueError('Invalid accuracy plot config sections')
    config = {}
    for key, defaults in DEFAULTS.items():
        override = loaded.get(key, {})
        if not isinstance(override, dict) or set(override) - set(defaults):
            raise ValueError(f'Unknown accuracy plot options in {key}')
        config[key] = {**defaults, **override}
    if not config['bars']['colors'] or not config['output']['formats'] or set(config['output']['formats']) - {'png', 'pdf'}:
        raise ValueError('Expected bar colors and png and/or pdf output formats')
    if config['bars']['color_mode'] not in ('highlight_max', 'palette'):
        raise ValueError('bars.color_mode must be highlight_max or palette')
    if not all(config['bars'][k] for k in ('highlight_color', 'base_face_color', 'base_edge_color')):
        raise ValueError('bars highlight/base colors must be non-empty color strings')
    ylim = config['axis']['ylim']
    if ylim is not None:
        if (not isinstance(ylim, list) or len(ylim) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in ylim)
                or ylim[0] >= ylim[1]):
            raise ValueError('axis.ylim must be null or a [min, max] list of finite numbers with min < max')
    combined = config['combined']
    if combined['group_by'] is not None:
        if combined['group_by'] not in ('loss', 'selection_criterion'):
            raise ValueError('combined.group_by must be loss or selection_criterion')
        combined['modes'] = [combined['group_by']]
    if (type(combined['enabled']) is not bool or not isinstance(combined['modes'], list) or not combined['modes']
            or any(m not in ('loss', 'selection_criterion') for m in combined['modes'])
            or len(set(combined['modes'])) != len(combined['modes'])):
        raise ValueError('combined.enabled must be boolean and combined.modes a unique list from [loss, selection_criterion]')
    if not combined['colors'] or not (0 < combined['group_width'] <= 0.95) or not (0 < combined['bar_gap'] <= 1.0):
        raise ValueError('Invalid combined bar width/gap or empty combined.colors')
    return config


def _parse_optional_mask_p(raw) -> float | None:
    if raw in (None, '', 'null', 'None'):
        return None
    val = round(float(raw), 6)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f'Invalid mask_p: {raw!r}')
    return val


def _format_mask_p_slug(p_val: float) -> str:
    return f'{round(float(p_val), 6):.6f}'.rstrip('0').rstrip('.').replace('.', 'p')


def _format_mask_p_percent(p_val: float) -> str:
    pct = round(float(p_val) * 100.0, 4)
    return f'{pct:g}%'


def _is_valid_selection_criterion(criterion: str) -> bool:
    return criterion in SELECTION_LABELS or DELTA_ENERGY2_SELECTION_RE.match(criterion) is not None


def _selection_sort_key(criterion: str) -> tuple[int, float, str]:
    if criterion in SELECTION_LABELS:
        return (list(SELECTION_LABELS).index(criterion), -1.0, criterion)
    match = DELTA_ENERGY2_SELECTION_RE.match(criterion)
    if match:
        direction, p_slug = match.groups()
        base = f'{direction}_delta_energy2'
        p_val = float(p_slug.replace('p', '.'))
        return (list(SELECTION_LABELS).index(base), p_val, criterion)
    return (len(SELECTION_LABELS), 0.0, criterion)


def _selection_label(criterion: str, *, short: bool = False) -> str:
    table = SHORT_SELECTION_LABELS if short else SELECTION_LABELS
    if criterion in table:
        return table[criterion]
    match = DELTA_ENERGY2_SELECTION_RE.match(criterion)
    if match:
        direction, p_slug = match.groups()
        base = f'{direction}_delta_energy2'
        pct = _format_mask_p_percent(float(p_slug.replace('p', '.')))
        if short:
            return f'{SHORT_SELECTION_LABELS[base]} ({pct})'
        return f'{SELECTION_LABELS[base]} (p={pct})'
    raise ValueError(f'Unknown selection_criterion: {criterion}')


def chart_rows(averages):
    """Convert saved fractions to percentages; retain undefined single-seed errors."""
    rows = []
    distinct_ps = {
        p for p in (_parse_optional_mask_p(item.get('mask_p')) for item in averages)
        if p is not None
    }
    multi_p = len(distinct_ps) > 1
    for item in averages:
        name, weight = item['loss_function'], item['lambda_weight']
        raw_p = _parse_optional_mask_p(item.get('mask_p'))
        selection_key = item.get('selection_key') or 'default'
        criterion = item.get('selection_criterion', 'low_entropy')
        if not _is_valid_selection_criterion(criterion):
            raise ValueError(f'Unknown selection_criterion: {criterion}')
        if name not in ALL_LOSS_LABELS:
            raise ValueError(f'Unknown loss: {name}')
        count, seeds = item['seed_count'], item['seeds']
        if count < 1 or len(seeds) != count or len(set(seeds)) != count:
            raise ValueError('Invalid seed identities')
        value, error = item['tpt_top1_mean'], item['tpt_top1_seed_std']
        baseline = item['zero_shot_top1_mean']
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (value, baseline)):
            raise ValueError('Accuracy must be a finite fraction in [0, 1]')
        if (count == 1 and error is not None) or (count > 1 and
                (error is None or not math.isfinite(error) or error < 0)):
            raise ValueError('Expected sample SD for multiple seeds and null for one seed')
        eff_criterion = (
            f'{criterion}_p{_format_mask_p_slug(raw_p)}'
            if (multi_p and criterion in DELTA_ENERGY2_SELECTION_CRITERIA and raw_p is not None)
            else criterion
        )
        loss_p = raw_p if (multi_p and name in DELTA_ENERGY2_LOSSES and raw_p is not None) else None
        group_values = {
            **{k: item[k] for k in ('dataset', 'model', 'learning_rate', 'tau', 'n')},
            'selection_key': selection_key,
            'selection_criterion': eff_criterion,
        }
        rows.append({**group_values,
                     'loss_function': name, 'lambda_weight': weight,
                     'mask_p': raw_p, 'loss_p': loss_p,
                     'label': _method_label(name, weight, loss_p, multiline=True),
                     'seed_count': count, 'seeds': json.dumps(seeds),
                     'samples_per_seed': json.dumps(item['samples_per_seed']),
                     'accuracy_percent': value * 100,
                     'seed_std_percent': None if error is None else error * 100,
                     'zero_shot_percent': baseline * 100})
    if not rows:
        raise ValueError('No accuracy summary rows')
    return rows


def _loss_sort_key(loss_name, lambda_weight, loss_p=None):
    p_val = _parse_optional_mask_p(loss_p)
    return (
        list(ALL_LOSS_LABELS).index(loss_name),
        float(lambda_weight) if lambda_weight not in ('', None) else -1.0,
        p_val if p_val is not None else -1.0,
    )


def _method_label(loss_name, lambda_weight, loss_p=None, multiline=True, compact=False):
    base_label = ALL_SHORT_LOSS_LABELS[loss_name] if compact else ALL_LOSS_LABELS[loss_name]
    p_val = _parse_optional_mask_p(loss_p)
    parts = []
    if lambda_weight not in ('', None):
        parts.append(f'λ={float(lambda_weight):g}')
    if p_val is not None:
        parts.append(f'p={_format_mask_p_percent(p_val)}')
    if not parts:
        return base_label
    if multiline:
        joiner = '\n' if compact and len(parts) > 1 else ', '
        return f'{base_label}\n{joiner.join(parts)}'
    return f"{base_label} ({', '.join(parts)})"


def _effective_ylim(configured_ylim, low, high, default_mult=1.25):
    """Honor explicit limits when data fits; expand gracefully only when data falls outside."""
    if not configured_ylim:
        return [0.0, max(high * default_mult, 1.0)]
    y_min, y_max = float(configured_ylim[0]), float(configured_ylim[1])
    if low < y_min:
        y_min = max(0.0, math.floor((low - 3.0) / 5.0) * 5.0)
    if high + 2.2 > y_max:
        y_max = max(y_min + 5.0, math.ceil((high + 4.0) / 5.0) * 5.0)
    return [y_min, y_max]


def _bar_colors(config, is_best, fallback_color):
    bars_cfg = config['bars']
    if bars_cfg['color_mode'] == 'highlight_max':
        if is_best:
            c = bars_cfg['highlight_color']
            return to_rgba(c, bars_cfg['face_alpha']), to_rgba(c, bars_cfg['edge_alpha'])
        return (to_rgba(bars_cfg['base_face_color'], bars_cfg['face_alpha']),
                to_rgba(bars_cfg['base_edge_color'], bars_cfg['edge_alpha']))
    return to_rgba(fallback_color, bars_cfg['face_alpha']), to_rgba(fallback_color, bars_cfg['edge_alpha'])


def _resolve_xtick_overlap(fig, axis, min_gap_pt=10.0):
    """Widen single-panel figure if any adjacent horizontal x-tick labels touch or overlap."""
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ticks = [t for t in axis.get_xticklabels() if t.get_visible() and t.get_text().strip()]
        if len(ticks) < 2:
            return
        bboxes = sorted((t.get_window_extent(renderer) for t in ticks), key=lambda b: 0.5 * (b.x0 + b.x1))
        min_gap_px = min_gap_pt * fig.dpi / 72.0
        required_scale = 1.0
        for left, right in zip(bboxes, bboxes[1:]):
            center_dist = 0.5 * (right.x0 + right.x1) - 0.5 * (left.x0 + left.x1)
            needed_dist = 0.5 * (left.width + right.width) + min_gap_px
            if center_dist > 0 and needed_dist > center_dist:
                required_scale = max(required_scale, needed_dist / center_dist)
        if required_scale <= 1.005:
            return
        width, height = fig.get_size_inches()
        fig.set_size_inches(width * min(required_scale * 1.03, 2.5), height)
        fig.tight_layout()


def _save_figure(fig, stem, output, config, filenames, files, *, tight=True):
    if stem in filenames:
        raise ValueError('Accuracy figure filenames collide')
    filenames.add(stem)
    for extension in config['output']['formats']:
        path = output / extension / f'loss_accuracy__{stem}.{extension}'
        path.parent.mkdir(parents=True, exist_ok=True)
        save_publication_figure(fig, path, dpi=config['output']['dpi'], transparent=config['output']['transparent'],
                    bbox_inches='tight' if tight else None, config=config)
        files.append(path)
        # Keep references to historical filenames working after criterion labels
        # were added to the naming scheme. New bundles use the explicit name.
        if path.stem.endswith('__low_entropy'):
            alias = path.with_name(path.stem.removesuffix('__low_entropy') + path.suffix)
            if alias.is_file():
                copy_plot_asset(path, alias)
                files.append(alias)
    plt.close(fig)


def _generate_combined_plots(normalized_rows, config, output, filenames, files):
    combined_cfg = config['combined']
    parent_keys = ('dataset', 'model', 'learning_rate', 'tau', 'n', 'selection_key')
    parent_groups = {}
    for row in normalized_rows:
        parent_groups.setdefault(tuple(row[k] for k in parent_keys), []).append(row)
    for identity, group in parent_groups.items():
        criteria = sorted({r['selection_criterion'] for r in group}, key=_selection_sort_key)
        if len(criteria) < 2:
            continue
        quads = [(r['selection_criterion'], r['loss_function'], r['lambda_weight'] or '', r.get('loss_p') or '') for r in group]
        if len(set(quads)) != len(quads):
            raise ValueError('Duplicate selection_criterion/loss/lambda bars in combined accuracy comparison')
        if len({(r['seeds'], r['samples_per_seed'], r['seed_count']) for r in group}) != 1:
            raise ValueError('Combined comparison requires identical seeds and sample counts across selection criteria')
        if len({float(r['zero_shot_percent']) for r in group}) != 1:
            raise ValueError('Combined comparison requires a shared zero-shot baseline')
        methods = sorted({(r['loss_function'], r['lambda_weight'] or '', r.get('loss_p') or '') for r in group},
                         key=lambda m: _loss_sort_key(m[0], m[1], m[2]))
        by_cell = {(r['selection_criterion'], r['loss_function'], r['lambda_weight'] or '', r.get('loss_p') or ''): r for r in group}
        count = int(group[0]['seed_count'])
        highlight_mode = config['bars']['color_mode'] == 'highlight_max'
        total_slots = len(methods) * len(criteria)
        max_sub_chars = max(
            [
                *(len(line) for name, weight, lp in methods
                  for line in _method_label(name, weight, lp, multiline=True, compact=True).splitlines()),
                *(len(_selection_label(c, short=True)) for c in criteria),
            ],
            default=1,
        )
        sub_scale = float(combined_cfg['sublabel_fontsize']) / 8.8
        min_slot_in = max(
            0.90,
            (0.095 * max_sub_chars * sub_scale + 0.18) / max(float(combined_cfg['group_width']), 0.5),
        )
        shared_width = max(float(combined_cfg['figsize'][0]), min_slot_in * total_slots)
        shared_height = float(combined_cfg['figsize'][1])
        for mode in combined_cfg['modes']:
            if mode == 'loss':
                x_items = methods
                x_labels = [_method_label(name, weight, lp, multiline=True) for name, weight, lp in methods]
                series_items = criteria
                series_labels = [_selection_label(c) for c in criteria]
                sub_labels = [_selection_label(c, short=True) for c in criteria]
                series_colors = [combined_cfg['colors'][_selection_sort_key(c)[0] % len(combined_cfg['colors'])]
                                 for c in criteria]
                lookup = lambda x_item, s_item: by_cell.get((s_item, x_item[0], x_item[1], x_item[2]))
                suffix = 'all_by_loss'
                mode_title = 'grouped by loss'
            else:
                x_items = criteria
                x_labels = [_selection_label(c) for c in criteria]
                series_items = methods
                series_labels = [_method_label(name, weight, lp, multiline=False) for name, weight, lp in methods]
                sub_labels = [_method_label(name, weight, lp, multiline=True, compact=True) for name, weight, lp in methods]
                palette = config['bars']['colors']
                series_colors = [palette[idx % len(palette)] for idx in range(len(methods))]
                lookup = lambda x_item, s_item: by_cell.get((x_item, s_item[0], s_item[1], s_item[2]))
                suffix = 'all_by_selection_criterion'
                mode_title = 'grouped by selection criterion'

            n_groups, n_series = len(x_items), len(series_items)
            fig, axis = plt.subplots(figsize=[shared_width, shared_height], dpi=config['figure']['dpi'])
            group_width = float(combined_cfg['group_width'])
            slot = group_width / n_series
            bar_width = slot * float(combined_cfg['bar_gap'])
            capsize = max(2.0, config['errorbar']['capsize'] * 0.75)
            group_maxima = {}
            for g_idx, x_item in enumerate(x_items):
                vals = [float(lookup(x_item, s_item)['accuracy_percent'])
                        for s_item in series_items if lookup(x_item, s_item) is not None]
                if vals:
                    group_maxima[g_idx] = max(vals)
            plotted_tops = []
            labeled_keys = set()
            bar_ticks, bar_tick_labels = [], []
            for g_idx, x_item in enumerate(x_items):
                for s_idx, (s_item, s_label, sub_label, s_color) in enumerate(
                        zip(series_items, series_labels, sub_labels, series_colors)):
                    cell = lookup(x_item, s_item)
                    if cell is None:
                        continue
                    value = float(cell['accuracy_percent'])
                    raw_err = None if cell['seed_std_percent'] == '' else float(cell['seed_std_percent'])
                    if count < 1 or not math.isfinite(value) or not 0 <= value <= 100:
                        raise ValueError('Invalid accuracy values in combined chart')
                    if (count == 1 and raw_err is not None) or (count > 1 and
                            (raw_err is None or not math.isfinite(raw_err) or raw_err < 0)):
                        raise ValueError('Invalid seed standard deviations in combined chart')
                    error = raw_err if config['errorbar']['enabled'] else None
                    x_pos = g_idx - group_width / 2 + (s_idx + 0.5) * slot
                    is_best = g_idx in group_maxima and math.isclose(value, group_maxima[g_idx], rel_tol=0.0, abs_tol=1e-9)
                    face_rgba, edge_rgba = _bar_colors(config, is_best, s_color)
                    if highlight_mode:
                        key = 'best' if is_best else 'other'
                        legend_text = 'Group highest' if is_best else 'Others'
                        legend_label = legend_text if key not in labeled_keys else '_nolegend_'
                        labeled_keys.add(key)
                        bar_ticks.append(x_pos)
                        bar_tick_labels.append(sub_label)
                    else:
                        legend_label = s_label if s_idx not in labeled_keys else '_nolegend_'
                        labeled_keys.add(s_idx)
                    drawn = axis.bar(x_pos, value, width=bar_width, label=legend_label,
                             facecolor=face_rgba, edgecolor=edge_rgba,
                             linewidth=config['bars']['edge_width'],
                             yerr=error, error_kw={'ecolor': config['errorbar']['color'],
                                                   'elinewidth': config['errorbar']['linewidth'],
                                                   'capsize': capsize}, zorder=3)
                    drawn.patches[0]._publication_best = is_best
                    top = value + (error or 0.0)
                    plotted_tops.append(top)
                    if combined_cfg['value_labels'] and config['text']['value_labels']:
                        axis.annotate(format(value, config['text']['format']), (x_pos, top),
                                      xytext=(0, 5), textcoords='offset points', ha='center',
                                      fontsize=combined_cfg['value_fontsize'],
                                      fontweight='bold' if (highlight_mode and is_best) else 'normal',
                                      color='#22252A' if (highlight_mode and is_best) else '#283236',
                                      zorder=4,
                                      bbox={'boxstyle': 'round,pad=0.08', 'facecolor': 'white',
                                            'edgecolor': 'none', 'alpha': 0.72})
            baseline = float(group[0]['zero_shot_percent'])
            if config['baseline']['enabled']:
                axis.axhline(baseline, color=config['baseline']['color'], linestyle=config['baseline']['linestyle'],
                             linewidth=config['baseline']['linewidth'], label=f'CLIP zero-shot: {baseline:.2f}%', zorder=2)
            handles, labels = axis.get_legend_handles_labels()
            if highlight_mode and handles:
                order = {'Group highest': 0, 'Others': 1}
                paired_legend = sorted(zip(handles, labels), key=lambda pair: order.get(pair[1], 2))
                handles, labels = [h for h, _ in paired_legend], [l for _, l in paired_legend]
            if handles:
                expected_items = len(handles) + (1 if config.get('publication', {}).get('best_star') else 0)
                axis.legend(handles, labels, loc='upper right' if highlight_mode else 'upper center',
                            ncol=min(expected_items, int(combined_cfg['legend_ncol'])),
                            frameon=False, fontsize=max(9.5, config['axis']['fontsize'] - 0.5))
            high = max([baseline] + plotted_tops)
            low = min([baseline] + [float(r['accuracy_percent']) for r in group])
            axis.set_ylim(_effective_ylim(config['axis']['ylim'], low, high, default_mult=1.25))
            left_bar_edge = -0.5 * group_width + 0.5 * (slot - bar_width)
            right_bar_edge = (n_groups - 1) + 0.5 * group_width - 0.5 * (slot - bar_width)
            edge_pad = min(0.16, 0.45 * bar_width)
            axis.set_xlim(left_bar_edge - edge_pad, right_bar_edge + edge_pad)
            max_sub_lines = max((len(lbl.splitlines()) for lbl in bar_tick_labels), default=1)
            if highlight_mode:
                axis.set_xticks(bar_ticks, bar_tick_labels, rotation=config['axis']['x_tick_rotation'],
                                fontsize=combined_cfg['sublabel_fontsize'])
                axis.tick_params(axis='x', pad=3)
                group_label_y = -0.14 - 0.045 * max(0, max_sub_lines - 2)
                for g_idx, g_label in enumerate(x_labels):
                    axis.text(g_idx, group_label_y, g_label, transform=axis.get_xaxis_transform(),
                              ha='center', va='top', fontsize=config['axis']['fontsize'], fontweight='bold',
                              color='#22252A')
                for g_idx in range(1, n_groups):
                    axis.axvline(g_idx - 0.5, color='#DCE3E5', linestyle=':', linewidth=1.0, zorder=1)
            else:
                axis.set_xticks(range(n_groups), x_labels, rotation=config['axis']['x_tick_rotation'])
            axis.tick_params(axis='y', labelsize=config['axis']['fontsize'])
            axis.set_ylabel(config['text']['ylabel'], fontsize=config['axis']['fontsize'])
            dataset, model, lr, tau, n, selection_key = identity
            scope = f'{count} seed' + ('s' if count > 1 else '') + (
                '; mean ± sample SD (ddof=1)' if count > 1 and config['errorbar']['enabled']
                else '; mean' if count > 1 else '; SD undefined')
            sel_prefix = f'{selection_key} | ' if selection_key != 'default' else ''
            title = f'{dataset} | {model} | {sel_prefix}all criteria ({mode_title}) | n={n} | LR={lr} | τ={tau}'
            if config['text']['title']:
                title += '\n' + config['text']['title']
            axis.set_title(title + '\n' + scope)
            axis.set_axisbelow(True)
            axis.grid(axis='y', linestyle='--', alpha=config['axis']['grid_alpha'])
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(config['spines']['linewidth'])
                spine.set_color('#283236')
            has_multiline_group = any('\n' in g_label for g_label in x_labels)
            left_margin = min(0.10, 0.62 / shared_width)
            right_margin = 1.0 - min(0.03, 0.12 / shared_width)
            bottom_margin = (
                (0.205 if has_multiline_group else 0.175) + 0.035 * max(0, max_sub_lines - 2)
                if highlight_mode else (0.165 if has_multiline_group else 0.13)
            )
            fig.subplots_adjust(left=left_margin, right=right_margin,
                                bottom=bottom_margin, top=0.885)
            stem_parts = (dataset, model, lr, tau, n,
                          *(() if selection_key == 'default' else (selection_key,)), suffix)
            stem = '__'.join(re.sub(r'[^\w.\-]+', '_', str(v)) for v in stem_parts)
            _save_figure(fig, stem, output, config, filenames, files, tight=False)


def generate_plots(config_path, data_path=None, output_dir=None):
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    source = Path(data_path) if data_path else config_path.parent / config['data']['input']
    output = Path(output_dir) if output_dir else config_path.parent / config['output']['directory']
    with source.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('No accuracy chart data')
    groups = {}
    normalized_rows = []
    for raw_row in rows:
        row = dict(raw_row)
        row['selection_key'] = row.get('selection_key') or 'default'
        row['selection_criterion'] = row.get('selection_criterion') or 'low_entropy'
        if not _is_valid_selection_criterion(row['selection_criterion']):
            raise ValueError(f"Unknown selection_criterion: {row['selection_criterion']}")
        normalized_rows.append(row)
        groups.setdefault(tuple(row[k] for k in GROUP_KEYS), []).append(row)
    files, filenames = [], set()
    for identity, group in groups.items():
        if len({(r['loss_function'], r['lambda_weight'], r.get('loss_p') or '') for r in group}) != len(group):
            raise ValueError('Duplicate loss/lambda bars in an accuracy comparison')
        if len({(r['seeds'], r['samples_per_seed'], r['seed_count']) for r in group}) != 1:
            raise ValueError('Compare losses only with identical seeds and sample counts')
        if len({float(r['zero_shot_percent']) for r in group}) != 1:
            raise ValueError('Losses in one comparison must share the zero-shot baseline')
        group.sort(key=lambda r: _loss_sort_key(r['loss_function'], r['lambda_weight'], r.get('loss_p')))
        count = int(group[0]['seed_count'])
        values = [float(r['accuracy_percent']) for r in group]
        errors = [None if r['seed_std_percent'] == '' else float(r['seed_std_percent']) for r in group]
        if count < 1 or any(not math.isfinite(v) or not 0 <= v <= 100 for v in values):
            raise ValueError('Invalid accuracy values')
        if any((count == 1 and e is not None) or (count > 1 and
                (e is None or not math.isfinite(e) or e < 0)) for e in errors):
            raise ValueError('Invalid seed standard deviations')
        tick_labels = [r['label'] for r in group]
        max_line_chars = max((len(line) for label in tick_labels for line in label.splitlines()), default=1)
        min_slot_in = max(1.15, (0.095 * max_line_chars + 0.22) * (config['axis']['fontsize'] / 11.0))
        single_figsize = [max(float(config['figure']['figsize'][0]), min_slot_in * len(group) + 1.0),
                          float(config['figure']['figsize'][1])]
        fig, axis = plt.subplots(figsize=single_figsize, dpi=config['figure']['dpi'])
        highlight_mode = config['bars']['color_mode'] == 'highlight_max'
        max_value = max(values)
        labeled_keys = set()
        for i, (row, value, error) in enumerate(zip(group, values, errors)):
            error = error if config['errorbar']['enabled'] else None
            is_best = math.isclose(value, max_value, rel_tol=0.0, abs_tol=1e-9)
            fallback_color = config['bars']['colors'][list(ALL_LOSS_LABELS).index(row['loss_function']) % len(config['bars']['colors'])]
            face_rgba, edge_rgba = _bar_colors(config, is_best, fallback_color)
            if highlight_mode:
                key = 'best' if is_best else 'other'
                legend_text = 'Group highest' if is_best else 'Others'
                legend_label = legend_text if key not in labeled_keys else '_nolegend_'
                labeled_keys.add(key)
            else:
                legend_label = '_nolegend_'
            drawn = axis.bar(i, value, width=config['bars']['width'], label=legend_label,
                     facecolor=face_rgba, edgecolor=edge_rgba, linewidth=config['bars']['edge_width'],
                     yerr=error, error_kw={'ecolor': config['errorbar']['color'],
                                          'elinewidth': config['errorbar']['linewidth'],
                                          'capsize': config['errorbar']['capsize']}, zorder=3)
            drawn.patches[0]._publication_best = is_best
            if config['text']['value_labels']:
                axis.annotate(format(value, config['text']['format']), (i, value + (error or 0)),
                              xytext=(0, 6), textcoords='offset points', ha='center', fontsize=10,
                              fontweight='bold' if (highlight_mode and is_best) else 'normal',
                              color='#22252A' if (highlight_mode and is_best) else '#283236',
                              zorder=4,
                              bbox={'boxstyle': 'round,pad=0.08', 'facecolor': 'white',
                                    'edgecolor': 'none', 'alpha': 0.72})
        baseline = float(group[0]['zero_shot_percent'])
        if config['baseline']['enabled']:
            axis.axhline(baseline, color=config['baseline']['color'], linestyle=config['baseline']['linestyle'],
                         linewidth=config['baseline']['linewidth'], label=f'CLIP zero-shot: {baseline:.2f}%')
        handles, labels = axis.get_legend_handles_labels()
        if highlight_mode and handles:
            order = {'Group highest': 0, 'Others': 1}
            paired_legend = sorted(zip(handles, labels), key=lambda pair: order.get(pair[1], 2))
            handles, labels = [h for h, _ in paired_legend], [l for _, l in paired_legend]
        if handles:
            expected_items = len(handles) + (1 if config.get('publication', {}).get('best_star') else 0)
            axis.legend(handles, labels, loc='upper right', ncol=expected_items, frameon=False)
        high = max([baseline] + [v + (e or 0) for v, e in zip(values, errors)])
        low = min([baseline] + values)
        axis.set_ylim(_effective_ylim(config['axis']['ylim'], low, high, default_mult=1.23))
        axis.set_xlim(-0.6, len(group) - 0.4)
        axis.set_xticks(range(len(group)), tick_labels, rotation=config['axis']['x_tick_rotation'])
        axis.tick_params(labelsize=config['axis']['fontsize'])
        axis.set_ylabel(config['text']['ylabel'], fontsize=config['axis']['fontsize'])
        dataset, model, lr, tau, n, selection_key, selection_criterion = identity
        scope = f'{count} seed' + ('s' if count > 1 else '') + ('; mean ± sample SD (ddof=1)' if count > 1 and config['errorbar']['enabled']
                                   else '; mean' if count > 1 else '; SD undefined')
        sel_prefix = f'{selection_key} | ' if selection_key != 'default' else ''
        title = f'{dataset} | {model} | {sel_prefix}selection={selection_criterion} | n={n} | LR={lr} | τ={tau}'
        if config['text']['title']:
            title += '\n' + config['text']['title']
        axis.set_title(title + '\n' + scope)
        axis.set_axisbelow(True)
        axis.grid(axis='y', linestyle='--', alpha=config['axis']['grid_alpha'])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(config['spines']['linewidth'])
            spine.set_color('#283236')
        fig.tight_layout()
        if config['axis']['x_tick_rotation'] == 0:
            _resolve_xtick_overlap(fig, axis, min_gap_pt=10.0)
        stem_parts = (dataset, model, lr, tau, n,
                      *(() if selection_key == 'default' else (selection_key,)), selection_criterion)
        stem = '__'.join(re.sub(r'[^\w.\-]+', '_', str(v)) for v in stem_parts)
        _save_figure(fig, stem, output, config, filenames, files)
    if config['combined']['enabled']:
        _generate_combined_plots(normalized_rows, config, output, filenames, files)
    return files


def make_bundle(data_path, config_path, output_dir):
    data_path, output_dir = Path(data_path), Path(output_dir)
    rows = chart_rows(json.loads(data_path.read_text(encoding='utf-8')))
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    with chart_csv_output(output_dir / 'chart_data.csv') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config['data']['input'], config['data']['source'] = 'chart_data.csv', str(data_path.resolve())
    config['output']['directory'] = '.'
    saved = output_dir / 'plot_config.json'
    saved.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    script = output_dir / 'plot_loss_accuracy.py'
    if script.resolve() != Path(__file__).resolve():
        copy_plot_asset(__file__, script)
    return generate_plots(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--run-dir', type=Path, help='Completed experiment 16 run to plot')
    source.add_argument('--data', type=Path, help='average_accuracy_results.json to plot')
    parser.add_argument('--config', type=Path, help='YAML style config or saved bundle JSON')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.run_dir or args.data:
        data = args.data or args.run_dir / 'summary/metrics/average_accuracy_results.json'
        output = args.output_dir or (args.run_dir / 'summary/plots/loss_accuracy' if args.run_dir
                                     else data.parent.parent / 'plots/loss_accuracy')
        files = make_bundle(data, args.config or DEFAULT_CONFIG, output)
    else:
        files = generate_plots(args.config or Path(__file__).with_name('plot_config.json'), output_dir=args.output_dir)
    print(f'[SUCCESS] Saved {len(files)} accuracy figure files')


if __name__ == '__main__':
    main()
