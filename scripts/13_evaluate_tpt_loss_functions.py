#!/usr/bin/env python3
"""Compare twelve differentiable entropy, Energy, Delta Energy, and masked Delta Energy 2 objectives across view selection criteria for episodic TPT."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from functools import partial
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr
import torch
import yaml

from artifact_paths import artifact_path, writable
from output_summaries import partition_summaries

from runtime_optimizations import (
    apply_subset_idea_guard,
    configure_cpu_threads,
    validate_subset_and_limit,
    validate_workers_per_gpu,
)

configure_cpu_threads(2)

base = importlib.import_module('12_evaluate_delta_energy_and_entropy')
accuracy_plots = importlib.import_module('13_plot_loss_accuracy')
shared = base.shared
ROOT = base.ROOT
SELECTION_CRITERIA = {
    'low_entropy': 'lowest per-view prediction entropy H_v = -sum_i p_{v,i} log p_{v,i}, p_v = softmax(s^(v))',
    'low_energy': 'lowest per-view free energy E_v = -tau * logsumexp(s^(v) / tau)',
    'high_delta_energy': 'highest per-view marginal energy gap Delta E_v = E_{1,v} - E_{0,v} (top-n independently zeroed Ec mean minus E0)',
    'low_delta_energy2': 'lowest per-view feature-masking energy gap Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v} (top-p% Hadamard feature mask)',
    'high_delta_energy2': 'highest per-view feature-masking energy gap Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v} (top-p% Hadamard feature mask)',
    'high_entropy': 'highest per-view prediction entropy H_v = -sum_i p_{v,i} log p_{v,i}, p_v = softmax(s^(v))',
    'high_energy': 'highest per-view free energy E_v = -tau * logsumexp(s^(v) / tau)',
}
DEFAULT_SELECTION_CRITERION = 'low_entropy'
LOSS_FUNCTIONS = {
    'entropy': 'H',
    'entropy_minus_delta_energy': 'H - lambda * mean_v(Delta E_v)',
    'entropy_plus_exp_neg_delta_energy': 'H + lambda * mean_v(exp(-Delta E_v))',
    'neg_delta_energy': '-mean_v(Delta E_v)',
    'energy': 'mean_v(E_v)',
    'entropy_plus_energy': 'H + lambda * mean_v(E_v)',
    'entropy_plus_exp_energy': 'H + lambda * mean_v(exp(E_v))',
    'delta_energy2': 'mean_v(Delta E_{2,v})',
    'entropy_plus_delta_energy2': 'H + lambda * mean_v(Delta E_{2,v})',
    'neg_delta_energy2': '-mean_v(Delta E_{2,v})',
    'entropy_minus_delta_energy2': 'H - lambda * mean_v(Delta E_{2,v})',
    'entropy_plus_exp_neg_delta_energy2': 'H + lambda * mean_v(exp(-Delta E_{2,v}))',
}
WEIGHTED_LOSSES = (
    'entropy_minus_delta_energy',
    'entropy_plus_exp_neg_delta_energy',
    'entropy_plus_energy',
    'entropy_plus_exp_energy',
    'entropy_plus_delta_energy2',
    'entropy_minus_delta_energy2',
    'entropy_plus_exp_neg_delta_energy2',
)
DELTA_ENERGY_LOSSES = (
    'entropy_minus_delta_energy',
    'entropy_plus_exp_neg_delta_energy',
    'neg_delta_energy',
)
DELTA_ENERGY2_LOSSES = (
    'delta_energy2',
    'entropy_plus_delta_energy2',
    'neg_delta_energy2',
    'entropy_minus_delta_energy2',
    'entropy_plus_exp_neg_delta_energy2',
)
N_DEPENDENT_SELECTION_CRITERIA = (
    'high_delta_energy',
)
DELTA_ENERGY2_SELECTION_CRITERIA = (
    'low_delta_energy2',
    'high_delta_energy2',
)
IDENTITY_FIELDS = ('selection_key', 'selection_count', 'selection_criterion', 'loss_function', 'lambda_weight', 'mask_p')
DEFAULTS = {**base.DEFAULTS, 'output_root': 'runs/13_tpt_loss_functions',
            'selection_fractions': True, 'fraction_options': None,
            'selection_counts': False, 'count_options': None, 'selection_count': None,
            'selection_criteria': list(SELECTION_CRITERIA),
            'loss_functions': list(LOSS_FUNCTIONS), 'lambdas': [1.0], 'mask_p': [0.1],
            'plot': {'enabled': True, 'config': 'configs/visualization/13_tpt_loss_functions.yaml'}}
LOSS_PROTOCOL = {
    'entropy': 'existing TPT average_entropy: entropy of mean probabilities over selected views',
    'energy': 'free energy E_v = -tau * logsumexp(s^(v) / tau) per selected view, then arithmetic mean over views; only E-decreasing objectives retained',
    'delta_energy': 'E1 - E0 per selected view, then arithmetic mean over views; only Delta E-increasing objectives retained',
    'delta_energy2': (
        'E2(p) - E0 per selected view via top-p% Hadamard feature masking: '
        's_j = alpha * (z_I . z_T,j), h_1 = z_T,argmax_j(s_j), z_P = z_I * h_1, '
        'm_prime keeps top max(1, round(D * p)) coordinates of z_P, '
        's_prime_j = alpha * ((z_I * m_prime) . z_T,j), E0 = -logsumexp(s / tau), E2(p) = -logsumexp(s_prime / tau); '
        'supports both decreasing (+Delta E2) and increasing (-Delta E2) objectives'
    ),
    'exponential': 'exponentiate each selected-view -Delta E_v, -Delta E_{2,v}, or E_v before averaging; no clipping',
    'selection': 'per-view entropy, free energy, top-n marginal delta energy, or top-p% masked delta energy 2 ranked in FP64 with stable view-index tie-breaking; supports fraction_options or count_options',
    'ranking_comparison': 'when >=2 selection_criteria are configured, compare all views selection preference ranks against low_entropy via Kendall tau-b and Spearman rho (average ranks for ties)',
    'gradients': 'differentiate E_v, E0, E1, and E2(p) in FP64; discrete top-1 class and binary mask m_prime detached for E2(p) while preserving autograd through z_T(theta)',
    'lambda': 'nonnegative; combined objectives sweep lambdas; pure objectives use null',
    'evaluation': 'original center-crop before and after one episodic AdamW step',
}


def validate_mask_p_scalar(p) -> float:
    """Validate a mask retention ratio p in (0, 1] and normalize to 6 decimal places."""
    if type(p) is bool or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 < float(p) <= 1.0):
        raise ValueError('mask_p must contain finite numbers in (0, 1]')
    return round(float(p), 6)


def normalize_mask_p_values(mask_p) -> list[float]:
    """Accept either a scalar ratio in (0, 1] or a nonempty list/tuple of distinct ratios in (0, 1]."""
    if isinstance(mask_p, (int, float)) and type(mask_p) is not bool:
        return [validate_mask_p_scalar(mask_p)]
    if not isinstance(mask_p, (list, tuple)) or not mask_p:
        raise ValueError('mask_p must be a ratio in (0, 1] or a nonempty list of distinct ratios in (0, 1]')
    vals = [validate_mask_p_scalar(x) for x in mask_p]
    if len(set(vals)) != len(vals):
        raise ValueError('mask_p must not contain duplicates')
    return vals


def format_mask_p_slug(p: float) -> str:
    val = validate_mask_p_scalar(p)
    return f'{val:.6f}'.rstrip('0').rstrip('.').replace('.', 'p')


def format_mask_p_percent(p: float) -> str:
    pct = round(validate_mask_p_scalar(p) * 100.0, 4)
    return f'{pct:g}%'


def resolve_selection_settings(args):
    if getattr(args, 'selection_settings', None):
        return args.selection_settings
    if getattr(args, 'selection_counts', False):
        counts = getattr(args, 'count_options', None) or [getattr(args, 'selection_count', None) or 1]
        return [{'selection_mode': 'count', 'selection_value': int(c), 'selection_count': int(c),
                 'selection_fraction': int(c) / args.views, 'selection_key': f'count_{int(c)}'} for c in counts]
    fractions = getattr(args, 'fraction_options', None) or [getattr(args, 'selection_fraction', 0.1)]
    return [{'selection_mode': 'fraction', 'selection_value': float(f),
             'selection_count': max(1, int(args.views * float(f))), 'selection_fraction': float(f),
             'selection_key': f'fraction_{shared.rate_slug(float(f))}'} for f in fractions]


def parse_args(argv=None):
    list_types = {'datasets': str, 'models': str, 'devices': str, 'seeds': int,
                  'learning_rates': float, 'n': int, 'metrics': str,
                  'selection_criteria': str, 'loss_functions': str, 'lambdas': float, 'mask_p': float}
    selection_keys = {'selection_fraction', 'selection_fractions', 'fraction_options',
                      'selection_count', 'selection_counts', 'count_options'}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/evaluation/13_tpt_loss_functions.yaml')
    for key in DEFAULTS:
        if key in selection_keys:
            continue
        if key in ('plot', 'gpu_augment'):
            parser.add_argument('--' + key.replace('_', '-'), action=argparse.BooleanOptionalAction, default=None)
        elif key in list_types:
            parser.add_argument('--' + key.replace('_', '-'), nargs='+', type=list_types[key])
        else:
            kind = int if key in ('views', 'resolution', 'num_workers', 'print_frequency', 'limit', 'workers_per_gpu') else (
                float if key in ('tau', 'weight_decay', 'subset_ratio') else str)
            parser.add_argument('--' + key.replace('_', '-'), type=kind)
    sel_group = parser.add_mutually_exclusive_group()
    sel_group.add_argument('--selection-fraction', type=float)
    sel_group.add_argument('--selection-fractions', nargs='+', type=float)
    sel_group.add_argument('--selection-count', type=int)
    sel_group.add_argument('--selection-counts', nargs='+', type=int)
    cli = vars(parser.parse_args(argv))
    cli_fraction = cli.pop('selection_fraction')
    cli_fractions = cli.pop('selection_fractions')
    cli_count = cli.pop('selection_count')
    cli_counts = cli.pop('selection_counts')
    source = shared.resolve_project_path(cli.pop('config'))
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) - set(DEFAULTS):
        parser.error('Config must be a mapping containing only supported keys')
    if 'selection_fractions' not in config and 'selection_counts' not in config:
        if 'selection_fraction' in config and 'selection_count' in config:
            parser.error('Config cannot set both selection_fraction and selection_count without selection_fractions/selection_counts')
        if 'selection_count' in config:
            config = {**config, 'selection_fractions': False, 'selection_counts': True,
                      'count_options': [config['selection_count']]}
        elif 'selection_fraction' in config:
            config = {**config, 'selection_fractions': True, 'selection_counts': False,
                      'fraction_options': [config['selection_fraction']]}
    plot_override = cli.pop('plot')
    gpu_aug_override = cli.pop('gpu_augment', None)
    values = {**DEFAULTS, **config, **{k: v for k, v in cli.items() if v is not None}}
    if gpu_aug_override is not None:
        values['gpu_augment'] = gpu_aug_override
    if cli_fraction is not None or cli_fractions is not None:
        values.update(selection_fractions=True, selection_counts=False,
                      fraction_options=cli_fractions if cli_fractions is not None else [cli_fraction])
    elif cli_count is not None or cli_counts is not None:
        values.update(selection_fractions=False, selection_counts=True,
                      count_options=cli_counts if cli_counts is not None else [cli_count])
    if type(values['n']) is int:
        values['n'] = [values['n']]
    try:
        values['mask_p'] = normalize_mask_p_values(values['mask_p'])
    except ValueError as error:
        parser.error(str(error))
    for key in list_types:
        items = values[key]
        if not isinstance(items, list) or not items or any(isinstance(x, (dict, list)) for x in items) or len(set(items)) != len(items):
            parser.error(f'{key} must be a nonempty list without duplicates')
    if any(x not in ('energy', 'entropy') for x in values['metrics']):
        parser.error('metrics must select energy and/or entropy')
    if any(not isinstance(x, str) or x not in SELECTION_CRITERIA for x in values['selection_criteria']):
        parser.error(f'selection_criteria must select from {list(SELECTION_CRITERIA)}')
    if any(not isinstance(x, str) or x not in LOSS_FUNCTIONS for x in values['loss_functions']):
        parser.error(f'loss_functions must select from {list(LOSS_FUNCTIONS)}')
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values['lambdas']):
        parser.error('lambdas must contain finite nonnegative numbers')
    for key, allowed in (('datasets', shared.DATASET_NAMES), ('models', shared.MODEL_FILES)):
        if any(x not in allowed for x in values[key]):
            parser.error(f'Unsupported {key}; choose from {list(allowed)}')
    if any(type(x) is not int or not 0 <= x < 2**32 for x in values['seeds']):
        parser.error('seeds must be integers in [0, 2**32)')
    for key in ('views', 'resolution', 'num_workers', 'print_frequency', 'limit'):
        x = values[key]
        if key == 'limit' and x is None:
            continue
        if type(x) is not int or x < (0 if key == 'num_workers' else 1):
            parser.error(f'Invalid {key}')
    values['workers_per_gpu'] = validate_workers_per_gpu(values.get('workers_per_gpu', 1), error_fn=parser.error)
    if type(values.get('gpu_augment', False)) is not bool:
        parser.error('gpu_augment must be boolean')
    values['subset_ratio'] = validate_subset_and_limit(values.get('subset_ratio'), values['limit'], error_fn=parser.error)
    max_n = 200 if any(d in ('imagenet-a', 'imagenet-r') for d in values['datasets']) else 1000
    if any(type(n) is not int or not 1 <= n <= max_n for n in values['n']):
        parser.error(f'n must contain positive integers no greater than {max_n}')
    for key in ('tau', 'weight_decay'):
        x = values[key]
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (key == 'tau' and x == 0):
            parser.error(f'Invalid {key}')
    fraction_mode, count_mode = values['selection_fractions'], values['selection_counts']
    if type(fraction_mode) is not bool or type(count_mode) is not bool or fraction_mode == count_mode:
        parser.error('Set exactly one of selection_fractions or selection_counts to true (booleans)')
    if fraction_mode:
        options = values['fraction_options'] if values['fraction_options'] is not None else [values['selection_fraction']]
        if (not isinstance(options, list) or not options or
                any(type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1 for v in options)):
            parser.error('fraction_options must contain finite numbers in (0, 1]')
        options = [float(v) for v in options]
        if len(set(options)) != len(options):
            parser.error('fraction_options must not contain duplicates')
        if any(int(values['views'] * v) < 1 for v in options):
            parser.error('Each fraction in fraction_options must select at least 1 view: int(views * fraction) >= 1')
        values['fraction_options'] = options
        selection_settings = [
            {'selection_mode': 'fraction', 'selection_value': v, 'selection_count': int(values['views'] * v),
             'selection_fraction': v, 'selection_key': f'fraction_{shared.rate_slug(v)}'}
            for v in options
        ]
    else:
        options = values['count_options']
        if options is None and values['selection_count'] is not None:
            options = [values['selection_count']]
        if (not isinstance(options, list) or not options or
                any(type(v) is not int or not 1 <= v <= values['views'] for v in options)):
            parser.error(f"count_options must contain integers in [1, {values['views']}]")
        if len(set(options)) != len(options):
            parser.error('count_options must not contain duplicates')
        values['count_options'] = options
        selection_settings = [
            {'selection_mode': 'count', 'selection_value': v, 'selection_count': v,
             'selection_fraction': v / values['views'], 'selection_key': f'count_{v}'}
            for v in options
        ]
    values['selection_settings'] = selection_settings
    values['selection_count'] = selection_settings[0]['selection_count']
    values['selection_fraction'] = selection_settings[0]['selection_fraction']
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values['learning_rates']):
        parser.error('learning_rates must be finite and non-negative')
    if not isinstance(values['prompt_init'], str) or not values['prompt_init'].strip():
        parser.error('prompt_init must be a nonempty string')
    for key in ('data_root', 'class_index', 'class_names', 'model_root', 'output_root'):
        values[key] = shared.resolve_project_path(values[key])
    required = [values['class_index'], values['class_names']]
    required += [values['model_root'] / shared.MODEL_FILES[m] for m in values['models']]
    required += [values['data_root'] / d for d in values['datasets']]
    if any(not p.exists() for p in required):
        parser.error(f'Missing input: {[str(p) for p in required if not p.exists()]}')
    devices = []
    for device in values['devices']:
        if not isinstance(device, str):
            parser.error('devices must contain strings')
        shared.validate_device(device)
        parsed = torch.device(device)
        if parsed.type not in ('cpu', 'cuda'):
            parser.error('Only CPU and CUDA are supported')
        devices.append('cuda:0' if device == 'cuda' else str(parsed))
    if len(set(devices)) != len(devices):
        parser.error('Duplicate device aliases')
    values['devices'] = devices
    plot = values['plot']
    if not isinstance(plot, dict) or set(plot) - {'enabled', 'config'}:
        parser.error('plot accepts enabled and config')
    plot = {**DEFAULTS['plot'], **plot}
    if plot_override is not None:
        plot['enabled'] = plot_override
    if type(plot['enabled']) is not bool:
        parser.error('plot.enabled must be boolean')
    plot['config'] = shared.resolve_project_path(plot['config'])
    if plot['enabled']:
        base.plots.load_config(plot['config'])
    values['plot'] = plot
    for key in ('idea', 'run_name'):
        values[key] = shared.safe_component(values[key], key)
    values['idea'] = apply_subset_idea_guard(values['idea'], values['subset_ratio'])
    parent = values['output_root']
    if values['idea']:
        parent /= 'idea_' + values['idea']
    values['output_root'] = parent / ('run_' + (values['run_name'] or datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    return argparse.Namespace(**values), source


def view_selection_scores(
    logits: torch.Tensor,
    criterion: str = DEFAULT_SELECTION_CRITERION,
    tau: float = 1.,
    n: int = 1,
    *,
    image_features: torch.Tensor | None = None,
    text_features: torch.Tensor | None = None,
    logit_scale_exp: float | torch.Tensor = 1.0,
    mask_p: float = 0.1,
) -> tuple[torch.Tensor, bool]:
    """Compute detached FP64 per-view selection scores and whether higher scores are preferred."""
    if logits.ndim != 2 or not logits.shape[0] or not logits.shape[1] or not torch.isfinite(logits).all():
        raise ValueError('Expected a finite, nonempty [views, classes] logit tensor')
    if criterion not in SELECTION_CRITERIA:
        raise ValueError(f'Unknown selection criterion: {criterion}')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    if type(n) is not int or not 1 <= n <= logits.shape[1]:
        raise ValueError('n must be between 1 and the number of classes')
    z = logits.detach().double()
    if criterion in ('low_entropy', 'high_entropy'):
        p = z.softmax(dim=-1)
        scores = -torch.special.xlogy(p, p).sum(dim=-1)
        descending = criterion == 'high_entropy'
    elif criterion in ('low_energy', 'high_energy'):
        scores = -tau * (z / tau).logsumexp(dim=-1)
        descending = criterion == 'high_energy'
    elif criterion == 'high_delta_energy':
        scores = delta_energy_per_view(z, tau=tau, n=n)
        descending = True
    elif criterion in DELTA_ENERGY2_SELECTION_CRITERIA:
        if image_features is None or text_features is None:
            raise ValueError(f'{criterion} requires image_features and text_features')
        if image_features.shape[0] != logits.shape[0] or text_features.shape[0] != logits.shape[1]:
            raise ValueError('image_features/text_features shapes must match logits [views, classes]')
        scores = delta_energy2_per_view(
            image_features.detach(),
            text_features.detach(),
            logit_scale_exp=logit_scale_exp,
            tau=tau,
            mask_p=mask_p,
        )
        descending = criterion == 'high_delta_energy2'
    else:
        raise AssertionError(f'Unhandled selection criterion: {criterion}')
    if not torch.isfinite(scores).all():
        raise RuntimeError('Non-finite view selection scores; check logits, tau, n, and mask_p')
    return scores, descending


def select_views(
    logits: torch.Tensor,
    selection_count: int,
    criterion: str = DEFAULT_SELECTION_CRITERION,
    tau: float = 1.,
    n: int = 1,
    *,
    image_features: torch.Tensor | None = None,
    text_features: torch.Tensor | None = None,
    logit_scale_exp: float | torch.Tensor = 1.0,
    mask_p: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select views by FP64 per-view entropy, energy, top-n Delta Energy, or top-p% Delta Energy 2 while preserving logit autograd."""
    if logits.ndim != 2 or not logits.shape[0] or not logits.shape[1] or not torch.isfinite(logits).all():
        raise ValueError('Expected a finite, nonempty [views, classes] logit tensor')
    if type(selection_count) is not int or not 1 <= selection_count <= logits.shape[0]:
        raise ValueError(f'selection_count must be an integer between 1 and {logits.shape[0]}')
    scores, descending = view_selection_scores(
        logits,
        criterion=criterion,
        tau=tau,
        n=n,
        image_features=image_features,
        text_features=text_features,
        logit_scale_exp=logit_scale_exp,
        mask_p=mask_p,
    )
    indices = torch.argsort(scores, dim=0, descending=descending, stable=True)[:selection_count]
    return logits[indices], indices


@torch.no_grad()
def compute_selection_rank_agreement(
    logits: torch.Tensor,
    criterion: str,
    tau: float = 1.,
    n: int = 1,
    reference: str = DEFAULT_SELECTION_CRITERION,
    *,
    image_features: torch.Tensor | None = None,
    text_features: torch.Tensor | None = None,
    logit_scale_exp: float | torch.Tensor = 1.0,
    mask_p: float = 0.1,
) -> dict:
    """Compare full-view selection preference ordering of `criterion` against `reference` (`low_entropy`)."""
    ref_scores, ref_desc = view_selection_scores(
        logits,
        criterion=reference,
        tau=tau,
        n=n,
        image_features=image_features,
        text_features=text_features,
        logit_scale_exp=logit_scale_exp,
        mask_p=mask_p,
    )
    crit_scores, crit_desc = view_selection_scores(
        logits,
        criterion=criterion,
        tau=tau,
        n=n,
        image_features=image_features,
        text_features=text_features,
        logit_scale_exp=logit_scale_exp,
        mask_p=mask_p,
    )
    num_views = int(logits.shape[0])
    if num_views < 2:
        return {
            'rank_views': num_views,
            'rank_kendall_tau_vs_low_entropy': None,
            'rank_spearman_rho_vs_low_entropy': None,
            'rank_corr_undefined_reason': 'fewer_than_2_views',
        }
    ref_pref = (-ref_scores if ref_desc else ref_scores).cpu().numpy()
    crit_pref = (-crit_scores if crit_desc else crit_scores).cpu().numpy()
    if np.ptp(ref_pref) == 0 or np.ptp(crit_pref) == 0:
        return {
            'rank_views': num_views,
            'rank_kendall_tau_vs_low_entropy': None,
            'rank_spearman_rho_vs_low_entropy': None,
            'rank_corr_undefined_reason': 'constant_selection_scores',
        }
    if criterion == reference:
        return {
            'rank_views': num_views,
            'rank_kendall_tau_vs_low_entropy': 1.0,
            'rank_spearman_rho_vs_low_entropy': 1.0,
            'rank_corr_undefined_reason': None,
        }
    ref_ranks = rankdata(ref_pref, method='average')
    crit_ranks = rankdata(crit_pref, method='average')
    kt = float(kendalltau(ref_ranks, crit_ranks, variant='b').statistic)
    sr = float(spearmanr(ref_ranks, crit_ranks).statistic)
    if not (math.isfinite(kt) and math.isfinite(sr)):
        raise RuntimeError('Unexpected non-finite view rank correlation')
    return {
        'rank_views': num_views,
        'rank_kendall_tau_vs_low_entropy': kt,
        'rank_spearman_rho_vs_low_entropy': sr,
        'rank_corr_undefined_reason': None,
    }


def energy_per_view(logits: torch.Tensor, tau: float = 1.) -> torch.Tensor:
    """FP64 free energy E_v = -tau * logsumexp(s^(v) / tau) per view, preserving autograd."""
    if logits.ndim != 2 or not logits.shape[0] or not logits.shape[1] or not torch.isfinite(logits).all():
        raise ValueError('Expected a finite, nonempty [views, classes] logit tensor')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    return -tau * (logits.double() / tau).logsumexp(dim=-1)


def delta_energy_per_view(logits: torch.Tensor, tau: float = 1., n: int = 1) -> torch.Tensor:
    """FP64 E1-E0: n top-ranked Ec terms per view, each summing all K classes.

    Preserve autograd through E0 and E1, including unselected classes in each sum.
    """
    if logits.ndim != 2 or not logits.shape[0] or not logits.shape[1] or not torch.isfinite(logits).all():
        raise ValueError('Expected a finite, nonempty [views, classes] logit tensor')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    if type(n) is not int or not 1 <= n <= logits.shape[1]:
        raise ValueError('n must be between 1 and the number of classes')
    scaled = logits.double() / tau
    top_n_indices = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :n]
    e0 = -scaled.logsumexp(dim=-1)
    # Only the n selected ranks generate Ec; no Ec is generated for lower ranks.
    ec = [-scaled.scatter(1, rank[:, None], 0.).logsumexp(dim=-1)
          for rank in top_n_indices.unbind(dim=1)]
    return torch.stack(ec, dim=-1).mean(dim=-1) - e0


def delta_energy2_per_view(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    logit_scale_exp: float | torch.Tensor = 1.0,
    tau: float = 1.0,
    mask_p: float = 0.1,
) -> torch.Tensor:
    """FP64 E2(p) - E0 per view via top-p% Hadamard feature masking.

    Discrete Top-1 text class index and binary mask m'(x_i) are detached, while
    autograd flows cleanly through text_features z_T(theta) in both E0 and E2.
    """
    if (image_features is None or text_features is None or
            image_features.ndim != 2 or text_features.ndim != 2 or
            not image_features.shape[0] or not text_features.shape[0] or
            not image_features.shape[1] or image_features.shape[1] != text_features.shape[1] or
            not torch.isfinite(image_features).all() or not torch.isfinite(text_features).all()):
        raise ValueError('Expected finite nonempty [views, dim] image_features and [classes, dim] text_features')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    p_val = validate_mask_p_scalar(mask_p)
    if torch.is_tensor(logit_scale_exp):
        if logit_scale_exp.numel() != 1:
            raise ValueError('logit_scale_exp tensor must be scalar')
        alpha_val = float(logit_scale_exp.detach().item())
        alpha = logit_scale_exp.double()
    else:
        if type(logit_scale_exp) is bool or not isinstance(logit_scale_exp, (int, float)):
            raise ValueError('logit_scale_exp must be a finite positive number')
        alpha_val = float(logit_scale_exp)
        alpha = alpha_val
    if not math.isfinite(alpha_val) or alpha_val <= 0:
        raise ValueError('logit_scale_exp must be finite and positive')

    z_i = image_features.double()
    z_t = text_features.double()
    dim = z_i.shape[1]
    keep_dims = max(1, min(dim, int(round(dim * p_val))))

    # Step 1: Original similarities s_j(x_i) = alpha * (z_I(x_i) . z_T(t_j)) and Top-1 text feature h_1(x_i)
    s = alpha * (z_i @ z_t.t())
    with torch.no_grad():
        top1_idx = torch.argsort(s.detach(), dim=-1, descending=True, stable=True)[:, 0]
        h1_detached = z_t.detach()[top1_idx]
        # Step 2: Hadamard product z_P(x_i) = z_I(x_i) * h_1(x_i) and top-p% binary mask m'(x_i)
        z_p = z_i.detach() * h1_detached
        top_dim_idx = torch.argsort(z_p, dim=-1, descending=True, stable=True)[:, :keep_dims]
        mask = torch.zeros_like(z_i)
        mask.scatter_(1, top_dim_idx, 1.0)

    # Step 3: Masked similarities s'_j(x_i) = alpha * ((z_I(x_i) * m'(x_i)) . z_T(t_j))
    s_prime = alpha * ((z_i * mask) @ z_t.t())

    # Step 4 & 5: E_0(x_i), E_2(x_i), and Delta E_2(x_i) = E_2(x_i) - E_0(x_i)
    e0 = -(s / tau).logsumexp(dim=-1)
    e2 = -(s_prime / tau).logsumexp(dim=-1)
    return e2 - e0


def training_objective(
    logits,
    loss_function,
    lambda_weight=None,
    tau=1.,
    n=1,
    *,
    image_features=None,
    text_features=None,
    logit_scale_exp=1.0,
    mask_p=0.1,
):
    if loss_function not in LOSS_FUNCTIONS:
        raise ValueError(f'Unknown loss function: {loss_function}')
    if loss_function in WEIGHTED_LOSSES and (type(lambda_weight) not in (int, float) or
            not math.isfinite(lambda_weight) or lambda_weight < 0):
        raise ValueError('Combined objectives require a finite nonnegative lambda_weight')
    if loss_function in DELTA_ENERGY2_LOSSES and (image_features is None or text_features is None):
        raise ValueError(f'{loss_function} requires image_features and text_features')
    entropy = shared.average_entropy(logits)
    energy = energy_per_view(logits, tau)
    mean_energy = energy.mean()
    delta = delta_energy_per_view(logits, tau, n)
    mean_delta = delta.mean()
    delta2 = None
    mean_delta2 = None
    if image_features is not None and text_features is not None:
        p_eff = 0.1 if mask_p is None else mask_p
        delta2 = delta_energy2_per_view(
            image_features,
            text_features,
            logit_scale_exp=logit_scale_exp,
            tau=tau,
            mask_p=p_eff,
        )
        mean_delta2 = delta2.mean()
    if loss_function == 'entropy':
        term = mean_energy.new_zeros(())
        contribution = term.new_zeros(())
        loss = entropy  # Identical baseline computation and dtype to experiment 15.
    elif loss_function == 'entropy_minus_delta_energy':
        term = mean_delta
        contribution = -lambda_weight * term
        loss = entropy + contribution
    elif loss_function == 'entropy_plus_exp_neg_delta_energy':
        term = (-delta).exp().mean()
        contribution = lambda_weight * term
        loss = entropy + contribution
    elif loss_function == 'neg_delta_energy':
        term = mean_delta
        contribution = -term
        loss = contribution
    elif loss_function == 'energy':
        term = mean_energy
        contribution = term
        loss = contribution
    elif loss_function == 'entropy_plus_energy':
        term = mean_energy
        contribution = lambda_weight * term
        loss = entropy + contribution
    elif loss_function == 'entropy_plus_exp_energy':
        term = energy.exp().mean()
        contribution = lambda_weight * term
        loss = entropy + contribution
    elif loss_function == 'delta_energy2':
        term = mean_delta2
        contribution = term
        loss = contribution
    elif loss_function == 'entropy_plus_delta_energy2':
        term = mean_delta2
        contribution = lambda_weight * term
        loss = entropy + contribution
    elif loss_function == 'neg_delta_energy2':
        term = mean_delta2
        contribution = -term
        loss = contribution
    elif loss_function == 'entropy_minus_delta_energy2':
        term = mean_delta2
        contribution = -lambda_weight * term
        loss = entropy + contribution
    elif loss_function == 'entropy_plus_exp_neg_delta_energy2':
        term = (-delta2).exp().mean()
        contribution = lambda_weight * term
        loss = entropy + contribution
    else:
        raise AssertionError(f'Unhandled loss function: {loss_function}')
    checks = [entropy.double(), mean_energy, mean_delta, term, contribution, loss.double()]
    if mean_delta2 is not None:
        checks.append(mean_delta2)
    if not torch.isfinite(torch.stack(checks)).all():
        raise RuntimeError('Non-finite training objective/components; check logits, tau, mask_p and lambda (exp is not clipped)')
    terms = {
        'optimizer_entropy': entropy,
        'optimizer_energy': mean_energy,
        'optimizer_delta_energy': mean_delta,
        'optimizer_energy_term': term,
        'optimizer_weighted_energy_term': contribution,
        'optimizer_loss': loss,
    }
    if mean_delta2 is not None:
        terms['optimizer_delta_energy2'] = mean_delta2
    return loss, terms


def is_n_invariant_task(spec: dict) -> bool:
    """Return True iff neither view selection nor the optimization objective depends on top-n zeroing."""
    criterion = spec.get('selection_criterion', DEFAULT_SELECTION_CRITERION)
    loss_name = spec.get('loss_function')
    return (
        criterion not in N_DEPENDENT_SELECTION_CRITERIA
        and loss_name not in DELTA_ENERGY_LOSSES
    )


def n_invariant_coalesce_key(spec: dict) -> tuple | None:
    """Group n-invariant tasks (e.g. entropy loss under low_entropy/low_energy) into 1 single GPU pass."""
    if not is_n_invariant_task(spec):
        return None
    return (
        spec['dataset'],
        spec['seed'],
        spec['model'],
        spec['learning_rate'],
        spec.get('selection_key') or 'default',
        spec.get('selection_count'),
        spec.get('selection_criterion') or DEFAULT_SELECTION_CRITERION,
        spec['loss_function'],
        spec.get('lambda_weight'),
        spec.get('mask_p'),
    )


def resolve_task_n(spec: dict, args) -> int:
    """Resolve and verify a single shared top-n parameter across view selection and Delta Energy losses."""
    spec_n = spec.get('n')
    args_n = getattr(args, 'n', None)
    if spec_n is not None and args_n is not None and not isinstance(args_n, (list, tuple)):
        if type(args_n) is bool or int(spec_n) != int(args_n):
            raise ValueError(f'Task spec n ({spec_n}) disagrees with args.n ({args_n})')
    raw_n = spec_n if spec_n is not None else args_n
    if type(raw_n) is not int or raw_n < 1:
        raise ValueError(f'Expected positive integer task n, got {raw_n!r}')
    if spec.get('selection_n') is not None and int(spec['selection_n']) != raw_n:
        raise ValueError(f"high_delta_energy selection_n ({spec['selection_n']}) disagrees with task n ({raw_n})")
    if spec.get('loss_n') is not None and int(spec['loss_n']) != raw_n:
        raise ValueError(f"Delta Energy loss_n ({spec['loss_n']}) disagrees with task n ({raw_n})")
    if (spec.get('selection_criterion') in N_DEPENDENT_SELECTION_CRITERIA
            and spec.get('loss_function') in DELTA_ENERGY_LOSSES
            and spec.get('selection_n') is not None and spec.get('loss_n') is not None
            and int(spec['selection_n']) != int(spec['loss_n'])):
        raise ValueError(
            f"high_delta_energy selection_n ({spec['selection_n']}) must equal Delta Energy loss_n ({spec['loss_n']})"
        )
    return raw_n


def resolve_task_mask_p(spec: dict, args) -> float:
    """Resolve and verify a single shared mask_p parameter across view selection and Delta Energy 2 losses."""
    criterion = spec.get('selection_criterion', DEFAULT_SELECTION_CRITERION)
    loss_name = spec.get('loss_function')
    uses_de2_sel = criterion in DELTA_ENERGY2_SELECTION_CRITERIA
    uses_de2_loss = loss_name in DELTA_ENERGY2_LOSSES
    spec_p = spec.get('mask_p')
    args_p = getattr(args, 'mask_p', None)
    if isinstance(args_p, (list, tuple)):
        default_p = args_p[0] if len(args_p) == 1 else 0.1
    elif args_p is not None:
        default_p = args_p
    else:
        default_p = 0.1
    if spec_p is not None and args_p is not None and not isinstance(args_p, (list, tuple)):
        if validate_mask_p_scalar(spec_p) != validate_mask_p_scalar(args_p):
            raise ValueError(f'Task spec mask_p ({spec_p}) disagrees with args.mask_p ({args_p})')
    raw_p = validate_mask_p_scalar(spec_p if spec_p is not None else default_p)
    if spec.get('selection_p') is not None and validate_mask_p_scalar(spec['selection_p']) != raw_p:
        raise ValueError(f"delta_energy2 selection_p ({spec['selection_p']}) disagrees with task mask_p ({raw_p})")
    if spec.get('loss_p') is not None and validate_mask_p_scalar(spec['loss_p']) != raw_p:
        raise ValueError(f"Delta Energy 2 loss_p ({spec['loss_p']}) disagrees with task mask_p ({raw_p})")
    if (uses_de2_sel and uses_de2_loss
            and spec.get('selection_p') is not None and spec.get('loss_p') is not None
            and validate_mask_p_scalar(spec['selection_p']) != validate_mask_p_scalar(spec['loss_p'])):
        raise ValueError(
            f"delta_energy2 selection_p ({spec['selection_p']}) must equal Delta Energy 2 loss_p ({spec['loss_p']})"
        )
    return raw_p


def adapt(model, views, spec, args, device, scaler):
    criterion = spec.get('selection_criterion', DEFAULT_SELECTION_CRITERION)
    task_n = resolve_task_n(spec, args)
    task_p = resolve_task_mask_p(spec, args)
    sibling_specs = spec.get('sibling_specs') or []
    if sibling_specs and not is_n_invariant_task(spec):
        raise RuntimeError(f'Cannot coalesce n-dependent task across multiple n: {criterion} / {spec.get("loss_function")}')
    has_feature_api = (
        hasattr(model, 'encode_images')
        and hasattr(model, 'encode_text')
        and hasattr(model, 'logit_scale')
    )
    theta0 = model.prompt_learner.ctx.detach().clone()
    optimizer = torch.optim.AdamW(
        [model.prompt_learner.ctx], lr=spec['learning_rate'], weight_decay=args.weight_decay
    )
    retries = 0
    while True:
        with torch.no_grad():
            model.prompt_learner.ctx.copy_(theta0)
        with shared.autocast_context(device):
            if has_feature_api:
                image_features = model.encode_images(views)
                text_features = model.encode_text()
                img_for_logits = (
                    image_features.to(text_features.dtype)
                    if (not torch.is_autocast_enabled() and image_features.dtype != text_features.dtype)
                    else image_features
                )
                logit_scale_exp = model.logit_scale.exp()
                initial_logits = logit_scale_exp * img_for_logits @ text_features.t()
            else:
                image_features = None
                text_features = None
                logit_scale_exp = 1.0
                initial_logits = model(views)
            selected_logits, selected = select_views(
                initial_logits,
                args.selection_count,
                criterion,
                args.tau,
                task_n,
                image_features=image_features,
                text_features=text_features,
                logit_scale_exp=logit_scale_exp,
                mask_p=task_p,
            )
            selected_img_features = image_features[selected] if image_features is not None else None
            loss, terms = training_objective(
                selected_logits,
                spec['loss_function'],
                spec['lambda_weight'],
                args.tau,
                task_n,
                image_features=selected_img_features,
                text_features=text_features,
                logit_scale_exp=logit_scale_exp,
                mask_p=task_p,
            )
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite objective during one-step TPT')
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        previous_scale = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        if float(scaler.get_scale()) >= previous_scale:
            diagnostics = {key: value.detach().item() for key, value in terms.items()}
            diagnostics.update(
                amp_scale=float(scaler.get_scale()),
                amp_retries=retries,
                prompt_update_l2=(model.prompt_learner.ctx.detach() - theta0).double().norm().item(),
            )
            configured_criteria = getattr(args, 'selection_criteria', None)
            configured_ps = getattr(args, 'mask_p', None)
            multi_criteria = (
                (isinstance(configured_criteria, (list, tuple)) and len(configured_criteria) > 1)
                or (
                    criterion in DELTA_ENERGY2_SELECTION_CRITERIA
                    and isinstance(configured_ps, (list, tuple))
                    and len(configured_ps) > 1
                )
            )
            if multi_criteria:
                diagnostics.update(
                    compute_selection_rank_agreement(
                        initial_logits,
                        criterion,
                        tau=args.tau,
                        n=task_n,
                        image_features=image_features,
                        text_features=text_features,
                        logit_scale_exp=logit_scale_exp,
                        mask_p=task_p,
                    )
                )
            if sibling_specs:
                per_n = {}
                detached_sel = selected_logits.detach()
                for sib in sibling_specs:
                    sib_n = int(sib['args']['n'])
                    sib_entry = {
                        'optimizer_delta_energy': delta_energy_per_view(detached_sel, args.tau, sib_n).mean().item(),
                    }
                    if multi_criteria:
                        sib_entry.update(
                            compute_selection_rank_agreement(
                                initial_logits,
                                criterion,
                                tau=args.tau,
                                n=sib_n,
                                image_features=image_features,
                                text_features=text_features,
                                logit_scale_exp=logit_scale_exp,
                                mask_p=task_p,
                            )
                        )
                    per_n[sib_n] = sib_entry
                diagnostics['_per_n_diagnostics'] = per_n
            return selected.detach(), diagnostics
        retries += 1
        if retries >= 16:
            raise RuntimeError(
                'One-step TPT kept overflowing after AMP scale recovery; '
                f'last scale={scaler.get_scale():g}, retries={retries}'
            )


def build_tasks(args):
    criteria = getattr(args, 'selection_criteria', [DEFAULT_SELECTION_CRITERION])
    selections = resolve_selection_settings(args)
    mask_p_list = normalize_mask_p_values(getattr(args, 'mask_p', DEFAULTS['mask_p']))
    tasks = []
    for parent in base.build_tasks(args):
        seed_root = Path(parent['task_root'])
        for selection in selections:
            for criterion in criteria:
                selection_label = 'selection_' + criterion
                uses_de2_sel = criterion in DELTA_ENERGY2_SELECTION_CRITERIA
                for loss_function in args.loss_functions:
                    uses_de2_loss = loss_function in DELTA_ENERGY2_LOSSES
                    p_candidates = mask_p_list if (uses_de2_sel or uses_de2_loss) else [None]
                    weights = args.lambdas if loss_function in WEIGHTED_LOSSES else [None]
                    for weight in weights:
                        for task_p in p_candidates:
                            spec = dict(parent)
                            task_n = int(parent['n'])
                            spec['n'] = task_n
                            spec['args'] = {
                                **parent['args'],
                                **selection,
                                'n': task_n,
                                'mask_p': task_p if task_p is not None else mask_p_list,
                            }
                            selection_n = task_n if criterion in N_DEPENDENT_SELECTION_CRITERIA else None
                            loss_n = task_n if loss_function in DELTA_ENERGY_LOSSES else None
                            if selection_n is not None and loss_n is not None and selection_n != loss_n:
                                raise ValueError(f'Mismatched Delta Energy n: selection_n={selection_n}, loss_n={loss_n}')
                            selection_p = task_p if uses_de2_sel else None
                            loss_p = task_p if uses_de2_loss else None
                            if selection_p is not None and loss_p is not None and selection_p != loss_p:
                                raise ValueError(f'Mismatched Delta Energy 2 mask_p: selection_p={selection_p}, loss_p={loss_p}')
                            label = 'loss_' + loss_function
                            if weight is not None:
                                label += '__lambda_' + shared.rate_slug(weight)
                            if task_p is not None and len(mask_p_list) > 1:
                                label += '__p_' + format_mask_p_slug(task_p)
                            task_dir = seed_root.parent / selection['selection_key'] / selection_label / label / seed_root.name
                            spec.update(
                                **selection,
                                selection_criterion=criterion,
                                selection_definition=SELECTION_CRITERIA[criterion],
                                selection_n=selection_n,
                                selection_p=selection_p,
                                loss_function=loss_function,
                                lambda_weight=weight,
                                loss_n=loss_n,
                                loss_p=loss_p,
                                mask_p=task_p,
                                task_root=str(task_dir),
                                loss_definition=LOSS_FUNCTIONS[loss_function],
                                loss_protocol=LOSS_PROTOCOL,
                            )
                            # Energy is part of optimization even if its evaluation plots are disabled.
                            spec['energy_definition'] = base.DEFINITION
                            tasks.append(spec)
    return tasks


average_seeds = partial(base.average_seeds, extra_keys=IDENTITY_FIELDS)
write_summaries = partial(base.write_summaries, averager=average_seeds)


def accuracy_row(result):
    keys = ('model', 'dataset', 'seed', 'learning_rate', 'tau', 'n', *IDENTITY_FIELDS,
            'samples', 'zero_shot_top1', 'tpt_top1')
    defaults = {
        'selection_key': 'default',
        'selection_count': result.get('args', {}).get('selection_count') if isinstance(result.get('args'), dict) else None,
        'selection_criterion': DEFAULT_SELECTION_CRITERION,
        'mask_p': None,
    }
    row = {key: result.get(key, defaults[key]) if key in defaults else result[key] for key in keys}
    row['top1_gain'] = row['tpt_top1'] - row['zero_shot_top1']
    return row


def selection_summary_row(result):
    base_row = accuracy_row(result)
    counts = result.get('accuracy_transition_counts') or {}
    w2c = result.get('wrong_to_correct', counts.get('wrong_to_correct'))
    c2w = result.get('correct_to_wrong', counts.get('correct_to_wrong'))
    net_gain = result.get('net_correct_gain', (w2c - c2w) if (w2c is not None and c2w is not None) else None)
    rank_info = result.get('rank_correlation_vs_low_entropy') or {}
    return {
        **{k: base_row[k] for k in ('model', 'dataset', 'seed', 'learning_rate', 'tau', 'n',
                                    *IDENTITY_FIELDS, 'samples', 'zero_shot_top1')},
        'selected_entropy_mean': result.get('selected_entropy_mean'),
        'selected_energy_mean': result.get('selected_energy_mean'),
        'selected_delta_energy_mean': result.get('selected_delta_energy_mean'),
        'selected_delta_energy2_mean': result.get('selected_delta_energy2_mean'),
        'wrong_to_correct': w2c,
        'correct_to_wrong': c2w,
        'net_correct_gain': net_gain,
        'tpt_top1': base_row['tpt_top1'],
        'top1_gain': base_row['top1_gain'],
        'kendall_tau_vs_low_entropy_mean': rank_info.get('kendall_tau_mean'),
        'kendall_tau_vs_low_entropy_std': rank_info.get('kendall_tau_std'),
        'spearman_rho_vs_low_entropy_mean': rank_info.get('spearman_rho_mean'),
        'spearman_rho_vs_low_entropy_std': rank_info.get('spearman_rho_std'),
    }


def ranking_correlation_rows(results):
    criteria_order = list(SELECTION_CRITERIA)
    grouped = {}
    for result in results:
        info = result.get('rank_correlation_vs_low_entropy')
        if not isinstance(info, dict):
            continue
        criterion = result.get('selection_criterion') or info.get('selection_criterion') or DEFAULT_SELECTION_CRITERION
        selection_p = result.get('selection_p')
        if selection_p is None and criterion in DELTA_ENERGY2_SELECTION_CRITERIA:
            selection_p = result.get('mask_p')
        if selection_p is not None:
            selection_p = validate_mask_p_scalar(selection_p)
        views = info.get('views')
        if views is None and isinstance(result.get('args'), dict):
            views = result['args'].get('views')
        key = (
            str(result['dataset']),
            str(result['model']),
            int(result['seed']),
            int(views) if views is not None else 0,
            float(result['tau']),
            int(result['n']),
            criterion,
            selection_p,
        )
        candidate = {
            'dataset': result['dataset'],
            'model': result['model'],
            'seed': result['seed'],
            'views': views,
            'tau': result['tau'],
            'n': result['n'],
            'selection_criterion': criterion,
            'mask_p': selection_p,
            'reference_criterion': info.get('reference_criterion', DEFAULT_SELECTION_CRITERION),
            'samples': info['samples'],
            'valid_samples': info['valid_samples'],
            'invalid_samples': info['invalid_samples'],
            'kendall_tau_mean': info['kendall_tau_mean'],
            'kendall_tau_std': info['kendall_tau_std'],
            'spearman_rho_mean': info['spearman_rho_mean'],
            'spearman_rho_std': info['spearman_rho_std'],
            'std_ddof': info.get('std_ddof', 0),
        }
        if key in grouped:
            prev = grouped[key]
            if prev['samples'] != candidate['samples'] or prev['valid_samples'] != candidate['valid_samples']:
                raise ValueError(f'Inconsistent view ranking sample counts across tasks for {key}')
            for field in ('kendall_tau_mean', 'spearman_rho_mean'):
                if (prev[field] is None) != (candidate[field] is None) or (
                    prev[field] is not None and not math.isclose(prev[field], candidate[field], rel_tol=0.0, abs_tol=1e-5)
                ):
                    raise ValueError(f'Inconsistent {field} across tasks for {key}')
        else:
            grouped[key] = candidate
    return sorted(
        grouped.values(),
        key=lambda r: (
            str(r['dataset']),
            str(r['model']),
            float(r['tau']),
            int(r['n']),
            int(r['views'] or 0),
            criteria_order.index(r['selection_criterion']) if r['selection_criterion'] in criteria_order else len(criteria_order),
            r['selection_criterion'],
            -1.0 if r.get('mask_p') is None else float(r['mask_p']),
            int(r['seed']),
        ),
    )


def write_task_accuracy(root, records, result):
    counts = {
        group: sum(r['accuracy_transition'] == group for r in records) for group in shared.ACCURACY_TRANSITIONS}
    result['accuracy_transition_counts'] = counts
    result['wrong_to_correct'] = counts['wrong_to_correct']
    result['correct_to_wrong'] = counts['correct_to_wrong']
    result['net_correct_gain'] = counts['wrong_to_correct'] - counts['correct_to_wrong']
    result['optimizer_loss_mean'] = statistics.mean(r['optimizer_loss'] for r in records)
    result['samples_with_prompt_update'] = sum(r['prompt_update_l2'] > 0 for r in records)
    for src_field, dst_field in (
        ('optimizer_entropy', 'selected_entropy_mean'),
        ('optimizer_energy', 'selected_energy_mean'),
        ('optimizer_delta_energy', 'selected_delta_energy_mean'),
        ('optimizer_delta_energy2', 'selected_delta_energy2_mean'),
    ):
        if records and all(src_field in r for r in records):
            result[dst_field] = statistics.mean(r[src_field] for r in records)
    if records and 'rank_kendall_tau_vs_low_entropy' in records[0]:
        valid_taus = [r['rank_kendall_tau_vs_low_entropy'] for r in records
                      if r.get('rank_kendall_tau_vs_low_entropy') is not None]
        valid_rhos = [r['rank_spearman_rho_vs_low_entropy'] for r in records
                      if r.get('rank_spearman_rho_vs_low_entropy') is not None]
        if len(valid_taus) != len(valid_rhos):
            raise ValueError('Mismatched valid sample counts between Kendall tau and Spearman rho')
        result['rank_correlation_vs_low_entropy'] = {
            'reference_criterion': DEFAULT_SELECTION_CRITERION,
            'selection_criterion': result.get('selection_criterion', DEFAULT_SELECTION_CRITERION),
            'views': records[0].get('rank_views'),
            'samples': len(records),
            'valid_samples': len(valid_taus),
            'invalid_samples': len(records) - len(valid_taus),
            'kendall_tau_mean': statistics.mean(valid_taus) if valid_taus else None,
            'kendall_tau_std': statistics.pstdev(valid_taus) if valid_taus else None,
            'spearman_rho_mean': statistics.mean(valid_rhos) if valid_rhos else None,
            'spearman_rho_std': statistics.pstdev(valid_rhos) if valid_rhos else None,
            'std_ddof': 0,
        }
    base.write_tables(root, 'accuracy_results', [accuracy_row(result)])
    base.write_tables(root, 'selection_summary', [selection_summary_row(result)])


def _has_multiple_mask_p(rows: list[dict]) -> bool:
    ps = {validate_mask_p_scalar(r['mask_p']) for r in rows if r.get('mask_p') is not None}
    return len(ps) > 1


def _row_selection_p(row: dict) -> float | None:
    if row.get('selection_criterion') in DELTA_ENERGY2_SELECTION_CRITERIA and row.get('mask_p') is not None:
        return validate_mask_p_scalar(row['mask_p'])
    return None


def _row_loss_p(row: dict) -> float | None:
    if row.get('loss_function') in DELTA_ENERGY2_LOSSES and row.get('mask_p') is not None:
        return validate_mask_p_scalar(row['mask_p'])
    return None


def _criterion_display(criterion: str, mask_p=None, *, show_p: bool = False) -> str:
    if show_p and criterion in DELTA_ENERGY2_SELECTION_CRITERIA and mask_p is not None:
        return f'{criterion} (p={format_mask_p_percent(mask_p)})'
    return criterion


def _formula_label(loss_name, lambda_weight, mask_p=None, *, show_p: bool = False):
    base_label = accuracy_plots.ALL_LOSS_LABELS.get(loss_name, loss_name)
    parts = []
    if lambda_weight is not None:
        parts.append(f'λ={float(lambda_weight):g}')
    if show_p and loss_name in DELTA_ENERGY2_LOSSES and mask_p is not None:
        parts.append(f'p={format_mask_p_percent(mask_p)}')
    if not parts:
        return base_label
    return f"{base_label} ({', '.join(parts)})"


def _accuracy_sort_key(row):
    criteria_order = list(SELECTION_CRITERIA)
    loss_order = list(accuracy_plots.ALL_LOSS_LABELS)
    criterion = row.get('selection_criterion') or DEFAULT_SELECTION_CRITERION
    loss_name = row['loss_function']
    return (
        str(row['dataset']),
        str(row['model']),
        float(row['learning_rate']),
        float(row['tau']),
        int(row['n']),
        str(row.get('selection_key') or 'default'),
        criteria_order.index(criterion) if criterion in criteria_order else len(criteria_order),
        criterion,
        -1.0 if _row_selection_p(row) is None else float(_row_selection_p(row)),
        loss_order.index(loss_name) if loss_name in loss_order else len(loss_order),
        loss_name,
        -1.0 if row.get('lambda_weight') is None else float(row['lambda_weight']),
        -1.0 if _row_loss_p(row) is None else float(_row_loss_p(row)),
        int(row.get('seed', -1)),
    )


def _bold_if(text: str, active: bool) -> str:
    return f'**{text}**' if active else text


def _selection_display(selection_key, selection_count):
    key = selection_key or 'default'
    return f'{key} (k={selection_count})' if selection_count is not None else str(key)


def _fmt_optional_float(val, fmt='.4f'):
    return 'n/a' if val is None else format(float(val), fmt)


def _fmt_optional_int(val, signed=False):
    if val is None:
        return 'n/a'
    return f'{int(val):+d}' if signed else f'{int(val)}'


def _render_ranking_correlation_table(ranking_rows: list[dict]) -> list[str]:
    if not ranking_rows:
        return []
    show_p = _has_multiple_mask_p(ranking_rows)
    lines = [
        '> 注：对每张图像的全部候选视图（如 `views=64`）按各选择方案从“最优先选中”到“最后淘汰”计算偏好名次（并列取平均名次），与 `low_entropy` 偏好名次逐视图配对计算带并列校正的 Kendall\'s Tau（tau-b）与 Spearman\'s Rho；均值与总体标准差（`ddof=0`）在有效图像上统计。',
        '',
        '| 数据集 | 模型 | seed | views | τ | n | 筛选条件 | 对比基准 | 有效样本 / 总样本 | Kendall\'s Tau (均值 ± SD) | Spearman\'s Rho (均值 ± SD) |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |',
    ]
    for r in ranking_rows:
        views_str = 'n/a' if r.get('views') is None else str(r['views'])
        crit_str = _criterion_display(r['selection_criterion'], r.get('mask_p'), show_p=show_p)
        kt_str = (
            'n/a' if r['kendall_tau_mean'] is None
            else f"{r['kendall_tau_mean']:+.4f} ± {r['kendall_tau_std']:.4f}"
        )
        sr_str = (
            'n/a' if r['spearman_rho_mean'] is None
            else f"{r['spearman_rho_mean']:+.4f} ± {r['spearman_rho_std']:.4f}"
        )
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['seed']} | {views_str} | {r['tau']:g} | {r['n']} | "
            f"`{crit_str}` | `{r['reference_criterion']}` | "
            f"{r['valid_samples']} / {r['samples']} | {kt_str} | {sr_str} |"
        )
    lines.append('')
    return lines


def _render_selection_effect_tables(selection_rows: list[dict], *, heading_prefix: str = '### 5.') -> list[str]:
    ordered = sorted(selection_rows, key=_accuracy_sort_key)
    if not ordered:
        return []
    show_p = _has_multiple_mask_p(ordered)
    global_best = max(r['tpt_top1'] for r in ordered)
    is_global_best = lambda val: math.isclose(val, global_best, rel_tol=0.0, abs_tol=1e-12)
    loss_order = list(accuracy_plots.ALL_LOSS_LABELS)
    criteria_order = list(SELECTION_CRITERIA)

    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in ordered:
        g_key = (
            row['dataset'], row['model'], row['seed'], row['n'],
            row['learning_rate'], row['tau'],
            row.get('selection_key') or 'default', row.get('selection_count'),
            row['loss_function'], row['lambda_weight'], _row_loss_p(row),
        )
        grouped[g_key].append(row)

    sorted_keys = sorted(
        grouped,
        key=lambda k: (
            str(k[0]), str(k[1]), float(k[4]), float(k[5]), int(k[3]), str(k[6]), int(k[2]),
            loss_order.index(k[8]) if k[8] in loss_order else len(loss_order), k[8],
            -1.0 if k[9] is None else float(k[9]),
            -1.0 if k[10] is None else float(k[10]),
        ),
    )
    lines = []
    for idx, g_key in enumerate(sorted_keys, 1):
        dataset, model, seed, n, lr, tau, sel_key, sel_cnt, loss_name, lam, loss_p = g_key
        group = sorted(
            grouped[g_key],
            key=lambda r: (
                criteria_order.index(r['selection_criterion'])
                if r['selection_criterion'] in criteria_order else len(criteria_order),
                r['selection_criterion'],
                -1.0 if _row_selection_p(r) is None else float(_row_selection_p(r)),
            ),
        )
        group_best = max(r['tpt_top1'] for r in group)
        formula = _formula_label(loss_name, lam, loss_p, show_p=show_p)
        lines += [
            f'{heading_prefix}{idx} `{dataset}` | `{model}` | `seed={seed}` | `n={n}` | `LR={lr:g}` | `τ={tau:g}` | `{_selection_display(sel_key, sel_cnt)}` | Loss = **{formula}**（Zero-Shot `{group[0]["zero_shot_top1"]*100:.2f}%`）',
            '',
            '| 筛选条件 | 选中视图平均熵 $H_{\\text{sel}}$ | 选中视图平均 Energy $E_{\\text{sel}}$ | 选中视图平均 $\\Delta E_{\\text{sel}}$ | 纠错数 (W→C) | 误伤数 (C→W) | 净增样本 | TPT 准确率 (%) |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for row in group:
            best = math.isclose(row['tpt_top1'], group_best, rel_tol=0.0, abs_tol=1e-12)
            star = ' ★' if is_global_best(row['tpt_top1']) else ''
            crit_disp = _criterion_display(row['selection_criterion'], row.get('mask_p'), show_p=show_p)
            crit_cell = _bold_if(f"`{crit_disp}`", best)
            acc_cell = _bold_if(f"{row['tpt_top1']*100:.2f}%{star}", best)
            net_cell = _bold_if(_fmt_optional_int(row.get('net_correct_gain'), signed=True), best)
            lines.append(
                f"| {crit_cell} | {_fmt_optional_float(row.get('selected_entropy_mean'))} | "
                f"{_fmt_optional_float(row.get('selected_energy_mean'))} | "
                f"{_fmt_optional_float(row.get('selected_delta_energy_mean'))} | "
                f"{_fmt_optional_int(row.get('wrong_to_correct'))} | "
                f"{_fmt_optional_int(row.get('correct_to_wrong'))} | "
                f"{net_cell} | {acc_cell} |"
            )
        lines.append('')
    return lines


def format_ranking_correlation_markdown(ranking_rows: list[dict], *, complete: bool = True) -> str:
    if not ranking_rows:
        return '# 多选择方案全视图排序一致性对比\n\n暂无排序相关性记录。\n'
    lines = [
        '# 多选择方案全视图排序一致性对比（与 `low_entropy` 对比）',
        '',
        f"- **运行状态**：{'已完成' if complete else '进行中'}（共 **{len(ranking_rows)}** 条筛选方案记录）",
        '',
        *_render_ranking_correlation_table(ranking_rows),
    ]
    return '\n'.join(lines).rstrip() + '\n'


def format_average_ranking_correlation_markdown(averages: list[dict], *, complete: bool = True) -> str:
    if not averages:
        return '# 跨 Seed 多选择方案全视图排序一致性汇总\n\n暂无已完成全部配置 seed 的组合。\n'
    show_p = _has_multiple_mask_p(averages)
    lines = [
        '# 跨 Seed 多选择方案全视图排序一致性汇总（与 `low_entropy` 对比）',
        '',
        f"- **运行状态**：{'已完成' if complete else '进行中（仅展示已完成全部配置 seed 的筛选方案）'}（共 **{len(averages)}** 条组合）",
        '',
        '| 数据集 | 模型 | seeds | views | τ | n | 筛选条件 | 对比基准 | Kendall\'s Tau 跨 Seed 均值 | Tau Seed SD | Spearman\'s Rho 跨 Seed 均值 | Rho Seed SD |',
        '| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for r in averages:
        views_str = 'n/a' if r.get('views') is None else str(r['views'])
        crit_str = _criterion_display(r['selection_criterion'], r.get('mask_p'), show_p=show_p)
        kt_m = 'n/a' if r['kendall_tau_mean_across_seeds'] is None else f"{r['kendall_tau_mean_across_seeds']:+.4f}"
        kt_s = 'n/a' if r['kendall_tau_seed_std'] is None else f"{r['kendall_tau_seed_std']:.4f}"
        sr_m = 'n/a' if r['spearman_rho_mean_across_seeds'] is None else f"{r['spearman_rho_mean_across_seeds']:+.4f}"
        sr_s = 'n/a' if r['spearman_rho_seed_std'] is None else f"{r['spearman_rho_seed_std']:.4f}"
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['seeds']} | {views_str} | {r['tau']:g} | {r['n']} | "
            f"`{crit_str}` | `{r['reference_criterion']}` | {kt_m} | {kt_s} | {sr_m} | {sr_s} |"
        )
    return '\n'.join(lines).rstrip() + '\n'


def format_selection_summary_markdown(selection_rows: list[dict], ranking_rows: list[dict] | None = None,
                                      *, complete: bool = True, planned_total: int | None = None) -> str:
    ordered = sorted(selection_rows, key=_accuracy_sort_key)
    if not ordered:
        return '# 不同样本选择方式效果与排序一致性汇总\n\n暂无已完成任务。\n'
    if planned_total is not None:
        status = (
            f'已完成（**{len(ordered)} / {planned_total}** 个任务）'
            if complete and len(ordered) == planned_total
            else f'进行中（已完成 **{len(ordered)} / {planned_total}** 个任务；实时更新）'
        )
    else:
        status = f"{'已完成' if complete else '部分已完成'}（共 **{len(ordered)}** 个任务）"
    lines = [
        '# 不同样本选择方式效果与排序一致性汇总',
        '',
        f'- **运行状态**：{status}',
        '',
    ]
    sec_num = 1
    if ranking_rows:
        lines += [
            f'## {sec_num}. 多选择方案全视图排序一致性对比（与 `low_entropy` 对比）',
            '',
            *_render_ranking_correlation_table(ranking_rows),
        ]
        sec_num += 1
    lines += [
        f'## {sec_num}. 按 Loss 分组的不同样本选择方式效果对比',
        '',
        *_render_selection_effect_tables(ordered, heading_prefix=f'### {sec_num}.'),
    ]
    sec_num += 1
    lines += [
        f'## {sec_num}. 全部已完成任务选择方式指标总表',
        '',
        '| 数据集 | 模型 | seed | n | 视图规模 | Loss 公式 | 筛选条件 | 选中视图平均熵 $H_{\\text{sel}}$ | 选中视图平均 Energy $E_{\\text{sel}}$ | 选中视图平均 $\\Delta E_{\\text{sel}}$ | 纠错数 (W→C) | 误伤数 (C→W) | 净增样本 | TPT 准确率 (%) |',
        '| --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    global_best = max(r['tpt_top1'] for r in ordered)
    show_p = _has_multiple_mask_p(ordered)
    for row in ordered:
        best = math.isclose(row['tpt_top1'], global_best, rel_tol=0.0, abs_tol=1e-12)
        formula = _formula_label(row['loss_function'], row['lambda_weight'], row.get('mask_p'), show_p=show_p)
        crit_str = _criterion_display(row['selection_criterion'], row.get('mask_p'), show_p=show_p)
        acc_str = _bold_if(f"{row['tpt_top1']*100:.2f}%{' ★' if best else ''}", best)
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['seed']} | {row['n']} | "
            f"{_selection_display(row.get('selection_key'), row.get('selection_count'))} | {formula} | "
            f"`{crit_str}` | {_fmt_optional_float(row.get('selected_entropy_mean'))} | "
            f"{_fmt_optional_float(row.get('selected_energy_mean'))} | "
            f"{_fmt_optional_float(row.get('selected_delta_energy_mean'))} | "
            f"{_fmt_optional_int(row.get('wrong_to_correct'))} | {_fmt_optional_int(row.get('correct_to_wrong'))} | "
            f"{_fmt_optional_int(row.get('net_correct_gain'), signed=True)} | {acc_str} |"
        )
    return '\n'.join(lines).rstrip() + '\n'


def format_average_selection_summary_markdown(averages: list[dict], avg_ranking_rows: list[dict] | None = None,
                                              *, complete: bool = True) -> str:
    ordered = sorted(averages, key=_accuracy_sort_key)
    if not ordered:
        return '# 跨 Seed 不同样本选择方式效果汇总\n\n暂无已完成全部配置 seed 的组合。\n'
    lines = [
        '# 跨 Seed 不同样本选择方式效果汇总',
        '',
        f"- **运行状态**：{'已完成' if complete else '进行中（仅展示已完成全部配置 seed 的方法）'}（共 **{len(ordered)}** 个方法组合）",
        '',
    ]
    if avg_ranking_rows:
        rank_show_p = _has_multiple_mask_p(avg_ranking_rows)
        lines += [
            '## 1. 跨 Seed 全视图排序一致性对比（与 `low_entropy` 对比）',
            '',
            '| 数据集 | 模型 | seeds | views | τ | n | 筛选条件 | 对比基准 | Kendall\'s Tau 均值 | Spearman\'s Rho 均值 |',
            '| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |',
        ]
        for r in avg_ranking_rows:
            views_str = 'n/a' if r.get('views') is None else str(r['views'])
            crit_str = _criterion_display(r['selection_criterion'], r.get('mask_p'), show_p=rank_show_p)
            kt_m = 'n/a' if r['kendall_tau_mean_across_seeds'] is None else f"{r['kendall_tau_mean_across_seeds']:+.4f}"
            sr_m = 'n/a' if r['spearman_rho_mean_across_seeds'] is None else f"{r['spearman_rho_mean_across_seeds']:+.4f}"
            lines.append(
                f"| {r['dataset']} | {r['model']} | {r['seeds']} | {views_str} | {r['tau']:g} | {r['n']} | "
                f"`{crit_str}` | `{r['reference_criterion']}` | {kt_m} | {sr_m} |"
            )
        lines.append('')
    lines += [
        '## 2. 跨 Seed 选择方式效果对比总表' if avg_ranking_rows else '## 1. 跨 Seed 选择方式效果对比总表',
        '',
        '| 数据集 | 模型 | seeds | n | 视图规模 | Loss 公式 | 筛选条件 | 选中视图平均熵 $H_{\\text{sel}}$ | 选中视图平均 Energy $E_{\\text{sel}}$ | 选中视图平均 $\\Delta E_{\\text{sel}}$ | 平均纠错数 (W→C) | 平均误伤数 (C→W) | 平均净增样本 | TPT 准确率均值 (%) |',
        '| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    global_best = max(r['tpt_top1_mean'] for r in ordered)
    show_p = _has_multiple_mask_p(ordered)
    for row in ordered:
        best = math.isclose(row['tpt_top1_mean'], global_best, rel_tol=0.0, abs_tol=1e-12)
        formula = _formula_label(row['loss_function'], row['lambda_weight'], row.get('mask_p'), show_p=show_p)
        crit_str = _criterion_display(row['selection_criterion'], row.get('mask_p'), show_p=show_p)
        acc_str = _bold_if(f"{row['tpt_top1_mean']*100:.2f}%{' ★' if best else ''}", best)
        net_val = row.get('net_correct_gain_mean')
        net_str = 'n/a' if net_val is None else f'{net_val:+.1f}'
        w2c_val = row.get('wrong_to_correct_mean')
        c2w_val = row.get('correct_to_wrong_mean')
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['seeds']} | {row['n']} | "
            f"{_selection_display(row.get('selection_key'), row.get('selection_count'))} | {formula} | "
            f"`{crit_str}` | {_fmt_optional_float(row.get('selected_entropy_mean_mean'))} | "
            f"{_fmt_optional_float(row.get('selected_energy_mean_mean'))} | "
            f"{_fmt_optional_float(row.get('selected_delta_energy_mean_mean'))} | "
            f"{'n/a' if w2c_val is None else f'{w2c_val:.1f}'} | {'n/a' if c2w_val is None else f'{c2w_val:.1f}'} | "
            f"{net_str} | {acc_str} |"
        )
    return '\n'.join(lines).rstrip() + '\n'


def format_accuracy_markdown(rows: list[dict], *, complete: bool = True, planned_total: int | None = None,
                             selection_rows: list[dict] | None = None,
                             ranking_rows: list[dict] | None = None) -> str:
    """Render live-updated Markdown with overall table, categorized sub-tables, and bolded best accuracies."""
    ordered = sorted(rows, key=_accuracy_sort_key)
    if not ordered:
        return '# TPT Loss Function 准确率汇总\n\n暂无已完成任务。\n'

    global_best = max(r['tpt_top1'] for r in ordered)
    is_global_best = lambda val: math.isclose(val, global_best, rel_tol=0.0, abs_tol=1e-12)
    global_winners = [r for r in ordered if is_global_best(r['tpt_top1'])]
    show_p = _has_multiple_mask_p(ordered)

    if planned_total is not None:
        status_text = (
            f'已完成（**{len(ordered)} / {planned_total}** 个任务）'
            if complete and len(ordered) == planned_total
            else f'进行中（已完成 **{len(ordered)} / {planned_total}** 个任务；每完成 1 个任务实时追加并刷新最优 Acc）'
        )
    else:
        status_text = f"{'已完成' if complete else '部分已完成'}（共 **{len(ordered)}** 个任务）"

    lines = [
        '# TPT Loss Function 准确率汇总',
        '',
        f'- **运行状态**：{status_text}',
        f'- **当前全局最优 TPT Top-1**：**{global_best * 100:.2f}%**（`{global_best:.6f}`）',
    ]
    for winner in global_winners:
        win_crit = _criterion_display(winner['selection_criterion'], winner.get('mask_p'), show_p=show_p)
        win_formula = _formula_label(winner['loss_function'], winner['lambda_weight'], winner.get('mask_p'), show_p=show_p)
        lines.append(
            f"  - `{winner['dataset']}` | `{winner['model']}` | `seed={winner['seed']}` | `n={winner['n']}` | "
            f"`LR={winner['learning_rate']:g}` | `τ={winner['tau']:g}` | "
            f"`{_selection_display(winner.get('selection_key'), winner.get('selection_count'))}` | "
            f"`selection={win_crit}` | **{win_formula}** "
            f"（Zero-Shot `{winner['zero_shot_top1']*100:.2f}%`，增益 **{winner['top1_gain']*100:+.2f} pp**）"
        )
    lines += [
        '',
        '> 注：Markdown 表格展示百分比（`%`）与百分点增益（`pp`），**粗体**表示对应范围内的当前最高 TPT Top-1（`★` 标出全局最高）；完整 `0..1` 浮点数值同步保存在同目录 `accuracy_results.json` 与 `accuracy_results.csv`。',
        '',
    ]

    # Group by (dataset, model, lr, tau, n, selection_key, selection_count, seed, selection_criterion, selection_p)
    criterion_groups: dict[tuple, list[dict]] = defaultdict(list)
    parent_groups: dict[tuple, list[dict]] = defaultdict(list)
    dataset_groups: dict[str, list[dict]] = defaultdict(list)
    for row in ordered:
        c_key = (
            row['dataset'], row['model'], row['learning_rate'], row['tau'], row['n'],
            row.get('selection_key') or 'default', row.get('selection_count'),
            row['seed'], row['selection_criterion'], _row_selection_p(row),
        )
        p_key = (
            row['dataset'], row['model'], row['learning_rate'], row['tau'], row['n'],
            row.get('selection_key') or 'default', row.get('selection_count'), row['seed'],
        )
        criterion_groups[c_key].append(row)
        parent_groups[p_key].append(row)
        dataset_groups[row['dataset']].append(row)

    lines += [
        '## 1. 各分组当前最优速览',
        '',
        '| 数据集 | 模型 | seed | n | LR | τ | 视图规模 | 筛选凭据 | 已完成数 | Zero-Shot (%) | 当前组内最优 Loss | 当前最优 TPT Top-1 (%) | 较 Zero-Shot (pp) | 较同组 H (pp) |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |',
    ]
    for c_key, group in criterion_groups.items():
        dataset, model, lr, tau, n, sel_key, sel_cnt, seed, criterion, sel_p = c_key
        crit_disp = _criterion_display(criterion, sel_p, show_p=show_p)
        cat_best = max(r['tpt_top1'] for r in group)
        winners = [r for r in group if math.isclose(r['tpt_top1'], cat_best, rel_tol=0.0, abs_tol=1e-12)]
        entropy_base = next((r['tpt_top1'] for r in group if r['loss_function'] == 'entropy'), None)
        winner_names = ' / '.join(
            _formula_label(w['loss_function'], w['lambda_weight'], w.get('mask_p'), show_p=show_p)
            for w in winners
        )
        star = ' ★' if is_global_best(cat_best) else ''
        gain_zs = winners[0]['top1_gain'] * 100
        gain_h = 'n/a' if entropy_base is None else f'**{(cat_best - entropy_base) * 100:+.2f}**'
        lines.append(
            f"| {dataset} | {model} | {seed} | {n} | {lr:g} | {tau:g} | {_selection_display(sel_key, sel_cnt)} | "
            f"`{crit_disp}` | {len(group)} | {winners[0]['zero_shot_top1']*100:.2f}% | "
            f"**{winner_names}** | **{cat_best*100:.2f}%{star}** | **{gain_zs:+.2f}** | {gain_h} |"
        )

    if len(dataset_groups) > 1:
        lines += [
            '',
            '### 按数据集当前最优速览',
            '',
            '| 数据集 | 已完成任务数 | Zero-Shot (%) | 当前数据集最优配置 | 当前最优 TPT Top-1 (%) | 较 Zero-Shot (pp) |',
            '| --- | ---: | ---: | --- | ---: | ---: |',
        ]
        for dataset, d_rows in dataset_groups.items():
            d_best = max(r['tpt_top1'] for r in d_rows)
            d_win = next(r for r in d_rows if math.isclose(r['tpt_top1'], d_best, rel_tol=0.0, abs_tol=1e-12))
            cfg_desc = (
                f"{d_win['model']} | seed={d_win['seed']} | n={d_win['n']} | "
                f"{_criterion_display(d_win['selection_criterion'], d_win.get('mask_p'), show_p=show_p)} | "
                f"{_formula_label(d_win['loss_function'], d_win['lambda_weight'], d_win.get('mask_p'), show_p=show_p)}"
            )
            lines.append(
                f"| {dataset} | {len(d_rows)} | {d_win['zero_shot_top1']*100:.2f}% | **{cfg_desc}** | "
                f"**{d_best*100:.2f}%** | **{d_win['top1_gain']*100:+.2f}** |"
            )

    lines += [
        '',
        '## 2. 总结果（全部已完成任务）',
        '',
        '| 数据集 | 模型 | seed | LR | τ | n | 视图规模 | 筛选凭据 | loss_function | λ | 公式 | 样本数 | Zero-Shot (%) | TPT Top-1 (%) | 较 Zero-Shot (pp) |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    overall_display_rows: list[tuple[str, dict]] = []
    invariant_buckets: dict[tuple, list[dict]] = {}
    for row in ordered:
        if is_n_invariant_task(row):
            inv_key = (
                row['dataset'], row['model'], row['seed'], row['learning_rate'], row['tau'],
                row.get('selection_key') or 'default', row.get('selection_count'),
                row['selection_criterion'], row['loss_function'], row['lambda_weight'], row.get('mask_p'),
                row['samples'], round(float(row['zero_shot_top1']), 12), round(float(row['tpt_top1']), 12),
            )
            if inv_key not in invariant_buckets:
                bucket = [row]
                invariant_buckets[inv_key] = bucket
                overall_display_rows.append(('__invariant__', inv_key))
            else:
                invariant_buckets[inv_key].append(row)
        else:
            overall_display_rows.append((str(row['n']), row))

    for tag, payload in overall_display_rows:
        if tag == '__invariant__':
            bucket = invariant_buckets[payload]
            row = bucket[0]
            n_list = sorted({int(r['n']) for r in bucket})
            n_str = ','.join(str(v) for v in n_list) if len(n_list) > 1 else str(n_list[0])
        else:
            n_str, row = tag, payload
        best = is_global_best(row['tpt_top1'])
        lam_str = '—' if row['lambda_weight'] is None else f"{row['lambda_weight']:g}"
        crit_disp = _criterion_display(row['selection_criterion'], row.get('mask_p'), show_p=show_p)
        formula = _formula_label(row['loss_function'], row['lambda_weight'], row.get('mask_p'), show_p=show_p)
        acc_str = f"{row['tpt_top1']*100:.2f}%{' ★' if best else ''}"
        gain_str = f"{row['top1_gain']*100:+.2f}"
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['seed']} | {row['learning_rate']:g} | {row['tau']:g} | "
            f"{n_str} | {_selection_display(row.get('selection_key'), row.get('selection_count'))} | "
            f"`{crit_disp}` | {_bold_if(row['loss_function'], best)} | {_bold_if(lam_str, best)} | "
            f"{_bold_if(formula, best)} | {row['samples']} | {row['zero_shot_top1']*100:.2f}% | "
            f"{_bold_if(acc_str, best)} | {_bold_if(gain_str, best)} |"
        )

    lines += ['', '## 3. 分类别结果：按视图筛选凭据（By Selection Criterion）', '']
    for idx, (c_key, group) in enumerate(criterion_groups.items(), 1):
        dataset, model, lr, tau, n, sel_key, sel_cnt, seed, criterion, sel_p = c_key
        crit_disp = _criterion_display(criterion, sel_p, show_p=show_p)
        cat_best = max(r['tpt_top1'] for r in group)
        entropy_base = next((r['tpt_top1'] for r in group if r['loss_function'] == 'entropy'), None)
        winners = [r for r in group if math.isclose(r['tpt_top1'], cat_best, rel_tol=0.0, abs_tol=1e-12)]
        winner_text = ' / '.join(
            _formula_label(w['loss_function'], w['lambda_weight'], w.get('mask_p'), show_p=show_p)
            for w in winners
        )
        lines += [
            f'### 3.{idx} `{dataset}` | `{model}` | `seed={seed}` | `n={n}` | `LR={lr:g}` | `τ={tau:g}` | `{_selection_display(sel_key, sel_cnt)}` | `selection={crit_disp}`',
            '',
            f"- 已完成 **{len(group)}** 个目标 | Zero-Shot = `{group[0]['zero_shot_top1']*100:.2f}%` | "
            f"当前组内最优：**{winner_text}**（**{cat_best*100:.2f}%**，较 Zero-Shot **{winners[0]['top1_gain']*100:+.2f} pp**）",
            '',
            '| loss_function | λ | 公式 | 样本数 | Zero-Shot (%) | TPT Top-1 (%) | 较 Zero-Shot (pp) | 较同组 H (pp) |',
            '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |',
        ]
        for row in group:
            best = math.isclose(row['tpt_top1'], cat_best, rel_tol=0.0, abs_tol=1e-12)
            lam_str = '—' if row['lambda_weight'] is None else f"{row['lambda_weight']:g}"
            formula = _formula_label(row['loss_function'], row['lambda_weight'], row.get('mask_p'), show_p=show_p)
            star = ' ★' if is_global_best(row['tpt_top1']) else ''
            acc_str = f"{row['tpt_top1']*100:.2f}%{star}"
            gain_zs = f"{row['top1_gain']*100:+.2f}"
            gain_h = 'n/a' if entropy_base is None else f"{(row['tpt_top1'] - entropy_base)*100:+.2f}"
            lines.append(
                f"| {_bold_if(row['loss_function'], best)} | {_bold_if(lam_str, best)} | {_bold_if(formula, best)} | "
                f"{row['samples']} | {row['zero_shot_top1']*100:.2f}% | {_bold_if(acc_str, best)} | "
                f"{_bold_if(gain_zs, best)} | {_bold_if(gain_h, best) if gain_h != 'n/a' else gain_h} |"
            )
        lines.append('')

    lines += ['## 4. 分类别结果：按 Loss 目标跨筛选凭据对比（By Loss Function）', '']
    loss_order = list(accuracy_plots.ALL_LOSS_LABELS)
    criteria_order = list(SELECTION_CRITERIA)
    for idx, (p_key, group) in enumerate(parent_groups.items(), 1):
        dataset, model, lr, tau, n, sel_key, sel_cnt, seed = p_key
        criteria = sorted(
            {(r['selection_criterion'], _row_selection_p(r)) for r in group},
            key=lambda cp: (
                criteria_order.index(cp[0]) if cp[0] in criteria_order else len(criteria_order),
                cp[0],
                -1.0 if cp[1] is None else float(cp[1]),
            ),
        )
        methods = sorted(
            {(r['loss_function'], r['lambda_weight'], _row_loss_p(r)) for r in group},
            key=lambda triple: (
                loss_order.index(triple[0]) if triple[0] in loss_order else len(loss_order),
                triple[0],
                -1.0 if triple[1] is None else float(triple[1]),
                -1.0 if triple[2] is None else float(triple[2]),
            ),
        )
        by_cell = {
            (r['loss_function'], r['lambda_weight'], _row_loss_p(r), r['selection_criterion'], _row_selection_p(r)): r
            for r in group
        }
        setting_best = max(r['tpt_top1'] for r in group)
        header_cols = ' | '.join(f'`{_criterion_display(c, sp, show_p=show_p)}` (%)' for c, sp in criteria)
        sep_cols = ' | '.join('---:' for _ in criteria)
        lines += [
            f'### 4.{idx} `{dataset}` | `{model}` | `seed={seed}` | `n={n}` | `LR={lr:g}` | `τ={tau:g}` | `{_selection_display(sel_key, sel_cnt)}`',
            '',
            f'| Loss 公式 | loss_function | λ | {header_cols} | 该 Loss 当前最优 (%) | 最优筛选凭据 |',
            f'| --- | --- | ---: | {sep_cols} | ---: | --- |',
        ]
        for loss_name, lam, lp in methods:
            present = [by_cell[(loss_name, lam, lp, c, sp)] for c, sp in criteria if (loss_name, lam, lp, c, sp) in by_cell]
            row_best = max(r['tpt_top1'] for r in present)
            is_setting_best = math.isclose(row_best, setting_best, rel_tol=0.0, abs_tol=1e-12)
            best_criteria = [
                _criterion_display(c, sp, show_p=show_p) for c, sp in criteria
                if (loss_name, lam, lp, c, sp) in by_cell
                and math.isclose(by_cell[(loss_name, lam, lp, c, sp)]['tpt_top1'], row_best, rel_tol=0.0, abs_tol=1e-12)
            ]
            cells = []
            for c, sp in criteria:
                cell = by_cell.get((loss_name, lam, lp, c, sp))
                if cell is None:
                    cells.append('—')
                else:
                    win = math.isclose(cell['tpt_top1'], row_best, rel_tol=0.0, abs_tol=1e-12)
                    star = ' ★' if is_global_best(cell['tpt_top1']) else ''
                    cells.append(_bold_if(f"{cell['tpt_top1']*100:.2f}%{star}", win))
            lam_str = '—' if lam is None else f'{lam:g}'
            formula = _formula_label(loss_name, lam, lp, show_p=show_p)
            best_star = ' ★' if is_global_best(row_best) else ''
            lines.append(
                f"| {_bold_if(formula, is_setting_best)} | {_bold_if(loss_name, is_setting_best)} | "
                f"{_bold_if(lam_str, is_setting_best)} | {' | '.join(cells)} | "
                f"**{row_best*100:.2f}%{best_star}** | {', '.join(f'`{c}`' for c in best_criteria)} |"
            )
        lines.append('')

    has_sel_diag = bool(selection_rows) and any(
        r.get('selected_entropy_mean') is not None or r.get('wrong_to_correct') is not None
        for r in selection_rows
    )
    next_sec = 5
    if has_sel_diag:
        lines += [
            f'## {next_sec}. 不同样本选择方式效果对比（$H_{{\\text{{sel}}}}$ / $E_{{\\text{{sel}}}}$ / $\\Delta E_{{\\text{{sel}}}}$ / 纠错与误伤 / TPT 准确率）',
            '',
            *_render_selection_effect_tables(selection_rows, heading_prefix=f'### {next_sec}.'),
        ]
        next_sec += 1
    if ranking_rows:
        lines += [
            f'## {next_sec}. 多选择方案全视图排序一致性对比（与 `low_entropy` 对比）',
            '',
            *_render_ranking_correlation_table(ranking_rows),
        ]

    return '\n'.join(lines).rstrip() + '\n'


def format_average_accuracy_markdown(averages: list[dict], *, complete: bool = True) -> str:
    """Render cross-seed mean ± SD Markdown with overall + categorized sub-tables and bolded best accuracies."""
    ordered = sorted(averages, key=_accuracy_sort_key)
    if not ordered:
        return '# TPT Loss Function 跨 Seed 平均准确率汇总\n\n暂无已完成全部配置 seed 的组合。\n'

    global_best = max(r['tpt_top1_mean'] for r in ordered)
    is_global_best = lambda val: math.isclose(val, global_best, rel_tol=0.0, abs_tol=1e-12)
    winners = [r for r in ordered if is_global_best(r['tpt_top1_mean'])]
    show_p = _has_multiple_mask_p(ordered)

    lines = [
        '# TPT Loss Function 跨 Seed 平均准确率汇总',
        '',
        f"- **运行状态**：{'已完成' if complete else '进行中（仅展示当前已完成全部配置 seed 的方法）'}（共 **{len(ordered)}** 个方法组合）",
        f"- **当前全局最优平均 TPT Top-1**：**{global_best*100:.2f}%**（`{global_best:.6f}`）",
    ]
    for w in winners:
        sd_note = '' if w['tpt_top1_seed_std'] is None else f" ± {w['tpt_top1_seed_std']*100:.2f}%"
        w_crit = _criterion_display(w['selection_criterion'], w.get('mask_p'), show_p=show_p)
        w_formula = _formula_label(w['loss_function'], w['lambda_weight'], w.get('mask_p'), show_p=show_p)
        lines.append(
            f"  - `{w['dataset']}` | `{w['model']}` | `seeds={w['seeds']}` | `n={w['n']}` | "
            f"`{_selection_display(w.get('selection_key'), w.get('selection_count'))}` | "
            f"`selection={w_crit}` | **{w_formula}** "
            f"（**{w['tpt_top1_mean']*100:.2f}%{sd_note}**，较 Zero-Shot **{w['top1_gain_mean']*100:+.2f} pp**）"
        )
    lines += [
        '',
        '## 1. 总结果（全部已完成组合）',
        '',
        '| 数据集 | 模型 | seeds | LR | τ | n | 视图规模 | 筛选凭据 | loss_function | λ | 公式 | Zero-Shot 均值 (%) | TPT Top-1 均值 (%) | Seed SD (pp, ddof=1) | 平均增益 (pp) |',
        '| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for row in ordered:
        best = is_global_best(row['tpt_top1_mean'])
        lam_str = '—' if row['lambda_weight'] is None else f"{row['lambda_weight']:g}"
        crit_disp = _criterion_display(row['selection_criterion'], row.get('mask_p'), show_p=show_p)
        formula = _formula_label(row['loss_function'], row['lambda_weight'], row.get('mask_p'), show_p=show_p)
        sd_str = 'n/a' if row['tpt_top1_seed_std'] is None else f"{row['tpt_top1_seed_std']*100:.2f}"
        acc_str = f"{row['tpt_top1_mean']*100:.2f}%{' ★' if best else ''}"
        gain_str = f"{row['top1_gain_mean']*100:+.2f}"
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['seeds']} | {row['learning_rate']:g} | {row['tau']:g} | "
            f"{row['n']} | {_selection_display(row.get('selection_key'), row.get('selection_count'))} | "
            f"`{crit_disp}` | {_bold_if(row['loss_function'], best)} | {_bold_if(lam_str, best)} | "
            f"{_bold_if(formula, best)} | {row['zero_shot_top1_mean']*100:.2f}% | {_bold_if(acc_str, best)} | "
            f"{sd_str} | {_bold_if(gain_str, best)} |"
        )

    criterion_groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in ordered:
        c_key = (
            row['dataset'], row['model'], row['learning_rate'], row['tau'], row['n'],
            row.get('selection_key') or 'default', row.get('selection_count'),
            row['selection_criterion'], _row_selection_p(row),
        )
        criterion_groups[c_key].append(row)

    lines += ['', '## 2. 分类别结果：按视图筛选凭据（By Selection Criterion）', '']
    for idx, (c_key, group) in enumerate(criterion_groups.items(), 1):
        dataset, model, lr, tau, n, sel_key, sel_cnt, criterion, sel_p = c_key
        crit_disp = _criterion_display(criterion, sel_p, show_p=show_p)
        cat_best = max(r['tpt_top1_mean'] for r in group)
        entropy_base = next((r['tpt_top1_mean'] for r in group if r['loss_function'] == 'entropy'), None)
        lines += [
            f'### 2.{idx} `{dataset}` | `{model}` | `n={n}` | `LR={lr:g}` | `τ={tau:g}` | `{_selection_display(sel_key, sel_cnt)}` | `selection={crit_disp}`',
            '',
            '| loss_function | λ | 公式 | seeds | Zero-Shot 均值 (%) | TPT Top-1 均值 (%) | Seed SD (pp) | 较 Zero-Shot (pp) | 较同组 H (pp) |',
            '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ]
        for row in group:
            best = math.isclose(row['tpt_top1_mean'], cat_best, rel_tol=0.0, abs_tol=1e-12)
            lam_str = '—' if row['lambda_weight'] is None else f"{row['lambda_weight']:g}"
            formula = _formula_label(row['loss_function'], row['lambda_weight'], row.get('mask_p'), show_p=show_p)
            sd_str = 'n/a' if row['tpt_top1_seed_std'] is None else f"{row['tpt_top1_seed_std']*100:.2f}"
            star = ' ★' if is_global_best(row['tpt_top1_mean']) else ''
            acc_str = f"{row['tpt_top1_mean']*100:.2f}%{star}"
            gain_zs = f"{row['top1_gain_mean']*100:+.2f}"
            gain_h = 'n/a' if entropy_base is None else f"{(row['tpt_top1_mean'] - entropy_base)*100:+.2f}"
            lines.append(
                f"| {_bold_if(row['loss_function'], best)} | {_bold_if(lam_str, best)} | {_bold_if(formula, best)} | "
                f"{row['seeds']} | {row['zero_shot_top1_mean']*100:.2f}% | {_bold_if(acc_str, best)} | {sd_str} | "
                f"{_bold_if(gain_zs, best)} | {_bold_if(gain_h, best) if gain_h != 'n/a' else gain_h} |"
            )
        lines.append('')

    return '\n'.join(lines).rstrip() + '\n'


def _write_accuracy_export(directory: Path, name: str, rows: list[dict], markdown_text: str) -> None:
    shared.atomic_write_json(artifact_path(directory / (name + '.json')), rows)
    shared.write_csv(artifact_path(directory / (name + '.csv')), rows)
    shared.atomic_write_text(artifact_path(directory / (name + '.md')), markdown_text)


def _average_ranking_rows(ranking_rows: list[dict], seeds: list[int], *, complete: bool = True) -> list[dict]:
    if not ranking_rows:
        return []
    criteria_order = list(SELECTION_CRITERIA)
    keys = ('dataset', 'model', 'views', 'tau', 'n', 'selection_criterion', 'mask_p', 'reference_criterion')
    grouped = defaultdict(list)
    for r in ranking_rows:
        grouped[tuple(r.get(k) for k in keys)].append(r)
    output = []
    for identity, group in grouped.items():
        actual_seeds = [r['seed'] for r in group]
        if len(actual_seeds) != len(set(actual_seeds)):
            raise ValueError('Duplicate seed in selection ranking correlation summary')
        if set(actual_seeds) != set(seeds):
            continue
        group.sort(key=lambda r: seeds.index(r['seed']))
        item = {
            **dict(zip(keys, identity)),
            'seeds': seeds,
            'seed_count': len(seeds),
            'samples_per_seed': [r['samples'] for r in group],
            'valid_samples_per_seed': [r['valid_samples'] for r in group],
        }
        for field, out_mean, out_std in (
            ('kendall_tau_mean', 'kendall_tau_mean_across_seeds', 'kendall_tau_seed_std'),
            ('spearman_rho_mean', 'spearman_rho_mean_across_seeds', 'spearman_rho_seed_std'),
        ):
            vals = [r[field] for r in group if r[field] is not None]
            item[out_mean] = statistics.mean(vals) if vals else None
            item[out_std] = statistics.stdev(vals) if len(vals) > 1 else None
        output.append(item)
    return sorted(
        output,
        key=lambda r: (
            str(r['dataset']), str(r['model']), float(r['tau']), int(r['n']), int(r['views'] or 0),
            criteria_order.index(r['selection_criterion']) if r['selection_criterion'] in criteria_order else len(criteria_order),
            r['selection_criterion'],
            -1.0 if r.get('mask_p') is None else float(r['mask_p']),
        ),
    )


def write_accuracy_summaries(root, results, seeds, *, complete=True, planned_total=None):
    rows = sorted((accuracy_row(result) for result in results), key=_accuracy_sort_key)
    if not rows:
        return
    sel_rows = sorted((selection_summary_row(result) for result in results), key=_accuracy_sort_key)
    has_sel_diag = any(
        r.get('selected_entropy_mean') is not None or r.get('wrong_to_correct') is not None
        for r in sel_rows
    )
    rank_rows = ranking_correlation_rows(results)

    by_dataset_seed = defaultdict(list)
    sel_by_dataset_seed = defaultdict(list)
    rank_by_dataset_seed = defaultdict(list)
    for row in rows:
        by_dataset_seed[(row['dataset'], row['seed'])].append(row)
    for row in sel_rows:
        sel_by_dataset_seed[(row['dataset'], row['seed'])].append(row)
    for row in rank_rows:
        rank_by_dataset_seed[(row['dataset'], row['seed'])].append(row)

    for (dataset, seed), subset in by_dataset_seed.items():
        ds_scope = root / 'summary' / 'by_dataset' / dataset / f'seed_{seed}'
        sel_sub = sel_by_dataset_seed[(dataset, seed)]
        rank_sub = rank_by_dataset_seed.get((dataset, seed), [])
        _write_accuracy_export(
            ds_scope,
            'accuracy_results',
            subset,
            format_accuracy_markdown(
                subset, complete=complete,
                selection_rows=sel_sub if has_sel_diag else None,
                ranking_rows=rank_sub or None,
            ),
        )
        if has_sel_diag:
            _write_accuracy_export(
                ds_scope,
                'selection_summary',
                sel_sub,
                format_selection_summary_markdown(sel_sub, rank_sub or None, complete=complete),
            )
        if rank_sub:
            _write_accuracy_export(
                ds_scope,
                'selection_ranking_correlation',
                rank_sub,
                format_ranking_correlation_markdown(rank_sub, complete=complete),
            )

    _write_accuracy_export(
        root / 'summary',
        'accuracy_results',
        rows,
        format_accuracy_markdown(
            rows, complete=complete, planned_total=planned_total,
            selection_rows=sel_rows if has_sel_diag else None,
            ranking_rows=rank_rows or None,
        ),
    )
    if has_sel_diag:
        _write_accuracy_export(
            root / 'summary',
            'selection_summary',
            sel_rows,
            format_selection_summary_markdown(
                sel_rows, rank_rows or None, complete=complete, planned_total=planned_total,
            ),
        )
    if rank_rows:
        _write_accuracy_export(
            root / 'summary',
            'selection_ranking_correlation',
            rank_rows,
            format_ranking_correlation_markdown(rank_rows, complete=complete),
        )

    keys = ('model', 'dataset', 'learning_rate', 'tau', 'n', *IDENTITY_FIELDS)
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    sel_groups = {}
    for row in sel_rows:
        sel_groups.setdefault(tuple(row[k] for k in keys), []).append(row)

    averages = []
    sel_averages = []
    for identity, group in groups.items():
        actual_seeds = [r['seed'] for r in group]
        if len(actual_seeds) != len(set(actual_seeds)):
            raise ValueError('Missing or duplicate accuracy seeds')
        if set(actual_seeds) != set(seeds):
            if complete:
                raise ValueError('Missing or duplicate accuracy seeds')
            continue
        group.sort(key=lambda row: seeds.index(row['seed']))
        average = {**dict(zip(keys, identity)), 'seeds': seeds, 'seed_count': len(seeds),
                   'samples_per_seed': [r['samples'] for r in group]}
        for metric in ('zero_shot_top1', 'tpt_top1', 'top1_gain'):
            values = [r[metric] for r in group]
            average[metric + '_mean'] = statistics.mean(values)
            average[metric + '_seed_std'] = statistics.stdev(values) if len(values) > 1 else None
        averages.append(average)

        if has_sel_diag:
            s_group = sorted(sel_groups[identity], key=lambda row: seeds.index(row['seed']))
            s_avg = {**dict(zip(keys, identity)), 'seeds': seeds, 'seed_count': len(seeds),
                     'samples_per_seed': [r['samples'] for r in s_group]}
            for metric in (
                'zero_shot_top1', 'selected_entropy_mean', 'selected_energy_mean',
                'selected_delta_energy_mean', 'selected_delta_energy2_mean',
                'wrong_to_correct', 'correct_to_wrong',
                'net_correct_gain', 'tpt_top1', 'top1_gain',
            ):
                vals = [r[metric] for r in s_group if r.get(metric) is not None]
                s_avg[metric + '_mean'] = statistics.mean(vals) if len(vals) == len(s_group) else None
                s_avg[metric + '_seed_std'] = statistics.stdev(vals) if len(vals) == len(s_group) and len(vals) > 1 else None
            sel_averages.append(s_avg)

    averages.sort(key=_accuracy_sort_key)
    sel_averages.sort(key=_accuracy_sort_key)
    avg_rank_rows = _average_ranking_rows(rank_rows, seeds, complete=complete)

    if complete or averages:
        _write_accuracy_export(
            root / 'summary',
            'average_accuracy_results',
            averages,
            format_average_accuracy_markdown(averages, complete=complete),
        )
    if has_sel_diag and (complete or sel_averages):
        _write_accuracy_export(
            root / 'summary',
            'average_selection_summary',
            sel_averages,
            format_average_selection_summary_markdown(sel_averages, avg_rank_rows or None, complete=complete),
        )
    if avg_rank_rows:
        _write_accuracy_export(
            root / 'summary',
            'average_selection_ranking_correlation',
            avg_rank_rows,
            format_average_ranking_correlation_markdown(avg_rank_rows, complete=complete),
        )


def write_accuracy_plots(root):
    root = Path(root)
    output = root / 'summary/plots/loss_accuracy'
    snapshot = artifact_path(root / 'accuracy_plot_config.yaml')
    saved = output / 'plot_config.json'
    config = saved if saved.is_file() else snapshot if snapshot.is_file() else accuracy_plots.DEFAULT_CONFIG
    return accuracy_plots.make_bundle(artifact_path(root / 'summary/average_accuracy_results.json'), config, output)


def evaluate_task(spec):
    return base.evaluate_task(spec, adaptation=adapt, identity_fields=IDENTITY_FIELDS,
                              result_writer=write_task_accuracy)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    worker_parser = argparse.ArgumentParser(add_help=False)
    worker_parser.add_argument('--task-config', type=Path)
    worker, remaining = worker_parser.parse_known_args(argv)
    if worker.task_config:
        if remaining:
            worker_parser.error(f'Unexpected worker arguments: {remaining}')
        evaluate_task(json.loads(worker.task_config.read_text()))
        return
    args, source = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=False)
    if args.plot['enabled']:
        destination = artifact_path(args.output_root / 'plot_config.yaml')
        shutil.copy2(args.plot['config'], writable(destination))
        args.plot['config'] = destination
        shutil.copy2(accuracy_plots.DEFAULT_CONFIG,
                     writable(artifact_path(args.output_root / 'accuracy_plot_config.yaml')))
    payload = {**shared.json_ready(vars(args)), 'source_config': str(source), 'command': argv,
               'energy_definition': base.DEFINITION, 'entropy_definition': base.ENTROPY_DEFINITION,
               'selection_criteria_definitions': SELECTION_CRITERIA,
               'loss_definitions': LOSS_FUNCTIONS, 'loss_protocol': LOSS_PROTOCOL,
               'summary_quantities': ['delta', '0', '1'], 'tta_steps': 1,
               'torch_version': str(torch.__version__),
               'output_layout': 'dataset/n/model_lr/selection_key/selection_criterion/loss_lambda/seed/categories_v1',
               'scheduler': 'shared_queue_one_task_per_gpu_with_uuid_lock_shared_with_experiment_15',
               'source_sha256': {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                 for p in (__file__, base.__file__, shared.__file__, base.plots.__file__, accuracy_plots.__file__)}}
    shared.atomic_write_text(artifact_path(args.output_root / 'resolved_config.yaml'), yaml.safe_dump(payload, sort_keys=False))
    try:
        specs = build_tasks(args)
        shared.atomic_write_json(artifact_path(args.output_root / 'task_plan.json'), specs)
        exec_groups = base.group_specs_for_execution(args, specs, coalesce_key_fn=n_invariant_coalesce_key)
        if len(exec_groups) < len(specs):
            print(
                f'[INFO] Scheduling {len(exec_groups)} GPU runs across {len(args.devices)} devices '
                f'({len(specs)} task outputs; coalesced {len(specs) - len(exec_groups)} n-invariant tasks across n={args.n})',
                flush=True,
            )
        else:
            print(f'[INFO] Scheduling {len(specs)} loss-function tasks across {len(args.devices)} devices', flush=True)
        results = base.run_tasks(
            args,
            specs,
            entrypoint=Path(__file__),
            summary_writer=write_summaries,
            result_writer=partial(write_accuracy_summaries, planned_total=len(specs)),
            coalesce_key_fn=n_invariant_coalesce_key,
        )
        write_accuracy_summaries(args.output_root, results, args.seeds, complete=True, planned_total=len(specs))
        partition_summaries(args.output_root)
        if args.plot['enabled']:
            write_accuracy_plots(args.output_root)
        shared.atomic_write_json(artifact_path(args.output_root / 'COMPLETED.json'), {'tasks': len(results), 'status': 'complete'})
        print(f'[SUCCESS] TPT loss comparison: {args.output_root}', flush=True)
    except Exception as error:
        shared.atomic_write_json(artifact_path(args.output_root / 'FAILED.json'), {'error': str(error)})
        raise


if __name__ == '__main__':
    main()
