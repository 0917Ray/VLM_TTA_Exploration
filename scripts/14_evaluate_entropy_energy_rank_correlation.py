#!/usr/bin/env python3
"""Compare pairwise rank correlations across configurable view-selection criteria."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import importlib
from itertools import combinations, product
import json
import math
from pathlib import Path
from queue import Empty, Queue
import random
import re
import shutil
import statistics
import sys
from threading import Event, Lock
import time

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr
import torch
from torch.utils.data import DataLoader, Subset
import yaml

from artifact_paths import artifact_path, writable
from output_summaries import export_rows
from overall_progress import OverallProgress
from task_outputs import complete_task_outputs

base = importlib.import_module('12_evaluate_delta_energy_and_entropy')
shared = base.shared
progress = base.progress
plots = importlib.import_module('14_plot_entropy_energy_rank_correlation')
matrix_plots = importlib.import_module('14_plot_correlation_matrix')
reference_plots = importlib.import_module('14_plot_reference_correlations')

ROOT = Path(__file__).resolve().parents[1]

SELECTION_CRITERIA = {
    'low_entropy': 'lowest per-view prediction entropy H_v = -sum(p * ln p)',
    'low_energy': 'lowest per-view free energy E_v = -tau * logsumexp(z_v / tau)',
    'high_delta_energy': 'highest per-view marginal energy gap Delta E_v = E_{1,v}(n) - E_{0,v} (expanded per n into high_delta_energy_n<k>)',
    'high_entropy': 'highest per-view prediction entropy H_v = -sum(p * ln p)',
    'high_energy': 'highest per-view free energy E_v = -tau * logsumexp(z_v / tau)',
    'low_delta_energy': 'lowest per-view marginal energy gap Delta E_v = E_{1,v}(n) - E_{0,v} (expanded per n into low_delta_energy_n<k>)',
    'high_delta_energy2': 'highest per-view feature-masking energy gap Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v} (expanded per mask_p into high_delta_energy2_p<slug>)',
    'low_delta_energy2': 'lowest per-view feature-masking energy gap Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v} (expanded per mask_p into low_delta_energy2_p<slug>)',
}
DEFAULT_SELECTION_CRITERIA = ['low_entropy', 'low_energy', 'high_delta_energy']
DEFAULT_REFERENCE_CRITERIA = ['low_entropy', 'low_energy']
DELTA_ENERGY_BASES = ('high_delta_energy', 'low_delta_energy')
DELTA_ENERGY_PATTERN = re.compile(r'^(high|low)_delta_energy_n([1-9]\d*)$')
DELTA_ENERGY2_BASES = ('high_delta_energy2', 'low_delta_energy2')
DELTA_ENERGY2_PATTERN = re.compile(r'^(high|low)_delta_energy2_p(\d+(?:p\d+)?)$')

CRITERION_MD_LABELS = {
    'low_entropy': 'Low Entropy',
    'low_energy': 'Low Energy',
    'high_delta_energy': 'High ΔEnergy',
    'high_entropy': 'High Entropy',
    'high_energy': 'High Energy',
    'low_delta_energy': 'Low ΔEnergy',
    'high_delta_energy2': 'High ΔEnergy₂',
    'low_delta_energy2': 'Low ΔEnergy₂',
}
METRIC_NAMES = ('kendall_tau', 'spearman_rho')
METRIC_LABELS = {
    'kendall_tau': 'Kendall tau-b',
    'spearman_rho': 'Spearman rho',
}

DEFAULTS = {
    'data_root': 'data/raw',
    'class_index': 'configs/visualization/imagenet_class_index.json',
    'class_names': 'configs/evaluation/imagenet_classes_tpt.json',
    'model_root': 'models',
    'output_root': 'runs/14_entropy_energy_rank_correlation',
    'idea': None,
    'run_name': None,
    'datasets': ['imagenet-a'],
    'models': ['ViT-B/16'],
    'devices': ['cuda:0'],
    'seeds': [42, 123],
    'views': [16, 32, 64],
    'selection_criteria': list(DEFAULT_SELECTION_CRITERIA),
    'reference_criteria': list(DEFAULT_REFERENCE_CRITERIA),
    'tau': 1.0,
    'n': [1, 3, 5],
    'mask_p': [0.1],
    'prompt_init': 'a photo of a',
    'resolution': 224,
    'inference_batch_size': 32,
    'num_workers': 2,
    'print_frequency': 100,
    'limit': None,
    'plot': {
        'enabled': True,
        'config': 'configs/visualization/14_entropy_energy_rank_correlation.yaml',
        'matrix_config': 'configs/visualization/14_correlation_matrix.yaml',
        'reference_config': 'configs/visualization/14_reference_correlations.yaml',
    },
}
IDENTITY = ('dataset', 'model', 'views', 'seed', 'tau')
DEFINITIONS = {
    'protocol': 'Fixed zero-shot CLIP; no adaptation or view selection; all views participate in pairwise preference-rank correlation',
    'logits': 'exp(CLIP logit_scale) * normalized image features @ normalized text features.T',
    'entropy': '-sum(p * ln(p)), p=softmax(logits); natural logarithm; independent of tau',
    'energy': '-tau * logsumexp(logits / tau)',
    'delta_energy': 'E1(n) - E0 per view in FP64: E0 = -logsumexp(logits / tau), E1(n) = mean of top-n independently zeroed Ec terms (each summing all K classes)',
    'delta_energy2': (
        'E2(p) - E0 per view in FP64 via top-p% Hadamard feature masking: '
        's_j = alpha * (z_I . z_T,j), h_1 = z_T,argmax_j(s_j), z_P = z_I * h_1, '
        'm_prime keeps top max(1, round(D * p)) coordinates of z_P, '
        's_prime_j = alpha * ((z_I * m_prime) . z_T,j), E0 = -logsumexp(s / tau), E2(p) = -logsumexp(s_prime / tau)'
    ),
    'selection_criteria': (
        'Selectable list; high_delta_energy/low_delta_energy expand across each configured n into '
        'high_delta_energy_n<k> / low_delta_energy_n<k>; high_delta_energy2/low_delta_energy2 expand across '
        'each configured mask_p into high_delta_energy2_p<slug> / low_delta_energy2_p<slug>'
    ),
    'preference_ranking': 'Rank 1 = most preferred view under each criterion (ascending for low_*, descending for high_*); average ranks for exact ties',
    'views': 'Total set size including canonical original at index 0; random resized crop + horizontal flip for others',
    'sorting': 'Preference order uses stable view-index order for ties in exported permutations',
    'correlations': 'Compare paired per-view preference ranks, NOT sorted view-index permutations; average ranks for exact ties',
    'kendall_tau': 'Kendall tau-b, including tie correction',
    'spearman_rho': 'Pearson correlation of average preference ranks',
    'undefined': 'If either criterion score vector in a pair is constant, both correlations for that pair are null; exclude nulls from statistics',
    'std': 'Population standard deviation across valid images, ddof=0',
    'cross_seed': 'Mean of per-seed means/stds and sample std across seeds (ddof=1, null for one valid seed)',
    'summary_order': 'dataset -> model -> views -> seed (followed by cross-seed average)',
    'precision': 'CLIP forward in float32 without AMP; score and rank computation in float64',
}


def validate_mask_p_scalar(p) -> float:
    """Validate a mask retention ratio p in (0, 1] and normalize to 6 decimal places."""
    if type(p) is bool or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 < float(p) <= 1.0):
        raise ValueError('mask_p ratios must be finite numbers in (0, 1]')
    return round(float(p), 6)


def format_mask_p_slug(p: float) -> str:
    val = validate_mask_p_scalar(p)
    return f'{val:.6f}'.rstrip('0').rstrip('.').replace('.', 'p')


def parse_mask_p_slug(slug: str) -> float:
    return validate_mask_p_scalar(float(slug.replace('p', '.')))


def format_mask_p_percent(p: float) -> str:
    pct = round(validate_mask_p_scalar(p) * 100.0, 4)
    return f'{pct:g}%'


def normalize_mask_p_values(mask_p) -> list[float]:
    """Accept either a positive ratio in (0, 1] or a nonempty list/tuple of distinct ratios in (0, 1]."""
    if isinstance(mask_p, (int, float)) and type(mask_p) is not bool:
        return [validate_mask_p_scalar(mask_p)]
    if not isinstance(mask_p, (list, tuple)) or not mask_p:
        raise ValueError('mask_p must be a ratio in (0, 1] or a nonempty list of distinct ratios in (0, 1]')
    vals = [validate_mask_p_scalar(x) for x in mask_p]
    if len(set(vals)) != len(vals):
        raise ValueError('mask_p must contain distinct ratios in (0, 1]')
    return vals


def parse_criterion(name: str) -> tuple[str, int | float | None]:
    """Return (base_criterion, explicit_param_or_none) for a base or parameterized criterion name."""
    if type(name) is not str or not name:
        raise ValueError(f'Invalid criterion name: {name!r}')
    if name in SELECTION_CRITERIA:
        return name, None
    match = DELTA_ENERGY_PATTERN.match(name)
    if match:
        direction, n_str = match.groups()
        return f'{direction}_delta_energy', int(n_str)
    match2 = DELTA_ENERGY2_PATTERN.match(name)
    if match2:
        direction, p_slug = match2.groups()
        p_val = parse_mask_p_slug(p_slug)
        if format_mask_p_slug(p_val) != p_slug:
            raise ValueError(f'Non-canonical mask_p slug in {name!r}; expected p{format_mask_p_slug(p_val)}')
        return f'{direction}_delta_energy2', p_val
    raise ValueError(
        f'Unsupported selection criterion {name!r}; choose from {list(SELECTION_CRITERIA)}, '
        'high_delta_energy_n<k> / low_delta_energy_n<k>, or '
        'high_delta_energy2_p<slug> / low_delta_energy2_p<slug>'
    )


def normalize_n_values(n) -> list[int]:
    """Accept either a positive int or a nonempty list/tuple of distinct positive ints."""
    if type(n) is int:
        if n < 1:
            raise ValueError('n must be a positive integer')
        return [n]
    if (not isinstance(n, (list, tuple)) or not n or
            any(type(x) is not int or x < 1 for x in n) or len(set(n)) != len(n)):
        raise ValueError('n must be a positive integer or a nonempty list of distinct positive integers')
    return list(n)


def resolve_selection_criteria(selection_criteria, n=1, mask_p=0.1) -> list[str]:
    """Expand delta_energy across n and delta_energy2 across mask_p into distinct criteria."""
    if (not isinstance(selection_criteria, (list, tuple)) or not selection_criteria or
            any(type(c) is not str for c in selection_criteria) or
            len(set(selection_criteria)) != len(selection_criteria)):
        raise ValueError('selection_criteria must be a nonempty list of distinct criterion names')
    n_list = normalize_n_values(n)
    p_list = normalize_mask_p_values(mask_p)
    resolved = []
    for raw in selection_criteria:
        base_name, explicit_param = parse_criterion(raw)
        if base_name in DELTA_ENERGY_BASES and explicit_param is None:
            for k in n_list:
                resolved.append(f'{base_name}_n{k}')
        elif base_name in DELTA_ENERGY2_BASES and explicit_param is None:
            for p_val in p_list:
                resolved.append(f'{base_name}_p{format_mask_p_slug(p_val)}')
        else:
            resolved.append(raw)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f'Duplicate criteria after expanding n={n_list}, mask_p={p_list}: {resolved}')
    if len(resolved) < 2:
        raise ValueError(f'At least 2 distinct selection criteria are required after expansion; got {resolved}')
    return resolved


def required_n_values(resolved_criteria) -> list[int]:
    """Return distinct n values referenced by any delta-energy criterion in resolved_criteria."""
    vals = []
    for crit in resolved_criteria:
        base_name, explicit_param = parse_criterion(crit)
        if base_name in DELTA_ENERGY_BASES:
            if explicit_param is None:
                raise ValueError(f'Unexpanded delta-energy criterion: {crit}')
            if int(explicit_param) not in vals:
                vals.append(int(explicit_param))
    return vals


def required_mask_p_values(resolved_criteria) -> list[float]:
    """Return distinct mask_p values referenced by any delta-energy2 criterion in resolved_criteria."""
    vals = []
    for crit in resolved_criteria:
        base_name, explicit_param = parse_criterion(crit)
        if base_name in DELTA_ENERGY2_BASES:
            if explicit_param is None:
                raise ValueError(f'Unexpanded delta-energy2 criterion: {crit}')
            p_val = validate_mask_p_scalar(explicit_param)
            if p_val not in vals:
                vals.append(p_val)
    return vals


def criterion_pairs(selection_criteria):
    return [(a, b) for a, b in combinations(selection_criteria, 2)]


def pair_key(criterion_a: str, criterion_b: str) -> str:
    return f'{criterion_a}__vs__{criterion_b}'


def criterion_label(criterion: str) -> str:
    if criterion in CRITERION_MD_LABELS:
        return CRITERION_MD_LABELS[criterion]
    match = DELTA_ENERGY_PATTERN.match(criterion)
    if match:
        direction, n_str = match.groups()
        prefix = 'High' if direction == 'high' else 'Low'
        return f'{prefix} ΔEnergy (n={n_str})'
    match2 = DELTA_ENERGY2_PATTERN.match(criterion)
    if match2:
        direction, p_slug = match2.groups()
        prefix = 'High' if direction == 'high' else 'Low'
        return f'{prefix} ΔEnergy₂ (p={format_mask_p_percent(parse_mask_p_slug(p_slug))})'
    return criterion.replace('_', ' ').title()


def delta_energy_per_view_multi(logits: torch.Tensor, tau: float = 1.0, n_values=(1,)) -> dict[int, torch.Tensor]:
    """FP64 E1(n) - E0 per view for multiple n values in a single argsort pass."""
    if (logits.ndim != 2 or logits.shape[0] < 1 or logits.shape[1] < 1 or
            not torch.isfinite(logits).all()):
        raise ValueError('Expected finite [views >= 1, classes >= 1] logits')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    ns = normalize_n_values(list(n_values))
    max_n = max(ns)
    if max_n > logits.shape[1]:
        raise ValueError(f'n={max_n} exceeds class count {logits.shape[1]}')
    z = logits.detach().double()
    scaled = z / tau
    top_indices = torch.argsort(z, dim=-1, descending=True, stable=True)[:, :max_n]
    e0 = -scaled.logsumexp(dim=-1)
    ec_terms = [
        -scaled.scatter(1, rank[:, None], 0.0).logsumexp(dim=-1)
        for rank in top_indices.unbind(dim=1)
    ]
    ec_stack = torch.stack(ec_terms, dim=-1)
    return {k: ec_stack[:, :k].mean(dim=-1) - e0 for k in ns}


def delta_energy_per_view(logits: torch.Tensor, tau: float = 1.0, n: int = 1) -> torch.Tensor:
    """FP64 E1(n) - E0 per view for a single n."""
    return delta_energy_per_view_multi(logits, tau=tau, n_values=[n])[n]


def delta_energy2_per_view_multi(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    logit_scale_exp: float | torch.Tensor = 1.0,
    tau: float = 1.0,
    p_values=(0.1,),
) -> dict[float, torch.Tensor]:
    """FP64 E2(p) - E0 per view via top-p% Hadamard feature masking for multiple p values in one argsort."""
    if (image_features.ndim != 2 or text_features.ndim != 2 or
            image_features.shape[0] < 1 or text_features.shape[0] < 1 or
            image_features.shape[1] < 1 or image_features.shape[1] != text_features.shape[1] or
            not torch.isfinite(image_features).all() or not torch.isfinite(text_features).all()):
        raise ValueError('Expected finite [views >= 1, dim >= 1] image_features and [classes >= 1, dim] text_features')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    alpha = float(logit_scale_exp.detach().item() if torch.is_tensor(logit_scale_exp) else logit_scale_exp)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('logit_scale_exp must be finite and positive')
    ps = normalize_mask_p_values(list(p_values))

    img = image_features.detach().double()
    txt = text_features.detach().double()
    dim = img.shape[1]

    # Step 1: Original similarities s_j(x_i) = alpha * (z_I(x_i) . z_T(t_j)) and Top-1 text feature h_1(x_i)
    s = alpha * (img @ txt.T)
    top1_idx = torch.argsort(s, dim=-1, descending=True, stable=True)[:, 0]
    h1 = txt[top1_idx]

    # Step 2: Hadamard product z_P(x_i) = z_I(x_i) * h_1(x_i) and top-p% binary mask m'(x_i)
    z_p = img * h1
    sorted_dims = torch.argsort(z_p, dim=-1, descending=True, stable=True)

    # Step 4 (base): Original energy E_0(x_i) = -log sum_j exp(s_j(x_i) / tau)
    e0 = -(s / tau).logsumexp(dim=-1)

    outputs: dict[float, torch.Tensor] = {}
    for p_val in ps:
        keep_dims = max(1, min(dim, int(round(dim * p_val))))
        mask = torch.zeros_like(img)
        mask.scatter_(1, sorted_dims[:, :keep_dims], 1.0)
        # Step 3: Masked similarities s'_j(x_i) = alpha * ((z_I(x_i) * m'(x_i)) . z_T(t_j))
        s_prime = alpha * ((img * mask) @ txt.T)
        # Step 4 & 5: Masked energy E_2(x_i) and second energy gap Delta E_2 = E_2(x_i) - E_0(x_i)
        e2 = -(s_prime / tau).logsumexp(dim=-1)
        outputs[p_val] = e2 - e0
    return outputs


def delta_energy2_per_view(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    logit_scale_exp: float | torch.Tensor = 1.0,
    tau: float = 1.0,
    mask_p: float = 0.1,
) -> torch.Tensor:
    """FP64 E2(p) - E0 per view for a single mask_p ratio."""
    p_norm = validate_mask_p_scalar(mask_p)
    return delta_energy2_per_view_multi(
        image_features, text_features, logit_scale_exp=logit_scale_exp, tau=tau, p_values=[p_norm],
    )[p_norm]


@torch.no_grad()
def compute_view_rankings(
    logits,
    tau=1.0,
    selection_criteria=None,
    n=1,
    mask_p=0.1,
    image_features=None,
    text_features=None,
    logit_scale_exp=1.0,
):
    """Return per-criterion scores, preference orders/ranks, and all pairwise correlations."""
    if (logits.ndim != 2 or logits.shape[0] < 2 or logits.shape[1] < 2 or
            not torch.isfinite(logits).all()):
        raise ValueError('Expected finite [views >= 2, classes >= 2] logits')
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('tau must be finite and positive')
    criteria = resolve_selection_criteria(
        DEFAULT_SELECTION_CRITERIA if selection_criteria is None else selection_criteria,
        n=n,
        mask_p=mask_p,
    )
    req_ns = required_n_values(criteria)
    req_ps = required_mask_p_values(criteria)
    if req_ns and max(req_ns) > logits.shape[1]:
        raise ValueError(f'n={max(req_ns)} exceeds class count {logits.shape[1]}')
    if req_ps:
        if image_features is None or text_features is None:
            raise ValueError('delta_energy2 selection criteria require image_features and text_features')
        if image_features.shape[0] != logits.shape[0] or text_features.shape[0] != logits.shape[1]:
            raise ValueError('image_features/text_features shapes must match logits [views, classes]')

    z = logits.detach().double()
    parsed = {c: parse_criterion(c) for c in criteria}
    raw_entropy = None
    raw_energy = None
    raw_delta = {}
    raw_delta2 = {}

    if any(b in ('low_entropy', 'high_entropy') for b, _ in parsed.values()):
        p = z.softmax(dim=-1)
        entropy = -torch.special.xlogy(p, p).sum(dim=-1)
        if not torch.isfinite(entropy).all():
            raise ValueError('Non-finite entropy; check logits')
        raw_entropy = entropy.cpu().numpy()
    if any(b in ('low_energy', 'high_energy') for b, _ in parsed.values()):
        energy = -tau * (z / tau).logsumexp(dim=-1)
        if not torch.isfinite(energy).all():
            raise ValueError('Non-finite energy; check logits and tau')
        raw_energy = energy.cpu().numpy()
    if req_ns:
        de_tensors = delta_energy_per_view_multi(z, tau=tau, n_values=req_ns)
        for k, tensor in de_tensors.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f'Non-finite delta_energy for n={k}; check logits and tau')
            raw_delta[k] = tensor.cpu().numpy()
    if req_ps:
        de2_tensors = delta_energy2_per_view_multi(
            image_features,
            text_features,
            logit_scale_exp=logit_scale_exp,
            tau=tau,
            p_values=req_ps,
        )
        for p_val, tensor in de2_tensors.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f'Non-finite delta_energy2 for mask_p={p_val}; check features and tau')
            raw_delta2[p_val] = tensor.cpu().numpy()

    scores, orders, ranks, is_const = {}, {}, {}, {}
    for crit in criteria:
        base_name, explicit_param = parsed[crit]
        if base_name in ('low_entropy', 'high_entropy'):
            raw = raw_entropy
            descending = base_name == 'high_entropy'
        elif base_name in ('low_energy', 'high_energy'):
            raw = raw_energy
            descending = base_name == 'high_energy'
        elif base_name in DELTA_ENERGY_BASES:
            raw = raw_delta[int(explicit_param)]
            descending = base_name == 'high_delta_energy'
        elif base_name in DELTA_ENERGY2_BASES:
            raw = raw_delta2[validate_mask_p_scalar(explicit_param)]
            descending = base_name == 'high_delta_energy2'
        else:
            raise AssertionError(f'Unhandled criterion: {crit}')
        pref = -raw if descending else raw
        scores[crit] = raw.tolist()
        orders[crit] = np.argsort(pref, kind='stable').tolist()
        ranks[crit] = rankdata(pref, method='average')
        is_const[crit] = bool(np.ptp(pref) == 0)

    pairwise = []
    pair_lookup = {}
    for c_a, c_b in criterion_pairs(criteria):
        constant = is_const[c_a] or is_const[c_b]
        kt = None if constant else float(kendalltau(ranks[c_a], ranks[c_b], variant='b').statistic)
        sr = None if constant else float(spearmanr(ranks[c_a], ranks[c_b]).statistic)
        if any(x is not None and not math.isfinite(x) for x in (kt, sr)):
            raise ValueError(f'Unexpected non-finite rank correlation for ({c_a}, {c_b})')
        entry = {
            'criterion_a': c_a,
            'criterion_b': c_b,
            'pair': pair_key(c_a, c_b),
            'kendall_tau': kt,
            'spearman_rho': sr,
            'undefined_reason': 'constant_selection_scores' if constant else None,
        }
        pairwise.append(entry)
        pair_lookup[(c_a, c_b)] = entry

    result = {
        'selection_criteria': criteria,
        'tau': float(tau),
        'n_values': req_ns,
        'mask_p_values': req_ps,
        'scores': scores,
        'orders': orders,
        'ranks': {c: r.tolist() for c, r in ranks.items()},
        'diagonal_valid': {c: (not is_const[c]) for c in criteria},
        'pairwise': pairwise,
    }
    if raw_entropy is not None:
        result['entropy'] = raw_entropy.tolist()
    if raw_energy is not None:
        result['energy'] = raw_energy.tolist()
    if raw_delta:
        result['delta_energy_by_n'] = {str(k): v.tolist() for k, v in raw_delta.items()}
        if len(raw_delta) == 1:
            result['delta_energy'] = next(iter(raw_delta.values())).tolist()
    if raw_delta2:
        result['delta_energy2_by_p'] = {format_mask_p_slug(p_val): v.tolist() for p_val, v in raw_delta2.items()}
        if len(raw_delta2) == 1:
            result['delta_energy2'] = next(iter(raw_delta2.values())).tolist()
    if 'low_entropy' in orders:
        result['entropy_order'] = orders['low_entropy']
        result['entropy_ranks'] = ranks['low_entropy'].tolist()
    if 'low_energy' in orders:
        result['energy_order'] = orders['low_energy']
        result['energy_ranks'] = ranks['low_energy'].tolist()
    if ('low_entropy', 'low_energy') in pair_lookup:
        le_pair = pair_lookup[('low_entropy', 'low_energy')]
        result['kendall_tau'] = le_pair['kendall_tau']
        result['spearman_rho'] = le_pair['spearman_rho']
        result['undefined_reason'] = le_pair['undefined_reason']
    return result


def summarize(records, selection_criteria=None):
    """Aggregate per-image pairwise correlations into per-task (metric, criterion_a, criterion_b) rows."""
    grouped = {}
    pair_order = []
    if selection_criteria is not None:
        for c_a, c_b in criterion_pairs(selection_criteria):
            grouped[(c_a, c_b)] = []
            pair_order.append((c_a, c_b))
    for rec in records:
        c_a = rec.get('criterion_a', 'low_entropy')
        c_b = rec.get('criterion_b', 'low_energy')
        key = (c_a, c_b)
        if key not in grouped:
            grouped[key] = []
            pair_order.append(key)
        grouped[key].append(rec)

    rows = []
    for metric in METRIC_NAMES:
        for c_a, c_b in pair_order:
            group = grouped[(c_a, c_b)]
            values = [r[metric] for r in group if r[metric] is not None]
            rows.append(dict(
                metric=metric,
                criterion_a=c_a,
                criterion_b=c_b,
                pair=pair_key(c_a, c_b),
                count=len(group),
                valid_count=len(values),
                invalid_count=len(group) - len(values),
                mean=statistics.mean(values) if values else None,
                std=statistics.pstdev(values) if values else None,
                std_ddof=0,
            ))
    return rows


def average_seeds(rows, seeds):
    """Average per-seed rows strictly within each (dataset, model, views, tau, metric, pair)."""
    keys = ('dataset', 'model', 'views', 'tau', 'metric', 'criterion_a', 'criterion_b', 'pair')
    grouped = {}
    for row in rows:
        c_a = row.get('criterion_a', 'low_entropy')
        c_b = row.get('criterion_b', 'low_energy')
        normalized = {
            'criterion_a': c_a,
            'criterion_b': c_b,
            'pair': row.get('pair', pair_key(c_a, c_b)),
            **row,
        }
        grouped.setdefault(tuple(normalized[k] for k in keys), []).append(normalized)
    output = []
    for identity, group in grouped.items():
        if len(group) != len(seeds) or {r['seed'] for r in group} != set(seeds):
            raise ValueError('Missing or duplicate seed results')
        ordered = sorted(group, key=lambda r: seeds.index(r['seed']))
        result = dict(zip(keys, identity))
        result.update(
            seeds=list(seeds),
            seed_count=len(seeds),
            expected_seed_count=len(seeds),
            image_counts=[r['count'] for r in ordered],
            valid_counts=[r['valid_count'] for r in ordered],
            seed_std_ddof=1,
        )
        for stat in ('mean', 'std'):
            values = [r[stat] for r in ordered if r[stat] is not None]
            result[stat + '_valid_seed_count'] = len(values)
            result[stat + '_across_seeds'] = statistics.mean(values) if values else None
            result[stat + '_seed_std'] = statistics.stdev(values) if len(values) > 1 else None
        output.append(result)
    return output


def build_matrix_rows(pair_rows, selection_criteria, *, is_average=False,
                      scope_id='', scope_title='', seed_label='', diagonal_valid_counts=None):
    """Expand off-diagonal pairwise rows into full symmetric M x M correlation matrix cells."""
    if not pair_rows:
        return []
    sample = pair_rows[0]
    lookup = {}
    for row in pair_rows:
        m = row['metric']
        ca = row.get('criterion_a', 'low_entropy')
        cb = row.get('criterion_b', 'low_energy')
        lookup[(m, ca, cb)] = row
        lookup[(m, cb, ca)] = row

    total_images = sample['image_counts'][0] if is_average else sample['count']
    matrix_rows = []
    for metric in METRIC_NAMES:
        for ca in selection_criteria:
            for cb in selection_criteria:
                if ca == cb:
                    diag_valid = (
                        diagonal_valid_counts.get(ca, total_images)
                        if diagonal_valid_counts is not None else total_images
                    )
                    defined = diag_valid > 0
                    val = 1.0 if defined else None
                    std = 0.0 if (defined and not is_average) else (
                        0.0 if (defined and sample.get('seed_count', 1) > 1) else None
                    )
                    std_kind = '' if not defined else (
                        'seed SD (ddof=1)' if (is_average and sample.get('seed_count', 1) > 1)
                        else ('image SD (ddof=0)' if not is_average else '')
                    )
                    valid_count = diag_valid
                else:
                    row = lookup.get((metric, ca, cb))
                    if row is None:
                        val, std, std_kind, valid_count = None, None, '', 0
                    elif is_average:
                        val = row['mean_across_seeds']
                        std = row['mean_seed_std']
                        std_kind = 'seed SD (ddof=1)' if std is not None else ''
                        valid_count = row['valid_counts'][0] if row.get('valid_counts') else 0
                    else:
                        val = row['mean']
                        std = row['std']
                        std_kind = 'image SD (ddof=0)' if std is not None else ''
                        valid_count = row['valid_count']
                matrix_rows.append({
                    'scope_id': scope_id,
                    'scope_title': scope_title,
                    'dataset': sample['dataset'],
                    'model': sample['model'],
                    'views': sample['views'],
                    'seed_label': seed_label,
                    'tau': sample['tau'],
                    'metric': metric,
                    'criterion_a': ca,
                    'criterion_b': cb,
                    'value': val,
                    'std': std,
                    'std_kind': std_kind,
                    'valid_count': valid_count,
                    'count': total_images,
                })
    return matrix_rows


def sort_rows(rows, datasets, models, views_list, seeds, selection_criteria):
    """Order strictly by dataset -> model -> views -> seed -> metric -> criterion pair."""
    pairs = [pair_key(a, b) for a, b in criterion_pairs(selection_criteria)]

    def idx(seq, val):
        return seq.index(val) if val in seq else len(seq)

    return sorted(
        rows,
        key=lambda r: (
            idx(datasets, r['dataset']),
            idx(models, r['model']),
            idx(views_list, r['views']),
            idx(seeds, r['seed']) if 'seed' in r else -1,
            idx(list(METRIC_NAMES), r['metric']),
            idx(pairs, r.get('pair', pair_key(r.get('criterion_a', 'low_entropy'), r.get('criterion_b', 'low_energy')))),
        ),
    )


def sort_avg_rows(rows, datasets, models, views_list, selection_criteria):
    """Order cross-seed averages strictly by dataset -> model -> views -> metric -> criterion pair."""
    pairs = [pair_key(a, b) for a, b in criterion_pairs(selection_criteria)]

    def idx(seq, val):
        return seq.index(val) if val in seq else len(seq)

    return sorted(
        rows,
        key=lambda r: (
            idx(datasets, r['dataset']),
            idx(models, r['model']),
            idx(views_list, r['views']),
            idx(list(METRIC_NAMES), r['metric']),
            idx(pairs, r.get('pair', pair_key(r.get('criterion_a', 'low_entropy'), r.get('criterion_b', 'low_energy')))),
        ),
    )


def _fmt_pm(mean, sd, digits=4):
    if mean is None:
        return 'n/a'
    if sd is None:
        return f'{mean:.{digits}f} (SD n/a)'
    return f'{mean:.{digits}f} ± {sd:.{digits}f}'


def _render_md_matrix(criteria, matrix_rows, metric, *, digits=4):
    """Format an M x M correlation matrix as a Markdown table."""
    lookup = {(r['criterion_a'], r['criterion_b']): r for r in matrix_rows if r['metric'] == metric}
    headers = ['Selection Criterion'] + [criterion_label(c) for c in criteria]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| --- | ' + ' | '.join('---:' for _ in criteria) + ' |',
    ]
    for ca in criteria:
        cells = [f'**{criterion_label(ca)}**']
        for cb in criteria:
            cell = lookup.get((ca, cb))
            if cell is None or cell['value'] is None:
                cells.append('n/a')
            elif ca == cb:
                cells.append(f'{cell["value"]:.{digits}f}')
            elif cell['std'] is not None:
                cells.append(f'{cell["value"]:.{digits}f} ± {cell["std"]:.{digits}f}')
            else:
                cells.append(f'{cell["value"]:.{digits}f}')
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def active_reference_criteria(selection_criteria, requested=None) -> list[str]:
    """Return configured reference criteria (default low_entropy, low_energy) present in selection_criteria."""
    candidates = DEFAULT_REFERENCE_CRITERIA if requested is None else requested
    active = []
    for ref in candidates:
        if ref in selection_criteria and ref not in active:
            active.append(ref)
    return active


def extract_reference_rows(rows, selection_criteria, reference: str, *, is_average: bool = False) -> list[dict]:
    """Filter and orient pairwise rows so `reference_criterion == reference` against every other criterion."""
    if reference not in selection_criteria:
        return []
    others = [c for c in selection_criteria if c != reference]
    other_idx = {c: i for i, c in enumerate(others)}
    oriented = []
    for row in rows:
        ca = row.get('criterion_a', 'low_entropy')
        cb = row.get('criterion_b', 'low_energy')
        if ca == reference and cb in other_idx:
            other = cb
        elif cb == reference and ca in other_idx:
            other = ca
        else:
            continue
        item = {
            'dataset': row['dataset'],
            'model': row['model'],
            'views': row['views'],
        }
        if not is_average and 'seed' in row:
            item['seed'] = row['seed']
        item.update({
            'tau': row['tau'],
            'metric': row['metric'],
            'reference_criterion': reference,
            'other_criterion': other,
            'other_label': criterion_label(other),
        })
        for key, value in row.items():
            if key not in item and key not in ('criterion_a', 'criterion_b', 'pair'):
                item[key] = value
        oriented.append(item)

    datasets = list(dict.fromkeys(r['dataset'] for r in oriented))
    models = list(dict.fromkeys(r['model'] for r in oriented))
    views_list = list(dict.fromkeys(r['views'] for r in oriented))
    seeds_seen = list(dict.fromkeys(r['seed'] for r in oriented if 'seed' in r))
    oriented.sort(key=lambda r: (
        datasets.index(r['dataset']),
        models.index(r['model']),
        views_list.index(r['views']),
        seeds_seen.index(r['seed']) if 'seed' in r else -1,
        list(METRIC_NAMES).index(r['metric']) if r['metric'] in METRIC_NAMES else len(METRIC_NAMES),
        other_idx[r['other_criterion']],
    ))
    return oriented


def build_reference_plot_rows(avg_rows, selection_criteria, references, seeds) -> list[dict]:
    """Build full-precision CSV rows for `14_plot_reference_correlations.make_bundle`."""
    plot_rows = []
    seed_label = f'mean({len(seeds)} seeds)' if len(seeds) > 1 else f'seed={seeds[0]}'
    for ref in references:
        ref_rows = extract_reference_rows(avg_rows, selection_criteria, ref, is_average=True)
        for row in ref_rows:
            std = row.get('mean_seed_std')
            plot_rows.append({
                'dataset': row['dataset'],
                'model': row['model'],
                'views': row['views'],
                'seed_label': seed_label,
                'tau': row['tau'],
                'metric': row['metric'],
                'reference_criterion': ref,
                'other_criterion': row['other_criterion'],
                'value': row['mean_across_seeds'],
                'std': std,
                'std_kind': 'seed SD (ddof=1)' if std is not None else '',
                'valid_count': row['valid_counts'][0] if row.get('valid_counts') else 0,
                'count': row['image_counts'][0] if row.get('image_counts') else 0,
            })
    return plot_rows


def _render_reference_sections(
    *,
    datasets,
    models,
    views_list,
    selection_criteria,
    references,
    avg_rows,
    ref_plot_rel_prefix='../plots/reference_correlations',
    has_ref_plots=True,
    single_scope=False,
    heading_level=2,
):
    """Render dedicated tables & plot links for each reference criterion (e.g. Low Entropy, Low Energy)."""
    if not references:
        return []
    h = '#' * heading_level
    sh = '#' * (heading_level + 1)
    ssh = '#' * (heading_level + 2)
    lines = []
    multi_combo = len({(r['dataset'], r['model'], r['views']) for r in avg_rows}) >= 2
    for idx, ref in enumerate(references, 1):
        ref_lbl = criterion_label(ref)
        others = [c for c in selection_criteria if c != ref]
        ref_avg = extract_reference_rows(avg_rows, selection_criteria, ref, is_average=True)
        if not ref_avg or not others:
            continue
        lookup = {
            (r['dataset'], r['model'], r['views'], r['metric'], r['other_criterion']): r
            for r in ref_avg
        }
        lines += [
            f'{h} {ref_lbl} (`{ref}`) 与其余所有筛选准则的相关性',
            '',
        ]
        for metric in METRIC_NAMES:
            lines += [
                f'{sh} {METRIC_LABELS[metric]} (`{metric}`)',
                '',
                '| 数据集 | 模型 | views | ' + ' | '.join(criterion_label(c) for c in others) + ' |',
                '| --- | --- | ---: | ' + ' | '.join('---:' for _ in others) + ' |',
            ]
            for ds in datasets:
                for mdl in models:
                    for v in views_list:
                        if not any((ds, mdl, v, metric, oc) in lookup for oc in others):
                            continue
                        cells = [ds, mdl, str(v)]
                        for oc in others:
                            rec = lookup.get((ds, mdl, v, metric, oc))
                            cells.append(_fmt_pm(rec['mean_across_seeds'], rec['mean_seed_std']) if rec else 'n/a')
                        lines.append('| ' + ' | '.join(cells) + ' |')
            lines.append('')

        if has_ref_plots:
            lines.append(f'{sh} {ref_lbl} 专项可视化索引')
            lines.append('')
            if not single_scope and multi_combo:
                lines += [
                    f'- 跨数据集 × 模型 × views 总览热力图（全部 views）：'
                    f'Kendall $\\tau_b$ ([PNG]({ref_plot_rel_prefix}/png/vs_{ref}__overview__kendall_tau_heatmap.png) / '
                    f'[PDF]({ref_plot_rel_prefix}/pdf/vs_{ref}__overview__kendall_tau_heatmap.pdf))；'
                    f'Spearman $\\rho$ ([PNG]({ref_plot_rel_prefix}/png/vs_{ref}__overview__spearman_rho_heatmap.png) / '
                    f'[PDF]({ref_plot_rel_prefix}/pdf/vs_{ref}__overview__spearman_rho_heatmap.pdf))',
                ]
                present_views = [v for v in views_list if any(r['views'] == v for r in ref_avg)]
                if len(present_views) >= 2:
                    for v in present_views:
                        v_dm_count = len({(r['dataset'], r['model']) for r in ref_avg if r['views'] == v})
                        if v_dm_count >= 2:
                            lines.append(
                                f'- 按增广样本数细分热力图（`views={v}`）：'
                                f'Kendall $\\tau_b$ ([PNG]({ref_plot_rel_prefix}/png/vs_{ref}__views_{v}__kendall_tau_heatmap.png) / '
                                f'[PDF]({ref_plot_rel_prefix}/pdf/vs_{ref}__views_{v}__kendall_tau_heatmap.pdf))；'
                                f'Spearman $\\rho$ ([PNG]({ref_plot_rel_prefix}/png/vs_{ref}__views_{v}__spearman_rho_heatmap.png) / '
                                f'[PDF]({ref_plot_rel_prefix}/pdf/vs_{ref}__views_{v}__spearman_rho_heatmap.pdf))'
                            )
                for ds in datasets:
                    for mdl in models:
                        if not any(r['dataset'] == ds and r['model'] == mdl for r in ref_avg):
                            continue
                        slug = shared.slugify(mdl)
                        lines.append(
                            f'- `{ds}` | `{mdl}` 分组柱状对比图：'
                            f'Kendall $\\tau_b$ ([PNG]({ref_plot_rel_prefix}/png/{ds}__{slug}__vs_{ref}__kendall_tau_bar.png) / '
                            f'[PDF]({ref_plot_rel_prefix}/pdf/{ds}__{slug}__vs_{ref}__kendall_tau_bar.pdf))；'
                            f'Spearman $\\rho$ ([PNG]({ref_plot_rel_prefix}/png/{ds}__{slug}__vs_{ref}__spearman_rho_bar.png) / '
                            f'[PDF]({ref_plot_rel_prefix}/pdf/{ds}__{slug}__vs_{ref}__spearman_rho_bar.pdf))'
                        )
            else:
                lines.append(
                    f'- 柱状对比图：'
                    f'Kendall $\\tau_b$ ([PNG]({ref_plot_rel_prefix}/png/vs_{ref}__kendall_tau_bar.png) / '
                    f'[PDF]({ref_plot_rel_prefix}/pdf/vs_{ref}__kendall_tau_bar.pdf))；'
                    f'Spearman $\\rho$ ([PNG]({ref_plot_rel_prefix}/png/vs_{ref}__spearman_rho_bar.png) / '
                    f'[PDF]({ref_plot_rel_prefix}/pdf/vs_{ref}__spearman_rho_bar.pdf))'
                )
            lines.append('')
    return lines


def render_reference_correlations_markdown(
    *,
    title,
    datasets,
    models,
    views_list,
    seeds,
    selection_criteria,
    references,
    tau,
    n_values,
    mask_p_values=None,
    per_seed_rows,
    avg_rows,
    ref_plot_rel_prefix='../plots/reference_correlations',
    has_ref_plots=True,
    single_scope=False,
):
    """Build standalone Markdown report dedicated to reference criteria (Low Entropy, Low Energy) vs all others."""
    n_desc = f'{n_values}' if n_values else 'unused'
    p_vals = required_mask_p_values(selection_criteria) if mask_p_values is None else mask_p_values
    p_desc = f'{p_vals}' if p_vals else 'unused'
    lines = [
        f'# {title}',
        '',
        '## 配置与说明',
        '',
        f'- **专项基准准则 (`reference_criteria`)**：`{references}`',
        f'- **全部生效筛选准则 (`selection_criteria`)**：`{selection_criteria}`',
        f'- **总结顺序**：`数据集 (dataset)` → `模型 (model)` → `增广样本数 (views)` → `随机种子 (seed)` → `跨随机种子平均 (cross-seed average)`',
        f'- **数据集 / 模型 / views / seeds**：`{datasets}` / `{models}` / `{views_list}` / `{seeds}`（`tau = {tau:g}`，`n = {n_desc}`，`mask_p = {p_desc}`）',
        '- **统计口径**：跨随机种子表展示各 seed 均值的算术平均 ± 样本标准差（`ddof=1`）；逐 seed 明细展示有效原图均值 ± 总体标准差（`ddof=0`）。',
        '',
    ]
    lines.extend(_render_reference_sections(
        datasets=datasets,
        models=models,
        views_list=views_list,
        selection_criteria=selection_criteria,
        references=references,
        avg_rows=avg_rows,
        ref_plot_rel_prefix=ref_plot_rel_prefix,
        has_ref_plots=has_ref_plots,
        single_scope=single_scope,
        heading_level=2,
    ))
    lines += [
        '## 逐随机种子明细（先数据集 → 再模型 → 再增广样本数 → 再随机种子）',
        '',
    ]
    for ref in references:
        ref_lbl = criterion_label(ref)
        others = [c for c in selection_criteria if c != ref]
        ref_seed = extract_reference_rows(per_seed_rows, selection_criteria, ref, is_average=False)
        if not ref_seed or not others:
            continue
        lookup = {
            (r['dataset'], r['model'], r['views'], r['seed'], r['metric'], r['other_criterion']): r
            for r in ref_seed
        }
        lines += [f'### {ref_lbl} (`{ref}`) 逐随机种子明细', '']
        for metric in METRIC_NAMES:
            lines += [
                f'#### {METRIC_LABELS[metric]} (`{metric}`)',
                '',
                '| 数据集 | 模型 | views | seed | ' + ' | '.join(criterion_label(c) for c in others) + ' |',
                '| --- | --- | ---: | ---: | ' + ' | '.join('---:' for _ in others) + ' |',
            ]
            for ds in datasets:
                for mdl in models:
                    for v in views_list:
                        for s in seeds:
                            if not any((ds, mdl, v, s, metric, oc) in lookup for oc in others):
                                continue
                            cells = [ds, mdl, str(v), str(s)]
                            for oc in others:
                                rec = lookup.get((ds, mdl, v, s, metric, oc))
                                cells.append(_fmt_pm(rec['mean'], rec['std']) if rec else 'n/a')
                            lines.append('| ' + ' | '.join(cells) + ' |')
            lines.append('')
    return '\n'.join(lines)


def render_summary_markdown(
    *,
    title,
    datasets,
    models,
    views_list,
    seeds,
    selection_criteria,
    tau,
    n_values,
    mask_p_values=None,
    per_seed_rows,
    avg_rows,
    avg_matrix_rows,
    plot_rel_prefix='../plots/correlation_matrix',
    ref_plot_rel_prefix='../plots/reference_correlations',
    references=None,
    has_plots=True,
    has_ref_plots=False,
    single_scope=False,
):
    """Build structured Markdown report strictly ordered: dataset -> model -> views -> seed -> cross-seed average."""
    pairs = criterion_pairs(selection_criteria)
    compact_wide = len(pairs) <= 3
    n_desc = f'{n_values}' if n_values else 'unused'
    p_vals = required_mask_p_values(selection_criteria) if mask_p_values is None else mask_p_values
    p_desc = f'{p_vals}' if p_vals else 'unused'
    lines = [
        f'# {title}',
        '',
        '## 配置与统计口径',
        '',
        f'- **生效筛选准则（`selection_criteria`，共 {len(selection_criteria)} 项，{len(pairs)} 组两两配对）**：`{selection_criteria}`',
        f'- **总结顺序**：`数据集 (dataset)` → `模型 (model)` → `增广样本数 (views)` → `随机种子 (seed)` → `跨随机种子平均 (cross-seed average)`',
        f'- **数据集**：`{datasets}`',
        f'- **模型**：`{models}`',
        f'- **增广样本数 (`views`)**：`{views_list}`',
        f'- **随机种子 (`seeds`)**：`{seeds}`',
        (
            f'- **参数**：`tau = {tau:g}`，`n = {n_desc}`，`mask_p = {p_desc}`'
            '（多个 `n` 展开为独立的 `high/low_delta_energy_n<k>`；多个 `mask_p` 展开为独立的 `high/low_delta_energy2_p<slug>`）'
        ),
        '- **统计口径**：每张原图内按各筛选准则的偏好顺序（rank 1 = 最优先选中）计算带并列校正的 Kendall $\\tau_b$ 与 Spearman $\\rho$；单 seed 内为有效原图均值与总体标准差（`ddof=0`）；跨随机种子平均为各 seed 均值的算术平均与样本标准差（`ddof=1`，单 seed 为 `n/a`）。',
        '',
    ]

    # Section 1: Overview cross-seed average table
    lines += [
        '## 1. 跨随机种子平均结果总览（按 数据集 → 模型 → 增广样本数 排序）',
        '',
    ]
    avg_lookup = {
        (r['dataset'], r['model'], r['views'], r['metric'], r['criterion_a'], r['criterion_b']): r
        for r in avg_rows
    }
    if compact_wide:
        header_cols = ['数据集', '模型', 'views', 'seeds', '有效/总原图数']
        for ca, cb in pairs:
            lbl = f'{criterion_label(ca)} vs {criterion_label(cb)}'
            header_cols += [f'{lbl} (Kendall τ_b)', f'{lbl} (Spearman ρ)']
        lines.append('| ' + ' | '.join(header_cols) + ' |')
        lines.append('| --- | --- | ---: | --- | ---: | ' + ' | '.join('---:' for _ in range(2 * len(pairs))) + ' |')
        for ds in datasets:
            for mdl in models:
                for v in views_list:
                    sample_avg = next(
                        (avg_lookup.get((ds, mdl, v, 'kendall_tau', ca, cb)) for ca, cb in pairs
                         if (ds, mdl, v, 'kendall_tau', ca, cb) in avg_lookup),
                        None,
                    )
                    if sample_avg is None:
                        continue
                    row_cells = [
                        ds, mdl, str(v), str(sample_avg['seeds']),
                        f"{sample_avg['valid_counts'][0]:,} / {sample_avg['image_counts'][0]:,}",
                    ]
                    for ca, cb in pairs:
                        kt = avg_lookup.get((ds, mdl, v, 'kendall_tau', ca, cb))
                        sr = avg_lookup.get((ds, mdl, v, 'spearman_rho', ca, cb))
                        row_cells.append(_fmt_pm(kt['mean_across_seeds'], kt['mean_seed_std']) if kt else 'n/a')
                        row_cells.append(_fmt_pm(sr['mean_across_seeds'], sr['mean_seed_std']) if sr else 'n/a')
                    lines.append('| ' + ' | '.join(row_cells) + ' |')
    else:
        lines += [
            '| 数据集 | 模型 | views | seeds | 有效/总原图数 | 筛选准则配对 | Kendall τ_b (跨 seed 均值 ± SD) | Spearman ρ (跨 seed 均值 ± SD) |',
            '| --- | --- | ---: | --- | ---: | --- | ---: | ---: |',
        ]
        for ds in datasets:
            for mdl in models:
                for v in views_list:
                    for ca, cb in pairs:
                        kt = avg_lookup.get((ds, mdl, v, 'kendall_tau', ca, cb))
                        sr = avg_lookup.get((ds, mdl, v, 'spearman_rho', ca, cb))
                        if not kt and not sr:
                            continue
                        ref = kt or sr
                        lbl = f'{criterion_label(ca)} vs {criterion_label(cb)}'
                        lines.append(
                            f'| {ds} | {mdl} | {v} | {ref["seeds"]} | '
                            f'{ref["valid_counts"][0]:,} / {ref["image_counts"][0]:,} | {lbl} | '
                            f'{_fmt_pm(kt["mean_across_seeds"], kt["mean_seed_std"]) if kt else "n/a"} | '
                            f'{_fmt_pm(sr["mean_across_seeds"], sr["mean_seed_std"]) if sr else "n/a"} |'
                        )
    lines.append('')

    if has_plots and not single_scope and len({(r['dataset'], r['model'], r['views']) for r in avg_rows}) >= 2:
        lines += [
            '### 全局跨随机种子平均热力相关总览图',
            '',
            f'- Kendall $\\tau_b$ 总览热力图：[overview__kendall_tau_correlation_matrix.png]({plot_rel_prefix}/png/overview__kendall_tau_correlation_matrix.png) / [PDF]({plot_rel_prefix}/pdf/overview__kendall_tau_correlation_matrix.pdf)',
            f'- Spearman $\\rho$ 总览热力图：[overview__spearman_rho_correlation_matrix.png]({plot_rel_prefix}/png/overview__spearman_rho_correlation_matrix.png) / [PDF]({plot_rel_prefix}/pdf/overview__spearman_rho_correlation_matrix.pdf)',
            '',
        ]

    # Section 2: Dedicated Reference-Criterion Comparisons (Low Entropy & Low Energy vs all other criteria)
    active_refs = active_reference_criteria(selection_criteria, references)
    if active_refs:
        lines += [
            '## 2. 基准筛选准则专项对比（Low Entropy / Low Energy 与其余全部筛选准则）',
            '',
            '- 专项完整报告（含逐 seed 明细）：[reference_correlations.md](reference_correlations.md)',
            '',
        ]
        lines.extend(_render_reference_sections(
            datasets=datasets,
            models=models,
            views_list=views_list,
            selection_criteria=selection_criteria,
            references=active_refs,
            avg_rows=avg_rows,
            ref_plot_rel_prefix=ref_plot_rel_prefix,
            has_ref_plots=has_ref_plots,
            single_scope=single_scope,
            heading_level=3,
        ))

    detail_sec = 3 if active_refs else 2
    # Hierarchical details (dataset -> model -> views -> seed -> cross-seed average)
    lines += [
        f'## {detail_sec}. 分层详细结果（先数据集 → 再模型 → 再增广样本数 → 再随机种子 → 最后跨种子平均）',
        '',
    ]
    seed_lookup = {
        (r['dataset'], r['model'], r['views'], r['seed'], r['metric'], r['criterion_a'], r['criterion_b']): r
        for r in per_seed_rows
    }
    avg_mat_by_scope = {}
    for row in avg_matrix_rows:
        avg_mat_by_scope.setdefault((row['dataset'], row['model'], row['views']), []).append(row)

    for ds in datasets:
        if not any(r['dataset'] == ds for r in per_seed_rows):
            continue
        lines += [f'### Dataset: `{ds}`', '']
        for mdl in models:
            if not any(r['dataset'] == ds and r['model'] == mdl for r in per_seed_rows):
                continue
            lines += [f'#### Model: `{mdl}`', '']
            for v in views_list:
                if not any(r['dataset'] == ds and r['model'] == mdl and r['views'] == v for r in per_seed_rows):
                    continue
                lines += [f'##### Views = `{v}`', '']

                # Per-seed table
                lines.append('**逐随机种子结果（`mean ± img_SD`，`ddof=0`）**')
                lines.append('')
                if compact_wide:
                    seed_headers = ['Seed', '有效/总原图数']
                    for ca, cb in pairs:
                        lbl = f'{criterion_label(ca)} vs {criterion_label(cb)}'
                        seed_headers += [f'{lbl} (Kendall τ_b)', f'{lbl} (Spearman ρ)']
                    lines.append('| ' + ' | '.join(seed_headers) + ' |')
                    lines.append('| ---: | ---: | ' + ' | '.join('---:' for _ in range(2 * len(pairs))) + ' |')
                    for s in seeds:
                        sample_s = next(
                            (seed_lookup.get((ds, mdl, v, s, 'kendall_tau', ca, cb)) for ca, cb in pairs
                             if (ds, mdl, v, s, 'kendall_tau', ca, cb) in seed_lookup),
                            None,
                        )
                        if sample_s is None:
                            continue
                        s_cells = [str(s), f"{sample_s['valid_count']:,} / {sample_s['count']:,}"]
                        for ca, cb in pairs:
                            kt = seed_lookup.get((ds, mdl, v, s, 'kendall_tau', ca, cb))
                            sr = seed_lookup.get((ds, mdl, v, s, 'spearman_rho', ca, cb))
                            s_cells.append(_fmt_pm(kt['mean'], kt['std']) if kt else 'n/a')
                            s_cells.append(_fmt_pm(sr['mean'], sr['std']) if sr else 'n/a')
                        lines.append('| ' + ' | '.join(s_cells) + ' |')
                else:
                    lines += [
                        '| Seed | 有效/总原图数 | 筛选准则配对 | Kendall τ_b (mean ± img_SD) | Spearman ρ (mean ± img_SD) |',
                        '| ---: | ---: | --- | ---: | ---: |',
                    ]
                    for s in seeds:
                        for ca, cb in pairs:
                            kt = seed_lookup.get((ds, mdl, v, s, 'kendall_tau', ca, cb))
                            sr = seed_lookup.get((ds, mdl, v, s, 'spearman_rho', ca, cb))
                            if not kt and not sr:
                                continue
                            ref = kt or sr
                            lbl = f'{criterion_label(ca)} vs {criterion_label(cb)}'
                            lines.append(
                                f'| {s} | {ref["valid_count"]:,} / {ref["count"]:,} | {lbl} | '
                                f'{_fmt_pm(kt["mean"], kt["std"]) if kt else "n/a"} | '
                                f'{_fmt_pm(sr["mean"], sr["std"]) if sr else "n/a"} |'
                            )
                lines.append('')

                # Cross-seed average tables & matrices
                lines.append(f'**跨随机种子平均结果（`seeds = {seeds}`，`Mean ± Seed SD (ddof=1)`）**')
                lines.append('')
                lines += [
                    '| 筛选准则配对 | Kendall τ_b (跨 seed 均值 ± SD) | Kendall τ_b 图间 SD | Spearman ρ (跨 seed 均值 ± SD) | Spearman ρ 图间 SD |',
                    '| --- | ---: | ---: | ---: | ---: |',
                ]
                for ca, cb in pairs:
                    kt = avg_lookup.get((ds, mdl, v, 'kendall_tau', ca, cb))
                    sr = avg_lookup.get((ds, mdl, v, 'spearman_rho', ca, cb))
                    lbl = f'{criterion_label(ca)} vs {criterion_label(cb)}'
                    lines.append(
                        f'| {lbl} | '
                        f'{_fmt_pm(kt["mean_across_seeds"], kt["mean_seed_std"]) if kt else "n/a"} | '
                        f'{_fmt_pm(kt["std_across_seeds"], kt["std_seed_std"]) if kt else "n/a"} | '
                        f'{_fmt_pm(sr["mean_across_seeds"], sr["mean_seed_std"]) if sr else "n/a"} | '
                        f'{_fmt_pm(sr["std_across_seeds"], sr["std_seed_std"]) if sr else "n/a"} |'
                    )
                lines.append('')

                scope_mat = avg_mat_by_scope.get((ds, mdl, v), [])
                if scope_mat:
                    lines.append('**Kendall $\\tau_b$ 跨种子平均相关矩阵**')
                    lines.append('')
                    lines.extend(_render_md_matrix(selection_criteria, scope_mat, 'kendall_tau'))
                    lines.append('')
                    lines.append('**Spearman $\\rho$ 跨种子平均相关矩阵**')
                    lines.append('')
                    lines.extend(_render_md_matrix(selection_criteria, scope_mat, 'spearman_rho'))
                    lines.append('')

                if has_plots:
                    scope_id = f'{ds}__{shared.slugify(mdl)}__views_{v}'
                    kt_stem = 'kendall_tau_correlation_matrix' if single_scope else f'{scope_id}__kendall_tau_correlation_matrix'
                    sr_stem = 'spearman_rho_correlation_matrix' if single_scope else f'{scope_id}__spearman_rho_correlation_matrix'
                    lines += [
                        f'- 热力相关图（Rounded-Porcelain-Tile）：'
                        f'Kendall $\\tau_b$ ([PNG]({plot_rel_prefix}/png/{kt_stem}.png) / [PDF]({plot_rel_prefix}/pdf/{kt_stem}.pdf))；'
                        f'Spearman $\\rho$ ([PNG]({plot_rel_prefix}/png/{sr_stem}.png) / [PDF]({plot_rel_prefix}/pdf/{sr_stem}.pdf))',
                        '',
                    ]

    return '\n'.join(lines)


def write_tables(root, name, rows):
    export_rows(Path(root) / 'metrics' / name, rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/evaluation/14_entropy_energy_rank_correlation.yaml')
    lists = {
        'datasets': str,
        'models': str,
        'devices': str,
        'seeds': int,
        'views': int,
        'selection_criteria': str,
        'reference_criteria': str,
        'n': int,
        'mask_p': float,
    }
    integers = ('resolution', 'inference_batch_size', 'num_workers', 'print_frequency', 'limit')
    for key in DEFAULTS:
        flag = '--' + key.replace('_', '-')
        if key == 'plot':
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif key in lists:
            parser.add_argument(flag, nargs='+', type=lists[key])
        else:
            parser.add_argument(flag, type=int if key in integers else float if key == 'tau' else str)
    cli = vars(parser.parse_args(argv))
    source = shared.resolve_project_path(cli.pop('config'))
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) - set(DEFAULTS):
        parser.error('Config must be a mapping containing only supported keys')
    plot_override = cli.pop('plot')
    values = {**DEFAULTS, **config, **{k: v for k, v in cli.items() if v is not None}}
    # Allow scalar int `n: 3` and scalar float `mask_p: 0.1` as well as lists in YAML.
    try:
        values['n'] = normalize_n_values(values['n'])
        values['mask_p'] = normalize_mask_p_values(values['mask_p'])
    except ValueError as error:
        parser.error(str(error))
    for key, kind in lists.items():
        items = values[key]
        if key == 'reference_criteria' and items == []:
            continue
        if (not isinstance(items, list) or not items or any(type(x) is not kind for x in items) or
                len(set(items)) != len(items)):
            parser.error(f'{key} must be a nonempty list of distinct {kind.__name__} values')
    try:
        values['configured_selection_criteria'] = list(values['selection_criteria'])
        values['selection_criteria'] = resolve_selection_criteria(
            values['selection_criteria'],
            n=values['n'],
            mask_p=values['mask_p'],
        )
        for ref in values['reference_criteria']:
            parse_criterion(ref)
    except ValueError as error:
        parser.error(str(error))
    for key, allowed in (('datasets', shared.DATASET_NAMES), ('models', shared.MODEL_FILES)):
        if any(x not in allowed for x in values[key]):
            parser.error(f'Unsupported {key}; choose from {list(allowed)}')
    if any(not 0 <= x < 2**32 for x in values['seeds']):
        parser.error('seeds must be integers in [0, 2**32)')
    if any(x < 2 for x in values['views']):
        parser.error('views includes the original and must contain integers >= 2')
    for key in integers:
        x = values[key]
        if key == 'limit' and x is None:
            continue
        if type(x) is not int or x < (0 if key == 'num_workers' else 1):
            parser.error(f'Invalid {key}')
    tau = values['tau']
    if type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        parser.error('tau must be finite and positive')
    if not isinstance(values['prompt_init'], str) or not values['prompt_init'].strip():
        parser.error('prompt_init must be a nonempty string')
    for key in ('data_root', 'class_index', 'class_names', 'model_root', 'output_root'):
        if not isinstance(values[key], str) or not values[key]:
            parser.error(f'{key} must be a nonempty path string')
        values[key] = shared.resolve_project_path(values[key])
    required = [values['class_index'], values['class_names']]
    required += [values['model_root'] / shared.MODEL_FILES[m] for m in values['models']]
    required += [values['data_root'] / d for d in values['datasets']]
    if any(not p.exists() for p in required):
        parser.error(f'Missing inputs: {[str(p) for p in required if not p.exists()]}')
    devices = []
    for name in values['devices']:
        shared.validate_device(name)
        device = torch.device(name)
        if device.type not in ('cpu', 'cuda'):
            parser.error('Only cpu and cuda devices are supported')
        devices.append('cpu' if device.type == 'cpu' else f'cuda:{device.index or 0}')
    if len(set(devices)) != len(devices):
        parser.error('Duplicate device aliases')
    values['devices'] = devices
    plot = values['plot']
    if not isinstance(plot, dict) or set(plot) - {'enabled', 'config', 'matrix_config', 'reference_config'}:
        parser.error('plot accepts only enabled, config, matrix_config, and reference_config')
    plot = {**DEFAULTS['plot'], **plot}
    if plot_override is not None:
        plot['enabled'] = plot_override
    if (type(plot['enabled']) is not bool or not isinstance(plot['config'], str) or
            not isinstance(plot['matrix_config'], str) or not isinstance(plot['reference_config'], str)):
        parser.error('plot.enabled must be boolean and plot config fields must be path strings')
    plot['config'] = shared.resolve_project_path(plot['config'])
    plot['matrix_config'] = shared.resolve_project_path(plot['matrix_config'])
    plot['reference_config'] = shared.resolve_project_path(plot['reference_config'])
    if plot['enabled']:
        plots.load_config(plot['config'])
        matrix_plots.load_config(plot['matrix_config'])
        reference_plots.load_config(plot['reference_config'])
    values['plot'] = plot
    parent = values['output_root']
    for key in ('idea', 'run_name'):
        values[key] = shared.safe_component(values[key], key)
    if values['idea']:
        parent /= 'idea_' + values['idea']
    values['output_root'] = parent / ('run_' + (values['run_name'] or datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    return argparse.Namespace(**values), source


def build_tasks(args):
    """Build task list strictly ordered: dataset -> model -> views -> seed."""
    tasks = []
    n_list = normalize_n_values(getattr(args, 'n', DEFAULTS['n']))
    mask_p_list = normalize_mask_p_values(getattr(args, 'mask_p', DEFAULTS['mask_p']))
    criteria = resolve_selection_criteria(
        getattr(args, 'selection_criteria', DEFAULT_SELECTION_CRITERIA),
        n=n_list,
        mask_p=mask_p_list,
    )
    for dataset, model, views, seed in product(args.datasets, args.models, args.views, args.seeds):
        root = args.output_root / dataset / shared.slugify(model) / f'views_{views}' / f'seed_{seed}'
        tasks.append(dict(
            args={
                **shared.json_ready(vars(args)),
                'views': views,
                'selection_criteria': criteria,
                'n': n_list,
                'mask_p': mask_p_list,
            },
            dataset=dataset,
            model=model,
            views=views,
            seed=seed,
            tau=args.tau,
            n=n_list,
            mask_p=mask_p_list,
            selection_criteria=criteria,
            task_root=str(root),
        ))
    return tasks


def seed_worker(_):
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def evaluate_task(spec):
    args = argparse.Namespace(**spec['args'])
    n_list = normalize_n_values(spec.get('n', getattr(args, 'n', DEFAULTS['n'])))
    mask_p_list = normalize_mask_p_values(spec.get('mask_p', getattr(args, 'mask_p', DEFAULTS['mask_p'])))
    criteria = resolve_selection_criteria(
        spec.get('selection_criteria', getattr(args, 'selection_criteria', DEFAULT_SELECTION_CRITERIA)),
        n=n_list,
        mask_p=mask_p_list,
    )
    req_ns = required_n_values(criteria)
    req_ps = required_mask_p_values(criteria)
    root, device = Path(spec['task_root']), torch.device(spec['runtime_device'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    shared.set_seed(spec['seed'])
    np.random.seed(spec['seed'])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import clip
    full = shared.IdentifiedVariantDataset(
        Path(args.data_root) / spec['dataset'], spec['dataset'],
        shared.load_class_index(Path(args.class_index)), shared.TPTTransform(args.resolution, spec['views'], True),
    )
    candidates = shared.candidate_class_indices(full, spec['dataset'])
    if req_ns and max(req_ns) > len(candidates):
        raise ValueError(f'n={max(req_ns)} exceeds candidate class count {len(candidates)} for {spec["dataset"]}')
    names = shared.load_class_names(Path(args.class_names))
    dataset = full if args.limit is None else Subset(full, range(min(args.limit, len(full))))
    model, _ = clip.load(str(Path(args.model_root) / shared.MODEL_FILES[spec['model']]), device=device, jit=False)
    model.float().eval().requires_grad_(False)
    if int(model.visual.input_resolution) != args.resolution:
        raise ValueError('resolution does not match model')
    prompt = args.prompt_init.replace('_', ' ').strip()
    tokens = clip.tokenize([f'{prompt} {names[i]}.' for i in candidates]).to(device)
    with torch.inference_mode():
        text = model.encode_text(tokens).float()
        text /= text.norm(dim=-1, keepdim=True)
        scale = model.logit_scale.exp()
    kwargs = dict(
        batch_size=1, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == 'cuda', persistent_workers=bool(args.num_workers),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(spec['seed']),
    )
    if args.num_workers:
        kwargs['multiprocessing_context'] = 'spawn'
    loader = DataLoader(dataset, **kwargs)
    identity = {k: spec[k] for k in IDENTITY}
    sample_records = []
    diagonal_valid_counts = {c: 0 for c in criteria}
    num_images = 0
    started = time.perf_counter()
    progress.report_progress(0, len(dataset), started, 'computing')
    path = writable(root / 'predictions' / 'view_metrics.jsonl')
    with path.open('w', encoding='utf-8', buffering=1) as stream:
        for index, (view_list, _, sample_ids) in enumerate(loader):
            views = (
                view_list.squeeze(0)
                if torch.is_tensor(view_list) and view_list.ndim == 5 and view_list.shape[0] == 1
                else view_list if torch.is_tensor(view_list)
                else torch.cat(list(view_list))
            )
            chunks = []
            img_chunks = [] if req_ps else None
            with torch.inference_mode():
                for batch in views.split(args.inference_batch_size):
                    image = model.encode_image(batch.to(device, non_blocking=(device.type == 'cuda'))).float()
                    image /= image.norm(dim=-1, keepdim=True)
                    chunks.append((scale * image @ text.T).cpu())
                    if img_chunks is not None:
                        img_chunks.append(image.cpu())
            measured = compute_view_rankings(
                torch.cat(chunks),
                args.tau,
                selection_criteria=criteria,
                n=n_list,
                mask_p=mask_p_list,
                image_features=torch.cat(img_chunks) if img_chunks is not None else None,
                text_features=text.cpu() if img_chunks is not None else None,
                logit_scale_exp=scale.item(),
            )
            num_images += 1
            for c, ok in measured['diagonal_valid'].items():
                if ok:
                    diagonal_valid_counts[c] += 1
            sample = {**identity, 'sample_index': index, 'sample_id': sample_ids[0]}
            for entry in measured['pairwise']:
                sample_records.append({**sample, **entry})
            stream.write(json.dumps({**sample, 'original_view_index': 0, **measured}, allow_nan=False) + '\n')
            progress.report_progress(
                index + 1, len(dataset), started,
                'saving' if index + 1 == len(dataset) else 'computing',
            )
    if not num_images:
        raise ValueError('No samples processed')

    write_tables(root, 'sample_scores', sample_records)
    rows = [{**identity, **row} for row in summarize(sample_records, selection_criteria=criteria)]
    write_tables(root, 'results', rows)

    scope_id = f"{spec['dataset']}__{shared.slugify(spec['model'])}__views_{spec['views']}__seed_{spec['seed']}"
    scope_title = f"{spec['dataset']} | {spec['model']} | views={spec['views']} | seed={spec['seed']}"
    task_matrix_rows = build_matrix_rows(
        rows, criteria, is_average=False,
        scope_id=scope_id, scope_title=scope_title,
        seed_label=f"seed={spec['seed']}",
        diagonal_valid_counts=diagonal_valid_counts,
    )
    write_tables(root, 'matrix', task_matrix_rows)

    result = {
        **identity,
        'n_values': req_ns,
        'mask_p_values': req_ps,
        'selection_criteria': criteria,
        'samples': num_images,
        'diagonal_valid_counts': diagonal_valid_counts,
        'task_root': str(root),
        'device': spec['device'],
        'candidate_class_indices': candidates,
        'logit_scale': scale.item(),
        'elapsed_minutes': (time.perf_counter() - started) / 60,
        'statistics': rows,
    }
    shared.atomic_write_json(artifact_path(root / 'task_result.json'), result)

    def plot():
        hist_title = f"{spec['dataset']} | {spec['model']} | views={spec['views']} | seed {spec['seed']}\ntau={args.tau:g}"
        plots.make_bundle(
            root / 'metrics/sample_scores.csv',
            Path(args.plot['config']),
            root / 'plots/distributions',
            hist_title,
        )
        matrix_plots.make_bundle(
            task_matrix_rows,
            root / 'plots/correlation_matrix',
            title=f"{scope_title} (tau={args.tau:g})",
            source=str((root / 'metrics/matrix.csv').resolve()),
            config_path=Path(args.plot['matrix_config']),
        )

    complete_task_outputs(root, plot if args.plot['enabled'] else None)
    return result


def write_summaries(run, specs, rows, seeds, *, args=None, refresh_matrix_plots=True):
    """Only called after every task completed successfully; strictly ordered dataset -> model -> views -> seed."""
    datasets = list(args.datasets) if args is not None else list(dict.fromkeys(r['dataset'] for r in rows))
    models = list(args.models) if args is not None else list(dict.fromkeys(r['model'] for r in rows))
    views_list = list(args.views) if args is not None else list(dict.fromkeys(r['views'] for r in rows))
    if args is not None:
        n_list = normalize_n_values(getattr(args, 'n', DEFAULTS['n']))
        mask_p_list = normalize_mask_p_values(getattr(args, 'mask_p', DEFAULTS['mask_p']))
        criteria = resolve_selection_criteria(
            getattr(args, 'selection_criteria', DEFAULT_SELECTION_CRITERIA),
            n=n_list,
            mask_p=mask_p_list,
        )
        requested_refs = getattr(args, 'reference_criteria', DEFAULT_REFERENCE_CRITERIA)
    else:
        criteria = list(dict.fromkeys(
            c for r in rows for c in (r.get('criterion_a', 'low_entropy'), r.get('criterion_b', 'low_energy'))
        ))
        requested_refs = DEFAULT_REFERENCE_CRITERIA
    references = active_reference_criteria(criteria, requested_refs)
    req_ns = required_n_values(criteria)
    tau = float(getattr(args, 'tau', rows[0]['tau'])) if rows else 1.0
    plot_enabled = bool(args.plot['enabled']) if args is not None and isinstance(getattr(args, 'plot', None), dict) else False
    matrix_cfg = Path(args.plot['matrix_config']) if plot_enabled and args.plot.get('matrix_config') else None
    ref_cfg_raw = args.plot.get('reference_config') if plot_enabled and isinstance(getattr(args, 'plot', None), dict) else None
    ref_cfg = Path(ref_cfg_raw) if ref_cfg_raw else (ROOT / 'configs/visualization/14_reference_correlations.yaml')

    ordered_rows = sort_rows(rows, datasets, models, views_list, seeds, criteria)
    averages = sort_avg_rows(average_seeds(ordered_rows, seeds), datasets, models, views_list, criteria)

    all_seed_matrix_rows = []
    all_avg_matrix_rows = []
    for ds in datasets:
        for mdl in models:
            for v in views_list:
                combo_avg = [r for r in averages if r['dataset'] == ds and r['model'] == mdl and r['views'] == v]
                if not combo_avg:
                    continue
                for s in seeds:
                    s_rows = [r for r in ordered_rows if r['dataset'] == ds and r['model'] == mdl and r['views'] == v and r['seed'] == s]
                    if s_rows:
                        s_id = f'{ds}__{shared.slugify(mdl)}__views_{v}__seed_{s}'
                        s_title = f'{ds} | {mdl} | views={v} | seed={s}'
                        all_seed_matrix_rows.extend(build_matrix_rows(
                            s_rows, criteria, is_average=False,
                            scope_id=s_id, scope_title=s_title, seed_label=f'seed={s}',
                        ))
                c_id = f'{ds}__{shared.slugify(mdl)}__views_{v}'
                c_title = f'{ds} | {mdl} | views={v} | mean over {len(seeds)} seeds (tau={tau:g})'
                all_avg_matrix_rows.extend(build_matrix_rows(
                    combo_avg, criteria, is_average=True,
                    scope_id=c_id, scope_title=c_title,
                    seed_label=f'mean({len(seeds)} seeds)',
                ))

    write_tables(run / 'summary', 'results', ordered_rows)
    write_tables(run / 'summary', 'average_results', averages)
    write_tables(run / 'summary', 'matrix_results', all_seed_matrix_rows)
    write_tables(run / 'summary', 'average_matrix_results', all_avg_matrix_rows)

    for ref in references:
        ref_seed_rows = extract_reference_rows(ordered_rows, criteria, ref, is_average=False)
        ref_avg_rows = extract_reference_rows(averages, criteria, ref, is_average=True)
        write_tables(run / 'summary', f'vs_{ref}_results', ref_seed_rows)
        write_tables(run / 'summary', f'vs_{ref}_average_results', ref_avg_rows)

    if plot_enabled and refresh_matrix_plots and all_avg_matrix_rows:
        matrix_plots.make_bundle(
            all_avg_matrix_rows,
            run / 'summary/plots/correlation_matrix',
            overview_title='Cross-Seed Mean Rank Correlation Matrix (Dataset × Model × Views)',
            source=str((run / 'summary/metrics/average_matrix_results.csv').resolve()),
            config_path=matrix_cfg,
        )

    all_ref_plot_rows = build_reference_plot_rows(averages, criteria, references, seeds) if references else []
    has_ref_plots = False
    if plot_enabled and all_ref_plot_rows:
        reference_plots.make_bundle(
            all_ref_plot_rows,
            run / 'summary/plots/reference_correlations',
            source=str((run / 'summary/metrics/average_results.csv').resolve()),
            config_path=ref_cfg if ref_cfg.is_file() else None,
        )
        has_ref_plots = True

    has_mat_plots = bool(all_avg_matrix_rows and (
        (plot_enabled and refresh_matrix_plots) or (run / 'summary/plots/correlation_matrix/png').is_dir()
    ))
    single_run_scope = len({(r['dataset'], r['model'], r['views']) for r in averages}) == 1
    writable(run / 'summary/reports/summary.md').write_text(
        render_summary_markdown(
            title='实验 14：多视图筛选准则排序相关性汇总报告',
            datasets=datasets,
            models=models,
            views_list=views_list,
            seeds=seeds,
            selection_criteria=criteria,
            tau=tau,
            n_values=req_ns,
            per_seed_rows=ordered_rows,
            avg_rows=averages,
            avg_matrix_rows=all_avg_matrix_rows,
            plot_rel_prefix='../plots/correlation_matrix',
            ref_plot_rel_prefix='../plots/reference_correlations',
            references=references,
            has_plots=has_mat_plots,
            has_ref_plots=has_ref_plots,
            single_scope=single_run_scope,
        ) + '\n',
        encoding='utf-8',
    )
    if references:
        writable(run / 'summary/reports/reference_correlations.md').write_text(
            render_reference_correlations_markdown(
                title='实验 14 专项报告：Low Entropy / Low Energy 与其余全部筛选准则的相关性',
                datasets=datasets,
                models=models,
                views_list=views_list,
                seeds=seeds,
                selection_criteria=criteria,
                references=references,
                tau=tau,
                n_values=req_ns,
                per_seed_rows=ordered_rows,
                avg_rows=averages,
                ref_plot_rel_prefix='../plots/reference_correlations',
                has_ref_plots=has_ref_plots,
                single_scope=single_run_scope,
            ) + '\n',
            encoding='utf-8',
        )

    roots = {
        (s['dataset'], s['model'], s['views'], s['seed'], s['tau']): Path(s['task_root']).parent
        for s in specs
    }
    grouped = {}
    for row in ordered_rows:
        key = (row['dataset'], row['model'], row['views'], row['seed'], row['tau'])
        combination = roots[key]
        grouped.setdefault(combination, []).append(row)

    for combination, subset in sorted(grouped.items()):
        sub_ordered = sort_rows(subset, datasets, models, views_list, seeds, criteria)
        sub_avg = sort_avg_rows(average_seeds(sub_ordered, seeds), datasets, models, views_list, criteria)
        ds = sub_avg[0]['dataset']
        mdl = sub_avg[0]['model']
        v = sub_avg[0]['views']
        c_id = f'{ds}__{shared.slugify(mdl)}__views_{v}'
        c_title = f'{ds} | {mdl} | views={v} | mean over {len(seeds)} seeds (tau={tau:g})'
        sub_mat = build_matrix_rows(
            sub_avg, criteria, is_average=True,
            scope_id=c_id, scope_title=c_title,
            seed_label=f'mean({len(seeds)} seeds)',
        )
        write_tables(Path(combination) / 'summary', 'results', sub_ordered)
        write_tables(Path(combination) / 'summary', 'average_results', sub_avg)
        write_tables(Path(combination) / 'summary', 'average_matrix', sub_mat)
        for ref in references:
            write_tables(Path(combination) / 'summary', f'vs_{ref}_results',
                         extract_reference_rows(sub_ordered, criteria, ref, is_average=False))
            write_tables(Path(combination) / 'summary', f'vs_{ref}_average_results',
                         extract_reference_rows(sub_avg, criteria, ref, is_average=True))

        if plot_enabled and refresh_matrix_plots and sub_mat:
            matrix_plots.make_bundle(
                sub_mat,
                Path(combination) / 'summary/plots/correlation_matrix',
                title=c_title,
                source=str((Path(combination) / 'summary/metrics/average_matrix.csv').resolve()),
                config_path=matrix_cfg,
            )
        sub_ref_plot_rows = build_reference_plot_rows(sub_avg, criteria, references, seeds) if references else []
        sub_has_ref_plots = False
        if plot_enabled and sub_ref_plot_rows:
            reference_plots.make_bundle(
                sub_ref_plot_rows,
                Path(combination) / 'summary/plots/reference_correlations',
                title=c_title,
                source=str((Path(combination) / 'summary/metrics/average_results.csv').resolve()),
                config_path=ref_cfg if ref_cfg.is_file() else None,
            )
            sub_has_ref_plots = True

        sub_has_mat_plots = bool(sub_mat and (
            (plot_enabled and refresh_matrix_plots) or (Path(combination) / 'summary/plots/correlation_matrix/png').is_dir()
        ))
        writable(Path(combination) / 'summary/reports/summary.md').write_text(
            render_summary_markdown(
                title=f'实验 14 组合汇总：{ds} | {mdl} | views={v}',
                datasets=[ds],
                models=[mdl],
                views_list=[v],
                seeds=seeds,
                selection_criteria=criteria,
                tau=tau,
                n_values=req_ns,
                per_seed_rows=sub_ordered,
                avg_rows=sub_avg,
                avg_matrix_rows=sub_mat,
                plot_rel_prefix='../plots/correlation_matrix',
                ref_plot_rel_prefix='../plots/reference_correlations',
                references=references,
                has_plots=sub_has_mat_plots,
                has_ref_plots=sub_has_ref_plots,
                single_scope=True,
            ) + '\n',
            encoding='utf-8',
        )
        if references:
            writable(Path(combination) / 'summary/reports/reference_correlations.md').write_text(
                render_reference_correlations_markdown(
                    title=f'实验 14 组合专项报告：{ds} | {mdl} | views={v}',
                    datasets=[ds],
                    models=[mdl],
                    views_list=[v],
                    seeds=seeds,
                    selection_criteria=criteria,
                    references=references,
                    tau=tau,
                    n_values=req_ns,
                    per_seed_rows=sub_ordered,
                    avg_rows=sub_avg,
                    ref_plot_rel_prefix='../plots/reference_correlations',
                    has_ref_plots=sub_has_ref_plots,
                    single_scope=True,
                ) + '\n',
                encoding='utf-8',
            )


def refresh_summaries(run_dir, *, reference_criteria=None, reference_config=None,
                      plot_enabled=True, refresh_matrix_plots=False):
    """Refresh summaries, reference reports, and plots for a completed run without rerunning inference."""
    run = Path(run_dir).resolve()
    if not artifact_path(run / 'COMPLETED.json').is_file():
        raise FileNotFoundError(f'Completed run marker missing in {run}; use 14_summarize_partial_rank_correlation.py for partial runs')
    config_file = artifact_path(run / 'resolved_config.yaml')
    plan_file = artifact_path(run / 'task_plan.json')
    results_file = run / 'summary/metrics/results.json'
    if not config_file.is_file() or not plan_file.is_file() or not results_file.is_file():
        raise FileNotFoundError(f'Missing resolved_config.yaml, task_plan.json, or summary/metrics/results.json in {run}')

    cfg = yaml.safe_load(config_file.read_text(encoding='utf-8'))
    raw_specs = json.loads(plan_file.read_text(encoding='utf-8'))
    rows = json.loads(results_file.read_text(encoding='utf-8'))

    configured_root = Path(cfg['output_root'])
    specs = []
    for s in raw_specs:
        try:
            rel = Path(s['task_root']).relative_to(configured_root)
            resolved_task = run / rel
        except ValueError:
            resolved_task = Path(s['task_root'])
        specs.append({**s, 'task_root': str(resolved_task)})

    ref_cfg_path = (
        shared.resolve_project_path(reference_config) if reference_config is not None
        else (artifact_path(run / 'reference_plot_config.yaml')
              if artifact_path(run / 'reference_plot_config.yaml').is_file()
              else ROOT / 'configs/visualization/14_reference_correlations.yaml')
    )
    if plot_enabled:
        reference_plots.load_config(ref_cfg_path)
        ref_dest = artifact_path(run / 'reference_plot_config.yaml')
        if ref_cfg_path.resolve() != ref_dest.resolve():
            shutil.copy2(ref_cfg_path, writable(ref_dest))
            ref_cfg_path = ref_dest

    mat_cfg_path = (
        artifact_path(run / 'matrix_plot_config.yaml')
        if artifact_path(run / 'matrix_plot_config.yaml').is_file()
        else ROOT / 'configs/visualization/14_correlation_matrix.yaml'
    )
    ref_list = list(DEFAULT_REFERENCE_CRITERIA) if reference_criteria is None else list(reference_criteria)
    for ref in ref_list:
        parse_criterion(ref)

    ns = argparse.Namespace(
        datasets=list(cfg['datasets']),
        models=list(cfg['models']),
        views=list(cfg['views']),
        seeds=list(cfg['seeds']),
        tau=float(cfg['tau']),
        n=normalize_n_values(cfg.get('n', [1])),
        mask_p=normalize_mask_p_values(cfg.get('mask_p', [0.1])),
        selection_criteria=list(cfg.get('selection_criteria') or ['low_entropy', 'low_energy']),
        reference_criteria=ref_list,
        plot={
            'enabled': bool(plot_enabled),
            'matrix_config': str(mat_cfg_path),
            'reference_config': str(ref_cfg_path),
        },
    )
    write_summaries(run, specs, rows, ns.seeds, args=ns, refresh_matrix_plots=refresh_matrix_plots)
    return run


def run_tasks(args, specs, *, task_runner=None):
    runner = task_runner or progress.run_task_process
    queue = Queue()
    for spec in specs:
        queue.put(spec)
    stop, lock = Event(), Lock()
    results, completed_rows = [], []

    with OverallProgress(len(specs), desc="Overall", unit="tasks") as overall:
        def consume(device, position):
            child_pos = overall.child_position(position)
            while not stop.is_set():
                with base.gpu_lease(device, stop) as acquired:
                    if not acquired or stop.is_set():
                        return
                    try:
                        spec = queue.get_nowait()
                    except Empty:
                        return
                    root = Path(spec['task_root'])
                    root.mkdir(parents=True, exist_ok=False)
                    spec.update(device=device, runtime_device='cuda:0' if device.startswith('cuda') else 'cpu')
                    config_path = artifact_path(root / 'task_config.json')
                    shared.atomic_write_json(config_path, spec)
                    overall.start_subtask()
                    overall.write(f"[INFO] {device}: {spec['dataset']} {spec['model']} views={spec['views']} seed={spec['seed']}")
                    try:
                        runner(config_path, device, child_pos, entrypoint=Path(__file__).resolve())
                        if not artifact_path(root / 'COMPLETED.json').is_file():
                            raise RuntimeError(f'Task completion marker missing: {root}')
                        result = json.loads(artifact_path(root / 'task_result.json').read_text())
                        rows = json.loads(artifact_path(root / 'results.json').read_text())
                        with lock:
                            results.append(result)
                            completed_rows.extend(rows)
                            shared.atomic_write_json(artifact_path(args.output_root / 'task_results.json'), results)
                            shared.atomic_write_json(
                                artifact_path(args.output_root / 'RUN_STATUS.json'),
                                dict(status='running', expected_tasks=len(specs), completed_tasks=len(results)),
                            )
                            scores = '; '.join(
                                f"{r['metric']}[{r.get('pair', 'low_entropy__vs__low_energy')}]: "
                                f"mean={r['mean']}, std={r['std']}, valid={r['valid_count']}/{r['count']}"
                                for r in rows
                            )
                            overall.write(f"[SUCCESS] {len(results)}/{len(specs)} | {device} | {root}\n  {scores}")
                        overall.advance(1, finish_active=1)
                    except BaseException as error:
                        stop.set()
                        shared.atomic_write_json(
                            artifact_path(root / 'FAILED.json'),
                            {'error': str(error), 'worker_log': str(artifact_path(root / 'worker.log'))},
                        )
                        overall.advance(1, failed=1, finish_active=1)
                        raise

        try:
            with ThreadPoolExecutor(max_workers=len(args.devices)) as executor:
                futures = [executor.submit(consume, device, pos) for pos, device in enumerate(args.devices)]
                for future in as_completed(futures):
                    future.result()
        except BaseException:
            stop.set()
            raise
    if len(results) != len(specs):
        raise RuntimeError(f'Only {len(results)}/{len(specs)} tasks completed')
    n_list = normalize_n_values(getattr(args, 'n', DEFAULTS['n']))
    mask_p_list = normalize_mask_p_values(getattr(args, 'mask_p', DEFAULTS['mask_p']))
    criteria = resolve_selection_criteria(
        getattr(args, 'selection_criteria', DEFAULT_SELECTION_CRITERIA),
        n=n_list,
        mask_p=mask_p_list,
    )
    completed_rows = sort_rows(completed_rows, args.datasets, args.models, args.views, args.seeds, criteria)
    write_summaries(args.output_root, specs, completed_rows, args.seeds, args=args)
    return results


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    worker_parser = argparse.ArgumentParser(add_help=False)
    worker_parser.add_argument('--task-config', type=Path)
    worker_parser.add_argument('--refresh-summaries', type=Path)
    worker, remaining = worker_parser.parse_known_args(argv)
    if worker.task_config:
        if remaining or worker.refresh_summaries:
            worker_parser.error(f'Unexpected worker arguments: {remaining}')
        evaluate_task(json.loads(worker.task_config.read_text()))
        return
    if worker.refresh_summaries:
        refresh_parser = argparse.ArgumentParser(description='Refresh summary reports and reference-criterion plots for a completed run.')
        refresh_parser.add_argument('--reference-criteria', nargs='+', type=str, default=None)
        refresh_parser.add_argument('--reference-config', type=str, default=None)
        refresh_parser.add_argument('--refresh-matrix-plots', action='store_true')
        refresh_parser.add_argument('--plot', action=argparse.BooleanOptionalAction, default=True)
        r_args = refresh_parser.parse_args(remaining)
        run = refresh_summaries(
            worker.refresh_summaries,
            reference_criteria=r_args.reference_criteria,
            reference_config=r_args.reference_config,
            plot_enabled=r_args.plot,
            refresh_matrix_plots=r_args.refresh_matrix_plots,
        )
        print(
            f'[SUCCESS] Refreshed summaries & reference-criterion outputs in {run}\n'
            f'  Summary:   {run / "summary/reports/summary.md"}\n'
            f'  Reference: {run / "summary/reports/reference_correlations.md"}\n'
            f'  Plots:     {run / "summary/plots/reference_correlations"}',
            flush=True,
        )
        return
    args, source = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=False)
    if args.plot['enabled']:
        destination = artifact_path(args.output_root / 'plot_config.yaml')
        shutil.copy2(args.plot['config'], writable(destination))
        args.plot['config'] = destination
        mat_dest = artifact_path(args.output_root / 'matrix_plot_config.yaml')
        shutil.copy2(args.plot['matrix_config'], writable(mat_dest))
        args.plot['matrix_config'] = mat_dest
        ref_dest = artifact_path(args.output_root / 'reference_plot_config.yaml')
        shutil.copy2(args.plot['reference_config'], writable(ref_dest))
        args.plot['reference_config'] = ref_dest
    specs = build_tasks(args)
    payload = {
        **shared.json_ready(vars(args)),
        'source_config': str(source),
        'command': argv,
        'definitions': DEFINITIONS,
        'scheduler': 'one independent dataset/model/views/seed task per GPU, shared queue',
        'torch_version': str(torch.__version__),
        'cudnn_deterministic': True,
        'cudnn_benchmark': False,
        'reproducibility': 'Reset Python/NumPy/Torch and DataLoader worker RNGs per task; hardware/library differences may change ranks',
        'source_sha256': {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, plots.__file__, matrix_plots.__file__, reference_plots.__file__,
                      base.__file__, shared.__file__, progress.__file__)
        },
    }
    shared.atomic_write_text(artifact_path(args.output_root / 'resolved_config.yaml'), yaml.safe_dump(payload, sort_keys=False))
    shared.atomic_write_json(artifact_path(args.output_root / 'task_plan.json'), specs)
    shared.atomic_write_json(
        artifact_path(args.output_root / 'RUN_STATUS.json'),
        dict(status='running', expected_tasks=len(specs), completed_tasks=0),
    )
    print(f'[INFO] Scheduling {len(specs)} tasks on {args.devices}; criteria={args.selection_criteria}; output: {args.output_root}', flush=True)
    try:
        results = run_tasks(args, specs)
        status = dict(status='complete', expected_tasks=len(specs), completed_tasks=len(results))
        shared.atomic_write_json(artifact_path(args.output_root / 'summary' / 'COMPLETED.json'), status)
        shared.atomic_write_json(artifact_path(args.output_root / 'COMPLETED.json'), status)
        shared.atomic_write_json(artifact_path(args.output_root / 'RUN_STATUS.json'), status)
        print(
            f'[SUCCESS] All {len(results)} tasks completed.\n'
            f'  Report: {args.output_root / "summary/reports/summary.md"}\n'
            f'  Table:  {args.output_root / "summary/metrics/average_results.md"}',
            flush=True,
        )
    except BaseException as error:
        shared.atomic_write_json(artifact_path(args.output_root / 'FAILED.json'), {'status': 'failed', 'error': str(error)})
        saved = artifact_path(args.output_root / 'task_results.json')
        count = len(json.loads(saved.read_text())) if saved.is_file() else 0
        shared.atomic_write_json(
            artifact_path(args.output_root / 'RUN_STATUS.json'),
            dict(status='failed', expected_tasks=len(specs), completed_tasks=count, error=str(error)),
        )
        raise


if __name__ == '__main__':
    main()
