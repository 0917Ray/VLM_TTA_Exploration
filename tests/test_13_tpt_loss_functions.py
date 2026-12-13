from __future__ import annotations

from contextlib import redirect_stderr
import importlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from artifact_paths import artifact_path
from output_summaries import partition_summaries

experiment = importlib.import_module('13_evaluate_tpt_loss_functions')
base = experiment.base
accuracy_plots = experiment.accuracy_plots


class ToyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prompt_learner = torch.nn.Module()
        self.prompt_learner.ctx = torch.nn.Parameter(torch.tensor([.2, -.1, .4]))

    def forward(self, views):
        return views + self.prompt_learner.ctx


class ToyFeatureClassifier(torch.nn.Module):
    """Feature-capable toy CLIP classifier supporting differentiable encode_text wrt prompt_learner.ctx."""

    def __init__(self):
        super().__init__()
        self.prompt_learner = torch.nn.Module()
        self.prompt_learner.ctx = torch.nn.Parameter(torch.tensor([
            [0.10, -0.05, 0.08, 0.02, -0.04, 0.06, -0.02, 0.03, 0.01, -0.03],
            [-0.04, 0.12, -0.03, 0.07, 0.05, -0.06, 0.04, -0.02, 0.08, 0.01],
            [0.03, -0.02, -0.09, 0.04, 0.11, 0.02, -0.07, 0.06, -0.05, 0.09],
        ], dtype=torch.float32))
        self.register_buffer('base_text', torch.tensor([
            [0.60, 0.30, -0.20, 0.15, 0.25, -0.10, 0.40, -0.30, 0.20, 0.10],
            [-0.25, 0.55, 0.35, -0.10, 0.20, 0.45, -0.15, 0.30, -0.20, 0.25],
            [0.10, -0.30, 0.50, 0.40, -0.35, 0.20, 0.25, 0.35, 0.30, -0.20],
        ], dtype=torch.float32))
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32), requires_grad=False)

    def encode_images(self, views: torch.Tensor) -> torch.Tensor:
        feats = views.detach().float()
        return feats / feats.norm(dim=-1, keepdim=True)

    def encode_text(self) -> torch.Tensor:
        raw = self.base_text + self.prompt_learner.ctx
        return raw / raw.norm(dim=-1, keepdim=True)

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        img = self.encode_images(views)
        txt = self.encode_text()
        return self.logit_scale.exp() * img @ txt.t()


class LossFunctionTest(unittest.TestCase):
    def test_top_n_is_selected_per_view_and_matches_independent_formula_and_gradients(self):
        logits = torch.tensor([[1., 4., -2., 3., .5], [4., 1., 0., -2., 3.]],
                              dtype=torch.float64, requires_grad=True)
        tau = 1.7
        n = 2
        # Explicit indices differ across views and from the first n class indices.
        expected = []
        for row, selected in zip(logits, ([1, 3], [0, 4])):
            e0 = -torch.log(torch.exp(row / tau).sum())
            ec = [-torch.log(1 + torch.stack([torch.exp(row[j] / tau)
                                             for j in range(5) if j != rank]).sum()) for rank in selected]
            expected.append(torch.stack(ec).mean() - e0)
        expected = torch.stack(expected)
        actual = experiment.delta_energy_per_view(logits, tau=tau, n=n)
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual.sum(), logits, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected.sum(), logits)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        # Non-top classes remain in the inner sums and keep their gradients.
        self.assertTrue(torch.all(actual_grad[:, 2] != 0))
        all_ranks = experiment.delta_energy_per_view(logits, tau=tau, n=5)
        self.assertFalse(torch.allclose(actual, all_ranks))

    def logits(self):
        return torch.tensor([[3., .5, -1.], [-2., 1., 2.]], dtype=torch.float64, requires_grad=True)

    def test_energy_matches_free_energy_formula_and_has_correct_gradient(self):
        logits = self.logits()
        tau = 1.7
        values = experiment.energy_per_view(logits, tau=tau)
        expected = torch.stack([-tau * torch.log(torch.exp(row / tau).sum()) for row in logits])
        torch.testing.assert_close(values, expected)
        self.assertTrue(torch.autograd.gradcheck(lambda x: experiment.energy_per_view(x, tau=tau), (logits,)))
        grad = torch.autograd.grad(values.sum(), logits)[0]
        torch.testing.assert_close(grad, -torch.softmax(logits / tau, dim=-1))

    def test_delta_matches_experiment_15_and_has_correct_gradient(self):
        logits = self.logits()
        values = experiment.delta_energy_per_view(logits, tau=2., n=2)
        expected = [base.compute_energy(row, tau=2., n=2)['delta_energy'] for row in logits]
        torch.testing.assert_close(values, torch.tensor(expected, dtype=torch.float64))
        self.assertTrue(torch.autograd.gradcheck(lambda x: experiment.delta_energy_per_view(x, tau=2., n=2), (logits,)))
        values.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.norm().item(), 0.)
        self.assertEqual(experiment.delta_energy_per_view(torch.tensor([[4.]]), n=1).item(), 4.)

    def feature_inputs(self):
        raw_img = torch.tensor([
            [0.70, 0.25, -0.15, 0.20, 0.30, -0.10, 0.35, -0.25, 0.15, 0.12],
            [-0.20, 0.60, 0.30, -0.15, 0.18, 0.42, -0.12, 0.28, -0.22, 0.20],
        ], dtype=torch.float64)
        img = raw_img / raw_img.norm(dim=-1, keepdim=True)
        raw_txt = torch.tensor([
            [0.65, 0.31, -0.18, 0.12, 0.22, -0.08, 0.38, -0.21, 0.18, 0.14],
            [-0.22, 0.58, 0.32, -0.12, 0.24, 0.44, -0.14, 0.26, -0.18, 0.22],
            [0.12, -0.28, 0.48, 0.38, -0.32, 0.18, 0.22, 0.34, 0.28, -0.18],
        ], dtype=torch.float64)
        txt_param = raw_txt.clone().detach().requires_grad_(True)
        txt = txt_param / txt_param.norm(dim=-1, keepdim=True)
        alpha = 4.0
        logits = alpha * (img @ txt.t())
        return img, txt, txt_param, alpha, logits

    def test_twelve_objectives_exact_values_and_gradients_and_removed_objectives_rejected(self):
        removed_losses = (
            'entropy_plus_delta_energy',
            'entropy_plus_exp_delta_energy',
            'delta_energy',
            'entropy_minus_energy',
            'entropy_minus_exp_energy',
        )
        for removed in removed_losses:
            self.assertNotIn(removed, experiment.LOSS_FUNCTIONS)
            with self.assertRaises(ValueError):
                experiment.training_objective(self.logits(), removed, 1.)
        for de2_loss in experiment.DELTA_ENERGY2_LOSSES:
            with self.assertRaises(ValueError):
                experiment.training_objective(self.logits(), de2_loss, 1.)
        img, txt, txt_param, alpha, logits = self.feature_inputs()
        tau = 1.4
        mask_p = 0.2
        entropy = experiment.shared.average_entropy(logits)
        energy = experiment.energy_per_view(logits, tau=tau)
        delta = experiment.delta_energy_per_view(logits, tau=tau, n=2)
        delta2 = experiment.delta_energy2_per_view(img, txt, logit_scale_exp=alpha, tau=tau, mask_p=mask_p)
        weight = .7
        expected = {
            'entropy': entropy,
            'entropy_minus_delta_energy': entropy - weight * delta.mean(),
            'entropy_plus_exp_neg_delta_energy': entropy + weight * (-delta).exp().mean(),
            'neg_delta_energy': -delta.mean(),
            'energy': energy.mean(),
            'entropy_plus_energy': entropy + weight * energy.mean(),
            'entropy_plus_exp_energy': entropy + weight * energy.exp().mean(),
            'delta_energy2': delta2.mean(),
            'entropy_plus_delta_energy2': entropy + weight * delta2.mean(),
            'neg_delta_energy2': -delta2.mean(),
            'entropy_minus_delta_energy2': entropy - weight * delta2.mean(),
            'entropy_plus_exp_neg_delta_energy2': entropy + weight * (-delta2).exp().mean(),
        }
        self.assertEqual(list(experiment.LOSS_FUNCTIONS), list(expected))
        for name, reference in expected.items():
            with self.subTest(name=name):
                loss, terms = experiment.training_objective(
                    logits, name, weight, tau=tau, n=2,
                    image_features=img, text_features=txt, logit_scale_exp=alpha, mask_p=mask_p,
                )
                torch.testing.assert_close(loss, reference)
                actual_grad = torch.autograd.grad(loss, txt_param, retain_graph=True)[0]
                expected_grad = torch.autograd.grad(reference, txt_param, retain_graph=True)[0]
                torch.testing.assert_close(actual_grad, expected_grad)
                self.assertGreater(actual_grad.norm().item(), 0.)
                torch.testing.assert_close(terms['optimizer_entropy'], entropy)
                torch.testing.assert_close(terms['optimizer_energy'], energy.mean())
                torch.testing.assert_close(terms['optimizer_delta_energy'], delta.mean())
                torch.testing.assert_close(terms['optimizer_delta_energy2'], delta2.mean())
        # The exponential reduction is exp per view followed by mean, not exp of mean.
        self.assertNotAlmostEqual((-delta).exp().mean().item(), (-delta).mean().exp().item())
        self.assertNotAlmostEqual((-delta2).exp().mean().item(), (-delta2).mean().exp().item())
        self.assertNotAlmostEqual(energy.exp().mean().item(), energy.mean().exp().item())

    def test_pure_energy_and_delta_gradients_and_zero_lambda_degeneracy(self):
        img, txt, txt_param, alpha, logits = self.feature_inputs()
        entropy = experiment.shared.average_entropy(logits)
        pure_energy = experiment.training_objective(logits, 'energy')[0]
        pure_neg_delta = experiment.training_objective(logits, 'neg_delta_energy')[0]
        plus_e = experiment.training_objective(logits, 'entropy_plus_energy', 1.5)[0]
        g_e = torch.autograd.grad(pure_energy, txt_param, retain_graph=True)[0]
        g_diff = torch.autograd.grad((plus_e - entropy.double()) / 1.5, txt_param, retain_graph=True)[0]
        torch.testing.assert_close(g_e, g_diff)
        self.assertGreater(torch.autograd.grad(pure_neg_delta, txt_param, retain_graph=True)[0].norm().item(), 0.)
        for name in experiment.WEIGHTED_LOSSES:
            loss = experiment.training_objective(
                logits, name, 0.,
                image_features=img, text_features=txt, logit_scale_exp=alpha, mask_p=0.2,
            )[0]
            torch.testing.assert_close(loss, entropy.double())

    def test_baseline_adamw_step_is_identical_and_every_loss_updates_prompt(self):
        device = torch.device('cpu')
        views = torch.tensor([[3., .5, -1.], [-2., 1., 2.], [1., .4, 0.]])
        reference = ToyClassifier()
        original = reference.prompt_learner.ctx.detach().clone()
        _, selected, entropy_loss, _, _ = experiment.shared.tune_one_step(
            reference, views, .01, 2, 0., device, experiment.shared.make_scaler(device))
        for name in experiment.LOSS_FUNCTIONS:
            if name in experiment.DELTA_ENERGY2_LOSSES:
                continue
            model = ToyClassifier()
            spec = dict(selection_criterion='low_entropy', loss_function=name,
                        lambda_weight=.7 if name in experiment.WEIGHTED_LOSSES else None,
                        learning_rate=.01)
            args = SimpleNamespace(tau=1., n=2, mask_p=[0.2], selection_count=2, weight_decay=0.)
            indices, diagnostics = experiment.adapt(model, views, spec, args, device,
                                                   experiment.shared.make_scaler(device))
            self.assertEqual(indices.tolist(), selected.tolist())
            self.assertGreater(diagnostics['prompt_update_l2'], 0.)
            self.assertFalse(torch.equal(model.prompt_learner.ctx, original))
            self.assertTrue(all(math.isfinite(v) for v in diagnostics.values()))
            if name == 'entropy':
                torch.testing.assert_close(model.prompt_learner.ctx, reference.prompt_learner.ctx, rtol=0., atol=0.)
                self.assertEqual(diagnostics['optimizer_loss'], entropy_loss)

        # Feature-capable classifier runs all 12 losses (including all 5 Delta Energy 2 losses) and updates ctx.
        feat_views = torch.tensor([
            [0.65, 0.25, -0.15, 0.15, 0.30, -0.10, 0.35, -0.25, 0.20, 0.10],
            [-0.20, 0.55, 0.35, -0.15, 0.20, 0.40, -0.15, 0.30, -0.20, 0.25],
            [0.15, -0.25, 0.45, 0.35, -0.30, 0.20, 0.25, 0.30, 0.25, -0.15],
        ], dtype=torch.float32)
        feat_ref = ToyFeatureClassifier()
        feat_orig = feat_ref.prompt_learner.ctx.detach().clone()
        _, feat_sel, feat_ent_loss, _, _ = experiment.shared.tune_one_step(
            feat_ref, feat_views, .01, 2, 0., device, experiment.shared.make_scaler(device),
        )
        for name in experiment.LOSS_FUNCTIONS:
            f_model = ToyFeatureClassifier()
            spec = dict(selection_criterion='low_entropy', loss_function=name,
                        lambda_weight=.7 if name in experiment.WEIGHTED_LOSSES else None,
                        mask_p=0.2 if name in experiment.DELTA_ENERGY2_LOSSES else None,
                        learning_rate=.01)
            args = SimpleNamespace(tau=1., n=2, mask_p=[0.2], selection_count=2, weight_decay=0.)
            indices, diagnostics = experiment.adapt(
                f_model, feat_views, spec, args, device, experiment.shared.make_scaler(device),
            )
            self.assertEqual(indices.tolist(), feat_sel.tolist())
            self.assertGreater(diagnostics['prompt_update_l2'], 0.)
            self.assertFalse(torch.equal(f_model.prompt_learner.ctx, feat_orig))
            self.assertIn('optimizer_delta_energy2', diagnostics)
            self.assertTrue(all(math.isfinite(v) for v in diagnostics.values()))
            if name == 'entropy':
                torch.testing.assert_close(f_model.prompt_learner.ctx, feat_ref.prompt_learner.ctx, rtol=0., atol=0.)
                self.assertEqual(diagnostics['optimizer_loss'], feat_ent_loss)

    def test_four_selection_criteria_select_distinct_views_and_preserve_autograd(self):
        # Construct four views whose entropy and energy rankings diverge:
        # view 0: lowest energy (large positive logits), moderate entropy
        # view 1: highest entropy (uniform), moderate energy
        # view 2: lowest entropy (sharp 4-logit gap), high energy (negative logits)
        # view 3: highest energy (most negative logits), intermediate entropy
        logits = torch.tensor([
            [10.0, 9.8, -20.0],
            [0.0, 0.0, 0.0],
            [-10.0, -14.0, -14.0],
            [-12.0, -12.1, -15.0],
        ], dtype=torch.float32, requires_grad=True)
        expected_single = {
            'low_entropy': [2],
            'high_entropy': [1],
            'low_energy': [0],
            'high_energy': [3],
        }
        for criterion, expected in expected_single.items():
            with self.subTest(criterion=criterion):
                selected_logits, indices = experiment.select_views(logits, 1, criterion=criterion, tau=1.0)
                self.assertEqual(indices.tolist(), expected)
                grad = torch.autograd.grad(selected_logits.sum(), logits, retain_graph=True)[0]
                self.assertEqual(grad.nonzero()[:, 0].unique().tolist(), expected)
        # Stable view-index tie-breaking in both ascending and descending directions.
        tied = torch.tensor([[1.0, 0.0], [1.0, 0.0], [5.0, -5.0]])
        self.assertEqual(experiment.select_views(tied, 2, 'high_entropy')[1].tolist(), [0, 1])
        self.assertEqual(experiment.select_views(tied, 2, 'low_entropy')[1].tolist(), [2, 0])
        # Four criteria yield four distinct AdamW prompt updates on identical views.
        device = torch.device('cpu')
        base_ctx = ToyClassifier().prompt_learner.ctx.detach()
        raw_views = logits.detach() - base_ctx
        updated_contexts = []
        for criterion, expected in expected_single.items():
            model = ToyClassifier()
            spec = dict(selection_criterion=criterion, loss_function='entropy',
                        lambda_weight=None, learning_rate=.05)
            args = SimpleNamespace(tau=1., n=1, selection_count=1, weight_decay=0.)
            indices, diagnostics = experiment.adapt(model, raw_views, spec, args, device,
                                                   experiment.shared.make_scaler(device))
            self.assertEqual(indices.tolist(), expected)
            self.assertGreater(diagnostics['prompt_update_l2'], 0.)
            updated_contexts.append(model.prompt_learner.ctx.detach().clone())
        for i in range(len(updated_contexts)):
            for j in range(i + 1, len(updated_contexts)):
                self.assertFalse(torch.allclose(updated_contexts[i], updated_contexts[j]))

    def test_invalid_inputs_and_exponential_overflow_fail_without_clipping(self):
        for logits, kwargs in ((torch.ones(3), {}), (torch.ones(0, 3), {}),
                               (torch.ones(1, 3), {'tau': 0}), (torch.ones(1, 3), {'tau': True}),
                               (torch.tensor([[float('nan')]]), {})):
            with self.assertRaises(ValueError):
                experiment.energy_per_view(logits, **kwargs)
        for logits, kwargs in ((torch.ones(3), {}), (torch.ones(0, 3), {}),
                               (torch.ones(1, 3), {'tau': 0}), (torch.ones(1, 3), {'n': 4}),
                               (torch.ones(1, 3), {'n': True}), (torch.tensor([[float('nan')]]), {})):
            with self.assertRaises(ValueError):
                experiment.delta_energy_per_view(logits, **kwargs)
        for logits, count, kwargs in ((torch.ones(3), 1, {}), (torch.ones(2, 3), 0, {}),
                                      (torch.ones(2, 3), 3, {}), (torch.ones(2, 3), True, {}),
                                      (torch.ones(2, 3), 1, {'criterion': 'random'}),
                                      (torch.ones(2, 3), 1, {'tau': 0.}),
                                      (torch.ones(2, 3), 1, {'tau': True}),
                                      (torch.tensor([[float('nan'), 0.]]), 1, {})):
            with self.assertRaises(ValueError):
                experiment.select_views(logits, count, **kwargs)
        for loss_name in experiment.WEIGHTED_LOSSES:
            for value in (None, -1, True, float('inf')):
                with self.assertRaises(ValueError):
                    experiment.training_objective(self.logits(), loss_name, value)
        with self.assertRaises(ValueError):
            experiment.training_objective(self.logits(), 'unknown')
        for exp_loss in ('entropy_plus_exp_neg_delta_energy', 'entropy_plus_exp_energy'):
            with self.subTest(exp_loss=exp_loss), self.assertRaisesRegex(RuntimeError, 'Non-finite training objective'):
                experiment.training_objective(torch.tensor([[-1000., -1000.]]), exp_loss, 1.)

    def test_delta_energy2_exact_5step_formula_and_autograd_gradcheck(self):
        img, _, txt_param, alpha, _ = self.feature_inputs()
        tau = 1.6
        mask_p = 0.3  # round(10 * 0.3) = 3 kept dims

        def fn(raw_t):
            norm_t = raw_t / raw_t.norm(dim=-1, keepdim=True)
            return experiment.delta_energy2_per_view(
                img, norm_t, logit_scale_exp=alpha, tau=tau, mask_p=mask_p,
            )

        actual = fn(txt_param)
        norm_t = txt_param / txt_param.norm(dim=-1, keepdim=True)
        expected_list = []
        for v_idx in range(img.shape[0]):
            z_i = img[v_idx]
            s_vec = alpha * (z_i @ norm_t.t())
            top1_cls = int(torch.argsort(s_vec.detach(), descending=True, stable=True)[0].item())
            h1 = norm_t.detach()[top1_cls]
            z_p = z_i.detach() * h1
            top_dims = torch.argsort(z_p, descending=True, stable=True)[:3]
            m_prime = torch.zeros_like(z_i)
            m_prime[top_dims] = 1.0
            s_prime = alpha * ((z_i * m_prime) @ norm_t.t())
            e0 = -torch.log(torch.exp(s_vec / tau).sum())
            e2 = -torch.log(torch.exp(s_prime / tau).sum())
            expected_list.append(e2 - e0)
        expected = torch.stack(expected_list)
        torch.testing.assert_close(actual, expected)

        actual_grad = torch.autograd.grad(actual.sum(), txt_param, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected.sum(), txt_param)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        self.assertTrue(torch.autograd.gradcheck(fn, (txt_param,)))

        # mask_p = 1.0 retains 100% of coordinates -> E2 == E0 -> Delta E2 == 0.
        zero_gap = experiment.delta_energy2_per_view(img, norm_t, logit_scale_exp=alpha, tau=tau, mask_p=1.0)
        torch.testing.assert_close(zero_gap, torch.zeros_like(zero_gap), atol=1e-12, rtol=0.0)

        # Invalid mask_p values are rejected.
        for bad_p in (0.0, -0.2, 1.01, float('nan'), True):
            with self.subTest(bad_p=bad_p), self.assertRaises(ValueError):
                experiment.delta_energy2_per_view(img, norm_t, logit_scale_exp=alpha, tau=tau, mask_p=bad_p)


class WorkflowTest(unittest.TestCase):
    def make_args(self, root, **overrides):
        return SimpleNamespace(**{**experiment.DEFAULTS, 'output_root': Path(root), 'devices': ['cpu'], **overrides})

    def test_cli_overrides_selection_count_and_invalid_lists(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'config.yaml'
            path.write_text('devices:\n  - cpu\nselection_fractions: false\nselection_counts: true\ncount_options:\n  - 1\n  - 6\nselection_criteria:\n  - low_entropy\nloss_functions:\n  - entropy\nlambdas:\n  - 0.5\n')
            args, _ = experiment.parse_args(['--config', str(path), '--no-plot'])
            self.assertEqual([s['selection_key'] for s in args.selection_settings], ['count_1', 'count_6'])
            self.assertEqual([s['selection_count'] for s in args.selection_settings], [1, 6])
            args, _ = experiment.parse_args(['--config', str(path),
                                             '--selection-counts', '1', '4',
                                             '--selection-criteria', 'low_energy', 'high_entropy',
                                             '--loss-functions', 'energy', 'neg_delta_energy',
                                             '--lambdas', '0', '2', '--n', '1', '3', '--no-plot'])
            self.assertEqual([s['selection_key'] for s in args.selection_settings], ['count_1', 'count_4'])
            self.assertEqual(args.selection_criteria, ['low_energy', 'high_entropy'])
            self.assertEqual(args.loss_functions, ['energy', 'neg_delta_energy'])
            self.assertEqual(args.lambdas, [0., 2.])
            self.assertEqual(args.n, [1, 3])
            # Default checked-in config parses with valid active loss functions; DEFAULTS covers all.
            default_args, _ = experiment.parse_args(['--devices', 'cpu', '--no-plot'])
            self.assertEqual(experiment.DEFAULTS['loss_functions'], list(experiment.LOSS_FUNCTIONS))
            self.assertTrue(default_args.loss_functions)
            self.assertTrue(set(default_args.loss_functions) <= set(experiment.LOSS_FUNCTIONS))
            # Scalar selection_count or selection_fraction shorthand in YAML also works.
            path.write_text('devices:\n  - cpu\nselection_count: 3\n')
            args_scalar, _ = experiment.parse_args(['--config', str(path), '--no-plot'])
            self.assertEqual(args_scalar.selection_settings[0]['selection_key'], 'count_3')
            self.assertEqual(args_scalar.selection_settings[0]['selection_count'], 3)
            for snippet in (
                'selection_criteria: [unknown]',
                'selection_criteria: [low_entropy, low_entropy]',
                'selection_criteria: low_entropy',
                'selection_criteria: []',
                'selection_fractions: true\nselection_counts: true\ncount_options: [1]',
                'selection_fractions: false\nselection_counts: false',
                'selection_fractions: false\nselection_counts: true\ncount_options: [0]',
                'selection_fractions: false\nselection_counts: true\ncount_options: [65]',
                'selection_fractions: false\nselection_counts: true\ncount_options: [1, 1]',
                'selection_fractions: true\nselection_counts: false\nfraction_options: [0.001]',
                'selection_fraction: 0.1\nselection_count: 1',
                'loss_functions: [unknown]',
                'loss_functions: [delta_energy]',
                'loss_functions: [entropy_plus_delta_energy]',
                'loss_functions: [entropy_plus_exp_delta_energy]',
                'loss_functions: [entropy_minus_energy]',
                'loss_functions: [entropy_minus_exp_energy]',
                'loss_functions: [entropy, entropy]',
                'loss_functions: entropy', 'loss_functions: []',
                'lambdas: []', 'lambdas: [-1]', 'lambdas: [.inf]',
                'lambdas: [true]', 'lambdas: [1, 1]',
                'mask_p: 0', 'mask_p: -0.1', 'mask_p: 1.5', 'mask_p: true',
                'mask_p: []', 'mask_p: [0.1, 0.1]',
            ):
                path.write_text(f'devices:\n  - cpu\n{snippet}\n')
                with self.subTest(snippet=snippet), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    experiment.parse_args(['--config', str(path), '--no-plot'])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                path.write_text('devices:\n  - cpu\n')
                experiment.parse_args(['--config', str(path), '--selection-fraction', '0.1', '--selection-count', '1', '--no-plot'])

    def test_task_grid_covers_selection_settings_criteria_and_losses_without_duplicating_unweighted_runs(self):
        args = self.make_args('/tmp/grid', datasets=['imagenet-a', 'imagenet-r'], models=['RN50', 'ViT-B/16'],
                              seeds=[42, 123], n=[1, 2], learning_rates=[.001, .003],
                              selection_fractions=False, selection_counts=True, count_options=[1, 6],
                              lambdas=[.1, 1.])
        tasks = experiment.build_tasks(args)
        num_unweighted = len(experiment.LOSS_FUNCTIONS) - len(experiment.WEIGHTED_LOSSES)
        num_weighted = len(experiment.WEIGHTED_LOSSES)
        self.assertEqual(len(tasks), 2**5 * 2 * len(experiment.SELECTION_CRITERIA) * (num_unweighted + num_weighted * 2))
        self.assertEqual(len({t['task_root'] for t in tasks}), len(tasks))
        for task in tasks:
            parts = Path(task['task_root']).relative_to(args.output_root).parts
            self.assertEqual(parts[:2], (task['dataset'], f"n_{task['n']}"))
            self.assertEqual(parts[-4], task['selection_key'])
            self.assertEqual(parts[-3], 'selection_' + task['selection_criterion'])
            self.assertTrue(parts[-2].startswith('loss_' + task['loss_function']))
            self.assertEqual(parts[-1], f"seed_{task['seed']}")
            self.assertEqual(task['args']['n'], task['n'])
            self.assertEqual(task['args']['selection_count'], task['selection_count'])
            self.assertEqual(task['selection_definition'], experiment.SELECTION_CRITERIA[task['selection_criterion']])
            self.assertEqual(task['lambda_weight'] is None, task['loss_function'] not in experiment.WEIGHTED_LOSSES)
            self.assertIn('energy_definition', task)

    def test_selection_loss_and_lambda_statistics_and_combination_partition_are_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root, seeds=[42, 123], n=[1],
                                  selection_criteria=['low_entropy', 'low_energy'],
                                  loss_functions=['entropy', 'entropy_plus_energy'], lambdas=[.1, 1.])
            rows, results = [], []
            for spec in experiment.build_tasks(args):
                task = Path(spec['task_root'])
                shared = experiment.shared
                shared.atomic_write_json(artifact_path(task / 'task_config.json'), spec)
                base_val = 1. if spec['lambda_weight'] is None else spec['lambda_weight'] * 10
                offset = .5 if spec['selection_criterion'] == 'low_energy' else 0.
                value = base_val + offset
                identity = {k: spec[k] for k in ('model', 'dataset', 'seed', 'n', 'learning_rate', *experiment.IDENTITY_FIELDS)}
                identity['tau'] = 1.
                rows.append(dict(**identity, metric='energy', quantity='delta', stage='tpt', group='all',
                                 count=2, mean=value, variance=0., std=0.))
                results.append(dict(**identity, samples=2, zero_shot_top1=.5, tpt_top1=min(1., value / 20)))
            experiment.write_summaries(root, rows, args.seeds, complete=True)
            experiment.write_accuracy_summaries(root, results, args.seeds)
            averages = json.loads(artifact_path(root / 'summary/average_results.json').read_text())
            self.assertEqual(len(averages), 6)
            self.assertEqual({r['mean_across_seeds'] for r in averages}, {1., 1.5, 10., 10.5})
            self.assertTrue(all(r['seed_count'] == 2 for r in averages))
            accuracy = json.loads(artifact_path(root / 'summary/average_accuracy_results.json').read_text())
            self.assertEqual(len(accuracy), 6)
            self.assertTrue(all(r['tpt_top1_seed_std'] == 0. for r in accuracy))
            with self.assertRaises(ValueError):
                experiment.write_accuracy_summaries(root, results[:-1], args.seeds)
            partitions = partition_summaries(root)
            self.assertEqual(len(partitions), 6)
            for combination in partitions:
                selected = json.loads((combination / 'summary/metrics/results.json').read_text())
                self.assertEqual(len({(r['selection_criterion'], r['loss_function'], r['lambda_weight']) for r in selected}), 1)
                self.assertEqual(len(json.loads((combination / 'summary/metrics/average_accuracy_results.json').read_text())), 1)

    def test_shared_queue_dispatches_experiment_16_entrypoint_and_keeps_selection_and_loss_identities(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.make_args(temp, seeds=[42], n=[1],
                                  selection_criteria=['low_entropy', 'high_energy'],
                                  loss_functions=['entropy', 'energy'])
            def worker(path, device, position, *, entrypoint):
                self.assertEqual(entrypoint.name, '13_evaluate_tpt_loss_functions.py')
                spec = json.loads(path.read_text())
                identity = {k: spec[k] for k in ('model','dataset','seed','learning_rate','n', *experiment.IDENTITY_FIELDS)}
                row = dict(**identity, tau=1., metric='energy', quantity='delta', stage='tpt', group='all',
                           count=1, mean=0., variance=0., std=0.)
                base.write_tables(path.parent.parent, 'results', [row])
                experiment.shared.atomic_write_json(artifact_path(path.parent.parent / 'COMPLETED.json'), identity)
            results = base.run_tasks(args, experiment.build_tasks(args), task_runner=worker,
                                      entrypoint=Path(experiment.__file__), summary_writer=experiment.write_summaries)
            self.assertEqual(len(results), 4)
            summaries = json.loads(artifact_path(args.output_root / 'summary/average_results.json').read_text())
            self.assertEqual({(r['selection_criterion'], r['loss_function']) for r in summaries},
                             {('low_entropy', 'entropy'), ('low_entropy', 'energy'),
                              ('high_energy', 'entropy'), ('high_energy', 'energy')})
            self.assertTrue(all(r['mean_seed_std'] is None for r in summaries))

    def test_incremental_accuracy_markdown_updates_per_task_and_shifts_bold_best(self):
        from functools import partial
        scores = {
            ('low_entropy', 'entropy'): 0.51,
            ('low_entropy', 'energy'): 0.54,
            ('low_energy', 'entropy'): 0.52,
            ('low_energy', 'energy'): 0.58,
        }
        with tempfile.TemporaryDirectory() as temp:
            args = self.make_args(temp, seeds=[42], n=[1],
                                  selection_criteria=['low_entropy', 'low_energy'],
                                  loss_functions=['entropy', 'energy'])
            specs = experiment.build_tasks(args)
            md_path = artifact_path(args.output_root / 'summary/accuracy_results.md')
            observed_snapshots = []

            def worker(path, device, position, *, entrypoint):
                if observed_snapshots or md_path.is_file():
                    observed_snapshots.append(md_path.read_text(encoding='utf-8'))
                spec = json.loads(path.read_text())
                identity = {k: spec[k] for k in ('model', 'dataset', 'seed', 'learning_rate', 'n', *experiment.IDENTITY_FIELDS)}
                acc = scores[(spec['selection_criterion'], spec['loss_function'])]
                row = dict(**identity, tau=1., metric='energy', quantity='delta', stage='tpt', group='all',
                           count=10, mean=0., variance=0., std=0.)
                base.write_tables(path.parent.parent, 'results', [row])
                result = dict(**identity, tau=1., samples=10, zero_shot_top1=0.45, tpt_top1=acc)
                experiment.shared.atomic_write_json(artifact_path(path.parent.parent / 'COMPLETED.json'), result)

            base.run_tasks(
                args, specs, task_runner=worker, entrypoint=Path(experiment.__file__),
                summary_writer=experiment.write_summaries,
                result_writer=partial(experiment.write_accuracy_summaries, planned_total=len(specs)),
            )
            # Before tasks 2, 3, 4 ran, accuracy_results.md was already published and shifting bold maxima live.
            self.assertEqual(len(observed_snapshots), 3)
            self.assertIn('进行中（已完成 **1 / 4** 个任务', observed_snapshots[0])
            self.assertIn('**51.00% ★**', observed_snapshots[0])
            self.assertIn('进行中（已完成 **2 / 4** 个任务', observed_snapshots[1])
            self.assertIn('**54.00% ★**', observed_snapshots[1])
            self.assertNotIn('**51.00% ★**', observed_snapshots[1])

            final_md = md_path.read_text(encoding='utf-8')
            self.assertIn('已完成（**4 / 4** 个任务）', final_md)
            self.assertIn('## 2. 总结果（全部已完成任务）', final_md)
            self.assertIn('## 3. 分类别结果：按视图筛选凭据（By Selection Criterion）', final_md)
            self.assertIn('## 4. 分类别结果：按 Loss 目标跨筛选凭据对比（By Loss Function）', final_md)
            # Overall best (58.00% in low_energy) and low_entropy's category best (54.00%) are both bolded.
            self.assertIn('**58.00% ★**', final_md)
            self.assertIn('**54.00%**', final_md)

        # Even if a later task crashes, previously completed tasks remain written in accuracy_results.md.
        with tempfile.TemporaryDirectory() as temp_fail:
            args = self.make_args(temp_fail, seeds=[42], n=[1],
                                  selection_criteria=['low_entropy'],
                                  loss_functions=['entropy', 'energy'])
            specs = experiment.build_tasks(args)
            md_path = artifact_path(args.output_root / 'summary/accuracy_results.md')
            seen = []

            def failing_worker(path, device, position, *, entrypoint):
                if seen:
                    raise RuntimeError('simulated second task crash')
                seen.append(True)
                spec = json.loads(path.read_text())
                identity = {k: spec[k] for k in ('model', 'dataset', 'seed', 'learning_rate', 'n', *experiment.IDENTITY_FIELDS)}
                row = dict(**identity, tau=1., metric='energy', quantity='delta', stage='tpt', group='all',
                           count=10, mean=0., variance=0., std=0.)
                base.write_tables(path.parent.parent, 'results', [row])
                result = dict(**identity, tau=1., samples=10, zero_shot_top1=0.45, tpt_top1=0.53)
                experiment.shared.atomic_write_json(artifact_path(path.parent.parent / 'COMPLETED.json'), result)

            with self.assertRaisesRegex(RuntimeError, 'simulated second task crash'):
                base.run_tasks(
                    args, specs, task_runner=failing_worker, entrypoint=Path(experiment.__file__),
                    summary_writer=experiment.write_summaries,
                    result_writer=partial(experiment.write_accuracy_summaries, planned_total=len(specs)),
                )
            self.assertTrue(md_path.is_file())
            partial_md = md_path.read_text(encoding='utf-8')
            self.assertIn('进行中（已完成 **1 / 2** 个任务', partial_md)
            self.assertIn('**53.00% ★**', partial_md)

    def test_rebuild_preserves_selection_and_loss_identities_and_supports_legacy_runs(self):
        rebuilder = importlib.import_module('13_rebuild_tpt_loss_functions')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = self.make_args(root, seeds=[42, 123], n=[1],
                                  selection_criteria=['low_entropy', 'low_energy'],
                                  loss_functions=['entropy', 'energy'])
            config = dict(seeds=args.seeds, metrics=['energy', 'entropy'], energy_definition=base.DEFINITION,
                          entropy_definition=base.ENTROPY_DEFINITION,
                          plot={'enabled': True},
                          output_layout='dataset/n/model_lr/selection_criterion/loss_lambda/seed/categories_v1')
            experiment.shared.atomic_write_text(artifact_path(root / 'resolved_config.yaml'),
                                                 experiment.yaml.safe_dump(config))
            experiment.shared.atomic_write_text(artifact_path(root / 'accuracy_plot_config.yaml'),
                                                 'output:\n  dpi: 40\n')
            measured = base.compute_metrics(torch.tensor([2., 1., -1.]), ['energy', 'entropy'])
            specs = experiment.build_tasks(args)
            for spec in specs:
                task = Path(spec['task_root'])
                identity = {k: spec[k] for k in ('model', 'dataset', 'seed', 'learning_rate', 'n', *experiment.IDENTITY_FIELDS)}
                records = [dict(zero_shot_correct=True, tpt_correct=True, accuracy_transition='correct_to_correct',
                                zero_shot=measured, tpt=measured, optimizer_loss=.1, prompt_update_l2=.01)]
                result = dict(**identity, tau=1., samples=1, zero_shot_top1=1., tpt_top1=1.)
                experiment.shared.atomic_write_json(artifact_path(task / 'task_config.json'), spec)
                experiment.shared.atomic_write_json(artifact_path(task / 'sample_metrics.json'), records)
                experiment.shared.atomic_write_json(artifact_path(task / 'COMPLETED.json'), result)
            experiment.shared.atomic_write_json(artifact_path(root / 'COMPLETED.json'), {'tasks': len(specs)})
            report = rebuilder.rebuild_run(root)
            self.assertEqual(len(report['tasks']), 8)
            rows = json.loads(artifact_path(root / 'summary/results.json').read_text())
            self.assertEqual(len(rows), 8 * 48)
            self.assertEqual({r['selection_criterion'] for r in rows}, {'low_entropy', 'low_energy'})
            self.assertEqual({r['loss_function'] for r in rows}, {'entropy', 'energy'})
            accuracy = json.loads(artifact_path(root / 'summary/average_accuracy_results.json').read_text())
            self.assertEqual(len(accuracy), 4)
            self.assertTrue(all(r['seed_count'] == 2 and r['tpt_top1_mean'] == 1. for r in accuracy))
            self.assertEqual(report['accuracy_figure_files'], 8)
            png_names = {p.name for p in (root / 'summary/plots/loss_accuracy/png').glob('*.png')}
            self.assertEqual(len(png_names), 4)
            self.assertTrue(any('all_by_loss' in n for n in png_names))
            self.assertTrue(any('all_by_selection_criterion' in n for n in png_names))
        with tempfile.TemporaryDirectory() as temp:
            legacy_root = Path(temp)
            config = dict(seeds=[42], metrics=['entropy'], entropy_definition=base.ENTROPY_DEFINITION,
                          plot={'enabled': True}, output_layout='dataset/n/model_lr/loss_lambda/seed/categories_v1')
            experiment.shared.atomic_write_text(artifact_path(legacy_root / 'resolved_config.yaml'),
                                                 experiment.yaml.safe_dump(config))
            experiment.shared.atomic_write_text(artifact_path(legacy_root / 'accuracy_plot_config.yaml'),
                                                 'output:\n  dpi: 40\n')
            measured = base.compute_metrics(torch.tensor([2., 1., -1.]), ['entropy'])
            task = legacy_root / 'imagenet-a/n_1/loss_entropy/seed_42'
            spec = dict(model='ViT-B/16', dataset='imagenet-a', seed=42, learning_rate=.003, n=1,
                        loss_function='entropy', lambda_weight=None, task_root=str(task),
                        args={'metrics': ['entropy'], 'tau': 1., 'n': 1})
            records = [dict(zero_shot_correct=True, tpt_correct=True, accuracy_transition='correct_to_correct',
                            zero_shot=measured, tpt=measured, optimizer_loss=.1, prompt_update_l2=.01)]
            result = dict(model='ViT-B/16', dataset='imagenet-a', seed=42, learning_rate=.003, tau=1., n=1,
                          loss_function='entropy', lambda_weight=None, samples=1, zero_shot_top1=1., tpt_top1=1.)
            experiment.shared.atomic_write_json(artifact_path(task / 'task_config.json'), spec)
            experiment.shared.atomic_write_json(artifact_path(task / 'sample_metrics.json'), records)
            experiment.shared.atomic_write_json(artifact_path(task / 'COMPLETED.json'), result)
            experiment.shared.atomic_write_json(artifact_path(legacy_root / 'COMPLETED.json'), {'tasks': 1})
            legacy_report = rebuilder.rebuild_run(legacy_root)
            self.assertEqual(len(legacy_report['tasks']), 1)
            self.assertEqual(legacy_report['accuracy_figure_files'], 2)


class AccuracyPlotTest(unittest.TestCase):
    def row(self, loss='entropy', n=1, seeds=(42, 123), selection_criterion='low_entropy', selection_key='count_1'):
        return dict(dataset='imagenet-a', model='ViT-B/16', learning_rate=.003, tau=1., n=n,
                    selection_key=selection_key,
                    selection_criterion=selection_criterion,
                    loss_function=loss, lambda_weight=None, seeds=list(seeds), seed_count=len(seeds),
                    samples_per_seed=[20] * len(seeds), zero_shot_top1_mean=.4,
                    tpt_top1_mean=.55, tpt_top1_seed_std=.02 if len(seeds) > 1 else None)

    def test_percent_units_legacy_default_and_undefined_single_seed_error(self):
        legacy = {k: v for k, v in self.row().items() if k not in ('selection_criterion', 'selection_key')}
        rows = accuracy_plots.chart_rows([legacy, self.row('energy', seeds=(42,), selection_criterion='low_energy', selection_key='count_6'),
                                          self.row('delta_energy', seeds=(42,), selection_criterion='low_energy', selection_key='count_6')])
        self.assertEqual(rows[0]['selection_key'], 'default')
        self.assertEqual(rows[0]['selection_criterion'], 'low_entropy')
        self.assertEqual(rows[1]['selection_key'], 'count_6')
        self.assertEqual(rows[1]['selection_criterion'], 'low_energy')
        self.assertEqual(rows[1]['label'], 'E')
        self.assertEqual(rows[2]['label'], 'ΔE')
        self.assertAlmostEqual(rows[0]['accuracy_percent'], 55.)
        self.assertEqual(rows[0]['seed_std_percent'], 2.)
        self.assertEqual(rows[0]['zero_shot_percent'], 40.)
        self.assertIsNone(rows[1]['seed_std_percent'])
        invalid = self.row()
        invalid['tpt_top1_seed_std'] = None
        with self.assertRaises(ValueError):
            accuracy_plots.chart_rows([invalid])
        with self.assertRaises(ValueError):
            accuracy_plots.chart_rows([self.row(selection_criterion='unknown')])
        with self.assertRaises(ValueError):
            accuracy_plots.chart_rows([self.row(loss='unknown')])

    def test_groups_by_selection_criterion_and_portable_bundle_replot_without_repository(self):
        output = base.ROOT / 'smoke_test/outputs/test_13_accuracy'
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            root = Path(temp)
            source = root / 'averages.json'
            source.write_text(json.dumps([
                {**self.row(loss, n=n, selection_criterion=criterion),
                 'lambda_weight': 1.0 if loss in experiment.WEIGHTED_LOSSES else None}
                for criterion in ('low_entropy', 'low_energy')
                for n in (1, 3)
                for loss in experiment.LOSS_FUNCTIONS
            ]))
            config = root / 'style.yaml'
            config.write_text('output:\n  dpi: 40\n  formats:\n    - png\n    - pdf\n')
            files = accuracy_plots.make_bundle(source, config, root / 'bundle')
            self.assertEqual(len(files), 16)
            self.assertTrue(all(path.is_file() and path.parent.name in ('png', 'pdf') for path in files))
            self.assertEqual(sum('all_by_loss' in path.name for path in files), 4)
            self.assertEqual(sum('all_by_selection_criterion' in path.name for path in files), 4)
            by_loss_png = next(p for p in files if p.suffix == '.png' and '__1__' in p.name and 'all_by_loss' in p.name)
            by_sel_png = next(p for p in files if p.suffix == '.png' and '__1__' in p.name and 'all_by_selection_criterion' in p.name)
            self.assertEqual(by_loss_png.read_bytes()[16:24], by_sel_png.read_bytes()[16:24])
            moved = root / 'moved'
            shutil.copytree(root / 'bundle', moved)
            shutil.rmtree(root / 'bundle')
            source.unlink()
            process = subprocess.run([sys.executable, str(moved / 'plot_loss_accuracy.py'),
                                      '--config', str(moved / 'plot_config.json'),
                                      '--output-dir', str(root / 'redraw')], cwd='/', capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(len(list((root / 'redraw').rglob('*.png'))), 8)

    def test_rejects_duplicate_bars_and_unpaired_seeds_or_samples(self):
        output = base.ROOT / 'smoke_test/outputs/test_13_accuracy'
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            root = Path(temp)
            source = root / 'averages.json'
            for changed in ({}, {'loss_function': 'energy', 'seeds': [123, 999]},
                            {'loss_function': 'energy', 'samples_per_seed': [19, 20]},
                            {'loss_function': 'energy', 'zero_shot_top1_mean': .5}):
                source.write_text(json.dumps([self.row(), {**self.row(), **changed}]))
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    accuracy_plots.make_bundle(source, accuracy_plots.DEFAULT_CONFIG, root / 'bundle')

    def test_single_criterion_xtick_labels_do_not_overlap(self):
        fig, axis = accuracy_plots.plt.subplots(figsize=[12.0, 6.0], dpi=160)
        labels = []
        for loss in experiment.LOSS_FUNCTIONS:
            weights = (1.0, 2.0) if loss in experiment.WEIGHTED_LOSSES else (None,)
            for w in weights:
                labels.append(accuracy_plots._method_label(loss, w, multiline=True))
        self.assertEqual(len(labels), (len(experiment.LOSS_FUNCTIONS) - len(experiment.WEIGHTED_LOSSES)) + 2 * len(experiment.WEIGHTED_LOSSES))
        axis.bar(range(len(labels)), [55.0] * len(labels), width=0.58)
        axis.set_xlim(-0.6, len(labels) - 0.4)
        axis.set_xticks(range(len(labels)), labels)
        axis.tick_params(labelsize=11)
        fig.tight_layout()
        accuracy_plots._resolve_xtick_overlap(fig, axis, min_gap_pt=10.0)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bboxes = sorted((t.get_window_extent(renderer) for t in axis.get_xticklabels()),
                        key=lambda b: 0.5 * (b.x0 + b.x1))
        for left, right in zip(bboxes, bboxes[1:]):
            self.assertGreater(right.x0 - left.x1, 0.0)
        accuracy_plots.plt.close(fig)

    def test_combined_selection_criterion_side_padding_scales_with_bar_width(self):
        group_width = 0.80
        n_groups, n_series = 2, 15
        slot = group_width / n_series
        bar_width = slot * 0.86
        left_bar_edge = -0.5 * group_width + 0.5 * (slot - bar_width)
        right_bar_edge = (n_groups - 1) + 0.5 * group_width - 0.5 * (slot - bar_width)
        edge_pad = min(0.16, 0.45 * bar_width)
        self.assertLess(edge_pad, bar_width)
        self.assertGreater(left_bar_edge - edge_pad, -0.45)
        self.assertLess(right_bar_edge + edge_pad, 1.45)

    def test_default_ylim_30_to_60_and_rejects_invalid_ylim(self):
        loaded = accuracy_plots.load_config(accuracy_plots.DEFAULT_CONFIG)
        self.assertEqual(loaded['axis']['ylim'], [30.0, 60.0])
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / 'bad.yaml'
            for raw in ('axis:\n  ylim: [60.0, 30.0]\n', 'axis:\n  ylim: [true, 60.0]\n', 'axis:\n  ylim: [30.0]\n'):
                bad.write_text(raw, encoding='utf-8')
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    accuracy_plots.load_config(bad)

    def test_high_delta_energy_selection_ranking_agreement_and_selection_summary_exports(self):
        # Construct 4 views where low_entropy, low_energy, and high_delta_energy behave distinctly:
        # view 0: high uniform positive logits -> lowest E, moderate H, small dE
        # view 1: all zero logits -> highest H, zero dE
        # view 2: strong single dominant positive logit [12, 1, 1] -> lowest H AND highest dE (n=1)
        # view 3: negative sharp logits [-10, -14, -14] -> low H, but tiny dE because zeroing -10 to 0 raises exp(0)=1!
        logits = torch.tensor([
            [10.0, 9.8, 9.7],
            [0.0, 0.0, 0.0],
            [12.0, 1.0, 1.0],
            [-10.0, -14.0, -14.0],
        ], dtype=torch.float32, requires_grad=True)
        sel_logits, idx_dE = experiment.select_views(logits, 1, criterion='high_delta_energy', tau=1.0, n=1)
        self.assertEqual(idx_dE.tolist(), [2])
        grad = torch.autograd.grad(sel_logits.sum(), logits, retain_graph=True)[0]
        self.assertEqual(grad.nonzero()[:, 0].unique().tolist(), [2])

        # Verify invalid n is rejected by select_views.
        for bad_n in (0, 4, True):
            with self.assertRaises(ValueError):
                experiment.select_views(logits, 1, criterion='high_delta_energy', tau=1.0, n=bad_n)

        # Verify ranking agreement against low_entropy:
        # 1) self-agreement = +1.0; 2) high_entropy = -1.0; 3) high_delta_energy aligns positively on positive CLIP-scale logits.
        clip_scale_logits = torch.tensor([
            [32.0, 20.0, 19.0],  # sharpest -> lowest H, highest dE
            [29.0, 26.0, 21.0],  # 2nd lowest H, 2nd highest dE
            [27.0, 26.5, 25.0],  # 3rd lowest H, 3rd highest dE
            [25.0, 25.0, 25.0],  # uniform -> highest H, lowest dE
        ], dtype=torch.float64)
        self_corr = experiment.compute_selection_rank_agreement(clip_scale_logits, 'low_entropy', tau=1.0, n=1)
        self.assertEqual(self_corr['rank_kendall_tau_vs_low_entropy'], 1.0)
        self.assertEqual(self_corr['rank_spearman_rho_vs_low_entropy'], 1.0)
        opp_corr = experiment.compute_selection_rank_agreement(clip_scale_logits, 'high_entropy', tau=1.0, n=1)
        self.assertAlmostEqual(opp_corr['rank_kendall_tau_vs_low_entropy'], -1.0)
        self.assertAlmostEqual(opp_corr['rank_spearman_rho_vs_low_entropy'], -1.0)
        hde_corr = experiment.compute_selection_rank_agreement(clip_scale_logits, 'high_delta_energy', tau=1.0, n=1)
        self.assertAlmostEqual(hde_corr['rank_kendall_tau_vs_low_entropy'], 1.0)
        self.assertAlmostEqual(hde_corr['rank_spearman_rho_vs_low_entropy'], 1.0)

        # Constant views or single view gracefully report undefined_reason and None correlations.
        const_corr = experiment.compute_selection_rank_agreement(torch.ones(4, 3), 'low_energy', tau=1.0, n=1)
        self.assertIsNone(const_corr['rank_kendall_tau_vs_low_entropy'])
        self.assertEqual(const_corr['rank_corr_undefined_reason'], 'constant_selection_scores')
        one_corr = experiment.compute_selection_rank_agreement(torch.tensor([[3.0, 1.0, 0.0]]), 'low_energy', tau=1.0, n=1)
        self.assertIsNone(one_corr['rank_kendall_tau_vs_low_entropy'])
        self.assertEqual(one_corr['rank_corr_undefined_reason'], 'fewer_than_2_views')

        # Auto-trigger inside adapt(): active iff len(selection_criteria) > 1.
        device = torch.device('cpu')
        raw_views = clip_scale_logits.float() - ToyClassifier().prompt_learner.ctx.detach()
        spec = dict(selection_criterion='high_delta_energy', loss_function='entropy', lambda_weight=None, learning_rate=0.01)
        single_args = SimpleNamespace(tau=1.0, n=1, selection_count=1, weight_decay=0.0, selection_criteria=['high_delta_energy'])
        _, diag_single = experiment.adapt(ToyClassifier(), raw_views, spec, single_args, device, experiment.shared.make_scaler(device))
        self.assertNotIn('rank_kendall_tau_vs_low_entropy', diag_single)

        multi_args = SimpleNamespace(
            tau=1.0, n=1, selection_count=1, weight_decay=0.0,
            selection_criteria=['low_entropy', 'low_energy', 'high_delta_energy'],
        )
        _, diag_multi = experiment.adapt(ToyClassifier(), raw_views, spec, multi_args, device, experiment.shared.make_scaler(device))
        self.assertAlmostEqual(diag_multi['rank_kendall_tau_vs_low_entropy'], 1.0)
        self.assertAlmostEqual(diag_multi['rank_spearman_rho_vs_low_entropy'], 1.0)
        self.assertEqual(diag_multi['rank_views'], 4)

        # Verify write_task_accuracy + write_accuracy_summaries + 3-criterion plots.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            measured = base.compute_metrics(torch.tensor([5.0, 2.0, 1.0]), ['energy', 'entropy'])
            results = []
            criteria_configs = [
                ('low_entropy', 0.90, -29.5, 0.85, 1.0, 1.0, ['wrong_to_correct', 'correct_to_correct', 'wrong_to_correct', 'correct_to_wrong']),
                ('low_energy', 1.95, -30.4, 0.62, 0.35, 0.48, ['wrong_to_correct', 'correct_to_wrong', 'wrong_to_wrong', 'correct_to_wrong']),
                ('high_delta_energy', 0.96, -29.6, 0.92, 0.88, 0.95, ['wrong_to_correct', 'correct_to_correct', 'wrong_to_correct', 'correct_to_correct']),
            ]
            for crit, h_sel, e_sel, de_sel, kt, sr, transitions in criteria_configs:
                task_dir = root / f'selection_{crit}'
                records = [
                    dict(
                        zero_shot_correct=t.startswith('correct_'),
                        tpt_correct=t.endswith('_correct'),
                        accuracy_transition=t,
                        zero_shot=measured,
                        tpt=measured,
                        optimizer_entropy=h_sel,
                        optimizer_energy=e_sel,
                        optimizer_delta_energy=de_sel,
                        optimizer_loss=h_sel,
                        prompt_update_l2=0.02,
                        rank_views=64,
                        rank_kendall_tau_vs_low_entropy=kt,
                        rank_spearman_rho_vs_low_entropy=sr,
                        rank_corr_undefined_reason=None,
                    )
                    for t in transitions
                ]
                zs_acc = sum(r['zero_shot_correct'] for r in records) / len(records)
                tpt_acc = sum(r['tpt_correct'] for r in records) / len(records)
                res = dict(
                    model='ViT-B/16', dataset='imagenet-a', seed=42, learning_rate=0.003, tau=1.0, n=3,
                    selection_key='fraction_0p1', selection_count=6, selection_criterion=crit,
                    loss_function='entropy', lambda_weight=None,
                    samples=len(records), zero_shot_top1=zs_acc, tpt_top1=tpt_acc,
                )
                experiment.write_task_accuracy(task_dir, records, res)
                results.append(res)

            experiment.write_accuracy_summaries(root, results, [42], complete=True, planned_total=3)
            sel_json = json.loads(artifact_path(root / 'summary/selection_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(len(sel_json), 3)
            by_crit = {r['selection_criterion']: r for r in sel_json}
            self.assertEqual(by_crit['high_delta_energy']['wrong_to_correct'], 2)
            self.assertEqual(by_crit['high_delta_energy']['correct_to_wrong'], 0)
            self.assertEqual(by_crit['high_delta_energy']['net_correct_gain'], 2)
            self.assertAlmostEqual(by_crit['high_delta_energy']['selected_delta_energy_mean'], 0.92)
            self.assertAlmostEqual(by_crit['low_energy']['selected_energy_mean'], -30.4)

            rank_json = json.loads(artifact_path(root / 'summary/selection_ranking_correlation.json').read_text(encoding='utf-8'))
            self.assertEqual([r['selection_criterion'] for r in rank_json], ['low_entropy', 'low_energy', 'high_delta_energy'])
            self.assertAlmostEqual(rank_json[2]['kendall_tau_mean'], 0.88)
            self.assertAlmostEqual(rank_json[2]['spearman_rho_mean'], 0.95)

            sel_md = artifact_path(root / 'summary/selection_summary.md').read_text(encoding='utf-8')
            acc_md = artifact_path(root / 'summary/accuracy_results.md').read_text(encoding='utf-8')
            for expected_col in ('选中视图平均熵', '选中视图平均 Energy', '纠错数 (W→C)', '误伤数 (C→W)', '净增样本', "Kendall's Tau", "Spearman's Rho"):
                self.assertIn(expected_col, sel_md)
                self.assertIn(expected_col, acc_md)

            # Verify 3-criterion accuracy plots render cleanly.
            style = root / 'style.yaml'
            style.write_text('output:\n  dpi: 40\n  formats:\n    - png\n', encoding='utf-8')
            plot_files = accuracy_plots.make_bundle(
                artifact_path(root / 'summary/average_accuracy_results.json'), style, root / 'plots',
            )
            self.assertEqual(len(plot_files), 5)

    def test_entropy_coalesces_across_n_and_high_delta_energy_locks_same_n_with_loss(self):
        args = SimpleNamespace(
            **{
                **experiment.DEFAULTS,
                'output_root': Path('/tmp/coalesce_check'),
                'devices': ['cpu'],
                'datasets': ['imagenet-a'],
                'models': ['ViT-B/16'],
                'seeds': [42],
                'n': [1, 2, 3],
                'learning_rates': [0.003],
                'selection_criteria': ['low_entropy', 'low_energy', 'high_delta_energy'],
                'loss_functions': ['entropy', 'entropy_minus_delta_energy', 'neg_delta_energy'],
                'lambdas': [1.0],
            }
        )
        specs = experiment.build_tasks(args)
        # 1 dataset * 1 seed * 3 n * 3 criteria * 3 objectives = 27 task outputs.
        self.assertEqual(len(specs), 27)
        groups = base.group_specs_for_execution(args, specs, coalesce_key_fn=experiment.n_invariant_coalesce_key)
        # (low_entropy, entropy) across n=[1,2,3] -> 1 GPU group (saves 2 runs)
        # (low_energy, entropy) across n=[1,2,3] -> 1 GPU group (saves 2 runs)
        # (high_delta_energy, entropy) depends on n via selection -> 3 separate GPU groups!
        # All Delta Energy losses depend on n -> separate GPU groups!
        # Total GPU runs = 27 - 4 = 23.
        self.assertEqual(len(groups), 23)
        coalesced = [g for g in groups if len(g) > 1]
        self.assertEqual(len(coalesced), 2)
        for g in coalesced:
            self.assertEqual([s['n'] for s in g], [1, 2, 3])
            self.assertTrue(all(s['loss_function'] == 'entropy' for s in g))
            self.assertNotEqual(g[0]['selection_criterion'], 'high_delta_energy')

        # Verify strict selection_n == loss_n == task_n for high_delta_energy + Delta Energy losses.
        for s in specs:
            if s['selection_criterion'] == 'high_delta_energy':
                self.assertEqual(s['selection_n'], s['n'])
                self.assertEqual(s['args']['n'], s['n'])
                if s['loss_function'] in experiment.DELTA_ENERGY_LOSSES:
                    self.assertEqual(s['loss_n'], s['n'])
                    self.assertEqual(s['selection_n'], s['loss_n'])
            else:
                self.assertIsNone(s['selection_n'])

        # Tampering with selection_n, loss_n, or args.n must immediately fail in resolve_task_n / adapt.
        valid_hde = next(
            s for s in specs
            if s['selection_criterion'] == 'high_delta_energy' and s['loss_function'] == 'entropy_minus_delta_energy' and s['n'] == 2
        )
        self.assertEqual(experiment.resolve_task_n(valid_hde, SimpleNamespace(**valid_hde['args'])), 2)
        for bad_override in ({'selection_n': 1}, {'loss_n': 3}, {'n': 1}):
            tampered = {**valid_hde, **bad_override}
            with self.subTest(bad_override=bad_override), self.assertRaises(ValueError):
                experiment.resolve_task_n(tampered, SimpleNamespace(**valid_hde['args']))

        # Verify adapt() computes distinct _per_n_diagnostics for coalesced entropy siblings in a single forward/step.
        device = torch.device('cpu')
        raw_views = torch.tensor([
            [30.0, 25.0, 10.0],
            [28.0, 27.0, 12.0],
        ], dtype=torch.float32) - ToyClassifier().prompt_learner.ctx.detach()
        primary_ent = dict(coalesced[0][0], sibling_specs=coalesced[0][1:])
        p_args = SimpleNamespace(**{**primary_ent['args'], 'selection_count': 1})
        _, diag = experiment.adapt(ToyClassifier(), raw_views, primary_ent, p_args, device, experiment.shared.make_scaler(device))
        self.assertIn('_per_n_diagnostics', diag)
        self.assertEqual(set(diag['_per_n_diagnostics']), {2, 3})
        self.assertNotAlmostEqual(diag['optimizer_delta_energy'], diag['_per_n_diagnostics'][2]['optimizer_delta_energy'])

        # Verify format_accuracy_markdown collapses n-invariant rows in Section 2 while keeping per-n baselines in Section 3.
        md_rows = [
            dict(
                model='ViT-B/16', dataset='imagenet-a', seed=42, learning_rate=0.003, tau=1.0, n=n_val,
                selection_key='count_1', selection_count=1, selection_criterion=crit,
                loss_function=loss, lambda_weight=None, samples=100, zero_shot_top1=0.48,
                tpt_top1=0.54 if (loss == 'entropy' and crit == 'low_entropy') else (0.53 + 0.005 * n_val),
                top1_gain=0.06 if (loss == 'entropy' and crit == 'low_entropy') else (0.05 + 0.005 * n_val),
            )
            for n_val in (1, 2, 3)
            for crit in ('low_entropy', 'high_delta_energy')
            for loss in ('entropy', 'neg_delta_energy')
        ]
        md_text = experiment.format_accuracy_markdown(md_rows, complete=True, planned_total=len(md_rows))
        sec2 = md_text.split('## 2. 总结果（全部已完成任务）')[1].split('## 3.')[0]
        self.assertIn('| 1,2,3 | count_1 (k=1) | `low_entropy` | entropy |', sec2)
        # Under high_delta_energy, entropy depends on n via selection, so n=1, 2, 3 stay separate in Section 2.
        self.assertIn('| 1 | count_1 (k=1) | `high_delta_energy` | entropy |', sec2)
        self.assertIn('| 3 | count_1 (k=1) | `high_delta_energy` |', sec2)

    def test_multi_mask_p_locks_selection_and_loss_p_without_duplicating_non_de2_tasks_and_plots_cleanly(self):
        args = SimpleNamespace(
            **{
                **experiment.DEFAULTS,
                'output_root': Path('/tmp/de2_multi_p_check'),
                'devices': ['cpu'],
                'datasets': ['imagenet-a'],
                'models': ['ViT-B/16'],
                'seeds': [42],
                'n': [1, 3],
                'mask_p': [0.1, 0.2],
                'learning_rates': [0.003],
                'selection_criteria': ['low_entropy', 'low_delta_energy2', 'high_delta_energy2'],
                'loss_functions': ['entropy', 'entropy_plus_delta_energy2', 'neg_delta_energy2'],
                'lambdas': [1.0],
            }
        )
        specs = experiment.build_tasks(args)
        # Per n (2 values of n):
        # - low_entropy + entropy: non-DE2 -> 1 task (mask_p=None)
        # - low_entropy + entropy_plus_delta_energy2: 2 tasks (p=0.1, 0.2)
        # - low_entropy + neg_delta_energy2: 2 tasks (p=0.1, 0.2)
        # - low_delta_energy2 + {3 losses}: 3 * 2 = 6 tasks (locked p=0.1, 0.2)
        # - high_delta_energy2 + {3 losses}: 3 * 2 = 6 tasks (locked p=0.1, 0.2)
        # Total per n = 1 + 2 + 2 + 6 + 6 = 17; across n=[1, 3] = 34 unique task roots!
        self.assertEqual(len(specs), 34)
        self.assertEqual(len({s['task_root'] for s in specs}), 34)

        # Since none of these criteria/losses depend on top-n zeroing, every task coalesces across n=[1, 3]
        # strictly within matching mask_p -> 17 GPU execution groups!
        groups = base.group_specs_for_execution(args, specs, coalesce_key_fn=experiment.n_invariant_coalesce_key)
        self.assertEqual(len(groups), 17)
        self.assertTrue(all(len(g) == 2 and {s['n'] for s in g} == {1, 3} for g in groups))
        self.assertTrue(all(len({s['mask_p'] for s in g}) == 1 for g in groups))

        # Verify strict selection_p == loss_p == mask_p locking and tamper rejection.
        for s in specs:
            if s['selection_criterion'] == 'low_entropy' and s['loss_function'] == 'entropy':
                self.assertIsNone(s['mask_p'])
                self.assertIsNone(s['selection_p'])
                self.assertIsNone(s['loss_p'])
            elif s['selection_criterion'] in experiment.DELTA_ENERGY2_SELECTION_CRITERIA:
                self.assertIn(s['mask_p'], (0.1, 0.2))
                self.assertEqual(s['selection_p'], s['mask_p'])
                if s['loss_function'] in experiment.DELTA_ENERGY2_LOSSES:
                    self.assertEqual(s['loss_p'], s['mask_p'])
                    self.assertEqual(s['selection_p'], s['loss_p'])
        sample_locked = next(
            s for s in specs
            if s['selection_criterion'] == 'low_delta_energy2'
            and s['loss_function'] == 'entropy_plus_delta_energy2'
            and s['mask_p'] == 0.2
        )
        self.assertEqual(experiment.resolve_task_mask_p(sample_locked, SimpleNamespace(**sample_locked['args'])), 0.2)
        for bad in ({'selection_p': 0.1}, {'loss_p': 0.1}, {'mask_p': 0.1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                experiment.resolve_task_mask_p({**sample_locked, **bad}, SimpleNamespace(**sample_locked['args']))

        # Verify multi-mask_p accuracy summaries + bar charts render side-by-side without collisions.
        output = base.ROOT / 'smoke_test/outputs/test_13_accuracy'
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            root = Path(temp)
            results = []
            for idx, s in enumerate(specs):
                if s['n'] != 1:
                    continue
                results.append(dict(
                    model=s['model'], dataset=s['dataset'], seed=s['seed'],
                    learning_rate=s['learning_rate'], tau=1.0, n=1,
                    selection_key=s['selection_key'], selection_count=s['selection_count'],
                    selection_criterion=s['selection_criterion'],
                    loss_function=s['loss_function'], lambda_weight=s['lambda_weight'],
                    mask_p=s['mask_p'], selection_p=s['selection_p'], loss_p=s['loss_p'],
                    samples=20, zero_shot_top1=0.45, tpt_top1=0.48 + 0.004 * idx,
                    rank_correlation_vs_low_entropy={
                        'reference_criterion': 'low_entropy',
                        'selection_criterion': s['selection_criterion'],
                        'views': 64,
                        'samples': 20,
                        'valid_samples': 20,
                        'invalid_samples': 0,
                        'kendall_tau_mean': 1.0 if s['selection_criterion'] == 'low_entropy' else (0.62 if s['mask_p'] == 0.1 else 0.71),
                        'kendall_tau_std': 0.05,
                        'spearman_rho_mean': 1.0 if s['selection_criterion'] == 'low_entropy' else (0.75 if s['mask_p'] == 0.1 else 0.83),
                        'spearman_rho_std': 0.04,
                        'std_ddof': 0,
                    },
                ))
            experiment.write_accuracy_summaries(root, results, [42], complete=True, planned_total=len(results))
            acc_md = artifact_path(root / 'summary/accuracy_results.md').read_text(encoding='utf-8')
            self.assertIn('p=10%', acc_md)
            self.assertIn('p=20%', acc_md)
            style = root / 'style.yaml'
            style.write_text('output:\n  dpi: 40\n  formats:\n    - png\n', encoding='utf-8')
            plot_files = accuracy_plots.make_bundle(
                artifact_path(root / 'summary/average_accuracy_results.json'), style, root / 'plots',
            )
            # 5 effective criteria (low_entropy, low_de2_p0p1, low_de2_p0p2, high_de2_p0p1, high_de2_p0p2) + 2 combined = 7 PNGs!
            self.assertEqual(len(plot_files), 7)



if __name__ == '__main__':
    unittest.main()
