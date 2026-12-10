"""Regression cases where the most confident augmentation contradicts the original."""

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts

from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
shared = importlib.import_module('evaluate_tpt')


class OppositeViews(nn.Module):
    def __init__(self):
        super().__init__()
        self.prompt_learner = nn.Module()
        self.prompt_learner.ctx = nn.Parameter(torch.tensor(1.))
        self.image_encoder = SimpleNamespace(input_resolution=224)
        self.seen = []

    def reset(self):
        with torch.no_grad():
            self.prompt_learner.ctx.fill_(1.)

    def forward(self, views):
        self.seen.append(views.detach().clone())
        value = views[:, 0] + self.prompt_learner.ctx - 1
        return torch.stack([value, -value], dim=1)


class OriginalViewEvaluationTest(unittest.TestCase):
    views = torch.tensor([[1.], [-4.]])  # Entropy selection must choose row 1.

    def task_patches(self, stack, module, model):
        stack.enter_context(patch.dict(sys.modules, {'clip': Mock()}))
        for name, value in (
            ('load_class_index', {}), ('load_class_names', ['a', 'b']),
            ('IdentifiedVariantDataset', [0]), ('candidate_class_indices', [0, 1]),
            ('TPTClassifier', model), ('setup_worker_logging', Mock()),
            ('DataLoader', [(list(self.views.split(1)), torch.tensor([0]), ['image'])]),
        ):
            stack.enter_context(patch.object(module, name, return_value=value))

    def test_transition_losses_and_predictions_are_original_with_selected_update(self):
        module = importlib.import_module('5_evaluate_tpt_transition_stats')
        model = OppositeViews()
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            (root / 'ViT-B-16.pt').touch()
            args = {**module.DEFAULTS, 'model_root': directory, 'num_workers': 0,
                    'views': 2, 'selection_count': 1}
            self.task_patches(stack, module, model)
            result = module.evaluate_task(args, 'ViT-B/16', 'imagenet-a', .2, 123, 'cpu', 0, directory)
            row, = json.loads(Path(result['sample_results']).read_text())
        self.assertEqual(row['selected_view_indices'], [1])
        self.assertTrue(row['zero_shot_correct'])
        self.assertAlmostEqual(row['entropy_before'], float(shared.average_entropy(torch.tensor([[1., -1.]]))))
        self.assertAlmostEqual(row['cross_entropy_before'], float(torch.nn.functional.cross_entropy(torch.tensor([[1., -1.]]), torch.tensor([0]))))
        # Confidence rises on the augmentation but falls on the original.
        self.assertGreater(row['entropy_delta'], 0.)
        self.assertGreater(row['cross_entropy_delta'], 0.)
        self.assertEqual(row['loss_transition'], 'entropy_up_ce_up')
        torch.testing.assert_close(model.seen[-1], self.views[:1])

    def test_ce_probe_target_losses_use_original_but_backward_uses_selected(self):
        module = importlib.import_module('7_evaluate_ce_probe_tta')
        model = OppositeViews()
        args = SimpleNamespace(selection_count=1, methods=['em'], optimizer='sgd',
                               learning_rate=.2, weight_decay=0., tta_steps=1,
                               project_updates=False, flip_strength=1.)
        rows = module.evaluate_sample(model, self.views, 0, 0, torch.eye(1), torch.ones(1), args)
        row, = rows
        self.assertAlmostEqual(row['initial_ce'], float(torch.nn.functional.cross_entropy(torch.tensor([[1., -1.]]), torch.tensor([0]))))
        self.assertGreater(row['delta_em'], 0.)
        self.assertGreater(row['delta_ce'], 0.)
        torch.testing.assert_close(model.seen[1], self.views[1:])
        torch.testing.assert_close(model.seen[2], self.views[:1])

    def test_datawise_lr_reports_original_entropy_and_keeps_search_objective(self):
        module = importlib.import_module('4_evaluate_datawise_lr_tpt')
        for steps in (1, 2):
            with self.subTest(steps=steps), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                root = Path(directory)
                (root / 'ViT-B-16.pt').touch()
                model = OppositeViews()
                args = {**module.DEFAULTS, 'model_root': directory, 'num_workers': 0,
                        'views': 2, 'candidate_lrs': [.2]}
                self.task_patches(stack, module, model)
                initial = model(self.views).detach()
                search_entropy = float(shared.average_entropy(initial[1:]))
                def select(*args):
                    with torch.no_grad():
                        model.prompt_learner.ctx.fill_(.5)
                    return SimpleNamespace(initial_logits=initial, initial_entropy=search_entropy,
                        candidate_entropies=[.0001], selected_lr=.2, selected_lr_index=0,
                        amp_retries=0, amp_scale=1.)
                stack.enter_context(patch.object(module, 'select_one_step_lr' if steps == 1 else 'select_multi_step_lr', side_effect=select))
                selection = dict(selection_count=1, selection_fraction=.5, selection_mode='count', selection_value=1)
                result = module.evaluate_task(args, 'ViT-B/16', 'imagenet-a', 123, steps, selection, 'cpu', 0, directory)
                row, = json.loads(Path(result['sample_results']).read_text())
                self.assertEqual(row['candidate_entropies'], [.0001])
                self.assertEqual(row['optimizer_initial_entropy'], search_entropy)
                self.assertEqual(row['optimizer_selected_entropy'], .0001)
                expected_before = float(shared.average_entropy(initial[:1]))
                expected_after = float(shared.average_entropy(torch.tensor([[.5, -.5]])))
                self.assertAlmostEqual(row['initial_entropy'], expected_before)
                self.assertAlmostEqual(row['selected_entropy'], expected_after)
                self.assertAlmostEqual(result['average_entropy_reduction'], expected_before - expected_after)
                self.assertLess(result['average_entropy_reduction'], 0.)


if __name__ == '__main__':
    unittest.main()
