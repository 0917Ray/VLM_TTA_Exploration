from __future__ import annotations

from contextlib import redirect_stderr
import importlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
experiment = importlib.import_module('14_evaluate_entropy_energy_rank_correlation')
from artifact_paths import artifact_path


class RankCorrelationTests(unittest.TestCase):
    def test_energy_entropy_and_paired_ranks_not_permutation_arrays(self):
        # Entropy order [2,0,3,1], energy order [2,3,1,0]. Correlating the
        # permutation arrays gives the WRONG rho=-0.4 rather than +0.4.
        d = torch.tensor([3., 1., 4., 2.], dtype=torch.float64)
        original = torch.stack((torch.zeros_like(d), d), dim=1)
        desired_energy = torch.tensor([3., 2., 0., 1.], dtype=torch.float64)
        offsets = -original.logsumexp(-1) - desired_energy
        logits = original + offsets[:, None]
        result = experiment.compute_view_rankings(logits)
        self.assertEqual(result['entropy_order'], [2, 0, 3, 1])
        self.assertEqual(result['energy_order'], [2, 3, 1, 0])
        self.assertEqual(result['entropy_ranks'], [2., 4., 1., 3.])
        self.assertEqual(result['energy_ranks'], [4., 3., 1., 2.])
        self.assertAlmostEqual(result['spearman_rho'], .4)
        self.assertAlmostEqual(result['kendall_tau'], 1 / 3)
        for i, row in enumerate(logits.tolist()):
            expected = -math.log(sum(math.exp(z) for z in row))
            self.assertAlmostEqual(result['energy'][i], expected)
            p = 1 / (1 + math.exp(d[i].item()))
            self.assertAlmostEqual(result['entropy'][i], -p * math.log(p) - (1-p) * math.log(1-p))
        changed = experiment.compute_view_rankings(logits, 2.)
        self.assertEqual(result['entropy'], changed['entropy'])
        for row, actual in zip(logits.tolist(), changed['energy']):
            self.assertAlmostEqual(actual, -2 * math.log(sum(math.exp(z / 2) for z in row)))

    def test_ties_constant_scores_and_extreme_logits(self):
        tied = experiment.compute_view_rankings(torch.tensor([[0., 0.], [0., 0.], [3., 0.]], dtype=torch.float64))
        self.assertEqual(tied['entropy_order'], [2, 0, 1])
        self.assertEqual(tied['entropy_ranks'], [2.5, 2.5, 1.])
        self.assertAlmostEqual(tied['kendall_tau'], 1.)
        self.assertAlmostEqual(tied['spearman_rho'], 1.)
        partial = experiment.compute_view_rankings(torch.tensor([[0., 0.], [1., 1.], [3., 0.]], dtype=torch.float64))
        self.assertAlmostEqual(partial['kendall_tau'], 2 / math.sqrt(6))
        self.assertAlmostEqual(partial['spearman_rho'], math.sqrt(3) / 2)
        constant = experiment.compute_view_rankings(torch.tensor([[0., 0.], [1., 1.]]))
        self.assertIsNone(constant['kendall_tau'])
        self.assertIsNone(constant['spearman_rho'])
        self.assertIsNotNone(constant['undefined_reason'])
        extreme = experiment.compute_view_rankings(torch.tensor([[10000., -10000.], [0., 0.]]))
        self.assertTrue(all(math.isfinite(x) for x in extreme['entropy'] + extreme['energy']))
        for tau in (0., -1., float('nan'), True):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                experiment.compute_view_rankings(torch.ones(2, 2), tau)

    def test_population_stats_exclude_undefined_and_cross_seed_does_not_mix_views(self):
        records = [dict(kendall_tau=-1., spearman_rho=-1.), dict(kendall_tau=1., spearman_rho=1.),
                   dict(kendall_tau=None, spearman_rho=None)]
        rows = experiment.summarize(records)
        for row in rows:
            self.assertEqual((row['count'], row['valid_count'], row['invalid_count']), (3, 2, 1))
            self.assertEqual((row['mean'], row['std']), (0., 1.))
        all_rows = [dict(dataset='imagenet-a', model='ViT-B/16', tau=1., views=views, seed=seed,
                         **{**row, 'mean': seed / 10})
                    for views in (4, 8) for seed in (1, 3) for row in rows]
        averaged = experiment.average_seeds(all_rows, [1, 3])
        self.assertEqual(len(averaged), 4)
        self.assertEqual({r['views'] for r in averaged}, {4, 8})
        self.assertTrue(all(abs(r['mean_across_seeds'] - .2) < 1e-14 for r in averaged))
        self.assertTrue(all(abs(r['mean_seed_std'] - math.sqrt(.02)) < 1e-14 for r in averaged))
        with self.assertRaises(ValueError):
            experiment.average_seeds(all_rows[:-1], [1, 3])

    def args(self, root, **overrides):
        return SimpleNamespace(**{**experiment.DEFAULTS, 'output_root': Path(root),
                                  'devices': ['cpu:0', 'cpu:1'], 'views': [4, 8],
                                  'seeds': [42, 123], **overrides})

    def test_task_cartesian_product_unique_outputs(self):
        args = self.args('/grid', datasets=['imagenet-a', 'imagenet-r'], models=['RN50', 'ViT-B/16'])
        specs = experiment.build_tasks(args)
        self.assertEqual(len(specs), 16)
        self.assertEqual(len({s['task_root'] for s in specs}), 16)
        self.assertTrue(all(s['views'] == s['args']['views'] for s in specs))

    def test_config_cli_precedence_and_reject_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            path.write_text('devices: [cpu]\nviews: [4, 8]\n')
            with patch.object(Path, 'exists', return_value=True):
                args, _ = experiment.parse_args(['--config', str(path), '--views', '6', '10', '--tau', '2', '--no-plot'])
                self.assertEqual(args.views, [6, 10])
                self.assertEqual(args.tau, 2.)
                self.assertFalse(args.plot['enabled'])
                for field in ('views: [1]', 'views: [4, 4]', 'views: [true]', 'seeds: [true]',
                              'tau: .nan', 'devices: [cpu, "cpu:0"]', 'limit: 0', 'unknown: 1'):
                    path.write_text('devices: [cpu]\n' + field + '\n')
                    with self.subTest(field=field), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        experiment.parse_args(['--config', str(path), '--no-plot'])

    def fake_task(self, spec):
        root = Path(spec['task_root'])
        identity = {k: spec[k] for k in experiment.IDENTITY}
        rows = [{**identity, **r} for r in experiment.summarize([dict(kendall_tau=.5, spearman_rho=.6)])]
        experiment.write_tables(root, 'results', rows)
        experiment.shared.atomic_write_json(artifact_path(root / 'task_result.json'), identity)
        experiment.shared.atomic_write_json(artifact_path(root / 'COMPLETED.json'), {'status': 'complete'})
        return rows

    def test_device_queue_immediate_outputs_and_final_summary_waits_for_all_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(tmp)
            specs = experiment.build_tasks(args)
            barrier, guard = Barrier(2), Lock()
            active, seen = set(), set()

            def runner(config, device, position, **kwargs):
                spec = json.loads(config.read_text())
                with guard:
                    self.assertNotIn(device, active)
                    active.add(device)
                    first = device not in seen
                    seen.add(device)
                if first:
                    barrier.wait(timeout=10)
                self.assertFalse((args.output_root / 'summary').exists())
                self.fake_task(spec)
                with guard:
                    active.remove(device)

            results = experiment.run_tasks(args, specs, task_runner=runner)
            self.assertEqual(len(results), 4)
            self.assertEqual(seen, set(args.devices))
            self.assertTrue(all(artifact_path(Path(s['task_root']) / 'COMPLETED.json').is_file() for s in specs))
            summary = json.loads((args.output_root / 'summary/metrics/average_results.json').read_text())
            self.assertEqual({r['views'] for r in summary}, {4, 8})
            self.assertTrue(all(r['seed_count'] == 2 for r in summary))
            self.assertTrue(all((Path(s['task_root']).parent / 'summary/metrics/results.md').is_file() for s in specs))

    def test_failure_retains_finished_tasks_and_does_not_publish_final_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(tmp, devices=['cpu'])
            specs = experiment.build_tasks(args)
            count = 0
            def runner(config, *a, **kw):
                nonlocal count
                count += 1
                if count == 2:
                    raise RuntimeError('simulated worker failure')
                self.fake_task(json.loads(config.read_text()))
            with self.assertRaisesRegex(RuntimeError, 'simulated worker failure'):
                experiment.run_tasks(args, specs, task_runner=runner)
            self.assertTrue(artifact_path(Path(specs[0]['task_root']) / 'COMPLETED.json').is_file())
            self.assertTrue(artifact_path(Path(specs[1]['task_root']) / 'FAILED.json').is_file())
            self.assertFalse((args.output_root / 'summary').exists())
            saved = json.loads(artifact_path(args.output_root / 'task_results.json').read_text())
            self.assertEqual(len(saved), 1)

    def test_movable_bundle_contains_two_plots_and_handles_all_undefined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [dict(sample_index=0, kendall_tau=None, spearman_rho=None)]
            experiment.write_tables(root, 'sample_scores', records)
            source = root / 'metrics/sample_scores.csv'
            config = ROOT / 'configs/visualization/14_entropy_energy_rank_correlation.yaml'
            bundle = root / 'plots'
            figures = experiment.plots.make_bundle(source, config, bundle, 'Undefined example')
            self.assertEqual(len(figures), 4)
            self.assertTrue(all((bundle / p).stat().st_size > 0 for p in figures))
            manifest = json.loads((bundle / 'manifest.json').read_text())
            self.assertEqual(manifest['statistics']['kendall_tau']['invalid_count'], 1)
            self.assertIsNone(manifest['statistics']['kendall_tau']['mean'])
            self.assertTrue((bundle / 'plot_rank_correlation.py').is_file())


if __name__ == '__main__':
    unittest.main()
