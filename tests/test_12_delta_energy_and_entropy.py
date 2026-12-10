from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import importlib
from contextlib import redirect_stderr
import io
import math
from pathlib import Path
import json
import sys
import tempfile
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import subprocess

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
energy = importlib.import_module('12_evaluate_delta_energy_and_entropy')
rebuild = importlib.import_module('12_rebuild_delta_energy_and_entropy')


class DeltaEnergyTest(unittest.TestCase):
    def test_e1_averages_only_top_n_independent_removals_with_all_classes_inside(self):
        logits = torch.tensor([1., 4., -2., 3., .5], dtype=torch.float64)
        tau = 1.7
        ranking = [1, 3, 0, 4, 2]
        expected_ec = [-math.log(1 + sum(math.exp(value / tau) for j, value in enumerate(logits.tolist())
                                       if j != rank)) for rank in ranking]
        for n in (1, 2, 5):
            measured = energy.compute_energy(logits, tau=tau, n=n)
            self.assertEqual(measured['top_class_indices'], ranking[:n])
            self.assertEqual(len(measured['Ec']), n)
            for actual, expected in zip(measured['Ec'], expected_ec[:n]):
                self.assertAlmostEqual(actual, expected, places=12)
            self.assertAlmostEqual(measured['E1'], sum(expected_ec[:n]) / n, places=12)
        actual = energy.compute_energy(logits, tau=tau, n=2)['E1']
        self.assertNotAlmostEqual(actual, sum(expected_ec) / len(expected_ec))
        self.assertNotAlmostEqual(actual, -math.log(1 + math.exp(3 / tau)))
        tied = energy.compute_energy(torch.tensor([1., 4., 4., 3.]), n=2)
        self.assertEqual(tied['top_class_indices'], [1, 2])

    def make_args(self, root, **overrides):
        return SimpleNamespace(**{**energy.DEFAULTS, 'output_root': root,
                                  'devices': ['cpu:0', 'cpu:1'], 'metrics': ['energy'], **overrides})

    def test_config_multi_n_cli_overrides_and_legacy_scalar(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = artifact_path(Path(temporary) / 'config.yaml')
            writable(config).write_text('datasets:\n  - imagenet-a\ndevices:\n  - cpu\nn:\n  - 1\n  - 3\n')
            args, _ = energy.parse_args(['--config', str(config), '--seeds', '42', '123', '--no-plot'])
            self.assertEqual(args.n, [1, 3])
            self.assertEqual(args.seeds, [42, 123])
            args, _ = energy.parse_args(['--config', str(config), '--n', '2', '4', '--no-plot'])
            self.assertEqual(args.n, [2, 4])
            writable(config).write_text('devices:\n  - cpu\nn: 5\n')
            self.assertEqual(energy.parse_args(['--config', str(config), '--no-plot'])[0].n, [5])
            for invalid in ('[]', '[1, 1]', '[true]', '[0]', '[201]'):
                writable(config).write_text(f'devices:\n  - cpu\nn: {invalid}\n')
                with self.subTest(n=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    energy.parse_args(['--config', str(config), '--datasets', 'imagenet-a', '--no-plot'])

    def test_grid_has_unique_paths_and_scalar_task_n(self):
        args = self.make_args(Path('/tmp/grid'), datasets=['imagenet-a', 'imagenet-r'],
                              seeds=[42, 123], n=[1, 2], models=['RN50', 'ViT-B/16'], learning_rates=[.001, .003])
        tasks = energy.build_tasks(args)
        self.assertEqual(len(tasks), 32)
        self.assertEqual(len({t['task_root'] for t in tasks}), 32)
        for task in tasks:
            parts = Path(task['task_root']).relative_to(args.output_root).parts
            self.assertEqual(parts[:2], (task['dataset'], f"n_{task['n']}"))
            self.assertEqual(parts[-1], f"seed_{task['seed']}")
            self.assertEqual(task['args']['n'], task['n'])
        args.models, args.learning_rates = ['ViT-B/16'], [.003]
        self.assertEqual(len(Path(energy.build_tasks(args)[0]['task_root']).relative_to(args.output_root).parts), 3)

    def test_shared_queue_uses_idle_device_across_seeds_and_n(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.make_args(Path(temporary), seeds=[42, 123], n=[1, 2])
            specs = energy.build_tasks(args)
            barrier, advanced, guard = Barrier(2), Event(), Lock()
            active, seen, calls = set(), set(), []

            def fake_runner(config_path, device, position, **kwargs):
                spec = json.loads(config_path.read_text())
                with guard:
                    self.assertNotIn(device, active)
                    active.add(device)
                    calls.append((device, spec['seed'], spec['n']))
                    first = device not in seen
                    seen.add(device)
                if first:
                    barrier.wait(timeout=10)
                if device == 'cpu:0':
                    self.assertTrue(advanced.wait(timeout=10))
                if spec['seed'] == 123:
                    advanced.set()
                identity = {key: spec[key] for key in ('model', 'dataset', 'seed', 'n', 'learning_rate')}
                identity['tau'] = 1.
                records = [dict(zero_shot_correct=True, accuracy_transition='correct_to_correct',
                                zero_shot={'delta_energy': spec['n']}, tpt={'delta_energy': spec['n']})]
                rows = [{**identity, **row} for row in energy.summarize(records)]
                energy.write_tables(artifact_scope(config_path.parent), 'results', rows)
                energy.shared.atomic_write_json(artifact_path(config_path.parent / 'COMPLETED.json'), identity)
                with guard:
                    active.remove(device)

            results = energy.run_tasks(args, specs, task_runner=fake_runner)
            self.assertEqual(len(results), 4)
            self.assertEqual(len({(seed, n) for _, seed, n in calls}), 4)
            self.assertTrue(advanced.is_set())
            averages = json.loads((artifact_path(args.output_root / 'summary/average_results.json')).read_text())
            self.assertEqual({r['n'] for r in averages}, {1, 2})
            self.assertTrue(all(r['seed_count'] == 2 for r in averages))
            self.assertTrue((artifact_path(args.output_root / 'summary/by_dataset/imagenet-a/seed_42/results.csv')).is_file())

    def test_gpu_uuid_lock_blocks_other_process_and_releases(self):
        with tempfile.TemporaryDirectory() as temporary:
            uuid = str(Path(temporary))
            lock_path = Path(tempfile.gettempdir()) / f'delta_energy_gpu_locks_{energy.os.getuid()}' / (energy.hashlib.sha256(uuid.encode()).hexdigest() + '.lock')
            code = ('import fcntl,sys; f=open(sys.argv[1], "a+"); '
                    'fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)')
            with patch.object(energy.torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid=uuid)):
                with energy.gpu_lease('cuda:0', Event()) as acquired:
                    self.assertTrue(acquired)
                    process = subprocess.run([sys.executable, '-c', code, str(lock_path)], capture_output=True)
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn(b'BlockingIOError', process.stderr)
                subprocess.run([sys.executable, '-c', code, str(lock_path)], check=True)
            lock_path.unlink()

    def test_task_failure_preserves_records_without_final_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.make_args(Path(temporary), devices=['cpu'], n=[1])
            def fail(config, *args, **kwargs):
                raise RuntimeError('fixture failure')
            specs = energy.build_tasks(args)
            with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                energy.run_tasks(args, specs, task_runner=fail)
            task = Path(specs[0]['task_root'])
            self.assertTrue((artifact_path(task / 'task_config.json')).is_file())
            self.assertTrue((artifact_path(task / 'FAILED.json')).is_file())
            self.assertFalse((artifact_path(args.output_root / 'summary/results.json')).exists())

    def test_literal_formula_zeroes_logit_and_independently_removes_each_rank(self):
        logits = torch.tensor([2., -1., 1.], dtype=torch.float64)
        original = logits.clone()
        result = energy.compute_energy(logits, tau=2., n=2)
        e0 = -math.log(math.exp(1) + math.exp(-0.5) + math.exp(0.5))
        ec1 = -math.log(1 + math.exp(-0.5) + math.exp(0.5))
        ec2 = -math.log(math.exp(1) + math.exp(-0.5) + 1)
        self.assertEqual(result['top_class_indices'], [0, 2])
        self.assertAlmostEqual(result['E0'], e0)
        self.assertAlmostEqual(result['E1'], (ec1 + ec2) / 2)
        for actual, expected in zip(result['Ec'], (ec1, ec2)):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(result['delta_energy'], (ec1 + ec2) / 2 - e0)
        self.assertGreater(result['delta_energy'], 0.)
        torch.testing.assert_close(logits, original)

    def test_negative_logits_and_extreme_logits(self):
        self.assertAlmostEqual(energy.compute_energy(torch.tensor([-3., -4.]))['E1'], -math.log(1 + math.exp(-4)))
        self.assertLess(energy.compute_energy(torch.tensor([-3., -4.]))['delta_energy'], 0.)
        self.assertEqual(energy.compute_energy(torch.zeros(3))['delta_energy'], 0.)
        result = energy.compute_energy(torch.tensor([10000., 9999., -10000.]))
        self.assertTrue(all(math.isfinite(result[k]) for k in ('E0', 'E1', 'delta_energy')))
        self.assertAlmostEqual(result['E1'], -9999.)
        # Zeroing the only class is legal and leaves exactly exp(0).
        self.assertEqual(energy.compute_energy(torch.tensor([4.]))['E1'], 0.)

    def test_each_stage_ranks_its_own_logits(self):
        self.assertEqual(energy.compute_energy(torch.tensor([1., 4.]))['top_class_indices'], [1])
        self.assertEqual(energy.compute_energy(torch.tensor([5., 2.]))['top_class_indices'], [0])
        self.assertEqual(energy.compute_energy(torch.tensor([2., 2.]))['top_class_indices'], [0])

    def test_invalid_inputs_fail(self):
        for kwargs in ({'tau': 0}, {'tau': -1}, {'tau': float('nan')}, {'n': 0}, {'n': 3}, {'n': True}):
            with self.assertRaises(ValueError):
                energy.compute_energy(torch.ones(2), **kwargs)
        for value in (torch.tensor([]), torch.ones(1, 2), torch.tensor([float('inf')])):
            with self.assertRaises(ValueError):
                energy.compute_energy(value)

    def test_entropy_redistributes_ranked_probability_independently(self):
        probabilities = torch.tensor([.6, .3, .1], dtype=torch.float64)
        logits = probabilities.log()
        original = logits.clone()
        result = energy.compute_entropy(logits, n=2)
        expected_h0 = -sum(p * math.log(p) for p in (.6, .3, .1))
        # c=1: [0, .6, .4]; c=2 independently: [.75, 0, .25].
        expected_hc = [-sum(p * math.log(p) for p in q) for q in ((.6, .4), (.75, .25))]
        self.assertEqual(result['top_class_indices'], [0, 1])
        self.assertAlmostEqual(result['H0'], expected_h0)
        for actual, expected in zip(result['Hc'], expected_hc):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(result['H1'], sum(expected_hc) / 2)
        self.assertAlmostEqual(result['delta_entropy'], sum(expected_hc) / 2 - expected_h0)
        torch.testing.assert_close(logits, original)

    def test_entropy_extremes_ties_negative_delta_and_all_ranks(self):
        result = energy.compute_entropy(torch.tensor([10000., -10000., -10000.]), n=3)
        self.assertEqual(result['H0'], 0.)
        self.assertEqual(result['top_class_indices'], [0, 1, 2])
        self.assertAlmostEqual(result['Hc'][0], math.log(2))
        self.assertEqual(result['Hc'][1:], [0., 0.])
        uniform = energy.compute_entropy(torch.zeros(4), n=4)
        self.assertAlmostEqual(uniform['H0'], math.log(4))
        self.assertAlmostEqual(uniform['H1'], math.log(3))
        self.assertLess(uniform['delta_entropy'], 0.)
        self.assertEqual(energy.compute_entropy(torch.zeros(2))['H1'], 0.)
        for logits, n in ((torch.ones(1), 1), (torch.ones(2), 0), (torch.ones(2), 3),
                          (torch.ones(2), True), (torch.ones(1, 2), 1), (torch.tensor([0., float('inf')]), 1)):
            with self.subTest(logits=logits, n=n), self.assertRaises(ValueError):
                energy.compute_entropy(logits, n)

    def test_metric_selection_and_temperature_scope(self):
        logits = torch.tensor([2., 1., -1.])
        for metrics in (['energy'], ['entropy'], ['energy', 'entropy']):
            measured = energy.compute_metrics(logits, metrics, tau=2., n=2)
            self.assertEqual('E0' in measured, 'energy' in metrics)
            self.assertEqual('H0' in measured, 'entropy' in metrics)
        self.assertEqual(energy.compute_metrics(logits, ['entropy'], tau=1.),
                         energy.compute_metrics(logits, ['entropy'], tau=2.))
        with self.assertRaises(ValueError):
            energy.compute_metrics(logits, ['unknown'])

    def test_metrics_config_and_cli_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / 'config.yaml'
            config.write_text('devices:\n  - cpu\nmetrics:\n  - entropy\n')
            args, _ = energy.parse_args(['--config', str(config), '--no-plot'])
            self.assertEqual(args.metrics, ['entropy'])
            args, _ = energy.parse_args(['--config', str(config), '--metrics', 'energy', 'entropy', '--no-plot'])
            self.assertEqual(args.metrics, ['energy', 'entropy'])
            for value in ('[]', '[energy, energy]', '[unknown]', 'entropy', '[true]'):
                config.write_text(f'devices:\n  - cpu\nmetrics: {value}\n')
                with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    energy.parse_args(['--config', str(config), '--no-plot'])

    def test_metrics_statistics_and_seed_averages_stay_separate(self):
        identity = dict(model='ViT-B/16', dataset='imagenet-a', learning_rate=.003, tau=1., n=1)
        records = [dict(zero_shot_correct=True, accuracy_transition='correct_to_correct',
                        **{stage: dict(delta_energy=e, delta_entropy=h) for stage in ('zero_shot', 'tpt')})
                   for e, h in ((1., -2.), (3., -6.))]
        rows = energy.summarize(records)
        self.assertEqual(len(rows), 16)
        overall = {r['metric']: r for r in rows if r['stage'] == 'zero_shot' and r['group'] == 'all'}
        self.assertEqual(overall['energy']['mean'], 2.)
        self.assertEqual(overall['entropy']['mean'], -4.)
        self.assertEqual(overall['entropy']['variance'], 4.)
        averages = energy.average_seeds([{**identity, 'seed': seed, **r} for seed in (42, 123) for r in rows], [42, 123])
        self.assertEqual(len(averages), 16)
        means = {r['metric']: r['mean_across_seeds'] for r in averages if r['stage'] == 'tpt' and r['group'] == 'all'}
        self.assertEqual(means, {'energy': 2., 'entropy': -4.})

    def test_plots_separate_metrics_and_accept_legacy_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            measured = energy.compute_metrics(torch.tensor([2., 1., -1.]), ['energy', 'entropy'])
            records = [dict(zero_shot_correct=True, accuracy_transition='correct_to_correct', zero_shot=measured, tpt=measured)]
            energy.write_tables(root, 'results', energy.summarize(records))
            config = energy.ROOT / 'configs/visualization/12_delta_energy_and_entropy.yaml'
            custom = root / 'custom.yaml'
            custom.write_text('text:\n  ylabels:\n    entropy: Custom entropy\n')
            labels = energy.plots.load_config(custom)['text']['ylabels']
            self.assertEqual(labels['entropy'], 'Custom entropy')
            self.assertEqual(labels['energy'], 'Delta Energy (E1 − E0)')
            custom.write_text('text:\n  ylabels:\n    unknown: Invalid\n')
            with self.assertRaises(ValueError):
                energy.plots.load_config(custom)
            files = energy.plots.make_bundle(artifact_path(root / 'results.csv'), config, root / 'plots')
            self.assertEqual(len(files), 24)
            self.assertEqual({p.stem for p in files},
                             {f'{stage}_{measurement}' for stage in ('zero_shot', 'tpt')
                              for measurement in ('delta_energy', 'energy_0', 'energy_1',
                                                  'delta_entropy', 'entropy_0', 'entropy_1')})
            self.assertTrue(all(p.is_file() and p.parent.name == p.suffix[1:] for p in files))
            legacy = [{k: v for k, v in r.items() if k not in ('metric', 'quantity')}
                      for r in energy.summarize(records, ['energy']) if r['quantity'] == 'delta']
            energy.write_tables(root, 'legacy', legacy)
            self.assertEqual(len(energy.plots.generate_plots(config, artifact_path(root / 'legacy.csv'), root / 'legacy_plots')), 4)
            energy.write_tables(root, 'invalid', energy.summarize(records) * 2)
            with self.assertRaises(ValueError):
                energy.plots.generate_plots(config, artifact_path(root / 'invalid.csv'), root / 'invalid_plots')

    def test_all_measurements_have_independent_stage_group_and_seed_statistics(self):
        records = [
            dict(zero_shot_correct=True, accuracy_transition='correct_to_wrong',
                 zero_shot=dict(E0=-10., E1=-9., delta_energy=1., H0=10., H1=8., delta_entropy=-2.),
                 tpt=dict(E0=-5., E1=-3., delta_energy=2., H0=6., H1=3., delta_entropy=-3.)),
            dict(zero_shot_correct=False, accuracy_transition='wrong_to_correct',
                 zero_shot=dict(E0=-6., E1=-3., delta_energy=3., H0=12., H1=6., delta_entropy=-6.),
                 tpt=dict(E0=-1., E1=3., delta_energy=4., H0=2., H1=1., delta_entropy=-1.)),
        ]
        rows = energy.summarize(records)
        self.assertEqual(len(rows), 48)
        indexed = {(r['stage'], r['metric'], r['quantity'], r['group']): r for r in rows}
        expected = {
            ('zero_shot', 'energy', '0'): (-8., 4.), ('zero_shot', 'energy', '1'): (-6., 9.),
            ('zero_shot', 'energy', 'delta'): (2., 1.),
            ('zero_shot', 'entropy', '0'): (11., 1.), ('zero_shot', 'entropy', '1'): (7., 1.),
            ('zero_shot', 'entropy', 'delta'): (-4., 4.),
            ('tpt', 'energy', '0'): (-3., 4.), ('tpt', 'energy', '1'): (0., 9.),
            ('tpt', 'energy', 'delta'): (3., 1.),
            ('tpt', 'entropy', '0'): (4., 4.), ('tpt', 'entropy', '1'): (2., 1.),
            ('tpt', 'entropy', 'delta'): (-2., 1.),
        }
        for key, (mean, variance) in expected.items():
            row = indexed[(*key, 'all')]
            self.assertEqual((row['count'], row['mean'], row['variance']), (2, mean, variance))
        self.assertEqual(indexed['zero_shot', 'energy', '0', 'correct']['mean'], -10.)
        self.assertEqual(indexed['tpt', 'entropy', '1', 'wrong_to_correct']['mean'], 1.)
        self.assertIsNone(indexed['tpt', 'energy', '1', 'wrong_to_wrong']['variance'])
        identity = dict(model='ViT-B/16', dataset='imagenet-a', learning_rate=.003, tau=1., n=1)
        repeated = [{**identity, 'seed': seed, **row} for seed in (42, 123) for row in rows]
        averages = energy.average_seeds(repeated, [42, 123])
        self.assertEqual(len(averages), 48)
        for row in averages:
            if row['group'] == 'all':
                key = row['stage'], row['metric'], row['quantity']
                self.assertEqual(row['mean_across_seeds'], expected[key][0])
                self.assertEqual(row['variance_across_seeds'], expected[key][1])

    def test_rebuild_combined_and_entropy_only_without_inference(self):
        for metrics in (['entropy'], ['energy', 'entropy']):
            with self.subTest(metrics=metrics), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                args = self.make_args(root, devices=['cpu'], seeds=[42], n=[2], metrics=metrics)
                config = dict(seeds=[42], metrics=metrics, output_layout='dataset/n/model_lr/seed/categories_v1',
                              entropy_definition=energy.ENTROPY_DEFINITION)
                if 'energy' in metrics:
                    config['energy_definition'] = energy.DEFINITION
                energy.shared.atomic_write_text(artifact_path(root / 'resolved_config.yaml'), energy.yaml.safe_dump(config))
                spec = energy.build_tasks(args)[0]
                task = Path(spec['task_root'])
                measured = energy.compute_metrics(torch.tensor([2., 1., -1.]), metrics, n=2)
                records = [dict(zero_shot_correct=True, accuracy_transition='correct_to_correct',
                                zero_shot=dict(measured), tpt=dict(measured))]
                energy.shared.atomic_write_json(artifact_path(task / 'task_config.json'), spec)
                energy.shared.atomic_write_json(artifact_path(task / 'sample_metrics.json'), records)
                for path in (task, root):
                    energy.shared.atomic_write_json(artifact_path(path / 'COMPLETED.json'), {})
                rebuild.rebuild_run(root)
                first = artifact_path(task / 'results.json').read_text()
                rebuild.rebuild_run(root)
                self.assertEqual(first, artifact_path(task / 'results.json').read_text())
                self.assertEqual({r['metric'] for r in json.loads(first)}, set(metrics))
                self.assertEqual(len(json.loads(first)), 24 * len(metrics))
                self.assertEqual({r['quantity'] for r in json.loads(first)}, {'delta', '0', '1'})
                self.assertTrue(artifact_path(task / 'sample_metrics.csv').is_file())
                self.assertTrue(artifact_path(root / 'delta_energy_and_entropy_rebuild.json').is_file())

    def test_rebuild_cannot_invent_entropy_from_energy_only(self):
        measured = energy.compute_energy(torch.tensor([2., 1.]))
        records = [dict(zero_shot=measured, tpt=measured)]
        with self.assertRaisesRegex(ValueError, 'Missing saved entropy'):
            rebuild.correct_records(records, metrics=['entropy'])

    def test_population_variance_and_empty_transitions(self):
        records = [
            {'zero_shot_correct': True, 'accuracy_transition': 'correct_to_correct',
             'zero_shot': {'delta_energy': 1.}, 'tpt': {'delta_energy': 2.}},
            {'zero_shot_correct': False, 'accuracy_transition': 'wrong_to_correct',
             'zero_shot': {'delta_energy': 3.}, 'tpt': {'delta_energy': 6.}},
        ]
        rows = energy.summarize(records)
        self.assertEqual(len(rows), 8)
        indexed = {(r['stage'], r['group']): r for r in rows}
        self.assertEqual(indexed['zero_shot', 'all']['variance'], 1.)
        self.assertEqual(indexed['tpt', 'all']['mean'], 4.)
        self.assertEqual(indexed['tpt', 'all']['variance'], 4.)
        self.assertEqual(indexed['tpt', 'wrong_to_correct']['count'], 1)
        self.assertEqual(indexed['tpt', 'wrong_to_correct']['variance'], 0.)
        self.assertIsNone(indexed['tpt', 'correct_to_wrong']['mean'])
        self.assertIsNone(indexed['tpt', 'wrong_to_wrong']['variance'])

    def test_seed_statistics_separate_populations_and_report_missing_values(self):
        identity = dict(model='ViT-B/16', dataset='imagenet-a', learning_rate=.003,
                        tau=1., n=1, stage='tpt', group='all')
        rows = [{**identity, 'seed': seed, 'count': 2, 'mean': value, 'variance': 4., 'std': 2.}
                for seed, value in ((42, 2.), (123, 4.))]
        summary = energy.average_seeds(rows, [42, 123])[0]
        self.assertEqual(summary['mean_across_seeds'], 3.)
        self.assertAlmostEqual(summary['mean_seed_std'], math.sqrt(2))
        self.assertEqual(summary['variance_across_seeds'], 4.)
        self.assertIsNone(energy.average_seeds(rows[:1], [42])[0]['mean_seed_std'])
        with self.assertRaises(ValueError):
            energy.average_seeds(rows[:1], [42, 123])

    def test_multiple_models_have_independent_cross_seed_statistics(self):
        rows = []
        for model, mean in (('RN50', 1.), ('ViT-B/16', 10.)):
            for seed in (42, 123):
                rows.append(dict(model=model, dataset='imagenet-a', learning_rate=.003,
                                 tau=1., n=2, stage='tpt', group='all', seed=seed,
                                 count=2, mean=mean, variance=0., std=0.))
        averages = {r['model']: r for r in energy.average_seeds(rows, [42, 123])}
        self.assertEqual(averages['RN50']['mean_across_seeds'], 1.)
        self.assertEqual(averages['ViT-B/16']['mean_across_seeds'], 10.)
        self.assertTrue(all(r['seed_count'] == 2 for r in averages.values()))

    def test_rebuild_updates_all_saved_formats_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            energy.shared.atomic_write_text(artifact_path(root / 'resolved_config.yaml'),
                energy.yaml.safe_dump({'seeds': [42], 'energy_definition': {**energy.DEFINITION, 'delta_energy': 'E0 - E1'}}))
            task = root / 'task/seed_42'
            task.mkdir(parents=True)
            spec = dict(model='ViT-B/16', dataset='imagenet-a', seed=42, learning_rate=.003,
                        args={'tau': 1., 'n': 1})
            energy.shared.atomic_write_json(artifact_path(task / 'task_config.json'), spec)
            records = []
            for e1 in (-2., -1.):
                measure = dict(E0=-3., E1=e1, Ec=[e1], delta_energy=-3.-e1)
                records.append(dict(zero_shot_correct=True, accuracy_transition='correct_to_correct',
                                    zero_shot=dict(measure), tpt=dict(measure)))
            energy.shared.atomic_write_json(artifact_path(task / 'sample_energy.json'), records)
            energy.shared.atomic_write_text(artifact_path(task / 'sample_energy.jsonl'), ''.join(json.dumps(r)+'\n' for r in records))
            for path in (task, root):
                energy.shared.atomic_write_json(artifact_path(path / 'COMPLETED.json'), {'status': 'complete'})
            rebuild.rebuild_run(root)
            first = (artifact_path(task / 'results.json')).read_text()
            rebuild.rebuild_run(root)
            self.assertEqual(first, (artifact_path(task / 'results.json')).read_text())
            rows = json.loads(first)
            overall = next(r for r in rows if r['stage'] == 'zero_shot' and r['group'] == 'all')
            self.assertEqual(overall['mean'], 1.5)
            self.assertEqual(overall['variance'], .25)
            self.assertEqual(json.loads((artifact_path(task / 'sample_energy.jsonl')).read_text().splitlines()[0])['tpt']['delta_energy'], 1.)
            for path in (task, root / 'summary/by_seed/seed_42', root / 'summary'):
                for extension in ('json', 'csv', 'md'):
                    self.assertTrue((artifact_path(path / f'results.{extension}')).is_file())
            self.assertEqual(json.loads((artifact_path(root / 'summary/average_results.json')).read_text())[0]['mean_across_seeds'], 1.5)

    def test_legacy_ec_correction_and_negative_logit_delta(self):
        records = [{stage: dict(E0=-3., E1=2., Ec=[2.], delta_energy=-5.)
                    for stage in ('zero_shot', 'tpt')}]
        corrected = rebuild.correct_records(records, legacy_positive_ec=True)
        self.assertEqual(corrected[0]['zero_shot']['E1'], -2.)
        self.assertEqual(corrected[0]['zero_shot']['delta_energy'], 1.)
        self.assertEqual(rebuild.correct_records(corrected)[0]['zero_shot']['delta_energy'], 1.)

    def test_rebuild_discovers_new_multi_n_layout_and_keeps_seed_groups_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = self.make_args(root, datasets=['imagenet-a', 'imagenet-r'], seeds=[42, 123], n=[1, 2])
            energy.shared.atomic_write_text(artifact_path(root / 'resolved_config.yaml'), energy.yaml.safe_dump(
                {'seeds': args.seeds, 'energy_definition': energy.DEFINITION, 'output_layout': 'dataset/seed/n'}))
            for spec in energy.build_tasks(args):
                task = Path(spec['task_root'])
                task.mkdir(parents=True)
                energy.shared.atomic_write_json(artifact_path(task / 'task_config.json'), spec)
                measure = dict(E0=-3., E1=-2., Ec=[-2.] * spec['n'], delta_energy=1.)
                records = [dict(zero_shot_correct=True, accuracy_transition='correct_to_correct',
                                zero_shot=dict(measure), tpt=dict(measure))]
                energy.shared.atomic_write_json(artifact_path(task / 'sample_energy.json'), records)
                energy.shared.atomic_write_json(artifact_path(task / 'COMPLETED.json'), {})
            energy.shared.atomic_write_json(artifact_path(root / 'COMPLETED.json'), {})
            report = rebuild.rebuild_run(root)
            self.assertEqual(len(report['tasks']), 8)
            averages = json.loads((artifact_path(root / 'summary/average_results.json')).read_text())
            self.assertEqual(len(averages), 96)
            self.assertTrue(all(r['seed_count'] == 2 for r in averages))
            for dataset in args.datasets:
                for seed in args.seeds:
                    rows = json.loads((artifact_path(root / 'summary/by_dataset' / dataset / f'seed_{seed}/results.json')).read_text())
                    self.assertEqual({r['n'] for r in rows}, {1, 2})
                    self.assertTrue(all(r['dataset'] == dataset and r['seed'] == seed for r in rows))


if __name__ == '__main__':
    unittest.main()
