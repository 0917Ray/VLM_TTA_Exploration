from __future__ import annotations

from contextlib import redirect_stderr
import importlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
experiment = importlib.import_module('15_evaluate_energy_entropy_accuracy')
plots = importlib.import_module('15_plot_energy_entropy_accuracy')
from artifact_paths import artifact_path


class EnergyEntropyAccuracyTests(unittest.TestCase):
    def test_batch_scores_and_minmax_normalized_energy(self):
        logits = torch.tensor([
            [0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [10000.0, -10000.0, -10000.0, -10000.0],
        ], dtype=torch.float32)
        scores_t1 = experiment.compute_batch_scores(logits, tau=1.0)
        scores_t2 = experiment.compute_batch_scores(logits, tau=2.0)

        # Entropy and Normalized Entropy are independent of tau
        self.assertEqual(scores_t1['entropy'], scores_t2['entropy'])
        self.assertEqual(scores_t1['normalized_entropy'], scores_t2['normalized_entropy'])

        # Row 0: uniform over 4 classes -> H = ln(4), H_norm = 1.0, E(tau=1) = -ln(4)
        self.assertAlmostEqual(scores_t1['entropy'][0], math.log(4), places=12)
        self.assertAlmostEqual(scores_t1['normalized_entropy'][0], 1.0, places=12)
        self.assertAlmostEqual(scores_t1['energy'][0], -math.log(4), places=12)
        self.assertAlmostEqual(scores_t2['energy'][0], -2.0 * math.log(4), places=12)

        # Row 2: extreme confident logit -> H = 0.0, H_norm = 0.0, finite E
        self.assertAlmostEqual(scores_t1['entropy'][2], 0.0, places=12)
        self.assertAlmostEqual(scores_t1['normalized_entropy'][2], 0.0, places=12)
        self.assertTrue(all(math.isfinite(x) for x in scores_t1['energy']))

        records = [
            {'energy': -30.0, 'entropy': 0.1, 'normalized_entropy': 0.05, 'zero_shot_correct': True},
            {'energy': -25.0, 'entropy': 0.5, 'normalized_entropy': 0.25, 'zero_shot_correct': False},
            {'energy': -10.0, 'entropy': 1.2, 'normalized_entropy': 0.60, 'zero_shot_correct': False},
        ]
        e_min, e_max, constant = experiment.attach_normalized_energy(records)
        self.assertEqual((e_min, e_max, constant), (-30.0, -10.0, False))
        self.assertAlmostEqual(records[0]['normalized_energy'], 0.0, places=12)
        self.assertAlmostEqual(records[1]['normalized_energy'], 0.25, places=12)
        self.assertAlmostEqual(records[2]['normalized_energy'], 1.0, places=12)

        const_records = [{'energy': -12.5}, {'energy': -12.5}]
        _, _, is_const = experiment.attach_normalized_energy(const_records)
        self.assertTrue(is_const)
        self.assertTrue(all(r['normalized_energy'] is None for r in const_records))
        self.assertTrue(all(r['normalized_energy_undefined_reason'] == 'constant_energy' for r in const_records))

    def test_exact_decimal_binning_boundaries_and_empty_vs_zero_accuracy(self):
        bins_ne = experiment.build_bins('normalized_energy', 0.1, 200)
        self.assertEqual(len(bins_ne), 10)
        self.assertEqual(bins_ne[0]['bin_label'], '[0.0, 0.1)')
        self.assertEqual(bins_ne[3]['bin_label'], '[0.3, 0.4)')
        self.assertEqual(bins_ne[9]['bin_label'], '[0.9, 1.0]')
        self.assertFalse(bins_ne[8]['right_closed'])
        self.assertTrue(bins_ne[9]['right_closed'])

        # Raw entropy upper bound adapts to candidate_classes K
        bins_h200 = experiment.build_bins('entropy', 0.1, 200)
        bins_h1000 = experiment.build_bins('entropy', 0.1, 1000)
        self.assertEqual(len(bins_h200), 53)    # ceil(ln(200) / 0.1) = 53 -> [5.2, 5.3]
        self.assertEqual(len(bins_h1000), 70)   # ceil(ln(1000) / 0.1) = 70 -> [6.9, 7.0]

        # Non-divisor bin_size = 0.3 clamps final [0.9, 1.0] bin cleanly
        bins_03 = experiment.build_bins('normalized_energy', 0.3, 200)
        self.assertEqual([b['bin_label'] for b in bins_03],
                         ['[0.0, 0.3)', '[0.3, 0.6)', '[0.6, 0.9)', '[0.9, 1.0]'])

        # Check left-closed right-open boundary assignment and 0% vs empty bin distinction
        records = [
            {'energy': -20.0, 'normalized_energy': 0.0, 'entropy': 0.0, 'normalized_entropy': 0.0, 'zero_shot_correct': True},
            {'energy': -18.0, 'normalized_energy': 0.1, 'entropy': 0.1, 'normalized_entropy': 0.1, 'zero_shot_correct': True},
            {'energy': -14.0, 'normalized_energy': 0.3, 'entropy': 0.3, 'normalized_entropy': 0.3, 'zero_shot_correct': False},
            {'energy': -10.0, 'normalized_energy': 1.0, 'entropy': math.log(200), 'normalized_entropy': 1.0, 'zero_shot_correct': False},
        ]
        rows = experiment.summarize_bins(records, 0.1, 200, ['normalized_energy', 'entropy', 'normalized_entropy'])
        ne_rows = [r for r in rows if r['metric'] == 'normalized_energy']
        self.assertEqual(ne_rows[0]['sample_count'], 1)
        self.assertEqual(ne_rows[0]['accuracy_percent'], 100.0)
        self.assertEqual(ne_rows[1]['sample_count'], 1)       # 0.1 lands in [0.1, 0.2), NOT [0.0, 0.1)
        self.assertEqual(ne_rows[1]['accuracy_percent'], 100.0)
        self.assertEqual(ne_rows[2]['sample_count'], 0)       # Empty bin -> accuracy is None
        self.assertIsNone(ne_rows[2]['accuracy'])
        self.assertIsNone(ne_rows[2]['accuracy_percent'])
        self.assertEqual(ne_rows[3]['sample_count'], 1)       # 0.3 lands in [0.3, 0.4) with 0% accuracy (not None!)
        self.assertEqual(ne_rows[3]['accuracy'], 0.0)
        self.assertEqual(ne_rows[3]['accuracy_percent'], 0.0)
        self.assertEqual(ne_rows[9]['sample_count'], 1)       # 1.0 lands in closed [0.9, 1.0]
        self.assertEqual(ne_rows[9]['accuracy'], 0.0)

    def test_config_cli_precedence_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / 'config.yaml'
            cfg.write_text('devices: [cpu]\nbin_sizes: [0.1]\n', encoding='utf-8')
            with patch.object(Path, 'exists', return_value=True):
                args, _ = experiment.parse_args([
                    '--config', str(cfg),
                    '--bin-sizes', '0.05', '0.1', '0.2',
                    '--tau', '1.5',
                    '--no-plot',
                ])
                self.assertEqual(args.bin_sizes, [0.05, 0.1, 0.2])
                self.assertEqual(args.tau, 1.5)
                self.assertFalse(args.plot['enabled'])

                invalid_cases = (
                    'bin_sizes: [0.0]',
                    'bin_sizes: [1.2]',
                    'bin_sizes: [0.1, 0.10]',
                    'bin_sizes: [true]',
                    'bin_size: 0.1\nbin_sizes: [0.2]',
                    'tau: 0',
                    'tau: .nan',
                    'prompt_template: "a photo without placeholder"',
                    'devices: [cpu, "cpu:0"]',
                    'limit: 0',
                    'unknown_key: 123',
                )
                for snippet in invalid_cases:
                    cfg.write_text('devices: [cpu]\n' + snippet + '\n', encoding='utf-8')
                    with self.subTest(snippet=snippet), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        experiment.parse_args(['--config', str(cfg), '--no-plot'])

    def _make_args(self, root: str | Path, **overrides):
        return SimpleNamespace(**{
            **experiment.DEFAULTS,
            'output_root': Path(root),
            'datasets': ['imagenet-a', 'imagenet-r'],
            'models': ['ViT-B/16'],
            'bin_sizes': [0.1, 0.2],
            'devices': ['cpu:0', 'cpu:1'],
            'seeds': [42],
            **overrides,
        })

    def _fake_worker(self, spec: dict) -> None:
        root = Path(spec['task_root'])
        identity = {k: spec[k] for k in experiment.IDENTITY}
        records = [
            {'energy': -20.0, 'entropy': 0.2, 'normalized_entropy': 0.05, 'zero_shot_correct': True},
            {'energy': -10.0, 'entropy': 1.5, 'normalized_entropy': 0.35, 'zero_shot_correct': False},
        ]
        experiment.attach_normalized_energy(records)
        bin_core = experiment.summarize_bins(records, spec['bin_size'], 200, experiment.BINNED_METRICS)
        bin_rows = [{**identity, 'candidate_classes': 200, **r} for r in bin_core]
        task_row = {**identity, **experiment.summarize_task(records, bin_rows, 200)}
        experiment.write_tables(root, 'bin_results', bin_rows)
        experiment.write_tables(root, 'results', [task_row])
        experiment.shared.atomic_write_json(artifact_path(root / 'task_result.json'), task_row)
        experiment.shared.atomic_write_json(artifact_path(root / 'COMPLETED.json'), {'status': 'complete'})

    def test_multi_gpu_slot_isolation_and_summary_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._make_args(tmp)
            specs = experiment.build_tasks(args)
            self.assertEqual(len(specs), 4)
            self.assertEqual(len({s['task_root'] for s in specs}), 4)

            barrier, guard = Barrier(2), Lock()
            active, seen = set(), set()

            def runner(config_path, device, position, **kwargs):
                spec = json.loads(config_path.read_text(encoding='utf-8'))
                with guard:
                    self.assertNotIn(device, active)
                    active.add(device)
                    first = device not in seen
                    seen.add(device)
                if first:
                    barrier.wait(timeout=10)
                self.assertFalse((args.output_root / 'summary/metrics/average_bin_results.json').exists())
                self._fake_worker(spec)
                with guard:
                    active.remove(device)

            results = experiment.run_tasks(args, specs, task_runner=runner)
            self.assertEqual(len(results), 4)
            self.assertEqual(seen, {'cpu:0', 'cpu:1'})
            avg_bins = json.loads((args.output_root / 'summary/metrics/average_bin_results.json').read_text(encoding='utf-8'))
            self.assertEqual({r['bin_size'] for r in avg_bins}, {0.1, 0.2})
            self.assertEqual({r['dataset'] for r in avg_bins}, {'imagenet-a', 'imagenet-r'})

    def test_worker_failure_preserves_completed_tasks_without_final_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._make_args(tmp, devices=['cpu'])
            specs = experiment.build_tasks(args)
            calls = 0

            def runner(config_path, *a, **kw):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError('simulated task failure')
                self._fake_worker(json.loads(config_path.read_text(encoding='utf-8')))

            with self.assertRaisesRegex(RuntimeError, 'simulated task failure'):
                experiment.run_tasks(args, specs, task_runner=runner)

            self.assertTrue(artifact_path(Path(specs[0]['task_root']) / 'COMPLETED.json').is_file())
            self.assertTrue(artifact_path(Path(specs[1]['task_root']) / 'FAILED.json').is_file())
            self.assertFalse((args.output_root / 'summary/metrics/average_bin_results.json').exists())

    def test_portable_replot_bundle_and_standalone_redraw_outside_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            records = [
                {'energy': -30.0, 'entropy': 0.05, 'normalized_entropy': 0.01, 'zero_shot_correct': True},
                {'energy': -22.0, 'entropy': 0.85, 'normalized_entropy': 0.16, 'zero_shot_correct': True},
                {'energy': -15.0, 'entropy': 2.40, 'normalized_entropy': 0.45, 'zero_shot_correct': False},
                {'energy': -11.0, 'entropy': 4.80, 'normalized_entropy': 0.91, 'zero_shot_correct': False},
            ]
            experiment.attach_normalized_energy(records)
            bin_rows = experiment.summarize_bins(records, 0.1, 200, experiment.BINNED_METRICS)
            experiment.write_tables(work / 'task', 'bin_results', bin_rows)

            bundle_dir = work / 'task' / 'plots'
            cfg_path = ROOT / 'configs/visualization/15_energy_entropy_accuracy.yaml'
            manifest = plots.make_bundle(
                work / 'task/metrics/bin_results.csv',
                cfg_path,
                bundle_dir,
                'imagenet-a | ViT-B/16 | bin=0.1 | N=4',
                overall_zero_shot_percent=50.0,
            )
            # 3 metrics x 3 chart types x 2 formats (png, pdf) = 18 files
            self.assertEqual(len(manifest['files']), 18)
            for metric in experiment.BINNED_METRICS:
                for chart in plots.CHART_KINDS:
                    self.assertTrue((bundle_dir / 'png' / f'{metric}_{chart}.png').is_file())
                    self.assertTrue((bundle_dir / 'pdf' / f'{metric}_{chart}.pdf').is_file())

            # Copy bundle to an isolated directory and redraw with PYTHONPATH cleared
            copied = work / 'moved_bundle'
            shutil.copytree(bundle_dir, copied)
            copied_cfg = yaml.safe_load((copied / 'plot_config.yaml').read_text(encoding='utf-8'))
            copied_cfg['colors']['normalized_energy'] = '#75668A'
            (copied / 'plot_config.yaml').write_text(yaml.safe_dump(copied_cfg, sort_keys=False), encoding='utf-8')

            env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
            redrawn_out = work / 'redrawn_output'
            proc = subprocess.run(
                [sys.executable, str(copied / 'plot_energy_entropy_accuracy.py'), '--output-dir', str(redrawn_out)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertTrue((redrawn_out / 'png/normalized_energy_accuracy_with_counts.png').is_file())
            self.assertTrue((redrawn_out / 'pdf/entropy_accuracy_with_counts.pdf').is_file())

            # Invalid plot config key must fail cleanly
            with self.assertRaisesRegex(ValueError, 'Unknown config key'):
                plots.validate_config({'bars': {'nonexistent_option': 1}})


if __name__ == '__main__':
    unittest.main()
