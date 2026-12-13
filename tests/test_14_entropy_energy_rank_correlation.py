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
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
experiment = importlib.import_module('14_evaluate_entropy_energy_rank_correlation')
matrix_plots = importlib.import_module('14_plot_correlation_matrix')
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
        result = experiment.compute_view_rankings(
            logits, selection_criteria=['low_entropy', 'low_energy']
        )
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
            self.assertAlmostEqual(result['entropy'][i], -p * math.log(p) - (1 - p) * math.log(1 - p))
        changed = experiment.compute_view_rankings(
            logits, 2., selection_criteria=['low_entropy', 'low_energy']
        )
        self.assertEqual(result['entropy'], changed['entropy'])
        for row, actual in zip(logits.tolist(), changed['energy']):
            self.assertAlmostEqual(actual, -2 * math.log(sum(math.exp(z / 2) for z in row)))

    def test_default_three_criteria_multi_n_expansion_and_reverse_signs(self):
        # 4 views, 5 classes: test multi-n=[1, 2, 3] expanding high_delta_energy into 3 distinct criteria.
        logits = torch.tensor([
            [4.0, 2.0, 1.0, 0.5, 0.1],
            [2.0, 1.8, 1.6, 1.4, 1.2],
            [8.0, 0.2, 0.1, 0.0, -0.1],
            [5.0, 1.0, 0.5, 0.2, 0.0],
        ], dtype=torch.float64)
        res = experiment.compute_view_rankings(logits, tau=1.0, n=[1, 2, 3])
        self.assertEqual(
            res['selection_criteria'],
            ['low_entropy', 'low_energy', 'high_delta_energy_n1', 'high_delta_energy_n2', 'high_delta_energy_n3'],
        )
        # 5 criteria -> C(5, 2) = 10 distinct pairs
        self.assertEqual(len(res['pairwise']), 10)
        self.assertEqual(res['n_values'], [1, 2, 3])
        for n_k in (1, 2, 3):
            crit = f'high_delta_energy_n{n_k}'
            self.assertEqual(res['orders'][crit][0], 2)
            self.assertEqual(res['orders'][crit][-1], 1)
            for v_idx, row in enumerate(logits):
                e0 = -row.logsumexp(dim=0).item()
                top_k = torch.argsort(row, descending=True, stable=True)[:n_k]
                ecs = []
                for cls_idx in top_k:
                    mod = row.clone()
                    mod[cls_idx] = 0.0
                    ecs.append(-mod.logsumexp(dim=0).item())
                expected_de = sum(ecs) / float(n_k) - e0
                self.assertAlmostEqual(res['scores'][crit][v_idx], expected_de, places=12)

        # Opposing criteria must yield exact -1.0 rank correlation, including matching n.
        opp = experiment.compute_view_rankings(
            logits, tau=1.0,
            selection_criteria=['low_entropy', 'high_entropy', 'high_delta_energy', 'low_delta_energy'],
            n=[2],
        )
        by_pair = {(p['criterion_a'], p['criterion_b']): p for p in opp['pairwise']}
        self.assertAlmostEqual(by_pair[('low_entropy', 'high_entropy')]['kendall_tau'], -1.0)
        self.assertAlmostEqual(by_pair[('low_entropy', 'high_entropy')]['spearman_rho'], -1.0)
        self.assertAlmostEqual(by_pair[('high_delta_energy_n2', 'low_delta_energy_n2')]['kendall_tau'], -1.0)
        self.assertAlmostEqual(by_pair[('high_delta_energy_n2', 'low_delta_energy_n2')]['spearman_rho'], -1.0)

        # Pure multi-n comparison with a single base criterion (`high_delta_energy` + n=[1, 3]) is valid!
        only_de = experiment.compute_view_rankings(
            logits, tau=1.0, selection_criteria=['high_delta_energy'], n=[1, 3],
        )
        self.assertEqual(only_de['selection_criteria'], ['high_delta_energy_n1', 'high_delta_energy_n3'])
        self.assertEqual(len(only_de['pairwise']), 1)

    def test_ties_constant_scores_and_extreme_logits(self):
        tied = experiment.compute_view_rankings(
            torch.tensor([[0., 0.], [0., 0.], [3., 0.]], dtype=torch.float64),
            selection_criteria=['low_entropy', 'low_energy'],
        )
        self.assertEqual(tied['entropy_order'], [2, 0, 1])
        self.assertEqual(tied['entropy_ranks'], [2.5, 2.5, 1.])
        self.assertAlmostEqual(tied['kendall_tau'], 1.)
        self.assertAlmostEqual(tied['spearman_rho'], 1.)
        partial = experiment.compute_view_rankings(
            torch.tensor([[0., 0.], [1., 1.], [3., 0.]], dtype=torch.float64),
            selection_criteria=['low_entropy', 'low_energy'],
        )
        self.assertAlmostEqual(partial['kendall_tau'], 2 / math.sqrt(6))
        self.assertAlmostEqual(partial['spearman_rho'], math.sqrt(3) / 2)
        constant = experiment.compute_view_rankings(
            torch.tensor([[0., 0.], [1., 1.]]),
            selection_criteria=['low_entropy', 'low_energy'],
        )
        self.assertIsNone(constant['kendall_tau'])
        self.assertIsNone(constant['spearman_rho'])
        self.assertIsNotNone(constant['undefined_reason'])
        extreme = experiment.compute_view_rankings(
            torch.tensor([[10000., -10000.], [0., 0.]]),
            selection_criteria=['low_entropy', 'low_energy', 'high_delta_energy'],
            n=1,
        )
        self.assertTrue(all(math.isfinite(x) for x in extreme['entropy'] + extreme['energy'] + extreme['delta_energy']))
        for tau in (0., -1., float('nan'), True):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                experiment.compute_view_rankings(torch.ones(2, 2), tau)

    def test_population_stats_exclude_undefined_and_cross_seed_does_not_mix_views(self):
        records = [
            dict(criterion_a='low_entropy', criterion_b='low_energy', kendall_tau=-1., spearman_rho=-1.),
            dict(criterion_a='low_entropy', criterion_b='low_energy', kendall_tau=1., spearman_rho=1.),
            dict(criterion_a='low_entropy', criterion_b='low_energy', kendall_tau=None, spearman_rho=None),
        ]
        rows = experiment.summarize(records)
        for row in rows:
            self.assertEqual((row['count'], row['valid_count'], row['invalid_count']), (3, 2, 1))
            self.assertEqual((row['mean'], row['std']), (0., 1.))
        all_rows = [
            dict(dataset='imagenet-a', model='ViT-B/16', tau=1., n=3, views=views, seed=seed,
                 **{**row, 'mean': seed / 10})
            for views in (4, 8) for seed in (1, 3) for row in rows
        ]
        averaged = experiment.average_seeds(all_rows, [1, 3])
        self.assertEqual(len(averaged), 4)
        self.assertEqual({r['views'] for r in averaged}, {4, 8})
        self.assertTrue(all(abs(r['mean_across_seeds'] - .2) < 1e-14 for r in averaged))
        self.assertTrue(all(abs(r['mean_seed_std'] - math.sqrt(.02)) < 1e-14 for r in averaged))
        with self.assertRaises(ValueError):
            experiment.average_seeds(all_rows[:-1], [1, 3])

    def args(self, root, **overrides):
        return SimpleNamespace(**{
            **experiment.DEFAULTS,
            'output_root': Path(root),
            'devices': ['cpu:0', 'cpu:1'],
            'views': [4, 8],
            'seeds': [42, 123],
            'plot': {
                'enabled': True,
                'config': ROOT / 'configs/visualization/14_entropy_energy_rank_correlation.yaml',
                'matrix_config': ROOT / 'configs/visualization/14_correlation_matrix.yaml',
            },
            **overrides,
        })

    def test_task_cartesian_product_and_strict_dataset_model_views_seed_order(self):
        args = self.args('/grid', datasets=['imagenet-a', 'imagenet-r'], models=['RN50', 'ViT-B/16'])
        specs = experiment.build_tasks(args)
        self.assertEqual(len(specs), 16)
        self.assertEqual(len({s['task_root'] for s in specs}), 16)
        self.assertTrue(all(s['views'] == s['args']['views'] for s in specs))
        # Verify exact dataset -> model -> views -> seed ordering
        observed = [(s['dataset'], s['model'], s['views'], s['seed']) for s in specs]
        expected = [
            (ds, mdl, v, sd)
            for ds in ['imagenet-a', 'imagenet-r']
            for mdl in ['RN50', 'ViT-B/16']
            for v in [4, 8]
            for sd in [42, 123]
        ]
        self.assertEqual(observed, expected)
        self.assertTrue(specs[0]['task_root'].endswith('/imagenet-a/rn50/views_4/seed_42'))

    def test_config_cli_precedence_selection_criteria_and_reject_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            path.write_text('devices: [cpu]\nviews: [4, 8]\n')
            with patch.object(Path, 'exists', return_value=True):
                args, _ = experiment.parse_args(['--config', str(path), '--no-plot'])
                self.assertEqual(
                    args.selection_criteria,
                    ['low_entropy', 'low_energy', 'high_delta_energy_n1', 'high_delta_energy_n3', 'high_delta_energy_n5'],
                )
                self.assertEqual(args.n, [1, 3, 5])

                custom, _ = experiment.parse_args([
                    '--config', str(path),
                    '--views', '6', '10',
                    '--tau', '2',
                    '--n', '1', '5',
                    '--selection-criteria', 'low_entropy', 'high_delta_energy',
                    '--no-plot',
                ])
                self.assertEqual(custom.views, [6, 10])
                self.assertEqual(custom.tau, 2.)
                self.assertEqual(custom.n, [1, 5])
                self.assertEqual(
                    custom.selection_criteria,
                    ['low_entropy', 'high_delta_energy_n1', 'high_delta_energy_n5'],
                )
                self.assertFalse(custom.plot['enabled'])

                # Scalar n in YAML still works cleanly.
                path.write_text('devices: [cpu]\nviews: [4, 8]\nn: 3\n')
                scalar_n, _ = experiment.parse_args(['--config', str(path), '--no-plot'])
                self.assertEqual(scalar_n.n, [3])
                self.assertEqual(
                    scalar_n.selection_criteria,
                    ['low_entropy', 'low_energy', 'high_delta_energy_n3'],
                )

                for field in (
                    'views: [1]', 'views: [4, 4]', 'views: [true]', 'seeds: [true]',
                    'tau: .nan', 'devices: [cpu, "cpu:0"]', 'limit: 0', 'unknown: 1',
                    'n: 0', 'n: true', 'n: [1, 1]', 'n: []',
                    'mask_p: 0', 'mask_p: -0.1', 'mask_p: 1.2', 'mask_p: true',
                    'mask_p: [0.1, 0.1]', 'mask_p: []',
                    'selection_criteria: [low_entropy]',
                    'selection_criteria: [low_entropy, low_entropy]',
                    'selection_criteria: [low_entropy, invalid_rule]',
                    'selection_criteria: [high_delta_energy, high_delta_energy_n3]\nn: [3]',
                    'selection_criteria: [low_delta_energy2, low_delta_energy2_p0p1]\nmask_p: [0.1]',
                ):
                    path.write_text('devices: [cpu]\n' + field + '\n')
                    with self.subTest(field=field), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        experiment.parse_args(['--config', str(path), '--no-plot'])

    def fake_task(self, spec):
        root = Path(spec['task_root'])
        identity = {k: spec[k] for k in experiment.IDENTITY}
        criteria = spec['selection_criteria']
        pairs = experiment.criterion_pairs(criteria)
        seed_offset = 0.05 if spec['seed'] == 123 else 0.0
        recs = [
            dict(
                criterion_a=ca, criterion_b=cb, pair=experiment.pair_key(ca, cb),
                kendall_tau=min(0.95, 0.25 + 0.06 * idx + seed_offset),
                spearman_rho=min(0.98, 0.32 + 0.06 * idx + seed_offset),
            )
            for idx, (ca, cb) in enumerate(pairs)
        ]
        rows = [{**identity, **r} for r in experiment.summarize(recs, selection_criteria=criteria)]
        experiment.write_tables(root, 'results', rows)
        experiment.shared.atomic_write_json(artifact_path(root / 'task_result.json'), identity)
        experiment.shared.atomic_write_json(artifact_path(root / 'COMPLETED.json'), {'status': 'complete'})
        return rows

    def test_device_queue_ordered_summary_md_and_porcelain_matrix_heatmaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.args(tmp, datasets=['imagenet-a', 'imagenet-r'], models=['RN50', 'ViT-B/16'])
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
            self.assertEqual(len(results), 16)
            self.assertEqual(seen, set(args.devices))
            self.assertTrue(all(artifact_path(Path(s['task_root']) / 'COMPLETED.json').is_file() for s in specs))

            # Verify strict ordering in results.json: dataset -> model -> views -> seed
            per_seed = json.loads((args.output_root / 'summary/metrics/results.json').read_text())
            seen_order = list(dict.fromkeys((r['dataset'], r['model'], r['views'], r['seed']) for r in per_seed))
            expected_order = [
                (ds, mdl, v, sd)
                for ds in ['imagenet-a', 'imagenet-r']
                for mdl in ['RN50', 'ViT-B/16']
                for v in [4, 8]
                for sd in [42, 123]
            ]
            self.assertEqual(seen_order, expected_order)

            # Verify cross-seed averages exist and preserve dataset -> model -> views order
            summary = json.loads((args.output_root / 'summary/metrics/average_results.json').read_text())
            avg_order = list(dict.fromkeys((r['dataset'], r['model'], r['views']) for r in summary))
            self.assertEqual(avg_order, [
                (ds, mdl, v)
                for ds in ['imagenet-a', 'imagenet-r']
                for mdl in ['RN50', 'ViT-B/16']
                for v in [4, 8]
            ])
            self.assertTrue(all(r['seed_count'] == 2 for r in summary))
            self.assertTrue(all(r['mean_seed_std'] is not None for r in summary))

            # Verify hierarchical Markdown summary report follows dataset -> model -> views -> seed -> average
            md_path = args.output_root / 'summary/reports/summary.md'
            self.assertTrue(md_path.is_file())
            md_text = md_path.read_text(encoding='utf-8')
            self.assertLess(md_text.index('### Dataset: `imagenet-a`'), md_text.index('### Dataset: `imagenet-r`'))
            self.assertLess(md_text.index('#### Model: `RN50`'), md_text.index('#### Model: `ViT-B/16`'))
            self.assertIn('跨随机种子平均结果', md_text)
            self.assertIn('Kendall $\\tau_b$ 跨种子平均相关矩阵', md_text)

            # Verify rounded-porcelain-tile correlation matrix heatmaps (both per-combination & global overview)
            mat_bundle = args.output_root / 'summary/plots/correlation_matrix'
            self.assertTrue((mat_bundle / 'plot_correlation_matrix.py').is_file())
            self.assertTrue((mat_bundle / 'publication_style.py').is_file())
            self.assertTrue((mat_bundle / 'png/overview__kendall_tau_correlation_matrix.png').is_file())
            self.assertTrue((mat_bundle / 'pdf/overview__kendall_tau_correlation_matrix.pdf').is_file())
            self.assertTrue((mat_bundle / 'png/overview__spearman_rho_correlation_matrix.png').is_file())
            self.assertTrue((mat_bundle / 'pdf/overview__spearman_rho_correlation_matrix.pdf').is_file())

            # Portable standalone redraw after copying bundle to a separate directory
            copied = Path(tmp) / 'copied_matrix_bundle'
            shutil.copytree(mat_bundle, copied)
            subprocess.run(
                [sys.executable, str(copied / 'plot_correlation_matrix.py'), '--bundle', str(copied)],
                cwd='/tmp',
                check=True,
            )
            self.assertTrue((copied / 'png/overview__kendall_tau_correlation_matrix.png').stat().st_size > 0)

            # Verify combination-level summary & heatmaps
            combo_summary = Path(specs[0]['task_root']).parent / 'summary'
            self.assertTrue((combo_summary / 'metrics/average_results.md').is_file())
            self.assertTrue((combo_summary / 'reports/summary.md').is_file())
            self.assertTrue((combo_summary / 'reports/reference_correlations.md').is_file())
            self.assertTrue((combo_summary / 'plots/correlation_matrix/png/kendall_tau_correlation_matrix.png').is_file())
            self.assertTrue((combo_summary / 'plots/reference_correlations/png/vs_low_entropy__kendall_tau_bar.png').is_file())
            self.assertTrue((combo_summary / 'plots/reference_correlations/png/vs_low_energy__spearman_rho_bar.png').is_file())

            # Verify run-level reference-criterion tables, report, heatmaps, bar charts, and portable redraw
            for ref in ('low_entropy', 'low_energy'):
                self.assertTrue((args.output_root / f'summary/metrics/vs_{ref}_results.json').is_file())
                self.assertTrue((args.output_root / f'summary/metrics/vs_{ref}_average_results.md').is_file())
            ref_report = (args.output_root / 'summary/reports/reference_correlations.md').read_text(encoding='utf-8')
            self.assertIn('Low Entropy (`low_entropy`) 与其余所有筛选准则的相关性', ref_report)
            self.assertIn('Low Energy (`low_energy`) 与其余所有筛选准则的相关性', ref_report)
            self.assertIn('基准筛选准则专项对比', md_text)

            ref_bundle = args.output_root / 'summary/plots/reference_correlations'
            self.assertTrue((ref_bundle / 'plot_reference_correlations.py').is_file())
            self.assertTrue((ref_bundle / 'png/vs_low_entropy__overview__kendall_tau_heatmap.png').is_file())
            self.assertTrue((ref_bundle / 'png/vs_low_energy__overview__spearman_rho_heatmap.png').is_file())
            self.assertTrue((ref_bundle / 'png/vs_low_entropy__views_4__kendall_tau_heatmap.png').is_file())
            self.assertTrue((ref_bundle / 'png/vs_low_energy__views_8__spearman_rho_heatmap.png').is_file())
            self.assertTrue((ref_bundle / 'png/imagenet-a__rn50__vs_low_entropy__kendall_tau_bar.png').is_file())

            copied_ref = Path(tmp) / 'copied_ref_bundle'
            shutil.copytree(ref_bundle, copied_ref)
            subprocess.run(
                [sys.executable, str(copied_ref / 'plot_reference_correlations.py'), '--bundle', str(copied_ref)],
                cwd='/tmp',
                check=True,
            )
            self.assertTrue((copied_ref / 'png/vs_low_entropy__overview__kendall_tau_heatmap.png').stat().st_size > 0)

            # Verify --refresh-summaries works cleanly on a completed run without rerunning inference
            experiment.shared.atomic_write_json(artifact_path(args.output_root / 'COMPLETED.json'), {'status': 'complete'})
            experiment.shared.atomic_write_text(
                artifact_path(args.output_root / 'resolved_config.yaml'),
                experiment.yaml.safe_dump({
                    'output_root': str(args.output_root),
                    'datasets': list(args.datasets),
                    'models': list(args.models),
                    'views': list(args.views),
                    'seeds': list(args.seeds),
                    'tau': args.tau,
                    'n': list(args.n),
                    'selection_criteria': specs[0]['selection_criteria'],
                }, sort_keys=False),
            )
            experiment.shared.atomic_write_json(artifact_path(args.output_root / 'task_plan.json'), specs)
            shutil.rmtree(ref_bundle)
            experiment.refresh_summaries(args.output_root, refresh_matrix_plots=False)
            self.assertTrue((ref_bundle / 'png/vs_low_entropy__overview__spearman_rho_heatmap.png').is_file())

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

    def test_multi_pair_distribution_bundle_renders_all_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [
                dict(sample_index=0, criterion_a='low_entropy', criterion_b='low_energy',
                     pair='low_entropy__vs__low_energy', kendall_tau=0.35, spearman_rho=0.45),
                dict(sample_index=0, criterion_a='low_entropy', criterion_b='high_delta_energy',
                     pair='low_entropy__vs__high_delta_energy', kendall_tau=0.82, spearman_rho=0.90),
                dict(sample_index=0, criterion_a='low_energy', criterion_b='high_delta_energy',
                     pair='low_energy__vs__high_delta_energy', kendall_tau=0.25, spearman_rho=0.32),
            ]
            experiment.write_tables(root, 'sample_scores', records)
            bundle = root / 'plots'
            figures = experiment.plots.make_bundle(
                root / 'metrics/sample_scores.csv',
                ROOT / 'configs/visualization/14_entropy_energy_rank_correlation.yaml',
                bundle,
                'Three criteria example',
            )
            # 3 pairs x 2 metrics x 2 formats (png, pdf) = 12 files
            self.assertEqual(len(figures), 12)
            self.assertTrue(all((bundle / p).stat().st_size > 0 for p in figures))

    def test_delta_energy2_exact_formula_multi_p_expansion_and_labels(self):
        gen = torch.Generator().manual_seed(2026)
        raw_img = torch.randn(4, 10, generator=gen, dtype=torch.float64)
        image_features = raw_img / raw_img.norm(dim=-1, keepdim=True)
        raw_txt = torch.randn(5, 10, generator=gen, dtype=torch.float64)
        text_features = raw_txt / raw_txt.norm(dim=-1, keepdim=True)
        alpha = 100.0
        tau = 1.5
        logits = alpha * (image_features @ text_features.T)

        # p = 1.0 keeps all D=10 features, so E2 == E0 and Delta E2 == 0 identically.
        full_keep = experiment.delta_energy2_per_view(
            image_features, text_features, logit_scale_exp=alpha, tau=tau, mask_p=1.0,
        )
        torch.testing.assert_close(full_keep, torch.zeros(4, dtype=torch.float64), atol=1e-12, rtol=0.0)

        res = experiment.compute_view_rankings(
            logits,
            tau=tau,
            selection_criteria=['low_entropy', 'low_delta_energy2', 'high_delta_energy2'],
            mask_p=[0.1, 0.3],
            image_features=image_features,
            text_features=text_features,
            logit_scale_exp=alpha,
        )
        self.assertEqual(
            res['selection_criteria'],
            [
                'low_entropy',
                'low_delta_energy2_p0p1',
                'low_delta_energy2_p0p3',
                'high_delta_energy2_p0p1',
                'high_delta_energy2_p0p3',
            ],
        )
        self.assertEqual(res['mask_p_values'], [0.1, 0.3])

        # Verify exact 5-step formula per view for p=0.1 (keep 1 dim) and p=0.3 (keep 3 dims).
        for p_val, slug, keep_k in ((0.1, '0p1', 1), (0.3, '0p3', 3)):
            crit_low = f'low_delta_energy2_p{slug}'
            crit_high = f'high_delta_energy2_p{slug}'
            for v_idx in range(4):
                z_i = image_features[v_idx]
                s_vec = alpha * (z_i @ text_features.T)
                top1 = int(torch.argsort(s_vec, descending=True, stable=True)[0].item())
                h1 = text_features[top1]
                z_p = z_i * h1
                keep_idx = torch.argsort(z_p, descending=True, stable=True)[:keep_k]
                m_prime = torch.zeros_like(z_i)
                m_prime[keep_idx] = 1.0
                s_prime = alpha * ((z_i * m_prime) @ text_features.T)
                e0 = -(s_vec / tau).logsumexp(dim=0).item()
                e2 = -(s_prime / tau).logsumexp(dim=0).item()
                expected = e2 - e0
                self.assertAlmostEqual(res['scores'][crit_low][v_idx], expected, places=11)
                self.assertAlmostEqual(res['scores'][crit_high][v_idx], expected, places=11)

            by_pair = {(p['criterion_a'], p['criterion_b']): p for p in res['pairwise']}
            self.assertAlmostEqual(by_pair[(crit_low, crit_high)]['kendall_tau'], -1.0)
            self.assertAlmostEqual(by_pair[(crit_low, crit_high)]['spearman_rho'], -1.0)

        # Missing feature tensors must raise ValueError when delta_energy2 is requested.
        with self.assertRaises(ValueError):
            experiment.compute_view_rankings(
                logits, tau=tau, selection_criteria=['low_entropy', 'low_delta_energy2'], mask_p=0.1,
            )

        # Verify Markdown and plot display labels.
        self.assertEqual(experiment.criterion_label('high_delta_energy2_p0p1'), 'High ΔEnergy₂ (p=10%)')
        self.assertEqual(experiment.criterion_label('low_delta_energy2_p0p05'), 'Low ΔEnergy₂ (p=5%)')
        mat_cfg = matrix_plots.load_config(ROOT / 'configs/visualization/14_correlation_matrix.yaml')
        self.assertEqual(
            matrix_plots._display_label('high_delta_energy2_p0p1', mat_cfg, multiline=False),
            r'High $\Delta$Energy$_2$ (p=10%)',
        )
        self.assertEqual(
            matrix_plots._display_label('low_delta_energy2_p0p25', mat_cfg, multiline=True),
            'Low $\\Delta$Energy$_2$\n(p=25%)',
        )


if __name__ == '__main__':
    unittest.main()
