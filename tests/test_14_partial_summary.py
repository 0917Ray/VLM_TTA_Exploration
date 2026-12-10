from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
partial = importlib.import_module('14_summarize_partial_rank_correlation')

try:
    import matplotlib  # noqa: F401
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class PartialRankCorrelationSummaryTest(unittest.TestCase):
    def make_metric_rows(self, dataset, views, model, seed, samples=10, kt_mean=0.3, sr_mean=0.4):
        base = dict(dataset=dataset, model=model, views=views, tau=1.0, seed=seed,
                    count=samples, valid_count=samples, invalid_count=0, std_ddof=0)
        return [
            {**base, 'metric': 'kendall_tau', 'mean': kt_mean, 'std': 0.25},
            {**base, 'metric': 'spearman_rho', 'mean': sr_mean, 'std': 0.32},
        ]

    def test_aggregate_seed_groups_separates_full_and_partial_seeds(self):
        rows = (
            self.make_metric_rows('imagenet-a', 16, 'RN50', 42, kt_mean=0.2, sr_mean=0.3)
            + self.make_metric_rows('imagenet-a', 16, 'RN50', 123, kt_mean=0.4, sr_mean=0.5)
            + self.make_metric_rows('imagenet-a', 64, 'RN50', 42, kt_mean=0.25, sr_mean=0.35)
        )
        full = partial.aggregate_seed_groups(rows, [123, 42], require_full_seeds=True)
        self.assertEqual(len(full), 2)
        self.assertTrue(all(r['views'] == 16 and r['seeds'] == [123, 42] for r in full))
        kt_row = next(r for r in full if r['metric'] == 'kendall_tau')
        self.assertAlmostEqual(kt_row['mean_across_seeds'], 0.3)
        self.assertAlmostEqual(kt_row['mean_seed_std'], math.sqrt(0.02))

        avail = partial.aggregate_seed_groups(rows, [123, 42], require_full_seeds=False)
        self.assertEqual(len(avail), 4)
        partial_kt = next(r for r in avail if r['views'] == 64 and r['metric'] == 'kendall_tau')
        self.assertEqual(partial_kt['seed_completeness'], 'partial')
        self.assertEqual(partial_kt['seeds'], [42])
        self.assertEqual(partial_kt['missing_seeds'], [123])
        self.assertIsNone(partial_kt['mean_seed_std'])

        with self.assertRaises(ValueError):
            partial.aggregate_seed_groups(rows + rows[:1], [42, 123], require_full_seeds=False)

    def test_summarize_creates_per_views_and_per_dataset_summaries_without_mutating_run(self):
        parent = ROOT / 'smoke_test/outputs/test_14_partial_summary'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            run = Path(temp) / 'run_FULL'
            (run / 'metadata').mkdir(parents=True)
            datasets = ['imagenetv2', 'imagenet-r', 'imagenet-sketch']
            views_list = [16, 64]
            models = ['RN50', 'ViT-B/16']
            seeds = [42, 66]
            config = dict(
                output_root=str(run),
                datasets=datasets,
                views=views_list,
                models=models,
                seeds=seeds,
                tau=1.0,
                plot={'enabled': False, 'config': str(ROOT / 'configs/visualization/14_entropy_energy_rank_correlation.yaml')},
            )
            (run / 'metadata/resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

            plan = []
            for ds in datasets:
                samples = 10 if ds == 'imagenetv2' else 20
                for v in views_list:
                    for m in models:
                        slug = m.lower().replace('/', '-')
                        for s in seeds:
                            task = run / ds / f'views_{v}' / slug / f'seed_{s}'
                            spec = dict(dataset=ds, views=v, model=m, tau=1.0, seed=s,
                                        task_root=str(task), args=config)
                            plan.append(spec)
                            if ds == 'imagenet-sketch':
                                continue
                            (task / 'metadata').mkdir(parents=True)
                            (task / 'metadata/task_config.json').write_text(json.dumps(spec), encoding='utf-8')
                            if ds == 'imagenet-r' and v == 64 and not (m == 'RN50' and s == 42):
                                (task / 'predictions').mkdir()
                                (task / 'predictions/view_metrics.jsonl').write_text('{"kendall_tau": 0.9}\n', encoding='utf-8')
                                (task / 'metadata/FAILED.json').write_text('{"error": "interrupted"}', encoding='utf-8')
                                continue
                            metric_rows = self.make_metric_rows(
                                ds, v, m, s, samples=samples,
                                kt_mean=0.30 + (0.03 if m == 'ViT-B/16' else 0.0),
                                sr_mean=0.40 + (0.04 if m == 'ViT-B/16' else 0.0),
                            )
                            (task / 'metrics').mkdir()
                            (task / 'metrics/results.json').write_text(json.dumps(metric_rows), encoding='utf-8')
                            (task / 'metadata/task_result.json').write_text(
                                json.dumps({
                                    'dataset': ds, 'model': m, 'views': v, 'tau': 1.0, 'seed': s,
                                    'samples': samples, 'statistics': metric_rows,
                                }),
                                encoding='utf-8',
                            )
                            (task / 'metadata/COMPLETED.json').write_text('{"status": "complete"}', encoding='utf-8')

            (run / 'metadata/task_plan.json').write_text(json.dumps(plan), encoding='utf-8')
            output = run / 'partial_summary'
            report = partial.summarize(run, output, plot=HAS_MATPLOTLIB)

            self.assertEqual(report['planned_tasks'], 24)
            self.assertEqual(report['completed_tasks'], 13)
            self.assertEqual(report['unfinished_tasks'], 11)
            self.assertEqual(report['full_seed_combinations'], 6)
            self.assertEqual(report['partial_seed_combinations'], 1)
            self.assertEqual(report['views_summarized'], [16, 64])
            self.assertEqual(report['datasets_summarized'], ['imagenetv2', 'imagenet-r'])
            self.assertEqual(report['unstarted_datasets'], ['imagenet-sketch'])
            self.assertTrue(report['source_files_unchanged'])
            self.assertFalse((run / 'metadata/COMPLETED.json').exists())
            self.assertFalse((run / 'summary').exists())
            self.assertFalse((output / 'by_dataset/imagenet-sketch').exists())

            for v in (16, 64):
                scope = output / 'by_views' / f'views_{v}'
                self.assertTrue((scope / 'reports/summary.md').is_file())
                self.assertTrue((scope / 'metrics/average_results.json').is_file())
                self.assertTrue((scope / 'metrics/available_seed_averages.json').is_file())

            v2_meta = json.loads((output / 'by_dataset/imagenetv2/metadata/PARTIAL_SUMMARY.json').read_text())
            r_meta = json.loads((output / 'by_dataset/imagenet-r/metadata/PARTIAL_SUMMARY.json').read_text())
            self.assertTrue(v2_meta['dataset_complete'])
            self.assertFalse(r_meta['dataset_complete'])
            self.assertEqual(r_meta['completed_tasks'], 5)

            if HAS_MATPLOTLIB:
                self.assertGreater(report['new_figure_files'], 0)
                copied = Path(temp) / 'moved_bundle'
                shutil.copytree(output / 'by_views/views_16/plots', copied)
                subprocess.run(
                    [sys.executable, str(copied / 'plot_rank_correlation_summary.py'), '--bundle', str(copied)],
                    cwd=temp,
                    check=True,
                )
                self.assertEqual(len(list((copied / 'png').glob('*.png'))), 2)
                self.assertEqual(len(list((copied / 'pdf').glob('*.pdf'))), 2)

            with self.assertRaises(FileExistsError):
                partial.summarize(run, output, plot=False)


if __name__ == '__main__':
    unittest.main()
