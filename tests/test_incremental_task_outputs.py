"""Completed tasks survive a later failure without waiting for a final summary."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
import importlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
from artifact_paths import artifact_path, writable
from task_outputs import atomic_output, complete_task_outputs
import evaluate_tpt as tpt


def result(rate=.005, *, origin=False):
    return tpt.Result(
        method='TPT', idea=None, model='RN50', dataset='imagenet-r', samples=8,
        correct_top1=4, correct_top5=8, top1_accuracy=.5, top5_accuracy=1.,
        topk_correct=[4, 5, 6, 7, 8], topk_accuracy=[.5, .625, .75, .875, 1.],
        zero_shot_correct_top1=3, zero_shot_correct_top5=7,
        zero_shot_top1_accuracy=.375, zero_shot_top5_accuracy=.875,
        zero_shot_topk_correct=[3, 4, 5, 6, 7],
        zero_shot_topk_accuracy=[.375, .5, .625, .75, .875], candidate_classes=10,
        class_names_source='fixture', prompt_init='a photo of a', views=8,
        selection_fraction=0. if origin else .125, selection_count=0 if origin else 1,
        augment=not origin, only_origin=origin, selected_views=1, tta_steps=1,
        learning_rate=rate, weight_decay=.01, seed=42, device='cpu', elapsed_minutes=.01,
    )


class IncrementalTaskOutputsTest(unittest.TestCase):
    def assert_ready(self, task):
        self.assertTrue(artifact_path(task / 'COMPLETED.json').is_file())
        self.assertTrue(list((task / 'plots').rglob('png/*.png')))
        self.assertTrue(list((task / 'plots').rglob('pdf/*.pdf')))

    def test_atomic_refresh_preserves_previous_result_on_interrupt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.json'
            path.write_text('[1]\n')
            with self.assertRaises(KeyboardInterrupt):
                with atomic_output(path) as stream:
                    stream.write('[2')
                    raise KeyboardInterrupt()
            self.assertEqual(json.loads(path.read_text()), [1])
            self.assertEqual(list(path.parent.glob('*.tmp')), [])

    def test_plot_failure_retains_metrics_and_never_marks_task_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            task = Path(directory)
            saved = writable(artifact_path(task / 'results.json'))
            saved.write_text('[1]\n')
            complete_task_outputs(task, lambda: None)
            def fail():
                self.assertTrue(artifact_path(task / 'COMPUTE_COMPLETED.json').is_file())
                raise RuntimeError('plot failed')
            with self.assertRaisesRegex(RuntimeError, 'plot failed'):
                complete_task_outputs(task, fail)
            self.assertEqual(json.loads(saved.read_text()), [1])
            self.assertTrue(artifact_path(task / 'PLOTS_FAILED.json').is_file())
            self.assertFalse(artifact_path(task / 'PLOTS_COMPLETED.json').exists())
            self.assertFalse(artifact_path(task / 'COMPLETED.json').exists())
            complete_task_outputs(task)
            self.assertFalse(artifact_path(task / 'PLOTS_FAILED.json').exists())

    def test_tpt_task_plots_survive_later_task_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plotting = importlib.import_module('3_plot_tpt_ablations')
            config = plotting.load_config(ROOT / 'configs/visualization/3_tpt_ablations_plots.yaml')
            config['figure']['dpi'] = 35
            style = root / 'plot.json'
            style.write_text(json.dumps(config))
            args = SimpleNamespace(output_root=root, log_file='run.log', models=['RN50'],
                datasets=['imagenet-r'], prompt_init_values=['a photo of a'],
                selection_values=[.125], learning_rate_values=[.001, .005],
                tta_step_values=[1], seeds=[42], devices=['cpu'], only_origin=False,
                augment=True, selection_count_mode=True,
                plot={'enabled': True, 'kind': 'ablation', 'config': style})
            saved = []
            def compute(serialized, *job):
                if saved:
                    self.assert_ready(saved[0])
                    self.assertFalse(artifact_path(root / 'COMPLETED.json').exists())
                    raise RuntimeError('later task failed')
                row = result(job[5])
                saved.append(tpt.persist_task_outputs(args, row))
                return asdict(row)
            def pool(**kwargs):
                return ThreadPoolExecutor(max_workers=1)
            with patch.object(tpt, 'parse_args', return_value=(args, style)), \
                 patch.object(tpt, 'new_execution', return_value=root), \
                 patch.object(tpt, 'ProcessPoolExecutor', side_effect=pool), \
                 patch.object(tpt, 'evaluate_job', side_effect=compute), \
                 redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'later task failed'):
                tpt.main()
            self.assert_ready(saved[0])
            self.assertTrue((saved[0] / 'metrics/results.md').is_file())
            self.assertFalse((root / 'summary').exists())

    def test_lr_steps_and_origin_tasks_have_independent_plots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writable(root / 'metadata/resolved_config.yaml').write_text('output_root: ' + str(root))
            module = importlib.import_module('3_plot_tpt_lr_steps_ablation')
            config = module.load_config(ROOT / 'configs/visualization/3_tpt_lr_steps_plots.yaml')
            config['figure']['dpi'] = 35
            style = root / 'plot.json'
            style.write_text(json.dumps(config))
            args = SimpleNamespace(output_root=root, plot={'enabled': True, 'kind': 'lr_steps', 'config': style})
            for origin in (False, True):
                task = tpt.persist_task_outputs(args, result(origin=origin))
                self.assert_ready(task)
                moved = root / ('moved_origin' if origin else 'moved_lr_steps')
                shutil.copytree(task / 'plots', moved)
                shutil.rmtree(task)
                shutil.rmtree(moved / 'png', ignore_errors=True)
                shutil.rmtree(moved / 'pdf', ignore_errors=True)
                # LR/steps figures contain nested groups as well.
                for image in list(moved.rglob('*.png')) + list(moved.rglob('*.pdf')):
                    image.unlink()
                script = '3_plot_tpt_ablations.py' if origin else '3_plot_tpt_lr_steps_ablation.py'
                config_name = 'selection_fraction_plots_config.json' if origin else 'lr_steps_plots_config.json'
                completed = subprocess.run([sys.executable, str(moved / script), '--config', str(moved / config_name)],
                                           cwd=directory, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertTrue(list(moved.rglob('png/*.png')))
                self.assertTrue(list(moved.rglob('pdf/*.pdf')))

    def test_zeroshot_plots_are_ready_before_a_later_population_fails(self):
        zero = importlib.import_module('evaluate_clip_zeroshot')
        fixtures = importlib.import_module('test_1_clip_zero_shot_outputs')
        fixture = fixtures.RankDistributionTest()
        fixture.setUp()
        original_evaluate = zero.evaluate_job
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            style = root / 'plot.json'
            style.write_text(json.dumps({'dpi': 35, 'pdf': True}))
            config = root / 'eval.yaml'
            config.write_text('{}')
            (root / 'RN50.pt').touch()
            calls = []
            def compute(*args):
                if calls:
                    run = next((root / 'out').glob('run_*'))
                    self.assert_ready(run / 'imagenet-a/all/RN50')
                    raise RuntimeError('later population failed')
                calls.append(True)
                return original_evaluate(*args)
            argv = ['evaluate_clip_zeroshot.py', '--config', str(config),
                '--models', 'RN50', '--datasets', 'imagenet-a', '--device', 'cpu',
                '--model-root', str(root), '--output-root', str(root / 'out'),
                '--plot-config', str(style), '--top-k', '3', '--num-workers', '0']
            fake_clip = SimpleNamespace(load=lambda *a, **k: (fixtures.IdentityModel(), None))
            import torch
            with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'clip': fake_clip}), \
                 patch.object(zero, 'load_class_index', return_value={}), \
                 patch.object(zero, 'load_class_names', return_value=['a'] * 100), \
                 patch.object(zero, 'VariantDataset', return_value=fixture.dataset), \
                 patch.object(zero, 'candidate_class_indices', return_value=[10, 30, 50, 90]), \
                 patch.object(zero, 'encode_text', return_value=torch.eye(4)), \
                 patch.object(zero, 'evaluate_job', side_effect=compute), \
                 redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'later population failed'):
                zero.main()
            run = next((root / 'out').glob('run_*'))
            task = run / 'imagenet-a/all/RN50'
            self.assert_ready(task)
            self.assertTrue(json.loads(artifact_path(task / 'rank_distribution.json').read_text())['complete'])
            self.assertFalse(artifact_path(run / 'COMPLETED.json').exists())

    def test_prompt_svd_worker_finalizes_without_waiting_for_other_tasks(self):
        module = importlib.import_module('8_evaluate_tpt_prompt_svd')
        plotting = importlib.import_module('8_plot_tpt_prompt_svd')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = root / 'RN50__imagenet-a/seed_42'
            row = dict(model='RN50', dataset='imagenet-a', seed=42, matrix_scope='context',
                       full_prompt_class_index=None, mean_before=[3., 1.], mean_after=[2., 1.5], samples=2)
            module.write_table(task, 'mean_spectrum', module.mean_rows(row))
            config = plotting.load_config(ROOT / 'configs/visualization/8_tpt_prompt_svd.yaml')
            config['figure'].update(dpi=35, pdf=True)
            style = root / 'plot.json'
            style.write_text(json.dumps(config))
            module.persist_task_outputs(SimpleNamespace(plot={'enabled': True, 'config': style}),
                                        {'task_dir': str(task)})
            self.assert_ready(task)
            self.assertFalse((root / 'summary').exists())

    def test_datawise_and_transition_write_single_task_charts_without_other_groups(self):
        fixtures = importlib.import_module('test_4_datawise_lr_tpt')
        transition_fixtures = importlib.import_module('test_5_tpt_transition_stats')
        cases = [
            ('4_evaluate_datawise_lr_tpt', '4_plot_datawise_lr_tpt',
             fixtures.SummaryTest.result(42, .5, {'0.001': 2, '0.005': 2}),
             '4_datawise_lr_tpt_plots.yaml'),
            ('5_evaluate_tpt_transition_stats', '5_plot_tpt_transition_stats',
             transition_fixtures.make_result(), '5_tpt_transition_stats.yaml'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for evaluator, plotter, row, config_name in cases:
                with self.subTest(evaluator=evaluator):
                    task = Path(directory) / evaluator / 'seed_42'
                    module = importlib.import_module(evaluator)
                    plotting = importlib.import_module(plotter)
                    config = plotting.load_config(ROOT / 'configs/visualization' / config_name)
                    config['figure']['dpi'] = 35
                    style = Path(directory) / (evaluator + '.json')
                    style.write_text(json.dumps(config))
                    args = SimpleNamespace(plot={'enabled': True, 'config': style}, candidate_lrs=[.001, .005])
                    module.persist_task_outputs(args, row, task)
                    self.assert_ready(task)
                    self.assertTrue((task / 'metrics/results.json').is_file())
                    self.assertFalse(artifact_path(task.parent / 'COMPLETED.json').exists())

    def test_ce_probe_outputs_finish_before_dataset_task_set_is_complete(self):
        module = importlib.import_module('7_evaluate_ce_probe_tta')
        fixtures = importlib.import_module('test_7_ce_probe_tta')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = fixtures.CEProbeTTATest().scheduler_args(root)
            args.devices, args.seeds, args.fixture_slots = ['cpu'], [123], 0
            args.methods = ['em', 'subspace']
            args.plot = {'enabled': True, 'config': str(ROOT / 'configs/visualization/7_ce_probe_tta_plots.yaml')}
            tasks = module.build_tasks(args)
            original = module.persist_task_outputs
            finished = []
            def postprocess(task_args, task, rows):
                if finished:
                    self.assert_ready(finished[0])
                    self.assertFalse(artifact_path(root / 'summary/by_dataset/imagenet-a/COMPLETED.json').exists())
                original(task_args, task, rows)
                finished.append(task)
            with patch.object(module, 'persist_task_outputs', side_effect=postprocess), redirect_stdout(io.StringIO()):
                module.run_jobs(args, tasks, ROOT / 'smoke_test/7_task_worker_fixture.py')
            self.assertEqual(len(finished), 2)
            for task in finished:
                self.assert_ready(task)

    def test_final_export_failure_does_not_publish_run_completion(self):
        module = importlib.import_module('7_evaluate_ce_probe_tta')
        rows = importlib.import_module('test_7_ce_probe_tta_plots').summary_rows()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'run'
            args, source = module.parse_args(['--datasets', 'imagenet-a', '--devices', 'cpu', '--validate'])
            args.output_root, args.validate = root, False
            args.plot = {'enabled': False}
            with patch.object(module, 'parse_args', return_value=(args, source)), \
                 patch.object(module, 'run_jobs', return_value=rows), \
                 patch.object(module, 'partition_summaries', side_effect=RuntimeError('export failed')), \
                 self.assertRaisesRegex(RuntimeError, 'export failed'):
                module.main([])
            self.assertTrue(artifact_path(root / 'summary/pooled_target_summary.json').is_file())
            self.assertFalse(artifact_path(root / 'COMPLETED.json').exists())


if __name__ == '__main__':
    unittest.main()
