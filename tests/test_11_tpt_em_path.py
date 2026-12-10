from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


from contextlib import redirect_stdout
import importlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
em_path = importlib.import_module('11_evaluate_tpt_em_path')
plots = importlib.import_module('11_plot_tpt_em_path')
postprocess = importlib.import_module('11_summarize_tpt_em_path')


def toy_measure(parameter):
    t = float(parameter.detach())
    return dict(EM_loss=.5*t*t, CE_loss=.5*(t-2)**2,
                original_true_probability=float(torch.sigmoid(parameter.detach())),
                original_prediction=int(t > .9),
                original_correct=t > .9)


def fixture():
    parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
    points, _ = em_path.probe_em_path(parameter, lambda: .5*parameter**2,
        lambda: toy_measure(parameter), toy_measure(parameter), .2, .1, [.003])
    identity = dict(model='ViT-B/16', dataset='imagenet-a', learning_rate=.2, seed=123,
                    precision='float64', selection_key='count_1', selection_mode='count',
                    selection_value=1, selection_count=1, initial_correct=True,
                    original_initial_correct=True, evaluation_view='original', sample_id='image_a')
    return [{**identity, **point} for point in points]


class EMPathTest(unittest.TestCase):
    def test_only_em_update_same_points_show_opposite_loss_changes(self):
        parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        seen = []
        def measure():
            seen.append(float(parameter.detach()))
            return toy_measure(parameter)
        points, curves = em_path.probe_em_path(parameter, lambda: .5*parameter**2,
            measure, toy_measure(parameter), .2, .1, [.003, .05])
        self.assertEqual(len(points), 6)
        self.assertEqual(len(seen), 5)  # Actual optimizer snapshot once + 2 probes per h.
        actual = next(p for p in points if p['point']=='adamw')
        # First AdamW step including decay: 1 - .2/(1+eps) - .2*.1.
        expected = 1 - .2/(1+1e-8) - .02
        self.assertAlmostEqual(seen[0], expected)
        self.assertAlmostEqual(actual['EM_update_norm'], 1-expected)
        self.assertAlmostEqual(actual['EM_directional_derivative'], -1.)
        self.assertLess(actual['EM_loss_change'],0)
        self.assertGreater(actual['CE_loss_change'],0)
        for row in curves:
            self.assertAlmostEqual(row['EM_curvature'],1.,places=7)
            self.assertAlmostEqual(row['CE_curvature'],1.,places=7)
            self.assertAlmostEqual(row['EM_slope'],-1.)
            self.assertAlmostEqual(row['CE_slope'],1.)
        self.assertEqual(float(parameter.detach()),1.)
        self.assertIsNone(parameter.grad)

    def test_zero_update_retains_actual_point_and_skips_undefined_probes(self):
        parameter = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
        points, curves = em_path.probe_em_path(parameter, lambda: parameter**2,
            lambda: toy_measure(parameter), toy_measure(parameter), .003, 0., [.003])
        self.assertEqual({p['point'] for p in points},{'center','adamw','probe_plus','probe_minus'})
        actual = next(p for p in points if p['point']=='adamw')
        self.assertEqual(actual['point_status'],'ok')
        self.assertEqual(actual['direction_status'],'zero_update')
        self.assertEqual(actual['CE_loss_change'],0)
        for p in points:
            if p['point'].startswith('probe'):
                self.assertEqual(p['point_status'],'zero_update')
                self.assertIsNone(p['CE_loss'])
        self.assertIsNone(curves[0]['CE_curvature'])
        self.assertEqual(curves[0]['CE_status'],'zero_update')

    def test_restores_parameter_on_measurement_exception(self):
        parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        def fail():
            raise RuntimeError('measurement failed')
        with self.assertRaisesRegex(RuntimeError,'measurement failed'):
            em_path.probe_em_path(parameter, lambda: parameter**2, fail, toy_measure(parameter), .01, .01, [.003])
        self.assertEqual(float(parameter.detach()),1.)
        self.assertIsNone(parameter.grad)

    def test_evaluation_accepts_only_original_view(self):
        logits = torch.tensor([[4., 0.], [-2., 6.]], dtype=torch.float64)
        row = em_path.measure_logits(logits[:1], 0, [7, 19])
        probability = logits[0].softmax(-1)
        self.assertEqual(row['original_prediction'], 7)
        self.assertTrue(row['original_correct'])
        self.assertAlmostEqual(row['original_true_probability'], float(probability[0]))
        self.assertAlmostEqual(row['CE_loss'], float(-probability[0].log()))
        self.assertAlmostEqual(row['EM_loss'], float(-(probability * probability.log()).sum()))
        self.assertFalse(any(key.startswith('selected_') for key in row))
        with self.assertRaisesRegex(RuntimeError, 'exactly one'):
            em_path.measure_logits(logits, 0, [7, 19])

    def test_selected_em_update_can_worsen_original_em(self):
        parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        def measure():
            return em_path.measure_logits(torch.stack([parameter.detach(), -parameter.detach()]).reshape(1, 2), 0, [7, 19])
        center = measure()
        points, _ = em_path.probe_em_path(parameter, lambda: parameter.square(),
            measure, center, .2, 0., [.01])
        actual = next(row for row in points if row['point'] == 'adamw')
        self.assertGreater(actual['EM_loss_change'], 0.)
        self.assertGreater(actual['CE_loss_change'], 0.)
        self.assertLess(actual['original_true_probability_change'], 0.)
        self.assertEqual(float(parameter.detach()), 1.)


    def test_summary_semantic_conflict_transitions_and_seed_weighting(self):
        records=fixture()
        summaries=em_path.summarize(records)
        actual=next(r for r in summaries if r['point']=='adamw' and r['initial_group']=='all')
        self.assertEqual(actual['EM_down_CE_up_ratio'],1.)
        self.assertEqual(actual['original_harmed_count'],1)
        self.assertEqual(actual['original_accuracy_before'],1.)
        self.assertEqual(actual['original_accuracy'],0.)
        other={**actual,'seed':42,'samples':100,'valid_count':100,'CE_loss_change_mean':5.}
        averages=em_path.average_seeds([actual,other],[123,42])
        self.assertAlmostEqual(averages[0]['CE_loss_change_mean'],(actual['CE_loss_change_mean']+5.)/2)
        single=em_path.average_seeds([actual],[123])[0]
        self.assertIsNone(single['CE_loss_change_mean_seed_std'])

    def test_parser_defaults_selection_sweep_and_14_plot_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for dataset in em_path.DEFAULTS['datasets']:
                (root/'data'/dataset).mkdir(parents=True)
            (root/'models').mkdir()
            (root/'models/ViT-B-16.pt').touch()
            (writable(artifact_path(root/'names.json'))).write_text('{}')
            settings=dict(data_root=str(root/'data'),model_root=str(root/'models'),
                          class_names=str(artifact_path(root/'names.json')),class_index=str(artifact_path(root/'names.json')))
            config=artifact_path(root/'config.yaml')
            writable(config).write_text(yaml.safe_dump(settings))
            args,_=em_path.parse_args(['--config',str(config),'--devices','cpu','--selection-counts','1','6',
                                      '--step-sizes','.003','.006','--seeds','11','42'])
            self.assertEqual(len(args.selection_settings),2)
            self.assertEqual(args.seeds,[11,42])
            self.assertIn('11_tpt_em_path',str(args.output_root))
            self.assertEqual(args.precision,'float32')
            with self.assertRaisesRegex(SystemExit,'both EM and CE'):
                em_path.parse_args(['--config',str(config),'--devices','cpu','--losses','CE'])


class EMPathPlotTest(unittest.TestCase):
    def test_completed_task_plot_integrity_and_portable_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            task=root/'finished/seed_123'
            task.mkdir(parents=True)
            sibling=root/'running/seed_123'
            sibling.mkdir(parents=True)
            rows=fixture()
            result={k:rows[0][k] for k in ('model','dataset','seed','learning_rate','precision','selection_key')}
            result.update(samples=1,record_count=4,step_sizes=[.003])
            (writable(artifact_path(task/'sample_points.json'))).write_text(json.dumps(rows))
            (writable(artifact_path(task/'task_result.json'))).write_text(json.dumps(result))
            config=artifact_path(root/'style.yaml')
            writable(config).write_text(yaml.safe_dump(dict(figure=dict(dpi=25),metrics=['CE_loss_change'],output=dict(pdf=False))))
            with self.assertRaisesRegex(ValueError,'completion'):
                plots.generate_task_plots(task,config)
            (writable(artifact_path(task/'COMPLETED.json'))).write_text('{}')
            paths=plots.generate_task_plots(task,config)
            self.assertEqual(len(paths),2)
            self.assertTrue((artifact_path(task/'PLOTS_COMPLETED.json')).is_file())
            self.assertFalse((artifact_path(task/'PLOTS_FAILED.json')).exists())
            self.assertFalse((sibling/'plots').exists())
            self.assertFalse((artifact_path(root/'PLOTS_COMPLETED.json')).exists())
            settings=dict(models=['ViT-B/16'],datasets=['imagenet-a'],learning_rates=[.2],
                          seeds=[123],selection_settings=[dict(selection_key='count_1')])
            (writable(artifact_path(root/'resolved_config.yaml'))).write_text(yaml.safe_dump(settings))
            self.assertEqual(len(plots.generate_run_plots(root,config)),4)
            settings['seeds'].append(42)
            (writable(artifact_path(root/'resolved_config.yaml'))).write_text(yaml.safe_dump(settings))
            with self.assertRaisesRegex(ValueError,'resolved configuration'):
                plots.generate_run_plots(root,config)
            moved=root/'copied'
            shutil.copytree(task/'plots',moved)
            subprocess.run([sys.executable,str(moved/'11_plot_tpt_em_path.py'),'--output-dir',str(root/'redrawn')],
                           cwd='/tmp',capture_output=True,text=True,check=True)
            self.assertEqual(len(list((root/'redrawn').rglob('*.png'))),2)
            (writable(artifact_path(task/'sample_points.json'))).write_text(json.dumps(rows[:-1]))
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                plots.generate_task_plots(task,config)
            self.assertFalse((artifact_path(task/'PLOTS_COMPLETED.json')).exists())

    def test_legacy_selected_view_measurements_rejected(self):
        rows = fixture()
        for row in rows:
            row.pop('evaluation_view')
        with self.assertRaisesRegex(ValueError, 'recover-legacy-original-view'):
            plots.normalize(rows)

    def test_duplicate_and_nonfinite_valid_points_rejected(self):
        rows=fixture()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            plots.normalize(rows+[rows[0]])
        rows[0]['CE_loss_change']=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):
            plots.normalize(rows)


class EMPathPostprocessTest(unittest.TestCase):
    def make_task(self, root, complete=False):
        task = root/'toy/seed_123'
        task.mkdir(parents=True)
        rows = [{**r, 'sample_index':0} for r in fixture()]
        parameter = torch.nn.Parameter(torch.tensor(1.,dtype=torch.float64))
        _, curves = em_path.probe_em_path(parameter,lambda:.5*parameter**2,
            lambda:toy_measure(parameter),toy_measure(parameter),.2,.1,[.003])
        identity = {k:rows[0][k] for k in ('model','dataset','seed','learning_rate','precision',
            'selection_key','selection_mode','selection_value','selection_count','sample_id','sample_index','evaluation_view')}
        curves = [{**identity,**r} for r in curves]
        spec = {k:identity[k] for k in postprocess.IDENTITY if k != 'precision'}
        spec.update(args=dict(step_sizes=[.003],precision='float64'),selection={k:identity[k] for k in ('selection_key','selection_mode','selection_value','selection_count')})
        (writable(artifact_path(task/'task_config.json'))).write_text(json.dumps(spec))
        (writable(artifact_path(task/'worker.log'))).write_text(em_path.base.PROGRESS_PREFIX+json.dumps(dict(total=2,completed=1))+'\n')
        for name,data in (('sample_points',rows),('sample_curvatures',curves)):
            (writable(artifact_path(task/(name+'.jsonl')))).write_text(''.join(json.dumps(r)+'\n' for r in data))
        if complete:
            (writable(artifact_path(task/'COMPLETED.json'))).write_text('{}')
            (writable(artifact_path(task/'task_result.json'))).write_text(json.dumps(dict(samples=1,record_count=4,curvature_record_count=1)))
        settings = dict(models=['ViT-B/16'],datasets=['imagenet-a'],seeds=[123],learning_rates=[.2],
            selection_settings=[spec['selection']],plot=dict(config=str(ROOT/'configs/visualization/11_tpt_em_path.yaml')))
        (writable(artifact_path(root/'resolved_config.yaml'))).write_text(yaml.safe_dump(settings))
        return task,rows,curves

    def test_partial_requires_explicit_option_and_preserves_original_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task,_,_ = self.make_task(root)
            with self.assertRaisesRegex(ValueError,'completion marker'):
                postprocess.load_task(task)
            raw = (artifact_path(task/'sample_points.jsonl')).read_bytes()
            with (writable(artifact_path(task/'sample_points.jsonl'))).open('a') as stream:
                stream.write('{"sample_index":')
            loaded = postprocess.load_task(task,True)
            self.assertEqual(loaded['samples'],1)
            self.assertEqual(loaded['expected_samples'],2)
            self.assertTrue(loaded['sources'][0]['truncated_final_line'])
            postprocess.postprocess(run=root,allow_partial=True,make_plots=False)
            output = root/'partial_summary/summary'
            self.assertIn('1 / 2', (artifact_path(output/'report.md')).read_text())
            self.assertIn('部分结果', (artifact_path(output/'report.md')).read_text())
            self.assertFalse((artifact_path(task/'COMPLETED.json')).exists())
            self.assertFalse((artifact_path(root/'COMPLETED.json')).exists())
            self.assertEqual((artifact_path(task/'sample_points.jsonl')).read_bytes(),raw+b'{"sample_index":')
            self.assertEqual(json.loads((artifact_path(output/'POSTPROCESS_COMPLETED.json')).read_text())['status'],'partial')

    def test_completed_rebuild_and_reject_inconsistent_curvature_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task,points,curves = self.make_task(root,True)
            loaded = postprocess.load_task(task)
            self.assertEqual(loaded['samples'],1)
            postprocess.postprocess(run=root,make_plots=False)
            self.assertTrue((artifact_path(root/'summary/report.md')).is_file())
            self.assertTrue((artifact_path(task/'curvature_results.csv')).is_file())
            (artifact_path(task/'sample_curvatures.json')).unlink()
            curves[0]['CE_curvature'] += 1
            (writable(artifact_path(task/'sample_curvatures.jsonl'))).write_text(json.dumps(curves[0])+'\n')
            with self.assertRaisesRegex(ValueError,'Curvature does not match'):
                postprocess.load_task(task)
            (writable(artifact_path(task/'sample_points.json'))).write_text(json.dumps(points+[points[0]]))
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                postprocess.load_task(task)

    def test_explicit_legacy_recovery_uses_original_losses_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task, points, curves = self.make_task(root, True)
            original_curve = dict(curves[0])
            for row in points:
                row.pop('evaluation_view')
                for loss in ('EM', 'CE'):
                    key = loss+'_loss'
                    row['original_'+key] = row[key]
                    row[key] = 2*row[key]+3
                    row[key+'_change'] *= 2
            for row in curves:
                row.pop('evaluation_view')
                for loss in ('EM', 'CE'):
                    for key in ('loss_zero', 'loss_plus', 'loss_minus'):
                        row[loss+'_'+key] = 2*row[loss+'_'+key]+3
                    for key in ('curvature', 'slope', 'second_difference'):
                        row[loss+'_'+key] *= 2
            for name, rows in (('sample_points', points), ('sample_curvatures', curves)):
                (writable(artifact_path(task/(name+'.jsonl')))).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (writable(artifact_path(root/'FAILED.json'))).write_text('{"error":"legacy plot schema"}')
            sources = {p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with self.assertRaisesRegex(ValueError, 'Original-view'):
                postprocess.load_task(task)
            loaded = postprocess.load_task(task, recover_legacy_original_view=True)
            self.assertAlmostEqual(loaded['curves'][0]['EM_curvature'], original_curve['EM_curvature'])
            for row in loaded['points']:
                self.assertEqual(row['EM_loss'], row['original_EM_loss'])
                self.assertEqual(row['CE_loss'], row['original_CE_loss'])
                self.assertEqual(row['evaluation_view'], 'original')
            config = artifact_path(root/'style.yaml')
            writable(config).write_text(yaml.safe_dump(dict(figure=dict(dpi=25),metrics=['CE_loss_change'],output=dict(pdf=False))))
            paths = postprocess.postprocess(run=root, config=config, recover_legacy_original_view=True)
            output = root/'original_view_summary'
            self.assertEqual(len(paths), 6)
            self.assertTrue((artifact_path(output/'summary/report.md')).is_file())
            manifest = json.loads((artifact_path(output/'summary/POSTPROCESS_COMPLETED.json')).read_text())
            self.assertEqual(manifest['recovery'], 'legacy_saved_original_losses')
            for path, payload in sources.items():
                self.assertEqual(path.read_bytes(), payload)
            self.assertFalse((artifact_path(root/'COMPLETED.json')).exists())
            curves[0]['CE_curvature'] += 1
            with self.assertRaisesRegex(ValueError, 'Legacy curvature'):
                postprocess.recover_original_measurements(points, curves)
            del points[0]['original_EM_loss']
            with self.assertRaisesRegex(ValueError, 'requires saved original'):
                postprocess.recover_original_measurements(points, curves)

    def test_partial_drops_unfinished_last_sample_but_rejects_holes(self):
        with tempfile.TemporaryDirectory() as temporary:
            task,points,_ = self.make_task(Path(temporary))
            tail = {**points[0], 'sample_index':1,'sample_id':'image_b'}
            with (writable(artifact_path(task/'sample_points.jsonl'))).open('a') as stream:
                stream.write(json.dumps(tail)+'\n')
            loaded = postprocess.load_task(task,True)
            self.assertEqual(loaded['omitted_tail_samples'],1)
            tail['sample_index'] = 2
            (writable(artifact_path(task/'worker.log'))).write_text(em_path.base.PROGRESS_PREFIX+json.dumps(dict(total=3))+'\n')
            (writable(artifact_path(task/'sample_points.jsonl'))).write_text(''.join(json.dumps(r)+'\n' for r in points+[tail]))
            with self.assertRaisesRegex(ValueError,'Missing sample index'):
                postprocess.load_task(task,True)


if __name__=='__main__':
    unittest.main()
