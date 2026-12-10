from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
partial = importlib.import_module('13_summarize_partial_loss_functions')
experiment = partial.experiment


class PartialSummaryTest(unittest.TestCase):
    def row(self, loss, seed, selection_criterion='low_entropy', selection_key='count_1', selection_count=1):
        return dict(dataset='imagenet-a', model='ViT-B/16', learning_rate=.003, tau=1., n=1,
                    selection_key=selection_key, selection_count=selection_count,
                    selection_criterion=selection_criterion,
                    loss_function=loss, lambda_weight=None, seed=seed, samples=2,
                    zero_shot_top1=.5, tpt_top1=1., top1_gain=.5)

    def test_averages_require_identical_full_seed_set_per_selection_criterion(self):
        rows = [self.row('entropy', 42, 'low_entropy'), self.row('entropy', 123, 'low_entropy'),
                self.row('entropy', 42, 'low_energy'), self.row('energy', 42, 'low_entropy')]
        result = partial.averages(rows, [123, 42])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['selection_criterion'], 'low_entropy')
        self.assertEqual(result[0]['loss_function'], 'entropy')
        self.assertEqual(result[0]['seeds'], [123, 42])
        self.assertEqual(result[0]['tpt_top1_seed_std'], 0.)
        with self.assertRaises(ValueError):
            partial.averages(rows + [rows[0]], [42, 123])

    def test_partial_summary_excludes_incomplete_tasks_separates_selection_criteria_and_preserves_sources(self):
        parent = experiment.ROOT / 'smoke_test/outputs/test_13_partial_summary'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            run = Path(temp) / 'run'
            metadata = run / 'metadata'
            metadata.mkdir(parents=True)
            config = dict(output_root=str(run), seeds=[42, 123])
            (metadata / 'resolved_config.yaml').write_text(yaml.safe_dump(config))
            plan = []
            measured = experiment.base.compute_metrics(torch.tensor([2., 1.]), ['energy'])
            for criterion in ('low_entropy', 'low_energy'):
                for loss in ('entropy', 'energy'):
                    for seed in (42, 123):
                        identity = {k: self.row(loss, seed, criterion)[k] for k in (*partial.KEYS, 'seed')}
                        task = run / 'imagenet-a/n_1' / ('selection_' + criterion) / ('loss_' + loss) / f'seed_{seed}'
                        spec = dict(**identity, task_root=str(task), args={'metrics': ['energy'], 'tau': 1., 'n': 1})
                        plan.append(spec)
                        (task / 'metadata').mkdir(parents=True)
                        (task / 'metadata/task_config.json').write_text(json.dumps(spec))
                        if criterion == 'low_energy' and loss == 'energy' and seed == 123:
                            # A partial prediction file must never count as a complete task.
                            (task / 'predictions').mkdir()
                            (task / 'predictions/sample_metrics.jsonl').write_text('{"tpt_correct": true}\n')
                            continue
                        result = dict(**self.row(loss, seed, criterion), accuracy_transition_counts={
                            'correct_to_correct': 1, 'correct_to_wrong': 0, 'wrong_to_wrong': 0, 'wrong_to_correct': 1})
                        (task / 'metadata/COMPLETED.json').write_text(json.dumps(result))
                        records = [dict(zero_shot_correct=True, accuracy_transition='correct_to_correct', zero_shot=measured, tpt=measured),
                                   dict(zero_shot_correct=False, accuracy_transition='wrong_to_correct', zero_shot=measured, tpt=measured)]
                        rows = [{**identity, **r} for r in experiment.base.summarize(records, ['energy'])]
                        (task / 'metrics').mkdir()
                        (task / 'metrics/results.json').write_text(json.dumps(rows))
                        for extension in ('png', 'pdf'):
                            folder = task / 'plots' / extension
                            folder.mkdir(parents=True)
                            for i in range(6):
                                (folder / f'{i}.{extension}').touch()
            (metadata / 'task_plan.json').write_text(json.dumps(plan))
            style = Path(temp) / 'style.yaml'
            style.write_text('output:\n  dpi: 40\n')
            output = run / 'partial_summary'
            report = partial.summarize(run, output, style)
            self.assertEqual((report['planned_tasks'], report['completed_tasks']), (8, 7))
            self.assertEqual(report['new_figure_files'], 24)
            png_names = {p.name for p in (output / 'plots/loss_accuracy/png').glob('*.png')}
            self.assertTrue(any('all_by_loss' in n for n in png_names))
            self.assertTrue(any('all_by_selection_criterion' in n for n in png_names))
            self.assertTrue(report['source_files_unchanged'])
            self.assertFalse((metadata / 'COMPLETED.json').exists())
            rows = json.loads((output / 'metrics/accuracy_results.json').read_text())
            self.assertEqual(len(rows), 7)
            paired = json.loads((output / 'metrics/average_accuracy_results.json').read_text())
            self.assertEqual({(r['selection_criterion'], r['loss_function']) for r in paired},
                             {('low_entropy', 'entropy'), ('low_entropy', 'energy'), ('low_energy', 'entropy')})
            status = json.loads((output / 'metrics/task_status.json').read_text())
            self.assertEqual(sum(r['status'] != 'completed' for r in status), 1)
            self.assertTrue((output / 'reports/summary.md').is_file())
            with self.assertRaises(FileExistsError):
                partial.summarize(run, output, style)


if __name__ == '__main__':
    unittest.main()
