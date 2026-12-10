"""Check relocation, reference integrity and preflight failure on real files."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from artifact_paths import artifact_path, writable
from migrate_output_layout import migrate
from output_summaries import partition_summaries


class OutputLayoutMigrationTest(unittest.TestCase):
    def test_relocation_preserves_records_and_portable_bundle_and_is_idempotent(self):
        parent = ROOT / 'smoke_test/outputs/layout_fixtures'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            root = Path(temporary) / 'runs'
            run = root / '14_tpt_em_path/run_fixture'
            task = run / 'seed_123/model__dataset'
            bundle = task / 'plots'
            bundle.mkdir(parents=True)
            payload = [{'evaluation_view': 'original', 'CE_loss': 1.2345678901234567}]
            source = task / 'sample_points.json'
            source.write_text(json.dumps(payload))
            (task / 'task_config.json').write_text(json.dumps({'task_root': str(task)}))
            (task / 'task_result.json').write_text(json.dumps({'sample_results': str(source)}))
            (bundle / 'chart_data.csv').write_bytes(b'metric,value\nloss,1.2345678901234567\n')
            (bundle / 'plot_fixture.py').write_text('print("standalone")\n')
            (bundle / 'png').mkdir()
            (bundle / 'png/figure.png').write_bytes(b'unchanged raster')
            report = Path(temporary) / 'audit/metadata/migration.json'
            first = migrate([root], apply=True, report=report)
            new = run / 'model__dataset/seed_123'
            self.assertEqual(json.loads((new / 'predictions/sample_points.json').read_text()), payload)
            result = json.loads((new / 'metadata/task_result.json').read_text())
            self.assertEqual(result['sample_results'], str(new / 'predictions/sample_points.json'))
            self.assertEqual((new / 'plots/png/figure.png').read_bytes(), b'unchanged raster')
            self.assertEqual((new / 'plots/chart_data.csv').read_bytes(), b'metric,value\nloss,1.2345678901234567\n')
            self.assertEqual(first['files'], 6)
            self.assertEqual(migrate([root])['moved'], 0)
            self.assertEqual(migrate([root])['reference_files_updated'], 0)
            self.assertTrue(any(report.parent.joinpath('original_references').rglob('task_result.json')))

    def test_collision_aborts_before_moving_any_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            writable(root / 'results.json').write_text('[]')
            writable(root / 'metrics/results.json').write_text('[1]')
            with self.assertRaises(FileExistsError):
                migrate([root], apply=True)
            self.assertEqual((root / 'results.json').read_text(), '[]')
            self.assertEqual((root / 'metrics/results.json').read_text(), '[1]')

    def test_partition_never_averages_combinations_or_invents_uncertainty(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            rows = [dict(model='M', dataset='D', learning_rate=lr, seed=s, value=lr+s)
                    for lr in (.001, .01) for s in (11, 42)]
            writable(run / 'summary/metrics/results.json').write_text(json.dumps(rows))
            averages = [dict(model='M', dataset='D', learning_rate=lr, std=None) for lr in (.001, .01)]
            writable(run / 'summary/metrics/average_results.json').write_text(json.dumps(averages))
            outputs = partition_summaries(run)
            self.assertEqual(len(outputs), 2)
            for combination in outputs:
                saved = json.loads((combination / 'summary/metrics/results.json').read_text())
                self.assertEqual(len({r['learning_rate'] for r in saved}), 1)
                self.assertEqual([r['seed'] for r in saved], [11, 42])
                avg = json.loads((combination / 'summary/metrics/average_results.json').read_text())
                self.assertIsNone(avg[0]['std'])
                self.assertFalse((combination / 'metadata/COMPLETED.json').exists())

    def test_legacy_execution_logs_and_probe_comparisons_keep_their_scope(self):
        parent = ROOT / 'smoke_test/outputs/layout_fixtures'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            root = Path(temporary) / 'runs'
            old = root / '1_clip_zero_shot/idea_fixture'
            writable(old / 'run_20260101.log').write_bytes(b'original log')
            writable(old / 'summary/results.json').write_text('[]')
            probe = root / '10ce_probe_tta/run_fixture'
            writable(probe / 'pooled_target_summary.json').write_text('[{"model":"M","seed":11}]')
            writable(probe / 'plots/plot_fixture.py').write_text('print("portable")\n')
            writable(probe / 'COMPLETED.json').write_text('{"status":"complete"}')
            result = migrate([root], apply=True, report=Path(temporary) / 'audit/migration.json')
            self.assertEqual((old / 'run_legacy/logs/run_20260101.log').read_bytes(), b'original log')
            self.assertTrue((probe / 'summary/metrics/pooled_target_summary.json').is_file())
            self.assertTrue((probe / 'summary/plots/plot_fixture.py').is_file())
            self.assertTrue((probe / 'metadata/COMPLETED.json').is_file())
            self.assertEqual(migrate([root])['moved'], 0)


if __name__ == '__main__':
    unittest.main()
