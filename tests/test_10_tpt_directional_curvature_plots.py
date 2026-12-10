from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
plots = importlib.import_module("10_plot_tpt_directional_curvature")


def fixture_records():
    return [dict(sample_id=f"sample_{i}", model="ViT-B/16", dataset="imagenet-a",
                 learning_rate=0.003, step_size=0.003, seed=123, precision="float64", evaluation_view="original",
                 initial_correct=i < 2, EM_curvature=em, CE_curvature=ce,
                 EM_status="ok", CE_status="ok")
            for i, (em, ce) in enumerate([(-2.0, 1.0), (0.0, 2.0), (3.0, -4.0), (4.0, 5.0)])]


class CurvaturePlotTest(unittest.TestCase):
    def test_legacy_selected_view_measurements_rejected(self):
        rows = fixture_records()
        for row in rows:
            row.pop('evaluation_view')
        with self.assertRaisesRegex(ValueError, 'rerun legacy'):
            plots.normalize_records(rows)

    def test_density_uses_full_population_when_tails_hidden(self):
        values = np.array([-100.0, -1.0, 1.0, 100.0])
        edges = np.array([-2.0, 0.0, 2.0])
        density = plots.histogram_values(values, edges, True)
        np.testing.assert_allclose(density, [0.125, 0.125])
        self.assertEqual(float(np.sum(density * np.diff(edges))), 0.5)
        np.testing.assert_equal(plots.histogram_values(values, edges, False), [1, 1])

    def test_invalid_values_excluded_and_duplicate_pair_rejected(self):
        rows = fixture_records()
        rows[0].update(EM_status="zero_update", EM_curvature=None)
        normalized = plots.normalize_records(rows)
        self.assertIsNone(normalized[0]["EM_curvature"])
        self.assertEqual(normalized[0]["CE_curvature"], 1.0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            plots.normalize_records([rows[1], rows[1]])
        rows[1]["EM_curvature"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite curvature"):
            plots.normalize_records(rows)

    def test_difference_uses_same_sample_and_only_jointly_valid_pairs(self):
        rows = fixture_records()
        normalized = plots.normalize_records(rows)
        self.assertEqual([row["EM_minus_CE_curvature"] for row in normalized], [-3., -2., 7., -1.])
        rows[0].update(EM_status="zero_update", EM_curvature=None)
        rows[2].update(CE_status="unresolved_probe", CE_curvature=None)
        del rows[3]["CE_curvature"]
        del rows[3]["CE_status"]
        normalized = plots.normalize_records(rows)
        self.assertEqual([row["EM_minus_CE_curvature"] for row in normalized], [None, -2., None, None])
        self.assertEqual([row["EM_minus_CE_status"] for row in normalized],
                         ["invalid_pair", "ok", "invalid_pair", "invalid_pair"])
        self.assertEqual(plots.normalize_records(normalized), normalized)

    def test_difference_export_and_disable_or_single_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = artifact_path(root / "style.yaml")
            style = {"figure": {"dpi": 25}, "output": {"pdf": False}}
            writable(config).write_text(yaml.safe_dump(style))
            rows = fixture_records()
            rows[0].update(EM_status="zero_update", EM_curvature=None)
            paths = plots.generate_plots(config, output_dir=root / "paired", records=rows)
            self.assertEqual(len(paths), 4)
            saved = plots.read_records(root / "paired/distribution_data.csv")
            self.assertEqual([row["EM_minus_CE_curvature"] for row in saved], [None, -2., 7., -1.])
            manifest = json.loads((root / "paired/plot_manifest.json").read_text())
            self.assertEqual(manifest["groups"][0]["paired_difference"]["valid_pairs"], 3)
            for options, expected in (({"difference": {"enabled": False}}, 3), ({"losses": ["CE"]}, 1)):
                writable(config).write_text(yaml.safe_dump({**style, **options}))
                paths = plots.generate_plots(config, output_dir=root / f"option_{expected}", records=rows)
                self.assertEqual(len(paths), expected)
                self.assertFalse(any("minus" in path.stem for path in paths))

    def test_constant_and_empty_distributions_have_valid_edges(self):
        rows = fixture_records()
        for row in rows:
            row.update(EM_curvature=0, CE_curvature=0)
        edges = plots.common_edges(rows, ["EM", "CE"], plots.DEFAULTS)
        self.assertTrue(np.all(np.diff(edges) > 0))
        self.assertLess(edges[0], 0)
        self.assertGreater(edges[-1], 0)
        self.assertTrue(np.all(np.diff(plots.common_edges([], ["EM"], plots.DEFAULTS)) > 0))

    def test_four_figures_separate_steps_and_portable_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = artifact_path(root / "config.yaml")
            writable(config).write_text(yaml.safe_dump({"figure": {"dpi": 45}, "output": {"pdf": False}}))
            rows = fixture_records()
            paths = plots.generate_plots(config, output_dir=root / "original", records=rows)
            self.assertEqual(len(paths), 4)
            self.assertEqual({p.stem for p in paths}, {"directional_curvature_combined", "directional_curvature_EM", "directional_curvature_CE", "directional_curvature_EM_minus_CE"})
            moved = root / "moved"
            shutil.copytree(root / "original", moved)
            subprocess.run([sys.executable, str(moved / "10_plot_tpt_directional_curvature.py"),
                            "--output-dir", str(root / "redrawn")],
                           cwd="/tmp", check=True, capture_output=True, text=True)
            self.assertEqual(len(list((root / "redrawn").rglob("*.png"))), 4)
            for row in rows:
                row["step_size"] = 0.006
            paths = plots.generate_plots(config, output_dir=root / "multi", records=fixture_records() + rows)
            self.assertEqual(len(paths), 8)
            self.assertEqual(len({p.parent for p in paths}), 2)

    def test_run_replot_validates_tasks_and_generates_seed_and_pooled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = artifact_path(root / "style.yaml")
            writable(config).write_text(yaml.safe_dump({"figure": {"dpi": 40}, "output": {"pdf": False}}))
            task = root / "model_dataset_lr" / "seed_123"
            task.mkdir(parents=True)
            rows = fixture_records()
            result = {key: rows[0][key] for key in ("model", "dataset", "learning_rate", "seed")}
            result.update(samples=4, record_count=4, step_sizes=[0.003], losses=["EM", "CE"])
            (writable(artifact_path(task / "task_result.json"))).write_text(json.dumps(result))
            (writable(artifact_path(task / "sample_curvatures.json"))).write_text(json.dumps(rows))
            (writable(artifact_path(task / "COMPLETED.json"))).write_text("{}")
            settings = dict(models=["ViT-B/16"], datasets=["imagenet-a"], learning_rates=[0.003], seeds=[123])
            (writable(artifact_path(root / "resolved_config.yaml"))).write_text(yaml.safe_dump(settings))
            paths = plots.generate_run_plots(root, config)
            self.assertEqual(len(paths), 8)
            self.assertTrue((artifact_path(root / "summary/by_seed/seed_123/plots/distribution_data.csv")).is_file())
            self.assertTrue((artifact_path(root / "summary/plots/plot_manifest.json")).is_file())
            settings["seeds"].append(42)
            (writable(artifact_path(root / "resolved_config.yaml"))).write_text(yaml.safe_dump(settings))
            with self.assertRaisesRegex(ValueError, "resolved configuration"):
                plots.generate_run_plots(root, config)

    def test_selection_settings_remain_separate_in_plots_and_run_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = artifact_path(root / "style.yaml")
            writable(config).write_text(yaml.safe_dump({"figure": {"dpi": 30}, "output": {"pdf": False}}))
            selections = [dict(selection_mode="fraction", selection_value=0.1, selection_count=6, selection_key="fraction_0p1"),
                          dict(selection_mode="count", selection_value=6, selection_count=6, selection_key="count_6")]
            for selection in selections:
                task = root / selection["selection_key"] / "seed_123"
                task.mkdir(parents=True)
                rows = [{**row, **selection} for row in fixture_records()]
                result = {key: rows[0][key] for key in ("model", "dataset", "learning_rate", "seed")}
                result.update(selection, samples=4, record_count=4, step_sizes=[0.003], losses=["EM", "CE"])
                (writable(artifact_path(task / "task_result.json"))).write_text(json.dumps(result))
                (writable(artifact_path(task / "sample_curvatures.json"))).write_text(json.dumps(rows))
                (writable(artifact_path(task / "COMPLETED.json"))).write_text("{}")
            settings = dict(models=["ViT-B/16"], datasets=["imagenet-a"], learning_rates=[0.003], seeds=[123],
                            selection_settings=selections)
            (writable(artifact_path(root / "resolved_config.yaml"))).write_text(yaml.safe_dump(settings))
            paths = plots.generate_run_plots(root, config)
            self.assertEqual(len(paths), 16)
            self.assertEqual(len({path.parent for path in paths}), 4)
            bundle = root / "summary/plots"
            rows = plots.read_records(artifact_path(bundle / "distribution_data.csv"))
            self.assertEqual(len(rows), 8)
            self.assertEqual({row["selection_count"] for row in rows}, {6})
            self.assertEqual({row["selection_key"] for row in rows}, {"fraction_0p1", "count_6"})
            settings["selection_settings"].append(dict(selection_key="count_1"))
            (writable(artifact_path(root / "resolved_config.yaml"))).write_text(yaml.safe_dump(settings))
            with self.assertRaisesRegex(ValueError, "resolved configuration"):
                plots.generate_run_plots(root, config)

    def test_task_plots_publish_before_siblings_finish_and_validate_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = artifact_path(root / "style.yaml")
            writable(config).write_text(yaml.safe_dump({"figure": {"dpi": 30}, "output": {"pdf": False}}))
            task = root / "finished" / "seed_123"
            task.mkdir(parents=True)
            sibling = task.parent / "running"
            sibling.mkdir()
            (writable(artifact_path(sibling / "sample_curvatures.jsonl"))).write_text("still running")
            rows = fixture_records()
            result = {key: rows[0][key] for key in ("model", "dataset", "learning_rate", "seed")}
            result.update(samples=4, record_count=4, step_sizes=[0.003], losses=["EM", "CE"])
            (writable(artifact_path(task / "task_result.json"))).write_text(json.dumps(result))
            (writable(artifact_path(task / "sample_curvatures.json"))).write_text(json.dumps(rows))
            # No figures or completion status for an unfinished task.
            with self.assertRaisesRegex(ValueError, "completion marker"):
                plots.generate_task_plots(task, config)
            self.assertTrue((artifact_path(task / "PLOTS_FAILED.json")).is_file())
            (writable(artifact_path(task / "COMPLETED.json"))).write_text("{}")
            paths = plots.generate_task_plots(task, config)
            self.assertEqual(len(paths), 4)
            self.assertTrue(all(path.is_relative_to(task / "plots") for path in paths))
            self.assertFalse((artifact_path(task / "PLOTS_FAILED.json")).exists())
            marker = json.loads((artifact_path(task / "PLOTS_COMPLETED.json")).read_text())
            self.assertEqual(marker["record_count"], 4)
            self.assertEqual(marker["scope"], "task")
            self.assertFalse((artifact_path(root / "COMPLETED.json")).exists())
            self.assertFalse((artifact_path(root / "PLOTS_COMPLETED.json")).exists())
            self.assertFalse((sibling / "plots").exists())
            # A failed replot must not leave a stale success marker.
            result["record_count"] = 5
            (writable(artifact_path(task / "task_result.json"))).write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "Incomplete sample count"):
                plots.generate_task_plots(task, config)
            self.assertFalse((artifact_path(task / "PLOTS_COMPLETED.json")).exists())
            self.assertTrue((artifact_path(task / "COMPLETED.json")).is_file())


if __name__ == "__main__":
    unittest.main()
