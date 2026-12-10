
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts

import importlib.util
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("ce_probe_tta", ROOT / "scripts/7_evaluate_ce_probe_tta.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class CEProbeTTATest(unittest.TestCase):
    def setUp(self):
        self.output_parent = ROOT / "smoke_test/outputs/test_7_lifecycle"
        self.output_parent.mkdir(parents=True, exist_ok=True)

    def test_main_generates_plots_before_run_completion(self):
        from test_7_ce_probe_tta_plots import summary_rows

        with TemporaryDirectory(dir=self.output_parent) as directory:
            root = Path(directory) / "run_auto_plot"
            args, source = module.parse_args(["--datasets", "imagenet-a", "--devices", "cpu", "--validate"])
            args.output_root = root
            args.validate = False
            args.seeds = [123, 124]
            with patch.object(module, "parse_args", return_value=(args, source)), \
                 patch.object(module, "run_jobs", return_value=summary_rows()), \
                 contextlib.redirect_stdout(io.StringIO()):
                module.main([])
            self.assertEqual(json.loads((artifact_path(root / "COMPLETED.json")).read_text())["tasks"], 8)
            self.assertEqual(len(list((root / "summary/plots/png").glob("*.png"))), 1)
            self.assertEqual(len(list((root / "summary/plots/pdf").glob("*.pdf"))), 1)
            self.assertTrue((artifact_path(root / "summary/pooled_target_summary.csv")).is_file())
            averages = json.loads((artifact_path(root / "summary/average_target_summary.json")).read_text())
            em = next(row for row in averages if row["method"] == "em")
            self.assertEqual(em["seed_count"], 2)
            self.assertEqual(em["initial_accuracy_mean"], 0.75)
            self.assertEqual(em["initial_accuracy_std"], 0.25)
            self.assertEqual(em["final_accuracy_mean"], 0.625)
            self.assertEqual(em["final_accuracy_std"], 0.125)

    def test_plot_failure_retains_evaluation_results_and_has_no_completion_marker(self):
        from test_7_ce_probe_tta_plots import summary_rows

        with TemporaryDirectory(dir=self.output_parent) as directory:
            root = Path(directory) / "run_failed_plot"
            args, source = module.parse_args(["--datasets", "imagenet-a", "--devices", "cpu", "--validate"])
            args.output_root = root
            args.validate = False
            with patch.object(module, "parse_args", return_value=(args, source)), \
                 patch.object(module, "run_jobs", return_value=summary_rows()), \
                 patch.object(module.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "plot")), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaisesRegex(RuntimeError, "evaluation results retained"):
                module.main([])
            self.assertTrue((artifact_path(root / "summary/PLOT_FAILED.json")).is_file())
            self.assertTrue((artifact_path(root / "summary/pooled_target_summary.csv")).is_file())
            self.assertFalse((artifact_path(root / "COMPLETED.json")).exists())

    def test_direction_statistics_and_masks(self):
        V = torch.eye(2)
        ce = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
        em = torch.tensor([[2.0, -1.0], [1.0, 2.0]])
        rows, labels = module.direction_statistics(V, ce, em, 0.05)
        self.assertEqual(labels.tolist(), [1, -1])
        self.assertAlmostEqual(rows[0]["positive_ratio"], 1.0)
        self.assertAlmostEqual(rows[1]["negative_ratio"], 1.0)

    def test_aligned_and_flip_transforms(self):
        V = torch.eye(2)
        labels = torch.tensor([1.0, -1.0])
        gradient = torch.tensor([3.0, 4.0])
        aligned = module.transformed_gradient(gradient, V, labels, "aligned", 1.0)
        flipped = module.transformed_gradient(gradient, V, labels, "flip", 1.0)
        self.assertTrue(torch.equal(aligned, torch.tensor([3.0, 0.0])))
        self.assertTrue(torch.equal(flipped, torch.tensor([3.0, -4.0])))

    def test_output_names_expose_experiment_identity(self):
        self.assertEqual(module.rate_slug(0.003), "0p003")
        self.assertEqual(module.safe_slug("ViT-B/16"), "ViT-B-16")
        args = type("Args", (), {"probe_size": 64, "probe_rank": 8, "views": 64, "tta_steps": 1})()
        self.assertEqual(
            module.task_slug("ViT-B/16", "imagenet-a", 123, 0.003, args),
            "model_ViT-B-16__dataset_imagenet-a__seed_123__lr_0p003__probeK_64__rank_8__views_64__steps_1",
        )

    def test_summary_keeps_task_identity(self):
        records = [{
            "model": "ViT-B/16", "dataset": "imagenet-a", "seed": 123, "learning_rate": 0.003,
            "method": "em", "initial_correct": False, "final_correct": True,
            "delta_ce": -0.2, "delta_em": -0.1,
        }]
        rows = module.summarize(records)
        self.assertEqual(rows[0]["model"], "ViT-B/16")
        self.assertEqual(rows[0]["dataset"], "imagenet-a")
        self.assertEqual(rows[0]["seed"], 123)
        self.assertEqual(rows[0]["learning_rate"], 0.003)

    def scheduler_args(self, root):
        return argparse.Namespace(
            models=["ViT-B/16"], datasets=["imagenet-a"], seeds=[123, 124, 125],
            learning_rates=[0.003], devices=["cuda:0", "cuda:1"], output_root=root,
            probe_size=2, probe_rank=1, views=4, tta_steps=1, fixture_slots=2,
            methods=["em"], plot={"enabled": False},
        )

    def test_children_run_concurrently_and_serialize_per_device_with_live_progress(self):
        with TemporaryDirectory(dir=self.output_parent) as directory:
            root = Path(directory)
            args = self.scheduler_args(root)
            tasks = module.build_tasks(args)
            output = io.StringIO()
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-first,GPU-second"}), contextlib.redirect_stdout(output):
                summaries = module.run_jobs(args, tasks, ROOT / "smoke_test/7_task_worker_fixture.py")
            self.assertEqual(len(summaries), 3)
            intervals = []
            for task in module.build_probe_tasks(tasks) + tasks:
                task_root = Path(task["task_root"])
                start = json.loads((artifact_path(task_root / "started.json")).read_text())
                finish = json.loads((artifact_path(task_root / "finished.json")).read_text())
                self.assertEqual(start["runtime_device"], "cuda:0")
                self.assertEqual(start["visible"], {"cuda:0": "GPU-first", "cuda:1": "GPU-second"}[start["device"]])
                self.assertTrue((artifact_path(task_root / "COMPLETED.json")).is_file())
                if task["kind"] == "probe":
                    self.assertIn('"completed": 2', (artifact_path(task_root / "worker.log")).read_text())
                intervals.append({**start, **finish})
            first, second = intervals[:2]
            self.assertNotEqual(first["device"], second["device"])
            self.assertLess(max(first["started"], second["started"]), min(first["finished"], second["finished"]))
            for left in intervals:
                for right in intervals:
                    if left is not right and left["device"] == right["device"]:
                        self.assertTrue(left["finished"] <= right["started"] or right["finished"] <= left["started"])
            self.assertIn("CE probe", output.getvalue())
            self.assertIn("target TTA", output.getvalue())

    def test_failed_child_keeps_traceback_and_other_tasks_finish(self):
        with TemporaryDirectory(dir=self.output_parent) as directory:
            root = Path(directory)
            args = self.scheduler_args(root)
            args.fixture_fail_seed = 123
            tasks = module.build_tasks(args)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "1 jobs failed"):
                module.run_jobs(args, tasks, ROOT / "smoke_test/7_task_worker_fixture.py")
            failed = Path(tasks[0]["task_root"])
            self.assertTrue((artifact_path(root / "FAILED.json")).is_file())
            self.assertTrue((artifact_path(failed / "COMPUTE_FAILED.json")).is_file())
            self.assertIn("intentional fixture failure", (artifact_path(failed / "worker.log")).read_text())
            self.assertFalse((artifact_path(failed / "COMPLETED.json")).exists())
            for task in tasks[1:]:
                self.assertTrue((artifact_path(Path(task["task_root"]) / "COMPLETED.json")).is_file())

    def test_four_methods_share_one_probe_and_run_concurrently(self):
        with TemporaryDirectory(dir=self.output_parent) as directory:
            args = self.scheduler_args(Path(directory))
            args.seeds = [123]
            args.methods = list(module.METHODS)
            args.devices = [f"cuda:{index}" for index in range(4)]
            args.fixture_slots = 4
            tasks = module.build_tasks(args)
            probes = module.build_probe_tasks(tasks)
            self.assertEqual(len(tasks), 4)
            self.assertEqual(len(probes), 1)
            with contextlib.redirect_stdout(io.StringIO()):
                rows = module.run_jobs(args, tasks, ROOT / "smoke_test/7_task_worker_fixture.py")
            self.assertEqual({row["method"] for row in rows}, set(module.METHODS))
            starts, finishes, used = [], [], []
            for task in tasks:
                root = Path(task["task_root"])
                starts.append(json.loads((artifact_path(root / "started.json")).read_text())["started"])
                finishes.append(json.loads((artifact_path(root / "finished.json")).read_text())["finished"])
                used.append(json.loads((artifact_path(root / "probe_used.json")).read_text())["probe_root"])
                self.assertEqual(task["args"]["methods"], [task["method"]])
            self.assertLess(max(starts), min(finishes))
            self.assertEqual(set(used), {probes[0]["probe_root"]})
            # A learning-rate sweep reuses the same probe as well.
            args.learning_rates = [0.001, 0.003]
            self.assertEqual(len(module.build_probe_tasks(module.build_tasks(args))), 1)

    def test_dataset_summary_and_plots_finish_before_later_dataset_tasks(self):
        with TemporaryDirectory(dir=self.output_parent) as directory:
            root = Path(directory)
            args = self.scheduler_args(root)
            args.seeds = [123]
            args.datasets = ["imagenet-a", "imagenet-r"]
            args.methods = list(module.METHODS)
            args.fixture_wait_for_dataset = "imagenet-a"
            args.fixture_probe_wait_for_dataset = "imagenet-a"
            args.fixture_slots = 0
            args.plot = {"enabled": True, "config": str(ROOT / "configs/visualization/7_ce_probe_tta_plots.yaml")}
            tasks = module.build_tasks(args)
            with contextlib.redirect_stdout(io.StringIO()):
                module.run_jobs(args, tasks, ROOT / "smoke_test/7_task_worker_fixture.py")
            for dataset in args.datasets:
                result = root / "summary/by_dataset" / dataset
                self.assertTrue((artifact_path(result / "COMPLETED.json")).is_file())
                self.assertTrue((artifact_path(result / "average_target_summary.md")).is_file())
                self.assertEqual(len(list((result / "plots/png").glob("*.png"))), 1)
            for task in tasks:
                if task["dataset_name"] == "imagenet-r":
                    self.assertTrue((artifact_path(Path(task["task_root"]) / "saw_earlier_dataset_complete.json")).is_file())

    def test_probe_failure_skips_dependents_but_other_dataset_is_finalized(self):
        with TemporaryDirectory(dir=self.output_parent) as directory:
            root = Path(directory)
            args = self.scheduler_args(root)
            args.seeds = [123]
            args.datasets = ["imagenet-a", "imagenet-r"]
            args.methods = ["em", "subspace"]
            args.fixture_slots = 0
            args.fixture_fail_probe_dataset = "imagenet-a"
            tasks = module.build_tasks(args)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "1 jobs failed"):
                module.run_jobs(args, tasks, ROOT / "smoke_test/7_task_worker_fixture.py")
            for task in tasks:
                marker = "SKIPPED.json" if task["dataset_name"] == "imagenet-a" else "COMPLETED.json"
                self.assertTrue((artifact_path(Path(task["task_root"]) / marker)).is_file())
            result = root / "summary/by_dataset" / "imagenet-a"
            self.assertTrue((artifact_path(result / "INCOMPLETE.json")).is_file())
            self.assertFalse((artifact_path(result / "COMPLETED.json")).exists())
            self.assertTrue((artifact_path(root / "summary/by_dataset/imagenet-r/COMPLETED.json")).is_file())


if __name__ == "__main__":
    unittest.main()
