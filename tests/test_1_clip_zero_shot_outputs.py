from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_clip_zeroshot import (  # noqa: E402
    average_results,
    assign_jobs,
    clear_previous_outputs,
    parse_args,
    Result,
    RankResult,
    evaluate_dataset,
    main,
    rank_rows,
    write_average_results,
    write_rank_results,
    write_probability_results,
)


class ZeroShotOutputTest(unittest.TestCase):
    def test_rank_defaults_cli_overrides_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            config = artifact_path(Path(directory) / "config.yaml")
            writable(config).write_text("{}", encoding="utf-8")
            argv = ["evaluate_clip_zeroshot.py", "--config", str(config), "--device", "cpu"]
            with patch.object(sys, "argv", argv):
                args, _ = parse_args()
            self.assertEqual(args.datasets, ["imagenet-a"])
            self.assertEqual(args.top_k, 10)
            self.assertEqual(args.seeds, [42])
            with patch.object(sys, "argv", argv + ["--datasets", "imagenet-a", "imagenet-r", "--top-k", "5"]):
                args, _ = parse_args()
            self.assertEqual(args.datasets, ["imagenet-a", "imagenet-r"])
            self.assertEqual(args.top_k, 5)
            for invalid in ("0", "201"):
                with patch.object(sys, "argv", argv + ["--top-k", invalid]):
                    with self.assertRaisesRegex(SystemExit, "top_k"):
                        parse_args()

    def test_idea_routes_output_and_rejects_path_components(self):
        config = PROJECT_ROOT / "configs/evaluation/1_clip_zero_shot.yaml"
        with patch.object(sys, "argv", ["evaluate_clip_zeroshot.py", "--config", str(config),
                                        "--idea", "baseline repeat", "--device", "cpu"]):
            args, _ = parse_args()
        self.assertEqual(args.idea, "baseline_repeat")
        self.assertEqual(args.output_root.name, "idea_baseline_repeat")

        with patch.object(sys, "argv", ["evaluate_clip_zeroshot.py", "--config", str(config),
                                        "--idea", "../other", "--device", "cpu"]):
            with self.assertRaisesRegex(SystemExit, "directory-safe"):
                parse_args()

    def test_same_idea_replaces_all_summary_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "idea_baseline"
            for accuracy in (0.1, 0.2):
                clear_previous_outputs(root)
                self.assertFalse((artifact_path(root / "average_results.md")).exists())
                results = [Result(
                    model="RN50", dataset="imagenet-a", samples=10,
                    correct=int(accuracy * 10), top1_accuracy=accuracy,
                    candidate_classes=200, class_names_source="classes.json",
                    prompt_template="a photo of a {}.", seed=44,
                    device="cuda:0", idea="baseline",
                )]
                averages = average_results(results, ["RN50"], ["imagenet-a"])
                write_average_results(averages, root, ["RN50"], ["imagenet-a"])

            markdown = (artifact_path(root / "average_results.md")).read_text(encoding="utf-8")
            self.assertIn("Idea: `baseline`", markdown)
            self.assertIn("Seeds: 44", markdown)
            self.assertIn("20.0000%", markdown)
            self.assertNotIn("10.0000%", markdown)
            with (artifact_path(root / "average_results.csv")).open(encoding="utf-8", newline="") as stream:
                csv_row = next(csv.DictReader(stream))
            json_row = json.loads((artifact_path(root / "average_results.json")).read_text(encoding="utf-8"))[0]
            self.assertEqual(float(csv_row["average_top1_accuracy"]), 0.2)
            self.assertEqual(json_row["average_top1_accuracy"], 0.2)


class IdentityModel:
    def eval(self):
        return self

    def encode_image(self, images):
        return images.clone()


class RankDistributionTest(unittest.TestCase):
    def setUp(self):
        # Labels have ranks 1, 2, 3, 4, 1, 2 in non-contiguous global class IDs.
        self.dataset = TensorDataset(
            torch.tensor([[4., 3., 2., 1.]] * 6),
            torch.tensor([10, 30, 50, 90, 10, 30]),
        )

    def evaluate(self, population, dataset=None, seed=42):
        return evaluate_dataset(
            IdentityModel(), torch.eye(4), self.dataset if dataset is None else dataset,
            2, 0, torch.device("cpu"), "RN50", "imagenet-a", seed, None, 0,
            [10, 30, 50, 90], population, 3,
        )

    def record(self, population, values):
        total, correct, samples, counts, probability_sums = values
        return RankResult("RN50", "imagenet-a", population, 42, "cpu", total, samples,
                          4, counts, "a photo of a {}.", "classes.json", "test", probability_sums)

    def test_exact_cumulative_and_conditional_denominators(self):
        expected = {"all": (6, [2, 2, 1]), "correct": (2, [2, 0, 0]),
                    "incorrect": (4, [0, 2, 1])}
        for population, (samples, counts) in expected.items():
            result = self.evaluate(population)
            self.assertEqual(result[:4], (6, 2, samples, counts))
            rows = rank_rows(self.record(population, result))
            for index, row in enumerate(rows):
                self.assertEqual(row["exact_ratio"], counts[index] / samples)
                self.assertEqual(row["cumulative_ratio"], sum(counts[:index + 1]) / samples)
            self.assertEqual(rows[-1]["outside_top_k_count"], samples - sum(counts))
        self.assertEqual(self.evaluate("all", seed=123), self.evaluate("all"))

    def test_ties_and_empty_group_are_explicit(self):
        dataset = TensorDataset(torch.tensor([[1., 1., 0., 0.]]), torch.tensor([10]))
        self.assertEqual(self.evaluate("all", dataset)[:4], (1, 1, 1, [1, 0, 0]))
        result = self.evaluate("incorrect", dataset)
        self.assertEqual(result, (1, 1, 0, [0, 0, 0], [0., 0., 0.]))
        record = self.record("incorrect", result)
        for row in rank_rows(record):
            self.assertIsNone(row["exact_ratio"])
            self.assertIsNone(row["cumulative_ratio"])
            self.assertIsNone(row["mean_probability"])
            self.assertIsNone(row["cumulative_mean_probability"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_rank_results([record], root, complete=True)
            write_probability_results([record], root, complete=True)
            self.assertIn("N/A", (artifact_path(root / "rank_distribution.md")).read_text(encoding="utf-8"))
            payload = json.loads((artifact_path(root / "rank_distribution.json")).read_text(encoding="utf-8"))
            self.assertTrue(payload["complete"])
            self.assertIsNone(payload["rows"][0]["exact_ratio"])
            probability = json.loads((artifact_path(root / "prediction_probability.json")).read_text(encoding="utf-8"))
            self.assertIsNone(probability["rows"][0]["mean_probability"])
            self.assertIn("N/A", (artifact_path(root / "prediction_probability.md")).read_text(encoding="utf-8"))

    def test_sorted_probability_means_use_sample_weights_and_group_denominators(self):
        # Unsorted class probabilities differ for each image, including a short final batch.
        images = torch.tensor([[4., 0., 1., 2.], [0., 2., 1., 3.], [1., 1., 1., 1.],
                               [0., 4., 3., 2.], [2., 1., 0., 0.]])
        labels = torch.tensor([10, 30, 10, 90, 10])  # Correct indices are 0, 2, 4.
        dataset = TensorDataset(images, labels)
        # A small text-feature scale gives readable non-saturated softmax probabilities.
        normalized = images / images.norm(dim=-1, keepdim=True)
        expected = normalized.softmax(dim=-1).sort(dim=-1, descending=True).values.double()
        selected = {"all": [0, 1, 2, 3, 4], "correct": [0, 2, 4], "incorrect": [1, 3]}
        for population, indices in selected.items():
            values = evaluate_dataset(
                IdentityModel(), torch.eye(4) * 0.01, dataset, 2, 0, torch.device("cpu"),
                "RN50", "imagenet-a", 42, None, 0, [10, 30, 50, 90], population, 4,
            )
            self.assertEqual(values[:3], (5, 3, len(indices)))
            rows = rank_rows(self.record(population, values))
            for rank, row in enumerate(rows):
                self.assertAlmostEqual(row["probability_sum"], expected[indices, rank].sum().item(), places=6)
                self.assertAlmostEqual(row["mean_probability"], expected[indices, rank].mean().item(), places=6)
                self.assertAlmostEqual(row["cumulative_mean_probability"],
                                       expected[indices, :rank + 1].sum(dim=1).mean().item(), places=6)
            self.assertAlmostEqual(rows[-1]["cumulative_mean_probability"], 1., places=6)
            self.assertTrue(all(a["mean_probability"] >= b["mean_probability"] for a, b in zip(rows, rows[1:])))

    def test_device_queues_cover_each_dataset_population_once(self):
        assignments = assign_jobs(["RN50", "ViT-B/16"], ["imagenet-a", "imagenet-r"],
                                  [f"cuda:{index}" for index in range(4)])
        self.assertEqual([len(queue) for queue in assignments.values()], [3, 3, 3, 3])
        jobs = [job for queue in assignments.values() for job in queue]
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual({job[2] for job in jobs}, {"all", "correct", "incorrect"})
        self.assertEqual(assignments["cuda:0"][0], ("RN50", "imagenet-a", "all"))
        self.assertEqual(assignments["cuda:1"][0], ("RN50", "imagenet-a", "correct"))

    def test_main_writes_consistent_outputs_and_plot_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = artifact_path(root / "eval.yaml")
            writable(config).write_text("{}", encoding="utf-8")
            plot_config = artifact_path(root / "plot.json")
            writable(plot_config).write_text(json.dumps({"dpi": 40, "pdf": False, "layout": "dataset_task"}), encoding="utf-8")
            (root / "RN50.pt").touch()
            (root / "ViT-B-16.pt").touch()
            fake_clip = SimpleNamespace(load=lambda *args, **kwargs: (IdentityModel(), None))
            argv = ["evaluate_clip_zeroshot.py", "--config", str(config), "--device", "cpu",
                    "--datasets", "imagenet-a", "imagenet-r",
                    "--models", "RN50", "ViT-B/16", "--model-root", str(root), "--output-root", str(root / "out"),
                    "--top-k", "3", "--batch-size", "2", "--num-workers", "0",
                    "--plot-config", str(plot_config)]
            with (patch.object(sys, "argv", argv), patch.dict(sys.modules, {"clip": fake_clip}),
                  patch("evaluate_clip_zeroshot.load_class_index", return_value={}),
                  patch("evaluate_clip_zeroshot.load_class_names", return_value=["a"] * 100),
                  patch("evaluate_clip_zeroshot.VariantDataset", return_value=self.dataset),
                  patch("evaluate_clip_zeroshot.candidate_class_indices", return_value=[10, 30, 50, 90]),
                  patch("evaluate_clip_zeroshot.encode_text", return_value=torch.eye(4))):
                main()
                writable(plot_config).write_text('{"enabled": false}', encoding="utf-8")
                with patch("plot_clip_rank_distribution.plot_bundle") as plot:
                    # Use a separate root to retain the plotted run for inspection below.
                    argv[argv.index("--output-root") + 1] = str(root / "disabled")
                    main()
                    plot.assert_not_called()
                self.assertFalse(list((root / "disabled").rglob("*.png")))
            output = next((root / "out").glob("run_*"))
            summary = output / "summary"
            payload = json.loads((artifact_path(summary / "rank_distribution.json")).read_text(encoding="utf-8"))
            self.assertTrue(payload["complete"])
            self.assertEqual(len(payload["rows"]), 36)
            accuracy = json.loads((artifact_path(summary / "results.json")).read_text(encoding="utf-8"))
            self.assertEqual(len(accuracy), 4)  # No triple counting across populations.
            self.assertEqual(accuracy[0]["top1_accuracy"], 2 / 6)
            with (artifact_path(summary / "rank_distribution.csv")).open(newline="", encoding="utf-8") as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(float(csv_rows[-1]["cumulative_ratio"]), 3 / 4)
            probability = json.loads((artifact_path(summary / "prediction_probability.json")).read_text(encoding="utf-8"))
            self.assertTrue(probability["complete"])
            self.assertEqual(len(probability["rows"]), 36)
            self.assertNotIn("exact_ratio", probability["rows"][0])
            with (artifact_path(summary / "prediction_probability.csv")).open(newline="", encoding="utf-8") as stream:
                probability_csv = list(csv.DictReader(stream))
            self.assertEqual(float(probability_csv[-1]["mean_probability"]), probability["rows"][-1]["mean_probability"])
            self.assertIn("前 m 项平均预测概率累和", (artifact_path(summary / "prediction_probability.md")).read_text(encoding="utf-8"))
            self.assertEqual(len(list(output.rglob("*.png"))), 48)
            for dataset in ("imagenet-a", "imagenet-r"):
                for population in ("all", "correct", "incorrect"):
                    for model in ("RN50", "ViT-B/16"):
                        task = output / dataset / population / model.replace("/", "-")
                        task_rows = json.loads((artifact_path(task / "rank_distribution.json")).read_text())["rows"]
                        self.assertEqual(len(task_rows), 3)
                        self.assertTrue(all(row["dataset"] == dataset and row["population"] == population
                                            and row["model"] == model for row in task_rows))
                        self.assertTrue((artifact_path(task / "prediction_probability.md")).is_file())
                        self.assertEqual({path.name for path in (task / "plots/png").glob("*.png")}, {
                            "true_label_rank.png", "top_k_accuracy.png",
                            "mean_probability_by_rank.png", "top_k_probability_sum.png",
                        })
                        saved_style = json.loads((artifact_path(task / "plots/rank_distribution_config.json")).read_text())
                        self.assertEqual(saved_style["color"], "#971B49")
                        self.assertIn("{metric_title}", saved_style["title"])
                        with (artifact_path(task / "plots/rank_distribution_data.csv")).open(newline="") as stream:
                            plot_rows = list(csv.DictReader(stream))
                        self.assertTrue(all(row["dataset"] == dataset and row["population"] == population
                                            and row["model"] == model for row in plot_rows))
                        if population == "all":
                            local_accuracy = json.loads((artifact_path(task / "results.json")).read_text())
                            self.assertEqual(len(local_accuracy), 1)
                            self.assertEqual(local_accuracy[0]["model"], model)
            overview = (artifact_path(summary / "overview.md")).read_text(encoding="utf-8")
            self.assertIn("../../imagenet-a/all/RN50/metrics/rank_distribution.md", overview)
            self.assertIn("../../imagenet-r/incorrect/ViT-B-16/plots/", overview)
            self.assertFalse((artifact_path(output / "rank_distribution.csv")).exists())
            self.assertFalse((output / "rank_plots").exists())
            moved_bundle = root / "moved"
            shutil.copytree(output / "imagenet-a/correct/ViT-B-16/plots", moved_bundle)
            for path in (moved_bundle / "png").glob("*.png"):
                path.unlink()
            subprocess.run([sys.executable, str(moved_bundle / "plot_clip_rank_distribution.py"),
                            "--config", str(moved_bundle / "rank_distribution_config.json")],
                           cwd=root, check=True,
                           capture_output=True, text=True)
            self.assertEqual(len(list((moved_bundle / "png").glob("*.png"))), 4)
            global_bundle = summary / "plots"
            self.assertTrue((global_bundle / "plot_clip_rank_distribution.py").is_file())
            self.assertTrue((global_bundle / "rank_distribution_config.json").is_file())
            self.assertTrue((global_bundle / "rank_distribution_data.csv").is_file())
            moved_run = root / "moved_run"
            shutil.copytree(output, moved_run)
            for path in moved_run.rglob("*.png"):
                path.unlink()
            subprocess.run([sys.executable, str(moved_run / "summary/plots/plot_clip_rank_distribution.py"),
                            "--config", str(moved_run / "summary/plots/rank_distribution_config.json")],
                           cwd=moved_run / "summary/plots", check=True,
                           capture_output=True, text=True)
            self.assertEqual(len(list(moved_run.rglob("*.png"))), 48)
            note = artifact_path(output / "imagenet-a/all/notes.md")
            writable(note).write_text("keep this unrelated note", encoding="utf-8")
            clear_previous_outputs(output)
            self.assertFalse((artifact_path(summary / "rank_distribution.md")).exists())
            self.assertFalse((artifact_path(summary / "prediction_probability.md")).exists())
            self.assertFalse(list(output.rglob("*.png")))
            self.assertFalse((output / "imagenet-r").exists())
            self.assertTrue(note.is_file())


if __name__ == "__main__":
    unittest.main()
