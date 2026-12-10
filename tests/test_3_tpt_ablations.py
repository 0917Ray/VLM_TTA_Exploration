from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, writable

import csv
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_tpt import parse_args  # noqa: E402

ablation_plotter = importlib.import_module("3_plot_tpt_ablations")
lr_steps_plotter = importlib.import_module("3_plot_tpt_lr_steps_ablation")


class UnifiedTptAblationsTest(unittest.TestCase):
    def test_single_config_auto_plot_resolution_across_axes(self):
        base_path = PROJECT_ROOT / "configs/evaluation/3_tpt_ablations.yaml"
        cases = (
            (
                "count",
                ["--selection-counts", "1", "2", "3", "--idea", "my_counts"],
                "ablation",
                "selection_count",
                False,
                "3_tpt_ablations_plots.yaml",
            ),
            (
                "fraction",
                ["--no-augment", "--selection-fractions", "1.0", "--idea", "my_origin"],
                "ablation",
                "selection_percent",
                False,
                "3_tpt_ablations_plots.yaml",
            ),
            (
                "prompt",
                ["--selection-counts", "1", "--prompt-inits", "a photo of a", "a picture of a", "--idea", "my_prompts"],
                "ablation",
                "prompt_init",
                False,
                "3_tpt_ablations_plots.yaml",
            ),
            (
                "lr",
                ["--selection-counts", "1", "--learning-rates", "0.001", "0.005", "--idea", "my_lrs"],
                "ablation",
                "learning_rate",
                False,
                "3_tpt_ablations_plots.yaml",
            ),
            (
                "steps",
                ["--selection-counts", "1", "--tta-step-options", "1", "2", "3", "--idea", "my_steps"],
                "ablation",
                "tta_steps",
                False,
                "3_tpt_ablations_plots.yaml",
            ),
            (
                "lr_steps",
                ["--selection-counts", "1", "--learning-rates", "0.002", "0.005", "--tta-step-options", "1", "2", "--idea", "my_grid"],
                "lr_steps",
                None,
                False,
                "3_tpt_lr_steps_plots.yaml",
            ),
            (
                "multi_3d",
                ["--selection-counts", "1", "2", "--prompt-inits", "a photo of a", "a picture of a", "--idea", "my_3d"],
                "ablation",
                "selection_count",
                True,
                "3_tpt_ablations_plots.yaml",
            ),
        )
        raw_base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        raw_base["only_origin"] = False
        with tempfile.TemporaryDirectory() as directory:
            cfg_file = Path(directory) / "3_tpt_ablations.yaml"
            cfg_file.write_text(yaml.safe_dump(raw_base), encoding="utf-8")
            for label, extra_cli, expected_kind, expected_axis, expected_skip, expected_cfg in cases:
                with self.subTest(case=label):
                    with patch.object(sys, "argv", [
                        "3_evaluate_tpt_ablations.py", "--config", str(cfg_file),
                        "--devices", "cpu", *extra_cli,
                    ]):
                        args, _ = parse_args()
                    self.assertEqual(args.plot["kind"], expected_kind)
                    self.assertEqual(args.plot["auto_axis"], expected_axis)
                    self.assertEqual(args.plot["summary_auto_skip"], expected_skip)
                    self.assertEqual(Path(args.plot["config"]).name, expected_cfg)
                    self.assertTrue(args.output_root.name.startswith("idea_my_"))
                    self.assertEqual(args.output_root.parent.name, "3_tpt_ablations")

    def test_prompt_list_cli_override_and_duplicate_rejection(self):
        config_path = PROJECT_ROOT / "configs/evaluation/3_tpt_ablations.yaml"
        with patch.object(sys, "argv", [
            "evaluate_tpt.py", "--config", str(config_path), "--devices", "cpu",
            "--prompt-inits", "a photo of a", "a photo of the",
        ]):
            args, _ = parse_args()
        self.assertEqual(args.prompt_init_values, ["a photo of a", "a photo of the"])

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["prompt_init"] = ["a photo of a", "a photo of a"]
        with tempfile.TemporaryDirectory() as directory:
            bad_cfg = artifact_path(Path(directory) / "config.yaml")
            writable(bad_cfg).write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch.object(sys, "argv", ["evaluate_tpt.py", "--config", str(bad_cfg), "--devices", "cpu"]):
                with self.assertRaises(SystemExit):
                    parse_args()

    def test_auto_prompt_init_bar_chart_and_cross_prompt_zeroshot_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = yaml.safe_load(
                (PROJECT_ROOT / "configs/visualization/3_tpt_ablations_plots.yaml").read_text(encoding="utf-8")
            )
            cfg["figure"]["dpi"] = 50
            cfg["output"]["pdf"] = False
            cfg_path = artifact_path(root / "3_tpt_ablations_plots.yaml")
            writable(cfg_path).write_text(yaml.safe_dump(cfg), encoding="utf-8")

            fields = [
                "model", "dataset", "prompt_init", "selection_mode", "selection_fraction",
                "selection_count", "only_origin", "learning_rate", "tta_steps",
                "top1_accuracy_percent", "top1_std_percent", "top5_accuracy_percent", "top5_std_percent",
                "zero_shot_top1_accuracy_percent", "zero_shot_top1_std_percent",
                "zero_shot_top5_accuracy_percent", "zero_shot_top5_std_percent",
            ]
            data_path = artifact_path(root / "prompt_results.csv")
            with writable(data_path).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for prompt, zs1, tpt1 in (("a photo of a", 47.8, 54.2), ("a picture of a", 48.3, 54.9)):
                    writer.writerow({
                        "model": "ViT-B/16", "dataset": "imagenet-a", "prompt_init": prompt,
                        "selection_mode": "count", "selection_fraction": 1 / 64,
                        "selection_count": 1, "only_origin": "false", "learning_rate": 0.005, "tta_steps": 1,
                        "top1_accuracy_percent": tpt1, "top1_std_percent": 0.2,
                        "top5_accuracy_percent": tpt1 + 25, "top5_std_percent": 0.1,
                        "zero_shot_top1_accuracy_percent": zs1, "zero_shot_top1_std_percent": 0.0,
                        "zero_shot_top5_accuracy_percent": zs1 + 28, "zero_shot_top5_std_percent": 0.0,
                    })

            out = root / "plots"
            ablation_plotter.generate_plots(cfg_path, data_path, out)
            self.assertTrue((out / "png/prompt_init_bar.png").is_file())
            self.assertFalse((out / "png/prompt_init_line.png").exists())
            bundled = json.loads((out / "selection_fraction_plots_config.json").read_text(encoding="utf-8"))
            self.assertEqual(bundled["data"]["x_column"], "prompt_init")
            self.assertEqual(len(bundled["data"]["series"]), 4)

            # Guard against pooling distinct zero-shot accuracies across prompt templates.
            bad = dict(bundled, zero_shot={"enabled": True, "label": "CLIP zero-shot"})
            bad_path = artifact_path(root / "bad_prompt_plots.yaml")
            writable(bad_path).write_text(yaml.safe_dump(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "distinct pre-adaptation zero-shot"):
                ablation_plotter.generate_plots(bad_path, data_path, root / "bad_plots")

    def test_unified_auto_plot_handles_1d_lr_2d_lr_steps_and_multi_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unified_cfg = yaml.safe_load(
                (PROJECT_ROOT / "configs/visualization/3_tpt_ablations_plots.yaml").read_text(encoding="utf-8")
            )
            unified_cfg["figure"]["dpi"] = 50
            unified_cfg["output"]["pdf"] = False
            unified_path = artifact_path(root / "unified_plots.yaml")
            writable(unified_path).write_text(yaml.safe_dump(unified_cfg), encoding="utf-8")

            fields = [
                "model", "dataset", "prompt_init", "selection_mode", "selection_fraction",
                "selection_count", "only_origin", "learning_rate", "tta_steps",
                "weight_decay", "average_elapsed_minutes",
                "top1_accuracy_percent", "top1_std_percent",
                "top5_accuracy_percent", "top5_std_percent",
                "zero_shot_top1_accuracy_percent", "zero_shot_top1_std_percent",
                "zero_shot_top5_accuracy_percent", "zero_shot_top5_std_percent",
            ]

            # 1) 1D LR sweep across TWO datasets -> auto-splits into <dataset>/<model>/
            lr_data = artifact_path(root / "lr_multi_dataset.csv")
            with writable(lr_data).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for ds in ("imagenet-a", "imagenet-r"):
                    for rate in (0.001, 0.005):
                        writer.writerow({
                            "model": "RN50", "dataset": ds, "prompt_init": "a photo of a",
                            "selection_mode": "count", "selection_fraction": 1 / 64,
                            "selection_count": 1, "only_origin": "false",
                            "learning_rate": rate, "tta_steps": 1,
                            "weight_decay": 0.01, "average_elapsed_minutes": 1,
                            "top1_accuracy_percent": 50 + 1000 * rate, "top1_std_percent": 0.5,
                            "top5_accuracy_percent": 80 + 100 * rate, "top5_std_percent": 0.3,
                            "zero_shot_top1_accuracy_percent": 48, "zero_shot_top1_std_percent": 0,
                            "zero_shot_top5_accuracy_percent": 78, "zero_shot_top5_std_percent": 0,
                        })
            lr_out = root / "lr_plots"
            ablation_plotter.generate_plots(unified_path, lr_data, lr_out)
            self.assertTrue((lr_out / "imagenet-a/rn50/png/learning_rate_line.png").is_file())
            self.assertTrue((lr_out / "imagenet-r/rn50/png/learning_rate_bar.png").is_file())

            # 2) 2D LR x steps sweep -> explicit 3_tpt_lr_steps_plots.yaml works with model/dataset=null
            grid_cfg = yaml.safe_load(
                (PROJECT_ROOT / "configs/visualization/3_tpt_lr_steps_plots.yaml").read_text(encoding="utf-8")
            )
            grid_cfg["figure"]["dpi"] = 50
            grid_cfg["output"]["pdf"] = False
            grid_cfg["plots"].update({
                "per_learning_rate": False,
                "best_steps": False,
                "best_accuracy": False,
            })
            grid_cfg_path = artifact_path(root / "grid_plots.yaml")
            writable(grid_cfg_path).write_text(yaml.safe_dump(grid_cfg), encoding="utf-8")
            grid_data = artifact_path(root / "grid.csv")
            with writable(grid_data).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for rate in (0.001, 0.003):
                    for step in (1, 2):
                        writer.writerow({
                            "model": "RN50", "dataset": "imagenet-r", "prompt_init": "a photo of a",
                            "selection_mode": "fraction", "selection_fraction": 0.1,
                            "selection_count": 6, "only_origin": "false",
                            "learning_rate": rate, "tta_steps": step,
                            "weight_decay": 0.05, "average_elapsed_minutes": 1,
                            "top1_accuracy_percent": 50 + 1000 * rate + step, "top1_std_percent": 0.5,
                            "top5_accuracy_percent": 80 + 100 * rate + step, "top5_std_percent": 0.3,
                            "zero_shot_top1_accuracy_percent": 48, "zero_shot_top1_std_percent": 0,
                            "zero_shot_top5_accuracy_percent": 78, "zero_shot_top5_std_percent": 0,
                        })
            grid_out = root / "grid/plots"
            ablation_plotter.generate_plots(grid_cfg_path, grid_data, grid_out)
            self.assertTrue((grid_out / "png/top1_lr_steps_heatmap.png").is_file())
            saved = grid_out / "lr_steps_plots_config.json"
            self.assertEqual(json.loads(saved.read_text())["data"]["model"], "RN50")
            self.assertEqual(lr_steps_plotter.load_config(saved)["series"], grid_cfg["series"])


if __name__ == "__main__":
    unittest.main()
