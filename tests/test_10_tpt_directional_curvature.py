from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import importlib
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
curvature = importlib.import_module("10_evaluate_tpt_directional_curvature")


class DirectionalCurvatureTest(unittest.TestCase):
    def test_quadratic_matches_hessian_along_actual_adamw_update(self):
        parameter = nn.Parameter(torch.tensor([0.4, -0.8], dtype=torch.float64))
        theta0 = parameter.detach().clone()
        hessian = torch.tensor([[4.0, 0.5], [0.5, -2.0]], dtype=torch.float64)
        linear = torch.tensor([2.0, -3.0], dtype=torch.float64)

        def loss():
            return 7.0 + linear @ parameter + 0.5 * parameter @ hessian @ parameter

        # Independently construct the actual first AdamW update, including decay.
        gradient = linear + hessian @ theta0
        update = -0.07 * (gradient / (gradient.abs() + 1e-8) + 0.2 * theta0)
        direction = update / update.norm()
        expected = float(direction @ hessian @ direction)
        estimates = curvature.estimate_branch(parameter, loss, 0.07, 0.2, [0.003, 0.02], evaluation_loss_fn=loss)
        for h, result in estimates.items():
            self.assertEqual(result["status"], "ok")
            self.assertAlmostEqual(result["curvature"], expected, places=8)
            self.assertAlmostEqual(result["update_norm"], float(update.norm()), places=14)
            self.assertAlmostEqual(result["probe_plus_norm"], h, places=14)
            self.assertAlmostEqual(result["probe_minus_norm"], h, places=14)
        torch.testing.assert_close(parameter, theta0, rtol=0, atol=0)
        self.assertIsNone(parameter.grad)

    def test_selected_update_and_original_evaluation_are_independent(self):
        parameter = nn.Parameter(torch.tensor(1., dtype=torch.float64))
        update_calls = []
        def selected_loss():
            update_calls.append(float(parameter.detach()))
            return .5 * parameter.square()
        # The original view has different curvature and its gradient points the
        # other way: using it for the update would reverse the probe direction.
        def original_loss():
            return 3 * parameter.square() - 10 * parameter
        result = curvature.estimate_branch(parameter, selected_loss, .2, 0., [.01],
            evaluation_loss_fn=original_loss)[.01]
        self.assertEqual(update_calls, [1.])
        self.assertAlmostEqual(result['update_loss'], .5)
        self.assertAlmostEqual(result['loss_zero'], -7.)
        self.assertAlmostEqual(result['curvature'], 6., places=8)
        self.assertGreater(result['loss_plus'], result['loss_minus'])
        self.assertEqual(float(parameter.detach()), 1.)

    def test_symmetric_difference_cancels_linear_and_cubic_terms_at_center(self):
        parameter = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))

        def loss():
            x = parameter[0]
            return 10 + 9 * x - 3 * x**2 + 5 * x**3

        results = curvature.estimate_branch(parameter, loss, 0.003, 0, [0.003, 0.04], evaluation_loss_fn=loss)
        for row in results.values():
            self.assertAlmostEqual(row["curvature"], -6.0, places=8)

    def test_zero_direction_is_undefined_and_not_fake_zero_curvature(self):
        parameter = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        result = curvature.estimate_branch(parameter, lambda: (parameter**2).sum(), 0.003, 0, [0.003], evaluation_loss_fn=lambda: (parameter**2).sum())[0.003]
        self.assertEqual(result["status"], "zero_update")
        self.assertIsNone(result["curvature"])
        self.assertIsNone(parameter.grad)

    def test_restore_on_failed_probe(self):
        parameter = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
        calls = 0

        def loss():
            nonlocal calls
            calls += 1
            if calls > 1:
                raise RuntimeError("probe failure")
            return parameter.square().sum()

        with self.assertRaisesRegex(RuntimeError, "probe failure"):
            curvature.estimate_branch(parameter, loss, 0.003, 0.01, [0.003], evaluation_loss_fn=loss)
        self.assertEqual(parameter.item(), 1.0)
        self.assertIsNone(parameter.grad)

    def test_standard_ce_is_mean_view_ce_not_marginal_ce(self):
        logits = torch.tensor([[8.0, 0.0], [-3.0, 0.0]], dtype=torch.float64)
        expected = F.cross_entropy(logits, torch.tensor([0, 0]))
        torch.testing.assert_close(curvature.ce_loss(logits, 0), expected)
        marginal_ce = -logits.softmax(-1)[:, 0].mean().log()
        self.assertGreater(abs(float(expected - marginal_ce)), 0.5)
        probabilities = logits.softmax(-1).mean(0)
        expected_em = -(probabilities * probabilities.log()).sum()
        torch.testing.assert_close(curvature.em_loss(logits, 0), expected_em)

    def test_branches_are_independent_and_saved_in_same_sample_record(self):
        parameter = nn.Parameter(torch.tensor([0.7, -0.2], dtype=torch.float64))
        hessian = torch.tensor([[5.0, 1.0], [1.0, -2.0]], dtype=torch.float64)
        theta0 = parameter.detach().clone()

        def em():
            return 0.5 * parameter @ hessian @ parameter

        def ce():
            return (parameter[0] + 2 * parameter[1]).square()

        branches = {name: curvature.estimate_branch(parameter, fn, 0.003, 0.01, [0.003, 0.01], evaluation_loss_fn=fn)
                    for name, fn in (("EM", em), ("CE", ce))}
        reverse = curvature.estimate_branch(parameter, ce, 0.003, 0.01, [0.003, 0.01], evaluation_loss_fn=ce)
        self.assertEqual(branches["CE"], reverse)
        torch.testing.assert_close(parameter, theta0, rtol=0, atol=0)
        rows = curvature.paired_records({"sample_id": "class/image.jpg", "dataset": "imagenet-a"}, branches, [0.003, 0.01])
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[0]["EM_curvature"], rows[0]["CE_curvature"])
        self.assertEqual(rows[0]["sample_id"], "class/image.jpg")
        json.dumps(rows, allow_nan=False)

    def test_class_chunks_preserve_full_logits_loss_and_prompt_gradient(self):
        class Prompt(nn.Module):
            def __init__(self):
                super().__init__()
                self.ctx = nn.Parameter(torch.tensor([0.2, 0.3, 0.7], dtype=torch.float64))
                self.register_buffer("prefix", torch.arange(21, dtype=torch.float64).reshape(7, 1, 3) / 20)
                self.register_buffer("tokenized_prompts", torch.zeros(7, 1, dtype=torch.long))

            def forward(self):
                return self.prefix + self.ctx

        class Text(nn.Module):
            def forward(self, prompts, tokens):
                return prompts.squeeze(1).sin() + prompts.squeeze(1).square()

        prompt = Prompt()
        model = SimpleNamespace(prompt_learner=prompt, text_encoder=Text(),
                                logit_scale=torch.tensor(1.0, dtype=torch.float64))
        features = torch.tensor([[0.4, -0.2, 0.5], [0.1, 0.5, 0.7]], dtype=torch.float64)
        logits_full = curvature.logits_from_features(model, features, class_batch_size=20)
        full_loss = curvature.ce_loss(logits_full, 3)
        full_gradient, = torch.autograd.grad(full_loss, prompt.ctx)
        logits_chunked = curvature.logits_from_features(model, features, class_batch_size=2)
        chunked_loss = curvature.ce_loss(logits_chunked, 3)
        chunked_gradient, = torch.autograd.grad(chunked_loss, prompt.ctx)
        torch.testing.assert_close(logits_full, logits_chunked)
        torch.testing.assert_close(full_loss, chunked_loss)
        torch.testing.assert_close(full_gradient, chunked_gradient)
        with torch.no_grad():
            probe_logits = curvature.logits_from_features(model, features, class_batch_size=2)
        torch.testing.assert_close(probe_logits, logits_chunked)


class ConfigurationAndSummaryTest(unittest.TestCase):
    def parse_config(self, config, overrides=()):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Validate configuration without requiring real images or weights.
            for dataset in curvature.DEFAULTS["datasets"]:
                (root / "data" / dataset).mkdir(parents=True)
            (root / "models").mkdir()
            (root / "models" / "ViT-B-16.pt").touch()
            (writable(artifact_path(root / "index.json"))).write_text("{}")
            paths = {"data_root": str(root / "data"), "model_root": str(root / "models"),
                     "class_index": str(artifact_path(root / "index.json")), "class_names": str(artifact_path(root / "index.json"))}
            path = artifact_path(root / "config.yaml")
            writable(path).write_text(yaml.safe_dump({**paths, **config}), encoding="utf-8")
            return curvature.parse_args(["--config", str(path), "--devices", "cpu", *overrides])[0]

    def test_defaults_four_datasets_and_cli_grid_overrides(self):
        args = self.parse_config({})
        self.assertEqual(len(args.datasets), 4)
        self.assertEqual(args.losses, ["EM", "CE"])
        self.assertEqual(args.step_sizes, [0.003])
        self.assertEqual(args.precision, "float64")
        args = self.parse_config({"seeds": [11], "step_sizes": [0.003]},
                                 ["--seeds", "42", "123", "--step-sizes", "0.002", "0.006", "--losses", "CE"])
        self.assertEqual(args.seeds, [42, 123])
        self.assertEqual(args.step_sizes, [0.002, 0.006])
        self.assertEqual(args.losses, ["CE"])

    def test_invalid_grids_are_rejected_before_creating_outputs(self):
        for invalid in ({"step_sizes": [0]}, {"step_sizes": [0.003, 0.003]},
                        {"learning_rates": [float("nan")]}, {"seeds": [True]},
                        {"losses": ["unimplemented"]}, {"unknown_key": 1}):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse_config(invalid)

    def test_selection_modes_sweep_and_cli_override(self):
        args = self.parse_config({})
        self.assertEqual(args.selection_settings, [dict(selection_mode="fraction", selection_value=0.1,
                                                       selection_count=6, selection_key="fraction_0p1")])
        args = self.parse_config({"views": 64, "fraction_options": [0.1, 0.5]})
        self.assertEqual([s["selection_count"] for s in args.selection_settings], [6, 32])
        config = {"views": 100, "selection_fractions": False, "selection_counts": True,
                  "count_options": [1, 29]}
        args = self.parse_config(config)
        self.assertEqual([s["selection_count"] for s in args.selection_settings], [1, 29])
        self.assertEqual(args.selection_settings[1]["selection_key"], "count_29")
        args = self.parse_config(config, ["--selection-fraction", "0.5"])
        self.assertEqual([s["selection_count"] for s in args.selection_settings], [50])
        args = self.parse_config(config, ["--selection-fractions", "0.1", "0.2"])
        self.assertEqual([s["selection_count"] for s in args.selection_settings], [10, 20])
        args = self.parse_config({"fraction_options": [0.5]}, ["--selection-counts", "1", "6"])
        self.assertEqual([s["selection_key"] for s in args.selection_settings], ["count_1", "count_6"])
        legacy = self.parse_config({"selection_fraction": 0.5})
        self.assertEqual(legacy.selection_settings[0]["selection_count"], 32)

    def test_invalid_selection_modes_and_options(self):
        configs = [{"selection_counts": True}, {"selection_fractions": False},
                   {"selection_fractions": "true"}, {"fraction_options": []},
                   {"fraction_options": [True]}, {"fraction_options": [float("nan")]},
                   {"fraction_options": [0.1, 0.1]}, {"fraction_options": [0.001]},
                   {"fraction_options": [1.1]}, {"fraction_options": 0.1}]
        configs += [dict(selection_fractions=False, selection_counts=True, count_options=options)
                    for options in (None, [], [0], [65], [1.5], [True], [1, 1])]
        for config in configs:
            with self.subTest(config=config), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse_config(config)

    def test_selection_grid_creates_distinct_tasks_and_summaries(self):
        args = self.parse_config({}, ["--selection-counts", "1", "6", "--seeds", "11", "42"])
        args.models, args.datasets, args.learning_rates = ["ViT-B/16"], ["imagenet-a"], [0.003]
        specs = []
        events = []
        with tempfile.TemporaryDirectory() as temporary:
            args.output_root = Path(temporary)

            def complete_task(path, device, position):
                spec = json.loads(path.read_text())
                specs.append(spec)
                events.append(("compute", artifact_scope(path.parent)))
                result = {key: spec[key] for key in ("model", "dataset", "learning_rate", "seed")}
                result.update(spec["selection"])
                (writable(artifact_path(path.parent / "task_result.json"))).write_text(json.dumps(result))

            def plot_task(task_root, config):
                events.append(("plot", task_root))

            with patch.object(curvature, "run_task_process", side_effect=complete_task), \
                 patch.object(curvature, "run_task_plot_process", side_effect=plot_task), redirect_stdout(io.StringIO()):
                results = curvature.run_jobs(args)
            self.assertEqual(len(results), 4)
            self.assertEqual(len({spec["task_root"] for spec in specs}), 4)
            self.assertEqual([spec["seed"] for spec in specs], [11, 42, 11, 42])
            self.assertEqual(events, [(phase, Path(spec["task_root"])) for spec in specs for phase in ("compute", "plot")])
            records = [{**row, "step_size": 0.003, "EM_status": "ok", "EM_curvature": float(row["selection_count"])}
                       for row in results]
            summaries = curvature.summarize_records(records, ["EM"])
            self.assertEqual(len(summaries), 4)
            averages = curvature.average_seed_summaries(summaries, [11, 42])
            self.assertEqual(len(averages), 2)
            self.assertEqual({row["selection_key"]: row["mean"] for row in averages}, {"count_1": 1., "count_6": 6.})

    def test_task_plot_failure_preserves_computation_and_continues_other_datasets(self):
        for enabled in (True, False):
            with self.subTest(plot_enabled=enabled), tempfile.TemporaryDirectory() as temporary:
                args = self.parse_config({}, ["--selection-counts", "1"])
                args.output_root = Path(temporary)
                args.datasets = ["imagenet-a", "imagenetv2"]
                args.plot["enabled"] = enabled
                events = []

                def complete_task(path, device, position):
                    spec = json.loads(path.read_text())
                    events.append(spec["dataset"])
                    result = {key: spec[key] for key in ("model", "dataset", "learning_rate", "seed")}
                    result.update(spec["selection"])
                    (writable(artifact_path(path.parent / "task_result.json"))).write_text(json.dumps(result))
                    (writable(artifact_path(path.parent / "COMPLETED.json"))).write_text("{}")

                with patch.object(curvature, "run_task_process", side_effect=complete_task), \
                     patch.object(curvature, "run_task_plot_process", side_effect=[RuntimeError("plot failed"), None]) as plot, \
                     redirect_stdout(io.StringIO()):
                    if enabled:
                        with self.assertRaisesRegex(RuntimeError, "1 tasks failed"):
                            curvature.run_jobs(args)
                    else:
                        self.assertEqual(len(curvature.run_jobs(args)), 2)
                self.assertEqual(events, args.datasets)
                self.assertEqual(plot.call_count, 2 if enabled else 0)
                for task in args.output_root.glob("*/seed_*"):
                    self.assertTrue((artifact_path(task / "COMPLETED.json")).is_file())
                    self.assertFalse((artifact_path(task / "FAILED.json")).exists())
                if enabled:
                    failure = json.loads((artifact_path(args.output_root / "FAILED.json")).read_text())
                    self.assertEqual(failure["completed_tasks"], 2)
                    self.assertEqual(failure["failures"][0]["stage"], "plotting")
                    self.assertTrue((artifact_path(Path(failure["failures"][0]["task_root"]) / "PLOTS_FAILED.json")).is_file())

    def test_summary_preserves_step_and_seed_and_averages_seed_means_equally(self):
        base = {"model": "ViT-B/16", "dataset": "imagenet-a", "learning_rate": 0.003,
                "step_size": 0.003, "EM_status": "ok", "CE_status": "ok"}
        records = [
            {**base, "seed": 11, "EM_curvature": 1.0, "CE_curvature": 3.0},
            {**base, "seed": 11, "EM_curvature": 3.0, "CE_curvature": 5.0},
            {**base, "seed": 42, "EM_curvature": 8.0, "CE_curvature": 10.0},
            {**base, "seed": 11, "step_size": 0.006, "EM_curvature": None,
             "EM_status": "zero_update", "CE_curvature": -1.0},
        ]
        summaries = curvature.summarize_records(records, ["EM", "CE"])
        averages = curvature.average_seed_summaries(summaries, [11, 42])
        em = next(row for row in averages if row["loss"] == "EM" and row["step_size"] == 0.003)
        self.assertEqual(em["mean"], 5.0)  # (mean([1,3]) + mean([8])) / 2
        self.assertAlmostEqual(em["standard_deviation"], 18**0.5)
        self.assertEqual(em["valid_seed_count"], 2)
        invalid = next(row for row in summaries if row["loss"] == "EM" and row["step_size"] == 0.006)
        self.assertEqual(invalid["invalid_count"], 1)
        self.assertIsNone(invalid["mean"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            curvature.write_summaries(root, records, ["EM", "CE"], [11, 42])
            for name in ("results", "average_results"):
                for extension in ("json", "csv", "md"):
                    self.assertTrue((artifact_path(root / f"{name}.{extension}")).is_file())


class ProgressReportingTest(unittest.TestCase):
    def test_eta_uses_completed_images_and_zero_has_unknown_remaining(self):
        event = dict(completed=2, total=10, elapsed=20.0, phase="computing")
        message = curvature.progress_message("cuda:0 imagenet-a", event)
        self.assertIn("2/10 images", message)
        self.assertIn("Used 00:20 | Left 01:20 | 10.00s/image", message)
        event["completed"] = 0
        self.assertIn("Left ?", curvature.progress_message("device", event))
        with_acc = dict(completed=1909, total=7500, elapsed=135.0, phase="computing", top1=54.12, zero_shot_top1=47.84)
        self.assertIn("top1=54.12% zs=47.84%", curvature.progress_message("cuda:3 imagenet-a", with_acc))
        spec = dict(dataset="imagenet-sketch", seed=123, n=5, selection_key="count_1", selection_mode="count",
                    selection_value=1, selection_criterion="high_entropy",
                    loss_function="entropy_plus_exp_neg_delta_energy", lambda_weight=2.0)
        for ncols in (134, 100):
            extra = curvature.format_progress_metrics(with_acc)
            desc = curvature.compact_bar_description(spec, "cuda:3", "computing", max(16, ncols - (56 + len(extra) + 2)))
            rendered = curvature.tqdm.format_meter(
                1909, 7500, 135.0, ncols=ncols, prefix=desc, postfix=extra, bar_format=curvature.PROGRESS_FORMAT
            )
            self.assertLessEqual(len(rendered), ncols)
            self.assertIn("Used 02:15", rendered)
            self.assertIn("Left 06:35", rendered)
            self.assertIn("top1=54.12% zs=47.84%", rendered)

    def test_parent_streams_child_progress_and_preserves_failure_log(self):
        real_popen = subprocess.Popen
        for exit_code in (0, 7):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                config = artifact_path(root / "task_config.json")
                writable(config).write_text(json.dumps(dict(dataset="imagenet-a", model="ViT-B/16", seed=11,
                                                 learning_rate=0.003, args={"print_frequency": 100})))
                events = [{"completed": 0, "total": 2, "elapsed": 0, "phase": "computing"},
                          {"completed": 2, "total": 2, "elapsed": 4, "phase": "saving"}]
                lines = ["diagnostic retained"] + [curvature.PROGRESS_PREFIX + json.dumps(event) for event in events]
                child_code = "import sys\n" + "\n".join(f"print({line!r}, flush=True)" for line in lines) + f"\nsys.exit({exit_code})"

                def launch(command, **kwargs):
                    return real_popen([sys.executable, "-u", "-c", child_code], **kwargs)

                output = io.StringIO()
                with patch.object(curvature.subprocess, "Popen", side_effect=launch), \
                     patch.object(curvature._shared, "task_environment", return_value=None), \
                     patch.object(curvature.sys.stderr, "isatty", return_value=False), redirect_stdout(output):
                    if exit_code:
                        with self.assertRaises(subprocess.CalledProcessError):
                            curvature.run_task_process(config, "cpu", 0)
                    else:
                        curvature.run_task_process(config, "cpu", 0)
                self.assertIn("2/2 images | Used 00:04 | Left 00:00", output.getvalue())
                log = (artifact_path(root / "worker.log")).read_text()
                self.assertIn("diagnostic retained", log)
                self.assertIn(curvature.PROGRESS_PREFIX, log)


if __name__ == "__main__":
    unittest.main()
