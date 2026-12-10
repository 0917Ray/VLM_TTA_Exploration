from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import copy
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
evaluation = importlib.import_module("5_evaluate_tpt_transition_stats")
plotting = importlib.import_module("5_plot_tpt_transition_stats")


def make_result(seed=123, counts=(4, 1, 3, 2)):
    records = []
    for group, count in zip(evaluation.ACCURACY_TRANSITIONS, counts):
        for index in range(count):
            state = evaluation.LOSS_TRANSITIONS[index % 9]
            em, ce = state.removeprefix("entropy_").split("_ce_")
            values = {"up": 1.5, "down": 0.5, "equal": 1.0}
            records.append({"accuracy_transition": group, "entropy_before": 1.0,
                            "entropy_after": values[em], "cross_entropy_before": 1.0,
                            "cross_entropy_after": values[ce]})
    result = evaluation.transition_statistics(records, 1e-8)
    accuracy = dict(zip(evaluation.ACCURACY_TRANSITIONS, counts))
    total = sum(counts)
    result.update(model="ViT-B/16", dataset="imagenet-a", learning_rate=0.003, seed=seed,
                  zero_shot_top1_accuracy=(counts[0]+counts[1])/total,
                  tpt_top1_accuracy=(counts[0]+counts[3])/total,
                  mean_entropy_delta=-0.1, mean_cross_entropy_delta=-0.05,
                  accuracy_transition_counts=accuracy,
                  accuracy_transition_proportions={k: v/total for k, v in accuracy.items()},
                  loss_tolerance=1e-8, evaluation_view="original", elapsed_minutes=0.0)
    return result


class TransitionClassificationTest(unittest.TestCase):
    def test_accuracy_transitions_cover_binary_states(self):
        observed = {evaluation.accuracy_transition(before, after)
                    for before in (False, True) for after in (False, True)}
        self.assertEqual(observed, set(evaluation.ACCURACY_TRANSITIONS))

    def test_all_nine_loss_states_including_equal(self):
        observed = {evaluation.loss_transition(1.0, em, 1.0, ce, 1e-8)
                    for em in (0.5, 1.0, 1.5) for ce in (0.5, 1.0, 1.5)}
        self.assertEqual(observed, set(evaluation.LOSS_TRANSITIONS))
        self.assertEqual(evaluation.loss_transition(1, 1, 1, 1, 1e-8), "entropy_equal_ce_equal")

    def test_strict_delta_boundary_and_zero(self):
        for sign, direction in ((-1, "down"), (1, "up")):
            self.assertEqual(evaluation.loss_direction(0, sign * 0.125, 0.25), "equal")
            self.assertEqual(evaluation.loss_direction(0, sign * 0.25, 0.25), direction)
            self.assertEqual(evaluation.loss_direction(0, sign * 0.5, 0.25), direction)
            self.assertEqual(evaluation.loss_direction(0, sign * 1e-10, 0), direction)
        self.assertEqual(evaluation.loss_direction(1, 1, 0), "equal")
        for delta in (-1, float("nan")):
            with self.assertRaises(ValueError):
                evaluation.loss_direction(0, 1, delta)

    def test_threshold_changes_categories_without_changing_losses(self):
        records = [{"accuracy_transition": "wrong_to_correct", "entropy_before": 1.,
                    "entropy_after": 1.125, "cross_entropy_before": 1., "cross_entropy_after": 0.875}]
        original = copy.deepcopy(records)
        fine = evaluation.transition_statistics(records, 1e-8)
        coarse = evaluation.transition_statistics(records, 0.25)
        self.assertEqual(fine["loss_transition_counts"]["entropy_up_ce_down"], 1)
        self.assertEqual(coarse["loss_transition_counts"]["entropy_equal_ce_equal"], 1)
        self.assertEqual(records, original)

    def test_original_view_entropy_and_ce_are_single_image_losses(self):
        original = torch.tensor([[2., 0.]], dtype=torch.float64)
        augment = torch.tensor([[0., 5.]], dtype=torch.float64)
        torch.testing.assert_close(evaluation.marginal_cross_entropy(original, 1), -original.softmax(-1)[0, 1].log())
        torch.testing.assert_close(evaluation.average_entropy(original), -(original.softmax(-1)*original.log_softmax(-1)).sum())
        self.assertNotAlmostEqual(evaluation.marginal_cross_entropy(original, 1).item(),
                                  evaluation.marginal_cross_entropy(torch.cat([original, augment]), 1).item())


class ConfigurationAndSchedulingTest(unittest.TestCase):
    def test_requested_grid_becomes_independent_tasks(self):
        args, _ = evaluation.parse_args([
            "--config", "configs/evaluation/5_tpt_transition_stats.yaml", "--devices", "cpu",
            "--datasets", "imagenet-a", "imagenet-r", "--learning-rates", "0.001", "0.003",
            "--seeds", "42", "123", "--delta", "0.0001", "--no-plot"])
        jobs = evaluation.build_jobs(args)
        self.assertEqual(len(jobs), 8)
        self.assertEqual(args.loss_tolerance, 1e-4)
        assignments = evaluation.assign_jobs(jobs, ["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
        self.assertTrue(all(len(jobs) == 2 for jobs in assignments))


class SummaryAndPlotTest(unittest.TestCase):
    def test_rates_and_all_denominators(self):
        result = make_result(counts=(4, 1, 3, 2))
        self.assertAlmostEqual(result["correction_rate"], 2/5)
        self.assertAlmostEqual(result["damage_rate"], 1/5)
        self.assertAlmostEqual(result["net_accuracy_gain"], 1/10)
        self.assertAlmostEqual(sum(result["loss_transition_proportions"].values()), 1)
        for metric in ("em", "ce"):
            self.assertAlmostEqual(sum(result["loss_direction_proportions"][metric].values()), 1)
        rows = evaluation.build_statistics_rows([result])
        for chart in ("cross_within", "em_by_transition", "ce_by_transition"):
            for group in evaluation.ACCURACY_TRANSITIONS:
                group_rows = [r for r in rows if r["chart"] == chart and r["series" if chart == "cross_within" else "category"] == group]
                self.assertAlmostEqual(sum(r["proportion_percent"] for r in group_rows), 100)
        overall = [r for r in rows if r["chart"] == "cross_overall"]
        self.assertEqual(len(overall), 36)
        self.assertEqual(sum(r["count"] for r in overall), 10)
        self.assertAlmostEqual(sum(r["proportion_percent"] for r in overall), 100)

    def test_all_36_cross_cells_match_their_explicit_denominators(self):
        records = []
        expected = {}
        for state_index, state in enumerate(evaluation.LOSS_TRANSITIONS):
            em, ce = state.removeprefix("entropy_").split("_ce_")
            values = {"up": 2., "down": 0., "equal": 1.}
            for group_index, group in enumerate(evaluation.ACCURACY_TRANSITIONS):
                count = state_index + 2 * group_index + 1
                expected[state, group] = count
                records.extend([{"accuracy_transition": group, "entropy_before": 1.,
                                 "entropy_after": values[em], "cross_entropy_before": 1.,
                                 "cross_entropy_after": values[ce]}] * count)
        result = evaluation.transition_statistics(records, 1e-8)
        for (state, group), count in expected.items():
            denominator = sum(n for (s, g), n in expected.items() if g == group)
            self.assertEqual(result["joint_transition_counts"][state][group], count)
            self.assertAlmostEqual(result["joint_transition_within_proportions"][state][group], count/denominator)
            self.assertAlmostEqual(result["joint_transition_overall_proportions"][state][group], count/len(records))

    def test_pooling_uses_counts_with_unequal_seed_sizes(self):
        first, second = make_result(42), make_result(123, (1, 0, 1, 0))
        averages, accuracy, loss = evaluation.build_summary([first, second])
        row = next(r for r in accuracy if r["transition"] == "correct_to_correct")
        self.assertAlmostEqual(row["proportion_percent"], 100 * 5/12)
        self.assertAlmostEqual(row["seed_mean_proportion_percent"], 45)
        self.assertIsNotNone(row["proportion_percent_std"])
        self.assertEqual(sum(r["total_count"] for r in accuracy), 12)
        self.assertEqual(sum(r["total_count"] for r in loss), 12)
        rows = evaluation.build_statistics_rows([first, second])
        correction = next(r for r in rows if r["category"] == "Correction rate")
        self.assertAlmostEqual(correction["proportion_percent"], 100 * 2/6)
        self.assertEqual(len(averages), 1)

    def test_empty_prediction_groups_are_na_only_for_conditional_ratios(self):
        result = make_result(counts=(9, 0, 0, 0))
        self.assertIsNone(result["correction_rate"])
        self.assertEqual(result["damage_rate"], 0)
        rows = evaluation.build_statistics_rows([result])
        for row in rows:
            if row["chart"] == "cross_within" and row["series"] != "correct_to_correct":
                self.assertIsNone(row["proportion_percent"])
            if row["chart"] == "cross_overall" and row["series"] != "correct_to_correct":
                self.assertEqual(row["proportion_percent"], 0)
        self.assertEqual(make_result(counts=(0, 3, 0, 0))["net_accuracy_gain"], -1)
        with self.assertRaises(ValueError):
            evaluation.statistics_from_counts(result["accuracy_transition_counts"], {s: {g: 0 for g in evaluation.ACCURACY_TRANSITIONS} for s in evaluation.LOSS_TRANSITIONS})

    def test_mixed_protocols_cannot_be_pooled(self):
        for key, value in (("evaluation_view", "selected"), ("loss_tolerance", 1e-4)):
            second = make_result(42)
            second[key] = value
            with self.assertRaises(ValueError):
                evaluation.build_statistics_rows([make_result(), second])

    def test_complete_standalone_plot_bundle_and_invalid_data(self):
        result = make_result(counts=(9, 0, 0, 0))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "summary"
            evaluation.write_summary(summary, [result], *evaluation.build_summary([result]))
            config = copy.deepcopy(plotting.DEFAULT_CONFIG)
            config["figure"]["dpi"] = 45
            config_path = artifact_path(root / "config.json")
            writable(config_path).write_text(json.dumps(config))
            paths = plotting.generate_plots(config_path, artifact_path(summary / "accuracy_transition_plot_data.csv"),
                                            artifact_path(summary / "loss_transition_plot_data.csv"), root / "plots")
            self.assertEqual(len(paths), 22)  # Eleven PNG/PDF pairs.
            self.assertTrue(all(path.is_file() for path in paths))
            saved = plotting.read_statistics_rows(artifact_path(root / "plots/statistics_plot_data.csv"))
            with self.assertRaises(ValueError):
                plotting.validate_statistics(saved[:-1])
            duplicate_path = artifact_path(root / "duplicate.csv")
            evaluation.write_csv(duplicate_path, saved + [saved[0]])
            with self.assertRaises(ValueError):
                plotting.read_statistics_rows(duplicate_path)
            invalid = copy.deepcopy(saved)
            invalid[0]["proportion_percent"] = 999
            evaluation.write_csv(duplicate_path, invalid)
            with self.assertRaises(ValueError):
                plotting.read_statistics_rows(duplicate_path)
            # Replot using only the bundle from a different cwd, with the sources removed.
            import shutil
            shutil.rmtree(summary)
            config_path.unlink()
            completed = subprocess.run([sys.executable, str(root / "plots/5_plot_tpt_transition_stats.py"),
                                        "--config", str(artifact_path(root / "plots/plot_config.json"))],
                                       cwd=root, text=True, capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("22", completed.stdout)


if __name__ == "__main__":
    unittest.main()
