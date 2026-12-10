from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
evaluation = importlib.import_module("8_evaluate_tpt_prompt_svd")
plotting = importlib.import_module("8_plot_tpt_prompt_svd")


class SpectrumTest(unittest.TestCase):
    def test_complete_svd_matches_known_diagonal_without_centering(self):
        matrix = torch.tensor([[0., 2., 0., 0.], [0., 0., 0., 0.], [3., 0., 0., 0.]])
        np.testing.assert_allclose(evaluation.singular_values(matrix), [3., 2., 0.])
        np.testing.assert_allclose(evaluation.singular_values(matrix.T), [3., 2., 0.])
        with self.assertRaises(ValueError):
            evaluation.singular_values(torch.tensor([[float("nan")]]))

    def test_full_prompt_keeps_fixed_class_tokens_and_changes_context_only(self):
        learner = SimpleNamespace(ctx=torch.tensor([[2., 0., 0.]]), clip_dtype=torch.float32,
                                  token_prefix=torch.tensor([[[0., 1., 0.]], [[0., 3., 0.]]]),
                                  token_suffix=torch.tensor([[[0., 0., 1.]], [[0., 0., 4.]]]))
        before = evaluation.prompt_matrix(learner, "full_prompt", 1).clone()
        learner.ctx.add_(1)
        after = evaluation.prompt_matrix(learner, "full_prompt", 1)
        torch.testing.assert_close(before[[0, 2]], after[[0, 2]])
        torch.testing.assert_close(after[1], learner.ctx[0])
        np.testing.assert_allclose(evaluation.singular_values(before), [4., 3., 2.])
        self.assertEqual(evaluation.prompt_matrix(learner, "context").shape, (1, 3))


class AggregationTest(unittest.TestCase):
    @staticmethod
    def result(seed, mean, dataset="imagenet-a", samples=2):
        return {"model": "ViT-B/16", "dataset": dataset, "seed": seed,
                "matrix_scope": "context", "full_prompt_class_index": None, "samples": samples,
                "mean_before": [3., 1.], "mean_after": [mean, 0.5]}

    def test_equal_seed_weight_and_sample_std_without_mixing_datasets(self):
        results = [self.result(42, 4., samples=2), self.result(11, 6., samples=8),
                   self.result(42, 10., "imagenet-r"), self.result(11, 12., "imagenet-r")]
        rows = evaluation.aggregate_spectra(results, [42, 11])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["after"], 5.)
        self.assertAlmostEqual(rows[0]["after_seed_std"], 2**0.5)
        self.assertEqual(rows[0]["samples"], 10)
        self.assertEqual(rows[2]["after"], 11.)
        single = evaluation.aggregate_spectra([results[0]], [42])[0]
        self.assertIsNone(single["after_seed_std"])
        with self.assertRaises(ValueError):
            evaluation.aggregate_spectra(results[:-1], [42, 11])
        with self.assertRaises(ValueError):
            evaluation.aggregate_spectra([results[0], results[0]], [42, 11])

    def test_mean_is_mean_of_spectra_not_spectrum_of_mean_matrix(self):
        matrices = [torch.diag(torch.tensor([3., 1.])), torch.diag(torch.tensor([-3., 1.]))]
        mean_spectra = np.mean([evaluation.singular_values(x) for x in matrices], axis=0)
        np.testing.assert_allclose(mean_spectra, [3., 1.])
        self.assertFalse(np.allclose(mean_spectra, evaluation.singular_values(sum(matrices) / 2)))


class AccuracyTest(unittest.TestCase):
    def test_prediction_uses_global_labels_and_cumulative_topk(self):
        logits = torch.tensor([[1., 4., 3., 2.]])
        result = evaluation.prediction_record(logits, 500, [6, 42, 500, 999], 5, "tpt")
        self.assertEqual(result["tpt_topk_predictions"], [42, 500, 999, 6])
        self.assertFalse(result["tpt_top1_correct"])
        self.assertTrue(result["tpt_top2_correct"])
        self.assertTrue(result["tpt_top4_correct"])
        self.assertNotIn("tpt_top5_correct", result)

    def test_accuracy_aggregation_weights_seeds_and_keeps_protocols_separate(self):
        def result(seed, before, after, samples, rate=0.005):
            return {"model": "ViT-B/16", "dataset": "imagenet-a", "matrix_scope": "context",
                "full_prompt_class_index": None, "top_k": 1, "learning_rate": rate, "tta_steps": 1,
                "views": 64, "selection_fraction": 0.1, "weight_decay": 0.01,
                "prompt_init": "a photo of a", "resolution": 224, "limit": None,
                "seed": seed, "samples": samples, "zero_shot_top1_accuracy_percent": before,
                "tpt_top1_accuracy_percent": after}
        results = [result(42, 40., 50., 2), result(11, 60., 80., 8)]
        rows = evaluation.aggregate_accuracy(results, [42, 11])
        self.assertEqual(rows[0]["zero_shot_accuracy_percent"], 50.)
        self.assertEqual(rows[0]["tpt_accuracy_percent"], 65.)
        self.assertEqual(rows[0]["gain_percentage_points"], 15.)
        self.assertAlmostEqual(rows[0]["tpt_seed_std_percentage_points"], 30 / 2**0.5)
        self.assertEqual(rows[0]["samples_per_seed"], {"42": 2, "11": 8})
        single = evaluation.aggregate_accuracy(results[:1], [42])
        self.assertIsNone(single[0]["tpt_seed_std_percentage_points"])
        with self.assertRaises(ValueError):
            evaluation.aggregate_accuracy(results[:1], [42, 11])
        with self.assertRaises(ValueError):
            evaluation.aggregate_accuracy([results[0], results[0]], [42, 11])
        mixed = results + [result(42, 40., 90., 2, 0.01), result(11, 60., 100., 8, 0.01)]
        self.assertEqual(len(evaluation.aggregate_accuracy(mixed, [42, 11])), 2)


class ConfigAndPlotTest(unittest.TestCase):
    def test_config_overrides_and_invalid_values(self):
        args, _ = evaluation.parse_args(["--devices", "cpu", "--seeds", "42", "11",
                                         "--matrix-scope", "full_prompt", "--tta-steps", "2", "--no-plot"])
        self.assertEqual(args.seeds, [42, 11])
        self.assertEqual(args.matrix_scope, "full_prompt")
        self.assertEqual(args.tta_steps, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = artifact_path(Path(directory) / "bad.yaml")
            for config in ({"bogus": True}, {"seeds": [True]}, {"seeds": [42, 42]},
                           {"seeds": [-1]}, {"selection_fraction": 0}, {"tta_steps": False}, {"top_k": 0},
                           {"matrix_scope": "ctx"}, {"plot": {"bogus": 1}}):
                writable(path).write_text(yaml.safe_dump({"devices": ["cpu"], **config}), encoding="utf-8")
                with self.subTest(config=config), self.assertRaises(ValueError):
                    evaluation.parse_args(["--config", str(path)])

    def test_seeded_sampling_is_order_independent_without_replacement(self):
        records = [{"sample_id": str(i)} for i in range(20)]
        first = plotting.select_samples(records, 5, 42)
        self.assertEqual(first, plotting.select_samples(records[::-1], 5, 42))
        self.assertEqual(len({x["sample_id"] for x in first}), 5)
        self.assertNotEqual(first, plotting.select_samples(records, 5, 123))
        self.assertEqual(len(plotting.select_samples(records, 50, 42)), 20)
        self.assertEqual(plotting.select_samples(records, 0, 42), [])
        self.assertEqual(len(plotting.select_samples(records, None, 42)), 20)

    def test_portable_bundle_preserves_full_spectra_when_plot_truncates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            result = AggregationTest.result(42, 4.)
            evaluation.write_table(data, "mean_spectrum", evaluation.mean_rows(result))
            records = [{"sample_index": i, "sample_id": f"class/image{i}.jpg", "label": 0,
                        "before": [3., 1.], "after": [4., 0.5]} for i in range(3)]
            (writable(artifact_path(data / "sample_spectra.jsonl"))).write_text("".join(json.dumps(row) + "\n" for row in records))
            config = ROOT / "configs/visualization/8_tpt_prompt_svd.yaml"
            bundle = root / "bundle"
            paths = plotting.generate_plots(config, data, bundle,
                {"top_k": 1, "sample_count": 2, "figure": {"pdf": False, "dpi": 60}})
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(path.is_file() for path in paths))
            self.assertEqual(json.loads((bundle / "sample_spectra.jsonl").read_text().splitlines()[0])["before"], [3., 1.])
            selected = json.loads((bundle / "selected_samples.json").read_text())
            self.assertEqual(len(selected["selected"]), 2)
            saved_config = json.loads((bundle / "plot_config.json").read_text())
            self.assertEqual(saved_config["spines"]["linewidth"], 2.5)
            self.assertEqual(saved_config["colors"], {"before": "#004E51", "after": "#971B49"})
            self.assertTrue((bundle / "selected_spectra.csv").is_file())
            moved = root / "moved"
            shutil.copytree(bundle, moved)
            shutil.rmtree(data)
            shutil.rmtree(bundle)
            completed = subprocess.run([sys.executable, str(moved / "plot_prompt_svd.py"),
                "--config", str(moved / "plot_config.json"), "--output-dir", str(root / "redrawn"),
                "--top-k", "50", "--all-samples"], cwd="/tmp", capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads((root / "redrawn/plot_manifest.json").read_text())
            self.assertEqual(set(manifest["displayed_k"].values()), {2})
            self.assertEqual(len(manifest["images"]), 4)


if __name__ == "__main__":
    unittest.main()
