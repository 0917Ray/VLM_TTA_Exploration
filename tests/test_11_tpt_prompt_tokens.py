from __future__ import annotations

import csv
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
analysis = importlib.import_module("11_analyze_tpt_prompt_tokens")


class TokenAnalysisTest(unittest.TestCase):
    def test_cosines_distinguish_parallel_orthogonal_and_zero_vectors(self):
        vectors = np.array([[1., 0.], [0., 1.], [-2., 0.], [0., 0.]])
        result = analysis.cosine_matrix(vectors)
        self.assertEqual(result[0, 1], 0.)
        self.assertEqual(result[0, 2], -1.)
        self.assertTrue(np.isnan(result[3]).all())

    def test_export_preserves_vectors_and_reports_undefined_zero_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            task = Path(directory)
            initial = np.array([[1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
            # Cross the exporter chunk boundary and include a zero-update sample.
            adapted = np.repeat(initial[None], 257, axis=0)
            adapted[-1] += np.array([[0., 0., 1.], [0., 0., -1.]], dtype=np.float32)
            np.save(task / "initial_context.npy", initial)
            np.save(task / "adapted_contexts.npy", adapted)
            index = "".join(json.dumps({"matrix_index": i, "sample_id": f"{i}.jpg", "label": 1}) + "\n"
                            for i in range(len(adapted)))
            (task / "adapted_context_samples.jsonl").write_text(index)
            report = analysis.export_tokens(task)
            output = task / "token_vectors"
            for token in range(2):
                root = output / f"token_{token + 1:02d}"
                np.testing.assert_array_equal(np.load(root / "initial.npy"), initial[token])
                np.testing.assert_array_equal(np.load(root / "adapted.npy"), adapted[:, token])
            with (output / "token_pair_cosines.csv").open() as stream:
                pairs = list(csv.DictReader(stream))
            self.assertEqual(pairs[0]["update_cosine"], "")
            self.assertAlmostEqual(float(pairs[-1]["after_cosine"]), -0.5)
            self.assertEqual(float(pairs[-1]["update_cosine"]), -1.)
            with (output / "token_changes.csv").open() as stream:
                changes = list(csv.DictReader(stream))
            self.assertEqual(float(changes[-1]["update_norm"]), 1.)
            self.assertAlmostEqual(float(changes[-1]["before_after_cosine"]), 2**-0.5)
            self.assertEqual(report["update"]["valid_pairs"], 1)
            self.assertEqual(report["update"]["mean_abs_cosine"], 1.)
            self.assertEqual((output / "samples.jsonl").read_text(), index)
            self.assertTrue((output / "COMPLETED.json").is_file())


if __name__ == "__main__":
    unittest.main()
