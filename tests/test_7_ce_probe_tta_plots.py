
from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts

import importlib.util
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ce_probe_plots", ROOT / "scripts/7_plot_ce_probe_tta.py")
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)
CONFIG = ROOT / "configs/visualization/7_ce_probe_tta_plots.yaml"


def summary_rows():
    rows = []
    finals = {"em": (0.75, 0.5), "subspace": (0.5, 0.75), "aligned": (1.0, 1.0), "flip": (0.25, 0.5)}
    for index, seed in enumerate((123, 124)):
        for method, accuracies in finals.items():
            rows.append(dict(model="ViT-B/16", dataset="imagenet-a", learning_rate=0.003,
                             seed=seed, method=method, group="all", samples=4,
                             initial_accuracy=(0.5, 1.0)[index], final_accuracy=accuracies[index],
                             mean_delta_ce=-0.1, mean_delta_em=-0.2,
                             wrong_to_correct=1, correct_to_wrong=0))
    return rows


class CEProbePlotTest(unittest.TestCase):
    def test_paired_baseline_is_counted_once_and_seed_sd_is_population_sd(self):
        rows = summary_rows()
        rows.append({**rows[0], "group": "initial_correct", "final_accuracy": 0})
        charts = plots.aggregate_summary(rows)
        self.assertEqual(set(charts), {("ViT-B/16", 0.003)})
        methods = {row["method"]: row for row in charts[("ViT-B/16", 0.003)]}
        self.assertEqual(len(methods), 5)
        baseline = methods["zero_shot"]
        self.assertEqual(baseline["seed_count"], 2)
        self.assertEqual(baseline["seeds"], "123;124")
        self.assertEqual(baseline["accuracy_mean_percent"], 75)
        self.assertEqual(baseline["accuracy_std_percent"], 25)
        self.assertEqual(methods["em"]["accuracy_mean_percent"], 62.5)
        self.assertEqual(methods["em"]["accuracy_std_percent"], 12.5)

    def test_models_rates_and_datasets_remain_separate(self):
        rows = summary_rows()
        rows += [{**row, "model": "RN50"} for row in summary_rows()]
        rows += [{**row, "learning_rate": 0.01} for row in summary_rows()]
        rows += [{**row, "dataset": "imagenet-r"} for row in summary_rows()]
        charts = plots.aggregate_summary(rows)
        self.assertEqual(len(charts), 3)
        self.assertEqual(len(charts[("ViT-B/16", 0.003)]), 10)
        self.assertEqual(len(charts[("RN50", 0.003)]), 5)

    def test_unpaired_incomplete_or_duplicate_summaries_are_rejected(self):
        duplicate = summary_rows()
        duplicate.append(dict(duplicate[0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plots.aggregate_summary(duplicate)
        unpaired = summary_rows()
        unpaired[0]["initial_accuracy"] = 0.25
        with self.assertRaisesRegex(ValueError, "same zero-shot"):
            plots.aggregate_summary(unpaired)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            plots.aggregate_summary(summary_rows()[:-1])

    def test_saved_data_and_standalone_script_replot_after_move_without_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            summary = artifact_path(root / "summary.csv")
            with writable(summary).open("w", newline="") as handle:
                writer = plots.csv.DictWriter(handle, fieldnames=list(summary_rows()[0]))
                writer.writeheader()
                writer.writerows(summary_rows())
            paths = plots.export_charts(summary, CONFIG, root / "original")
            self.assertEqual({path.suffix for path in paths}, {".png", ".pdf"})
            self.assertTrue(all(path.stat().st_size > 1000 for path in paths))
            moved = root / "moved"
            shutil.move(root / "original", moved)
            summary.unlink()
            config = next(moved.glob("*_config.json"))
            saved = json.loads(config.read_text())
            saved["value_labels"]["enabled"] = False
            saved["axis"]["ylim"] = [0, 100]
            writable(config).write_text(json.dumps(saved))
            for path in (moved / "png").glob("*.png"):
                path.unlink()
            for path in (moved / "pdf").glob("*.pdf"):
                path.unlink()
            result = subprocess.run([sys.executable, str(next(moved.glob("*_plot.py"))),
                                     "--config", str(config)], cwd=root, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((moved / "png" / Path(saved["output"]["filename"]).name).is_file())
            data = plots.read_csv(moved / saved["data"]["input"])
            self.assertEqual(len(data), 5)
            self.assertEqual(float(next(row for row in data if row["method"] == "em")["accuracy_mean_percent"]), 62.5)


if __name__ == "__main__":
    unittest.main()
