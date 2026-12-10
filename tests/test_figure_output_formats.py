from __future__ import annotations

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
migration = importlib.import_module("migrate_figure_formats")


class FigureFormatTest(unittest.TestCase):
    def test_all_plotters_use_sibling_format_folders_including_explicit_format_path(self):
        modules = ("0_visualize_datasets", "plot_clip_rank_distribution",
                   "3_plot_tpt_ablations", "3_plot_tpt_lr_steps_ablation",
                   "4_plot_datawise_lr_tpt", "5_plot_tpt_transition_stats",
                   "6_plot_tpt_gradient_alignment", "7_plot_ce_probe_tta",
                   "8_plot_tpt_prompt_svd", "10_plot_tpt_directional_curvature",
                   "11_plot_tpt_em_path")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in modules:
                with self.subTest(plotter=name):
                    output_path = importlib.import_module(name).figure_output_path
                    png = output_path(root / "group/chart.png")
                    pdf = output_path(png.with_suffix(".pdf"))
                    self.assertEqual(png, root / "group/png/chart.png")
                    self.assertEqual(pdf, root / "group/pdf/chart.pdf")
                    self.assertEqual(output_path(png), png)
                    self.assertEqual(output_path(pdf), pdf)
                    self.assertTrue(png.parent.is_dir())
                    self.assertTrue(pdf.parent.is_dir())

    def test_migration_keeps_bytes_and_updates_portable_manifest_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "samples").mkdir()
            png = root / "samples/chart.png"
            pdf = root / "samples/chart.pdf"
            writable(png).write_bytes(b"original raster bytes")
            writable(pdf).write_bytes(b"original vector bytes")
            manifest = root / "plot_manifest.json"
            writable(manifest).write_text(json.dumps({"images": ["samples/chart.png", "samples/chart.pdf"],
                "absolute": str(png), "description": "keep this note", "count": 2}))
            report = migration.migrate([root, root / "samples"])
            self.assertEqual(report["moved_files"], 2)
            self.assertFalse(png.exists())
            self.assertFalse(pdf.exists())
            self.assertEqual((root / "samples/png/chart.png").read_bytes(), b"original raster bytes")
            self.assertEqual((root / "samples/pdf/chart.pdf").read_bytes(), b"original vector bytes")
            saved = json.loads(manifest.read_text())
            self.assertEqual(saved["images"], ["samples/png/chart.png", "samples/pdf/chart.pdf"])
            self.assertEqual(saved["absolute"], str(root / "samples/png/chart.png"))
            self.assertEqual(saved["count"], 2)
            self.assertEqual(saved["description"], "keep this note")
            self.assertEqual(migration.migrate([root])["moved_files"], 0)

    def test_collision_aborts_before_any_file_is_moved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "png").mkdir()
            (writable(root / "a.png")).write_bytes(b"first")
            (writable(root / "z.png")).write_bytes(b"source")
            (writable(root / "png/z.png")).write_bytes(b"existing destination")
            with self.assertRaises(FileExistsError):
                migration.migrate([root])
            self.assertEqual((root / "a.png").read_bytes(), b"first")
            self.assertEqual((root / "z.png").read_bytes(), b"source")
            self.assertEqual((root / "png/z.png").read_bytes(), b"existing destination")


if __name__ == "__main__":
    unittest.main()
