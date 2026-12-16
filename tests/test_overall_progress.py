"""Unit and integration tests for shared overall-run progress reporting."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import RLock, Thread
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from artifact_paths import artifact_path, writable
from overall_progress import OverallProgress
from tqdm import tqdm


class _FakeTTY(io.StringIO):
    def isatty(self) -> bool:
        return True


class OverallProgressUnitTest(unittest.TestCase):
    def test_single_subtask_is_noop_and_keeps_child_position_zero(self) -> None:
        log_buf = io.StringIO()
        bar_buf = _FakeTTY()
        with OverallProgress(1, file=bar_buf, log_file=log_buf) as overall:
            self.assertFalse(overall.active)
            self.assertEqual(overall.child_position_offset, 0)
            self.assertEqual(overall.child_position(0), 0)
            overall.start_subtask()
            overall.advance(1, finish_active=1)
            self.assertEqual(overall.format_tag(), "")
        self.assertEqual(bar_buf.getvalue(), "")
        self.assertEqual(log_buf.getvalue(), "")

    def test_multi_subtask_non_tty_emits_overall_lines_and_offsets_children(self) -> None:
        log_buf = io.StringIO()
        bar_buf = io.StringIO()
        with OverallProgress(4, desc="Overall", unit="tasks", file=bar_buf, log_file=log_buf, total_runs=2) as overall:
            self.assertTrue(overall.active)
            self.assertEqual(overall.child_position_offset, 1)
            self.assertEqual(overall.child_position(0), 1)
            self.assertEqual(overall.child_position(2), 3)
            overall.start_subtask(2)
            overall.start_subtask(2)
            overall.advance(2, ok=2, finish_active=2, run_delta=1)
            overall.advance(2, ok=1, failed=1, finish_active=2, run_delta=1)
            self.assertEqual(overall.completed, 4)
            self.assertEqual(overall.ok, 3)
            self.assertEqual(overall.failed, 1)
            self.assertEqual(overall.active_count, 0)
        self.assertEqual(bar_buf.getvalue(), "")
        lines = [line for line in log_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertIn("[OVERALL] Overall: 2/4 tasks (50.0%)", lines[0])
        self.assertIn("runs=1/2 ok=2 active=2", lines[0])
        self.assertIn("[OVERALL] Overall: 4/4 tasks (100.0%)", lines[1])
        self.assertIn("runs=2/2 ok=3 fail=1", lines[1])

    def test_multi_subtask_tty_renders_position_zero_bar_without_duplicate_log_lines(self) -> None:
        log_buf = io.StringIO()
        bar_buf = _FakeTTY()
        with OverallProgress(3, desc="Overall", unit="tasks", file=bar_buf, log_file=log_buf) as overall:
            self.assertTrue(overall.active)
            self.assertTrue(overall.interactive)
            self.assertIsNotNone(overall._bar)
            assert overall._bar is not None
            self.assertEqual(overall._bar.pos, 0)
            overall.start_subtask()
            overall.advance(1, finish_active=1)
            overall.advance(2, ok=1, skipped=1)
        rendered = bar_buf.getvalue()
        self.assertIn("Overall:", rendered)
        self.assertIn("3/3 tasks", rendered)
        self.assertIn("skip=1", rendered)
        self.assertEqual(log_buf.getvalue(), "")

    def test_installs_and_restores_multiprocessing_lock(self) -> None:
        original_lock = tqdm.get_lock()
        custom_lock = RLock()
        with OverallProgress(2, file=io.StringIO(), log_file=io.StringIO(), lock=custom_lock) as overall:
            self.assertIs(tqdm.get_lock(), custom_lock)
            overall.advance(2)
        self.assertIs(tqdm.get_lock(), original_lock)

    def test_thread_safe_concurrent_updates(self) -> None:
        log_buf = io.StringIO()
        total = 20
        with OverallProgress(total, file=io.StringIO(), log_file=log_buf) as overall:
            def worker() -> None:
                for _ in range(5):
                    overall.start_subtask()
                    overall.advance(1, finish_active=1)

            threads = [Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(overall.completed, total)
            self.assertEqual(overall.ok, total)
            self.assertEqual(overall.active_count, 0)
        lines = [line for line in log_buf.getvalue().splitlines() if line.startswith("[OVERALL]")]
        self.assertEqual(len(lines), total)
        self.assertIn(f"{total}/{total} tasks (100.0%)", lines[-1])


class WorkflowOverallProgressIntegrationTest(unittest.TestCase):
    def test_exp6_streams_worker_progress_and_emits_overall_for_multi_task(self) -> None:
        alignment = importlib.import_module("6_evaluate_tpt_gradient_alignment")
        real_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = artifact_path(root / "task_config.json")
            writable(cfg).write_text(
                json.dumps({
                    "dataset_name": "imagenet-a",
                    "model_name": "ViT-B/16",
                    "learning_rate": 0.003,
                    "seed": 42,
                    "device_name": "cpu",
                    "position": 1,
                    "args": {"print_frequency": 1},
                }),
                encoding="utf-8",
            )
            events = [
                {"completed": 0, "total": 2, "elapsed": 0.0},
                {"completed": 2, "total": 2, "elapsed": 2.0, "correct": 0.5},
            ]
            lines = [alignment.PROGRESS_PREFIX + json.dumps(e) for e in events]
            child_code = "\n".join(f"print({line!r}, flush=True)" for line in lines)

            def fake_popen(command, **kwargs):
                return real_popen([sys.executable, "-u", "-c", child_code], **kwargs)

            out = io.StringIO()
            with patch.object(alignment.subprocess, "Popen", side_effect=fake_popen), \
                 patch.object(alignment.sys.stderr, "isatty", return_value=False), \
                 redirect_stdout(out):
                alignment.run_task_process(cfg, "cpu")
            self.assertIn("2/2 images", out.getvalue())
            self.assertIn("correct=0.500", out.getvalue())
            log_text = artifact_path(root / "worker.log").read_text(encoding="utf-8")
            self.assertIn(alignment.PROGRESS_PREFIX, log_text)

    def test_exp10_offsets_subtask_position_and_logs_overall_only_when_multi_task(self) -> None:
        curvature = importlib.import_module("10_evaluate_tpt_directional_curvature")
        for seeds, expected_positions, expect_overall in (([42], [0], False), ([42, 123], [1, 1], True)):
            with self.subTest(seeds=seeds), tempfile.TemporaryDirectory() as tmp:
                seen_positions: list[int] = []
                args = argparse.Namespace(
                    models=["ViT-B/16"],
                    datasets=["imagenet-a"],
                    learning_rates=[0.003],
                    seeds=seeds,
                    devices=["cpu"],
                    selection_settings=[{"selection_key": "count_1", "selection_mode": "count", "selection_value": 1}],
                    output_root=Path(tmp),
                    plot={"enabled": False, "config": None},
                )

                def fake_runner(path, device, position):
                    seen_positions.append(position)
                    spec = json.loads(Path(path).read_text(encoding="utf-8"))
                    task_root = Path(spec["task_root"])
                    curvature.atomic_write_json(
                        artifact_path(task_root / "task_result.json"),
                        {
                            "seed": spec["seed"],
                            "model": spec["model"],
                            "dataset": spec["dataset"],
                            "learning_rate": spec["learning_rate"],
                            "selection_key": spec["selection"]["selection_key"],
                        },
                    )

                out = io.StringIO()
                with patch.object(curvature.sys.stderr, "isatty", return_value=False), redirect_stdout(out):
                    results = curvature.run_jobs(args, task_runner=fake_runner)
                self.assertEqual(len(results), len(seeds))
                self.assertEqual(seen_positions, expected_positions)
                if expect_overall:
                    self.assertIn("[OVERALL] Overall: 1/2 tasks (50.0%)", out.getvalue())
                    self.assertIn("[OVERALL] Overall: 2/2 tasks (100.0%)", out.getvalue())
                else:
                    self.assertNotIn("[OVERALL]", out.getvalue())

    def test_exp12_and_exp14_and_exp15_offset_positions_and_log_overall(self) -> None:
        exp12 = importlib.import_module("12_evaluate_delta_energy_and_entropy")
        exp14 = importlib.import_module("14_evaluate_entropy_energy_rank_correlation")
        exp15 = importlib.import_module("15_evaluate_energy_entropy_accuracy")

        # Experiment 12 (2 tasks on 1 device -> position 1 + [OVERALL])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args12 = argparse.Namespace(
                models=["ViT-B/16"],
                datasets=["imagenet-a"],
                learning_rates=[0.003],
                seeds=[42, 123],
                n=[1],
                devices=["cpu"],
                workers_per_gpu=1,
                output_root=root,
                metrics=["energy"],
            )
            specs12 = [
                {
                    "dataset": "imagenet-a",
                    "seed": s,
                    "n": 1,
                    "model": "ViT-B/16",
                    "learning_rate": 0.003,
                    "task_root": str(root / f"seed_{s}"),
                    "args": {"n": 1},
                }
                for s in (42, 123)
            ]
            seen12: list[int] = []

            def runner12(cfg_path, device, position, *, entrypoint):
                seen12.append(position)
                spec = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                t_root = Path(spec["task_root"])
                exp12.shared.atomic_write_json(artifact_path(t_root / "COMPLETED.json"), {"seed": spec["seed"]})
                exp12.shared.atomic_write_json(
                    artifact_path(t_root / "results.json"),
                    [{"dataset": "imagenet-a", "seed": spec["seed"], "n": 1, "model": "ViT-B/16", "learning_rate": 0.003}],
                )

            out12 = io.StringIO()
            with patch.object(sys.stderr, "isatty", return_value=False), redirect_stdout(out12):
                exp12.run_tasks(
                    args12, specs12, task_runner=runner12,
                    summary_writer=lambda *a, **kw: None,
                )
            self.assertEqual(seen12, [1, 1])
            self.assertIn("[OVERALL] Overall: 2/2 tasks (100.0%)", out12.getvalue())

        # Experiment 14 (2 tasks -> position 1 + [OVERALL])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args14 = argparse.Namespace(
                models=["ViT-B/16"],
                datasets=["imagenet-a"],
                views=[4],
                seeds=[42, 123],
                devices=["cpu"],
                n=[1],
                mask_p=[0.1],
                selection_criteria=["low_entropy", "low_energy"],
                output_root=root,
                plot={"enabled": False},
            )
            specs14 = [
                {
                    "dataset": "imagenet-a",
                    "model": "ViT-B/16",
                    "views": 4,
                    "seed": s,
                    "task_root": str(root / f"seed_{s}"),
                }
                for s in (42, 123)
            ]
            seen14: list[int] = []

            def runner14(cfg_path, device, position, **kwargs):
                seen14.append(position)
                spec = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                t_root = Path(spec["task_root"])
                exp14.shared.atomic_write_json(artifact_path(t_root / "COMPLETED.json"), {"status": "complete"})
                exp14.shared.atomic_write_json(artifact_path(t_root / "task_result.json"), {"seed": spec["seed"]})
                exp14.shared.atomic_write_json(
                    artifact_path(t_root / "results.json"),
                    [{
                        "dataset": "imagenet-a", "model": "ViT-B/16", "views": 4, "seed": spec["seed"],
                        "metric": "kendall_tau", "pair": "low_entropy__vs__low_energy",
                        "criterion_a": "low_entropy", "criterion_b": "low_energy",
                        "mean": 0.5, "std": 0.1, "valid_count": 1, "count": 1,
                    }],
                )

            out14 = io.StringIO()
            with patch.object(sys.stderr, "isatty", return_value=False), \
                 patch.object(exp14, "write_summaries"), redirect_stdout(out14):
                exp14.run_tasks(args14, specs14, task_runner=runner14)
            self.assertEqual(seen14, [1, 1])
            self.assertIn("[OVERALL] Overall: 2/2 tasks (100.0%)", out14.getvalue())

        # Experiment 15 (2 tasks -> position 1 + [OVERALL])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args15 = argparse.Namespace(
                models=["ViT-B/16"],
                datasets=["imagenet-a"],
                bin_sizes=[0.1],
                seeds=[42, 123],
                devices=["cpu"],
                output_root=root,
            )
            specs15 = [
                {
                    "dataset": "imagenet-a",
                    "model": "ViT-B/16",
                    "bin_size": 0.1,
                    "seed": s,
                    "task_root": str(root / f"seed_{s}"),
                }
                for s in (42, 123)
            ]
            seen15: list[int] = []

            def runner15(cfg_path, device, position, **kwargs):
                seen15.append(position)
                spec = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
                t_root = Path(spec["task_root"])
                (t_root / "metrics").mkdir(parents=True, exist_ok=True)
                exp15.shared.atomic_write_json(artifact_path(t_root / "COMPLETED.json"), {"status": "complete"})
                exp15.shared.atomic_write_json(
                    artifact_path(t_root / "task_result.json"),
                    {"seed": spec["seed"], "zero_shot_top1_percent": 50.0, "correct": 1, "samples": 2},
                )
                (t_root / "metrics" / "results.json").write_text(
                    json.dumps([{"dataset": "imagenet-a", "model": "ViT-B/16", "bin_size": 0.1, "seed": spec["seed"]}]),
                    encoding="utf-8",
                )
                (t_root / "metrics" / "bin_results.json").write_text(
                    json.dumps([{
                        "dataset": "imagenet-a", "model": "ViT-B/16", "bin_size": 0.1, "seed": spec["seed"],
                        "metric": exp15.BINNED_METRICS[0], "bin_index": 0,
                    }]),
                    encoding="utf-8",
                )

            out15 = io.StringIO()
            with patch.object(sys.stderr, "isatty", return_value=False), \
                 patch.object(exp15, "write_incremental_dataset_summaries"), \
                 patch.object(exp15, "write_final_summaries"), \
                 redirect_stdout(out15):
                exp15.run_tasks(args15, specs15, task_runner=runner15)
            self.assertEqual(seen15, [1, 1])
            self.assertIn("[OVERALL] Overall: 2/2 tasks (100.0%)", out15.getvalue())


if __name__ == "__main__":
    unittest.main()
