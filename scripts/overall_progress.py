#!/usr/bin/env python3
"""Shared overall-run progress bar and log reporter for multi-subtask workflows.

When a run executes multiple subtasks (``total > 1``), :class:`OverallProgress`
pins a parent-owned overall progress bar at ``tqdm`` position ``0`` on
interactive terminals and exposes :attr:`child_position_offset` (``1``) so
per-subtask progress bars render cleanly underneath without colliding.

In non-interactive (piped/redirected) environments, ANSI bar output is disabled
and concise, flushed ``[OVERALL]`` summary lines (with count, percentage,
elapsed time, and ETA) are emitted on each subtask completion.

When a run contains at most one subtask (``total <= 1``), :class:`OverallProgress`
acts as a no-op (``active == False``, ``child_position_offset == 0``) so
single-task runs keep their uncluttered single subtask progress bar.
"""

from __future__ import annotations

import sys
from threading import Lock
import time
from typing import Any

from tqdm import tqdm


OVERALL_BAR_FORMAT = (
    "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {unit} "
    "| Used {elapsed} | Left {remaining}{postfix}"
)


class OverallProgress:
    """Thread-safe overall progress tracker for multi-subtask workflows."""

    def __init__(
        self,
        total: int,
        *,
        desc: str = "Overall",
        unit: str = "tasks",
        file: Any = None,
        log_file: Any = None,
        lock: Any = None,
        total_runs: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.total = max(0, int(total))
        self.active = (self.total > 1) if enabled is None else bool(enabled)
        self.desc = desc
        self.unit = unit
        self._file = file
        self._log_file = log_file
        self._mp_lock = lock
        self._lock = Lock()
        self.total_runs = (
            int(total_runs)
            if total_runs is not None and int(total_runs) > 0 and int(total_runs) != self.total
            else None
        )
        self.completed = 0
        self.ok = 0
        self.failed = 0
        self.skipped = 0
        self.active_count = 0
        self.completed_runs = 0
        self.started = time.monotonic()
        self._bar: tqdm | None = None
        self._bar_stream: Any = None
        self._interactive = False
        self._previous_tqdm_lock: Any = None
        self._lock_installed = False

    @property
    def child_position_offset(self) -> int:
        return 1 if self.active else 0

    def child_position(self, slot_index: int = 0) -> int:
        return int(slot_index) + self.child_position_offset

    @property
    def interactive(self) -> bool:
        return self._interactive

    def _resolve_bar_stream(self) -> Any:
        return sys.stderr if self._file is None else self._file

    def _resolve_log_stream(self) -> Any:
        return sys.stdout if self._log_file is None else self._log_file

    def _postfix_text(self) -> str:
        parts: list[str] = []
        if self.total_runs is not None:
            parts.append(f"runs={self.completed_runs}/{self.total_runs}")
        if self.ok or self.failed or self.skipped:
            parts.append(f"ok={self.ok}")
        if self.failed:
            parts.append(f"fail={self.failed}")
        if self.skipped:
            parts.append(f"skip={self.skipped}")
        if self.active_count > 0:
            parts.append(f"active={self.active_count}")
        return " ".join(parts)

    def _sync_bar(self, delta: int = 0) -> None:
        if self._bar is None:
            return
        postfix = self._postfix_text()
        self._bar.set_postfix_str(postfix, refresh=False)
        if delta:
            self._bar.update(delta)
        elif self._interactive:
            self._bar.refresh()

    def __enter__(self) -> OverallProgress:
        self.started = time.monotonic()
        self._bar_stream = self._resolve_bar_stream()
        isatty = getattr(self._bar_stream, "isatty", None)
        self._interactive = bool(isatty()) if callable(isatty) else False
        if self._mp_lock is not None:
            self._previous_tqdm_lock = tqdm.get_lock()
            tqdm.set_lock(self._mp_lock)
            self._lock_installed = True
        if self.active:
            self._bar = tqdm(
                total=self.total,
                desc=self.desc,
                unit=self.unit,
                position=0,
                leave=True,
                file=self._bar_stream,
                dynamic_ncols=True,
                smoothing=0,
                disable=not self._interactive,
                bar_format=OVERALL_BAR_FORMAT,
            )
            self._sync_bar(0)
        return self

    def start_subtask(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self.active_count += int(count)
            if self.active:
                self._sync_bar(0)

    def finish_subtask(self, count: int = 1) -> None:
        if count <= 0:
            return
        with self._lock:
            self.active_count = max(0, self.active_count - int(count))
            if self.active:
                self._sync_bar(0)

    def advance(
        self,
        n: int = 1,
        *,
        ok: int | None = None,
        failed: int = 0,
        skipped: int = 0,
        finish_active: int = 0,
        run_delta: int = 0,
        emit_log: bool = True,
    ) -> None:
        step = max(0, int(n))
        with self._lock:
            if ok is None:
                ok_delta = max(0, step - int(failed) - int(skipped))
            else:
                ok_delta = max(0, int(ok))
            self.ok += ok_delta
            self.failed += max(0, int(failed))
            self.skipped += max(0, int(skipped))
            if finish_active > 0:
                self.active_count = max(0, self.active_count - int(finish_active))
            if run_delta > 0:
                self.completed_runs += int(run_delta)
            prev_completed = self.completed
            self.completed = min(self.total, self.completed + step) if self.total else (self.completed + step)
            bar_delta = self.completed - prev_completed
            if self.active:
                self._sync_bar(bar_delta)
                if not self._interactive and emit_log:
                    log_stream = self._resolve_log_stream()
                    print(self.format_log_line(), file=log_stream, flush=True)

    def format_tag(self) -> str:
        with self._lock:
            if not self.active or self.total <= 0:
                return ""
            pct = 100.0 * self.completed / self.total
            return f"[{self.completed}/{self.total} ({pct:.1f}%)]"

    def format_log_line(self) -> str:
        elapsed = max(0.0, time.monotonic() - self.started)
        remaining = (
            elapsed * (self.total - self.completed) / self.completed
            if self.completed > 0 and self.total >= self.completed
            else None
        )
        used = tqdm.format_interval(elapsed)
        left = tqdm.format_interval(remaining) if remaining is not None else "?"
        pct = (100.0 * self.completed / self.total) if self.total > 0 else 100.0
        postfix = self._postfix_text()
        base = (
            f"[OVERALL] {self.desc}: {self.completed}/{self.total} {self.unit} "
            f"({pct:.1f}%) | Used {used} | Left {left}"
        )
        return f"{base} | {postfix}" if postfix else base

    def write(self, message: str, *, file: Any = None) -> None:
        target = self._resolve_log_stream() if file is None else file
        if self.active and self._interactive:
            tqdm.write(message, file=target)
        else:
            print(message, file=target, flush=True)
        flush = getattr(target, "flush", None)
        if callable(flush):
            flush()

    def close(self) -> None:
        with self._lock:
            if self._bar is not None:
                self._bar.close()
                self._bar = None
            if self._lock_installed:
                if self._previous_tqdm_lock is not None:
                    tqdm.set_lock(self._previous_tqdm_lock)
                self._lock_installed = False

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
