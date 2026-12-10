"""Publish task completion only after its saved metrics and optional plots exist."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
import tempfile

from artifact_paths import artifact_path, writable


@contextmanager
def atomic_output(path, *, encoding='utf-8', newline=None):
    """Keep the last published file readable if a refreshed export is interrupted."""
    path = writable(Path(path))
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.',
                                     suffix='.tmp', encoding=encoding, newline=newline,
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_text(path, text, *, encoding='utf-8'):
    with atomic_output(path, encoding=encoding) as stream:
        stream.write(text)


def write_status(root: Path, name: str, payload: dict) -> None:
    path = artifact_path(Path(root) / name)
    atomic_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + '\n')


def complete_task_outputs(root: Path, plotter=None) -> None:
    """Call after persisting computation; plot failures never erase those files.

    The caller owns this task exclusively. Run summaries have separate completion
    markers and must never infer whole-run completion from this marker.
    """
    root = Path(root)
    artifact_path(root / 'COMPLETED.json').unlink(missing_ok=True)
    if not artifact_path(root / 'COMPUTE_COMPLETED.json').is_file():
        write_status(root, 'COMPUTE_COMPLETED.json', {'status': 'computed'})
    if plotter is not None:
        artifact_path(root / 'PLOTS_COMPLETED.json').unlink(missing_ok=True)
    try:
        if plotter is not None:
            plotter()
            write_status(root, 'PLOTS_COMPLETED.json', {'status': 'complete'})
        write_status(root, 'COMPLETED.json', {
            'status': 'complete', 'scope': 'task',
            'plot_status': 'complete' if plotter is not None else 'disabled',
        })
        artifact_path(root / 'PLOTS_FAILED.json').unlink(missing_ok=True)
    except BaseException as error:
        write_status(root, 'PLOTS_FAILED.json', {
            'status': 'failed', 'stage': 'plotting', 'error': str(error),
            'computation_retained': True,
        })
        raise
