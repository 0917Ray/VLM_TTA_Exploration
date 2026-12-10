"""Finish a requested directory migration after an existing execution exits."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time

from artifact_paths import writable
from migrate_output_layout import migrate
from output_summaries import partition_summaries


def process_token(pid):
    try:
        # starttime distinguishes a reused PID; fields after ')' begin at state.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def writers(run):
    found = []
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            command = (process / 'cmdline').read_bytes().split(b'\0')
        except (OSError, ProcessLookupError):
            continue
        if any(arg.endswith((b'15_evaluate_delta_energy.py', b'15_evaluate_delta_energy_and_entropy.py')) for arg in command) and any(str(run).encode() in arg for arg in command):
            found.append(int(process.name))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    token = process_token(args.pid)
    status = args.audit_root / 'metadata/deferred_status.json'

    def record(state, **details):
        payload = dict(status=state, run=str(run), watched_pid=args.pid,
                       process_start_token=token, watcher_pid=os.getpid(),
                       timestamp=datetime.now().astimezone().isoformat(), **details)
        temporary = writable(status.with_suffix('.tmp'))
        temporary.write_text(json.dumps(payload, indent=2) + '\n')
        temporary.replace(status)

    try:
        while (token is not None and process_token(args.pid) == token) or writers(run):
            record('waiting_for_writers', active_workers=writers(run))
            time.sleep(30)
        record('migrating')
        result = migrate([run], apply=True, report=args.audit_root / 'metadata/deferred_migration.json')
        combinations = partition_summaries(run)
        record('complete', moved=result['moved'], files=result['files'], combinations=len(combinations))
        print(f'[SUCCESS] Deferred output migration: {run}', flush=True)
    except Exception as error:
        record('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
