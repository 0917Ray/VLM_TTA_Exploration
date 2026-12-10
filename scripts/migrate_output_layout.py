"""Inventory and relocate existing outputs; default is a read-only plan.

Use --apply after inspecting the JSON plan. No evaluation or plotting is run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re

import yaml

from artifact_paths import artifact_path, writable

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {'.json', '.yaml', '.yml', '.md', '.csv'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def identity_path(path, root):
    """Identity changes shared by directories and files (before categorization)."""
    parts = list(path.relative_to(root).parts)
    if not parts:
        return root
    if 'original_references' in parts:
        return path  # Immutable pre-migration evidence, not another execution.
    if any(p in {'10ce_probe_tta', '7_ce_probe_tta'} for p in parts) or (
            'original_view_evaluation' in parts and any(p in {'10', '7'} for p in parts)):
        run_index = next((i for i, part in enumerate(parts) if part.startswith('run_') and not part.endswith('.log')), None)
        if run_index is not None and len(parts) > run_index + 1:
            child = parts[run_index + 1]
            if child in {'metrics', 'plots'} or child.startswith(('average_target_summary.', 'pooled_target_summary.')):
                parts.insert(run_index + 1, 'summary')
    # These old workflows did not isolate executions. The name makes no date claim.
    if root.name == 'runs' and parts[0] == '0_dataset_visualizations':
        if len(parts) < 2 or not parts[1].startswith('run_'):
            parts.insert(1, 'run_legacy')
    if root.name == 'runs' and parts[0] in {'1_clip_zero_shot', '2_tpt_classification'}:
        index = 2 if len(parts) > 1 and parts[1].startswith('idea_') else 1
        if len(parts) > index and not (parts[index].startswith('run_') and not parts[index].endswith('.log')):
            parts.insert(index, 'run_legacy')
    # Old CE probe tasks encoded the seed in a flat directory name.
    for i, part in enumerate(parts):
        match = re.search(r'__seed_(\d+)(?=__|$)', part)
        if match:
            parts[i] = part[:match.start()] + part[match.end():]
            parts.insert(i + 1, 'seed_' + match.group(1))
            break
    parts = ['shared_probes' if x == 'probe_cache' else x for x in parts]
    if 'dataset_results' in parts:
        i = parts.index('dataset_results')
        parts[i:i + 1] = ['summary', 'by_dataset']
    for i, part in enumerate(parts[:-1]):
        if not re.fullmatch(r'seed_\d+', part):
            continue
        following = parts[i + 1]
        if following == 'summary':
            parts[i:i + 2] = ['summary', 'by_seed', part]
        elif following.startswith('n_'):
            # Dataset/n/(optional model/lr)/seed.
            task_end = i + 2
            if len(parts) > task_end and '__lr_' in parts[task_end]:
                task_end += 1
            parts[i:task_end] = parts[i + 1:task_end] + [part]
        elif '__' in following and not following.startswith('seed_'):
            parts[i:i + 2] = [following, part]
        elif parts[0] in {'11_tpt_prompt_svd', '12_tpt_prompt_matrix',
                          '8_tpt_prompt_svd', '9_tpt_prompt_matrix'} and following.endswith(('.csv', '.json', '.md')):
            parts[i:i + 1] = ['summary', 'by_seed', part, 'incremental']
        break
    # Stable names for all figure bundles.
    for i, part in enumerate(list(parts)):
        if part == 'plot_bundle':
            parts[i] = 'plots'
        elif part == 'rank_plots':
            parts[i] = 'plots'
        elif part == 'lr_steps_plots':
            parts[i:i + 1] = ['plots', 'lr_steps']
        elif part == 'token_vectors' and (i == 0 or parts[i - 1] != 'predictions'):
            parts.insert(i, 'predictions')
            break
    return root.joinpath(*parts)


def make_plan(roots, exclude=()):
    inventory = sorted(p for root in roots for p in root.rglob('*') if p.is_file()
                       and not any(p.is_relative_to(ignored) for ignored in exclude))
    # Discover complete bundles, including arbitrary user-chosen redraw folders.
    bundles = {p.parent for p in inventory if p.suffix == '.py' and 'plot' in p.name}
    bundles |= {p.parent.parent for p in inventory if p.suffix.lower() in {'.png', '.pdf'}
                and p.parent.name in {'png', 'pdf'}}
    directory_map, entries = {}, []
    for source in inventory:
        root = next(r for r in roots if source.is_relative_to(r))
        destination = identity_path(source, root)
        for directory in [source.parent, *source.parents]:
            if not directory.is_relative_to(root) or directory == root:
                break
            directory_map[directory] = identity_path(directory, root)
        bundle = next((p for p in [source.parent, *source.parents] if p in bundles), None)
        if bundle is not None:
            target_bundle = identity_path(bundle, root)
            if 'plots' not in target_bundle.relative_to(root).parts and '.plot_history' not in target_bundle.parts:
                target_bundle = target_bundle / 'plots'
            directory_map[bundle] = target_bundle
            destination = target_bundle / source.relative_to(bundle)
        elif source.suffix.lower() in {'.png', '.pdf'}:
            raise ValueError(f'Unrecognized figure location: {source}')
        elif not any(p.startswith('.') for p in source.relative_to(root).parts):
            if source.suffix == '.gz' and 'metadata' not in destination.parts:
                destination = destination.parent / 'metadata' / 'backups' / destination.name
            else:
                destination = artifact_path(destination)
        entries.append({'source': str(source), 'destination': str(destination),
                        'bytes': source.stat().st_size, 'sha256_before': sha256(source)})
    # Resolve directory references after the whole inventory, so a nested image
    # group cannot reset its enclosing portable bundle's new location.
    for directory in list(directory_map):
        bundle = next((p for p in [directory, *directory.parents] if p in bundles), None)
        if bundle is not None:
            root = next(r for r in roots if directory.is_relative_to(r))
            target = identity_path(bundle, root)
            if 'plots' not in target.relative_to(root).parts and '.plot_history' not in target.parts:
                target /= 'plots'
            directory_map[directory] = target / directory.relative_to(bundle)
    destinations = [e['destination'] for e in entries]
    duplicates = [p for p, n in Counter(destinations).items() if n > 1]
    occupied = [e['destination'] for e in entries
                if e['source'] != e['destination'] and Path(e['destination']).exists()]
    if duplicates or occupied:
        raise FileExistsError(f'Output collisions: {duplicates + occupied}')
    return entries, directory_map


def rewrite_text(source, destination, text, mapping, directories):
    """Rewrite only known output references; leave numbers and inputs untouched."""
    if len(text) > 2_000_000 and not any(token in text for token in ('runs/', 'smoke_test/outputs/')):
        return text

    def path_value(value):
        if not isinstance(value, str) or not value or '\n' in value:
            return value
        if len(value) > 4096:
            return value
        raw = Path(value)
        candidates = [raw] if raw.is_absolute() else [source.parent / raw, ROOT / raw]
        for old in candidates:
            old = Path(os.path.normpath(old))
            new = mapping.get(old, directories.get(old))
            if new is None:
                continue
            if new == old and (raw.is_absolute() or destination.parent == source.parent):
                continue
            if raw.is_absolute():
                return str(new)
            if str(value).startswith(('runs/', 'smoke_test/outputs/')):
                return str(new.relative_to(ROOT))
            return os.path.relpath(new, destination.parent)
        return value

    def walk(obj):
        if isinstance(obj, dict):
            return {key: walk(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [walk(value) for value in obj]
        return path_value(obj)

    # Keeping lexical numeric values also preserves CSV formatting and JSON float
    # spellings. JSON replacements operate on string tokens only.
    if source.suffix == '.json':
        json.loads(text)  # Fail before moving anything if a saved JSON is corrupt.
        return re.sub(r'"(?:[^"\\]|\\.)*"',
                      lambda m: json.dumps(path_value(json.loads(m.group())), ensure_ascii=False)
                      if path_value(json.loads(m.group())) != json.loads(m.group()) else m.group(), text)
    if source.suffix in {'.yaml', '.yml'}:
        parsed = yaml.safe_load(text)
        updated = walk(parsed)
        return text if updated == parsed else yaml.safe_dump(updated, sort_keys=False, allow_unicode=True)
    if source.suffix == '.md':
        # Moving a report into reports/ also changes the base of relative links.
        text = re.sub(r'\]\(([^)]+)\)', lambda m: '](' + path_value(m.group(1)) + ')', text)
    # Most numeric tables contain no output references at all.
    if not any(token in text for token in (str(ROOT), 'runs/', 'smoke_test/outputs/')):
        return text
    # Human-readable links and CSV path columns, longest exact path first.
    for old, new in sorted({**directories, **mapping}.items(), key=lambda x: len(str(x[0])), reverse=True):
        if old != new:
            text = text.replace(str(old), str(new))
            if old.is_relative_to(ROOT) and new.is_relative_to(ROOT):
                text = text.replace(str(old.relative_to(ROOT)), str(new.relative_to(ROOT)))
    return text


def migrate(roots, *, apply=False, report=None, exclude=()):
    roots = [Path(r).resolve() for r in roots]
    exclude = [Path(p).resolve() for p in exclude]
    entries, directories = make_plan(roots, exclude)
    mapping = {Path(e['source']): Path(e['destination']) for e in entries}
    changes = {}
    relocated = any(old != new for old, new in mapping.items()) or any(old != new for old, new in directories.items())
    for entry in entries:
        if not relocated:
            break
        source, destination = Path(entry['source']), Path(entry['destination'])
        # Historical audit manifests are immutable evidence of earlier migrations.
        if (source.suffix not in TEXT_SUFFIXES or 'original_references' in source.parts or 'migration_report' in source.name
                or source.name in {'migration_report.json', 'deferred_migration.json', 'audit_checks.json', 'delta_direction_audit.json'}):
            continue
        old = source.read_text(encoding='utf-8')
        new = rewrite_text(source, destination, old, mapping, directories)
        if new != old:
            changes[source] = new.encode('utf-8')
            entry['references_updated'] = True
    if apply:
        if changes and report is None:
            raise ValueError('--report is required when applying reference changes')
        # Validate the full inventory before the first mutation.
        for entry in entries:
            if sha256(Path(entry['source'])) != entry['sha256_before']:
                raise RuntimeError(f"File changed since inventory: {entry['source']}")
        for entry in entries:
            source, destination = Path(entry['source']), Path(entry['destination'])
            if sha256(source) != entry['sha256_before']:
                raise RuntimeError(f'File changed since inventory: {source}')
            if source != destination:
                source.rename(writable(destination))
            if source in changes:
                # Original text is retained byte-for-byte for provenance/reversal.
                backup = Path(report).parent / 'original_references' / source.relative_to(ROOT)
                writable(backup).write_bytes(destination.read_bytes())
                destination.write_bytes(changes[source])
            entry['sha256_after'] = sha256(destination)
            if source not in changes and entry['sha256_after'] != entry['sha256_before']:
                raise RuntimeError(f'Content mismatch: {destination}')
        for root in roots:
            for directory in sorted((p for p in root.rglob('*') if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                if any(directory.is_relative_to(ignored) for ignored in exclude):
                    continue
                if not any(directory.iterdir()):
                    directory.rmdir()
    result = {'status': 'applied' if apply else 'plan', 'timestamp': datetime.now().astimezone().isoformat(),
              'files': len(entries), 'moved': sum(e['source'] != e['destination'] for e in entries),
              'reference_files_updated': len(changes), 'bytes': sum(e['bytes'] for e in entries),
              'excluded_roots': [str(p) for p in exclude], 'entries': entries}
    if report:
        writable(report).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots', nargs='+', type=Path, default=[ROOT / 'runs', ROOT / 'smoke_test/outputs'])
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--exclude', nargs='*', type=Path, default=[], help='Active executions to migrate after all writers exit')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.apply and any(args.report.resolve().is_relative_to(r.resolve()) for r in args.roots):
        parser.error('Keep the migration report outside the migrated roots, then archive it under metadata/.')
    result = migrate(args.roots, apply=args.apply, report=args.report, exclude=args.exclude)
    print(json.dumps({k: v for k, v in result.items() if k != 'entries'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
