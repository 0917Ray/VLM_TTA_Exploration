"""Partition saved summary rows by comparable parameter combinations.

This module selects existing records/statistics. It never recomputes measurements
or averages, and never promotes an incomplete run to complete.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

from artifact_paths import artifact_path, artifact_scope, task_artifacts, writable

DIMENSIONS = ('method', 'model', 'dataset', 'learning_rate', 'tta_steps', 'prompt_init',
              'only_origin', 'selection_key', 'selection_mode', 'selection_value',
              'selection_fraction', 'selection_count', 'selection_criterion', 'matrix_scope',
              'full_prompt_class_index', 'precision', 'n', 'tau', 'loss_function', 'lambda_weight',
              'mask_p', 'bin_size')


def export_rows(path, rows):
    """Keep JSON/CSV/Markdown as exports of exactly the same canonical records."""
    writable(path.with_suffix('.json')).write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with writable(path.with_suffix('.csv')).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()} for row in rows)
    def display(value):
        return 'n/a' if value is None else str(value).replace('|', '\\|').replace('\n', ' ')
    table = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join('---' for _ in columns) + ' |']
    table += ['| ' + ' | '.join(display(row.get(k)) for k in columns) + ' |' for row in rows]
    writable(path.with_suffix('.md')).write_text('\n'.join(table) + '\n')


def partition_summaries(run):
    """Publish combination-local views of saved execution summary tables."""
    run = Path(run)
    source = artifact_path(run / 'summary/results.json')
    if not source.is_file():
        source = artifact_path(run / 'summary/pooled_target_summary.json')
    if not source.is_file():
        return []
    records = json.loads(source.read_text())
    if not isinstance(records, list) or not records:
        return []
    groups = {}
    for row in records:
        identity = {k: row[k] for k in DIMENSIONS if k in row}
        groups.setdefault(json.dumps(identity, sort_keys=True), (identity, []))[1].append(row)
    tasks = []
    for name in ('task_config.json', 'task_result.json', 'task_launch_config.json'):
        for path in task_artifacts(run, name):
            spec = json.loads(path.read_text())
            spec = {**spec.get('args', {}), **spec, **spec.get('selection', {})}
            spec.setdefault('model', spec.get('model_name'))
            spec.setdefault('dataset', spec.get('dataset_name'))
            tasks.append((artifact_scope(path.parent).parent, spec))
    source_tables = []
    for table in sorted(source.parent.glob('*.json')):
        rows = json.loads(table.read_text())
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and 'model' in rows[0] and 'dataset' in rows[0]:
            source_tables.append((table, rows))
    outputs = []
    for signature, (identity, rows) in groups.items():
        matching = {scope for scope, spec in tasks
                    if all(spec[k] == value for k, value in identity.items() if k in spec)
                    and spec.get('model') == identity.get('model') and spec.get('dataset') == identity.get('dataset')}
        if len(matching) == 1:
            combination = matching.pop()
        else:
            label = re.sub(r'[^A-Za-z0-9_.-]+', '-', f"{identity.get('model', 'model')}__{identity.get('dataset', 'data')}")
            combination = run / f'task_{label}__{hashlib.sha256(signature.encode()).hexdigest()[:12]}'
        summary = combination / 'summary'
        export_rows(summary / 'metrics/results', rows)
        for table, table_rows in source_tables:
            if table == source:
                continue
            # A table must expose every dimension that differentiates groups;
            # otherwise retaining it here could imply an incompatible aggregate.
            differentiating = {key for key in identity
                               if len({json.dumps(g[0].get(key), sort_keys=True) for g in groups.values()}) > 1}
            selected = [r for r in table_rows if differentiating <= r.keys()
                        and all(r[k] == v for k, v in identity.items() if k in r)]
            if selected:
                export_rows(summary / 'metrics' / table.stem, selected)
        metadata = {'parameters': identity, 'source_summary': str(source.resolve()),
                    'seed_ids': sorted({r['seed'] for r in rows if 'seed' in r}),
                    'operation': 'partition_saved_rows_without_recalculation',
                    'completion': 'inherited_from_source_run; this index is not a completion marker',
                    'statistics': 'Original definitions and null uncertainties retained; consult source tables/reports.'}
        writable(combination / 'metadata/combination.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
        outputs.append(combination)
    return outputs
