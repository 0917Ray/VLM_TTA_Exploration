#!/usr/bin/env python3
"""Rebuild saved Delta Energy/Entropy, tables and figures without model inference."""
from __future__ import annotations

from output_summaries import partition_summaries
from overall_progress import OverallProgress
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts, read_artifact


import argparse
from datetime import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import tarfile

from tqdm import tqdm
import yaml

evaluation = importlib.import_module('12_evaluate_delta_energy_and_entropy')
shared = evaluation.shared
plots = evaluation.plots


def correct_records(records, legacy_positive_ec=False, metrics=None):
    """Derive Delta from energies so rerunning is safe; repair legacy Ec only once."""
    if metrics is None:
        metrics = [m for m, key in (('energy', 'E0'), ('entropy', 'H0'))
                   if records and key in records[0]['zero_shot']]
    for record in records:
        for stage in ('zero_shot', 'tpt'):
            measured = record[stage]
            for metric in metrics:
                prefix = 'E' if metric == 'energy' else 'H'
                if not all(prefix + suffix in measured for suffix in ('0', '1', 'c')):
                    raise ValueError(f'Missing saved {metric} values; rerun evaluation with this metric enabled')
                if metric == 'energy' and legacy_positive_ec:
                    measured['Ec'] = [-value for value in measured['Ec']]
                    measured['E1'] = -measured['E1']
                measured['delta_' + metric] = measured[prefix + '1'] - measured[prefix + '0']
                if not math.isfinite(measured['delta_' + metric]):
                    raise ValueError(f'Non-finite saved {metric}')
                if not math.isclose(measured[prefix + '1'], statistics.mean(measured[prefix + 'c']), abs_tol=1e-12):
                    raise ValueError(f'Saved {prefix}1 does not match {prefix}c')
    return records


def update_plot_config(path):
    config = plots.load_config(path)
    if config['text']['ylabel'] == 'Delta Energy':
        config['text']['ylabel'] = plots.DEFAULTS['text']['ylabels']['energy']
    text = json.dumps(config, indent=2, ensure_ascii=False) if path.suffix == '.json' else yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    shared.atomic_write_text(path, text + '\n')


_NESTED_REBUILD = False


def rebuild_run(run, *, identity_fields=(), summary_writer=None):
    config_path = read_artifact(run / 'resolved_config.yaml')
    config = yaml.safe_load(config_path.read_text())
    definition = config.get('energy_definition')
    legacy_positive_ec = bool(definition and definition['Ec'].startswith('+'))
    if definition and definition['Ec'] not in (evaluation.DEFINITION['Ec'], '+' + evaluation.DEFINITION['Ec'][1:]):
        raise ValueError(f'Unsupported Ec definition in {run}')
    if 'entropy_definition' in config and config['entropy_definition'] != evaluation.ENTROPY_DEFINITION:
        raise ValueError(f'Unsupported Entropy definition in {run}')
    task_files = sorted(p for p in run.rglob('task_config.json') if not any(x in {'plots', 'original_references', '.plot_history'} for x in p.relative_to(run).parts))
    all_rows, seed_rows, audit = [], {}, []
    figures = []
    expected_rows = 0
    if _NESTED_REBUILD:
        task_progress = tqdm(
            task_files,
            desc=f"Rebuild {run.name}",
            unit="task",
            position=1,
            leave=False,
            disable=not (sys.stderr.isatty() and len(task_files) > 1),
        )
        task_overall = None
    else:
        task_progress = task_files
        task_overall = OverallProgress(len(task_files), desc=f"Rebuild {run.name}", unit="tasks")
        task_overall.__enter__()
    try:
        for task_file in task_progress:
            if task_overall is not None:
                task_overall.start_subtask()
            try:
                task = artifact_scope(task_file.parent)
                spec = json.loads(task_file.read_text())
                metrics = spec['args'].get('metrics', config.get('metrics', ['energy']))
                expected_rows += 24 * len(metrics)
                basename = 'sample_metrics'
                if not any(read_artifact(task / (basename + ext)).is_file() for ext in ('.json', '.jsonl')):
                    basename = 'sample_energy'  # Explicit compatibility with saved Energy-only experiments.
                source = read_artifact(task / (basename + '.json'))
                jsonl = read_artifact(task / (basename + '.jsonl'))
                if not source.is_file() and not jsonl.is_file():
                    continue
                records = json.loads(source.read_text()) if source.is_file() else [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
                if not records:
                    continue
                correct_records(records, legacy_positive_ec, metrics)
                if source.is_file():
                    shared.atomic_write_json(source, records)
                    flat = [{**{k: v for k, v in r.items() if k not in ('zero_shot', 'tpt')},
                             **{f'{stage}_{k}': v for stage in ('zero_shot', 'tpt') for k, v in r[stage].items()}}
                            for r in records]
                    shared.write_csv(source.with_suffix('.csv'), flat)
                if jsonl.is_file():
                    shared.atomic_write_text(jsonl, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in records))
                if 'energy' in metrics:
                    spec['energy_definition'] = evaluation.DEFINITION
                if 'entropy' in metrics:
                    spec['entropy_definition'] = evaluation.ENTROPY_DEFINITION
                shared.atomic_write_json(task_file, spec)
                completed = read_artifact(task / 'COMPLETED.json').is_file()
                if completed:
                    identity = {k: spec[k] for k in ('model', 'dataset', 'seed', 'learning_rate')}
                    identity.update(tau=spec['args']['tau'], n=spec['args']['n'])
                    identity.update({key: spec[key] for key in identity_fields})
                    rows = [{**identity, **row} for row in evaluation.summarize(records, metrics)]
                    evaluation.write_tables(task, 'results', rows)
                    seed_rows.setdefault(spec['seed'], []).extend(rows)
                    all_rows.extend(rows)
                    plot_config = artifact_path(task / 'plots/plot_config.json')
                    if plot_config.is_file():
                        update_plot_config(plot_config)
                        shutil.copy2(artifact_path(task / 'results.csv'), artifact_path(artifact_scope(plot_config.parent) / 'chart_data.csv'))
                        shutil.copy2(Path(plots.__file__), plot_config.parent / 'plot_delta_energy_and_entropy.py')
                        figures.extend(plots.generate_plots(plot_config))
                audit.append({'task': str(task), 'samples': len(records), 'completed': completed,
                              'metrics': metrics, 'delta_definitions': {m: 'E1 - E0' if m == 'energy' else 'H1 - H0' for m in metrics}})
            finally:
                if task_overall is not None:
                    task_overall.advance(1, finish_active=1)
    finally:
        if task_overall is not None:
            task_overall.close()
    complete = read_artifact(run / 'COMPLETED.json').is_file()
    if complete:
        if len(seed_rows) != len(config['seeds']) or len(all_rows) != expected_rows:
            raise ValueError(f'Incomplete task set in completed run: {run}')
    if summary_writer is not None or config.get('output_layout') in {'dataset/seed/n', 'dataset/n/model_lr/seed/categories_v1'}:
        (summary_writer or evaluation.write_summaries)(run, all_rows, config['seeds'], complete=complete)
    else:  # Older runs retain their original layout.
        for seed, rows in seed_rows.items():
            evaluation.write_tables(run / 'summary/by_seed' / f'seed_{seed}', 'results', rows)
        if complete:
            evaluation.write_tables(run / 'summary', 'results', all_rows)
            evaluation.write_tables(run / 'summary', 'average_results', evaluation.average_seeds(all_rows, config['seeds']))
    for path in (read_artifact(run / 'plot_config.yaml'),):
        if path.is_file():
            update_plot_config(path)
    if definition:
        config['energy_definition'] = evaluation.DEFINITION
    event = {'timestamp': datetime.now().astimezone().isoformat(),
             'delta_definitions': {'energy': 'E1 - E0', 'entropy': 'H1 - H0'},
             'summary_quantities': ['delta', '0', '1'],
             'legacy_positive_Ec_corrected': legacy_positive_ec,
             'source_sha256': {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                               for path in (__file__, evaluation.__file__, plots.__file__)}}
    config.setdefault('postprocessing', []).append(event)
    shared.atomic_write_text(config_path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    report = {**event, 'run': str(run), 'tasks': audit, 'figure_files': len(figures),
              'status': 'complete' if complete else 'partial'}
    shared.atomic_write_json(artifact_path(run / 'delta_energy_and_entropy_rebuild.json'), report)
    if (artifact_path(run / 'audit_checks.json')).is_file():
        shared.atomic_write_json(artifact_path(run / 'audit_checks.json'), audit)
    partition_summaries(run)
    return report


def main(*, rebuilder=None, backup_root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, nargs='+', required=True)
    parser.add_argument('--backup-root', type=Path, default=backup_root or evaluation.ROOT / 'smoke_test/outputs/12_delta_energy_and_entropy_backups')
    args = parser.parse_args()
    runs = list(dict.fromkeys(path.resolve() for path in args.run_dir))
    for run in runs:
        if not read_artifact(run / 'resolved_config.yaml').is_file():
            parser.error(f'Missing resolved_config.yaml in {run}')
    backup = args.backup_root.resolve() / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')) / 'metadata/backups'
    backup.mkdir(parents=True)
    global _NESTED_REBUILD
    with OverallProgress(len(runs), desc="Overall rebuild", unit="runs") as overall:
        prev_nested = _NESTED_REBUILD
        _NESTED_REBUILD = overall.active
        try:
            for index, run in enumerate(runs):
                overall.start_subtask()
                archive = backup / f'{index:02d}_{run.name}.tar.gz'
                try:
                    with tarfile.open(archive, 'w:gz') as stream:
                        stream.add(run, arcname=run.name)
                    overall.write(f'[INFO] Backup: {archive}')
                    report = (rebuilder or rebuild_run)(run)
                except BaseException:
                    overall.advance(1, failed=1, finish_active=1)
                    raise
                overall.write(f"[SUCCESS] {run}: {len(report['tasks'])} tasks, {report['figure_files']} figures ({report['status']})")
                overall.advance(1, finish_active=1)
        finally:
            _NESTED_REBUILD = prev_nested


if __name__ == '__main__':
    main()
