#!/usr/bin/env python3
"""Rebuild experiment 16 statistics and plots while preserving selection/loss/lambda identities."""
from functools import partial
from importlib import import_module
import json

from artifact_paths import artifact_path, artifact_scope, task_artifacts
from output_summaries import partition_summaries
import yaml

experiment = import_module('13_evaluate_tpt_loss_functions')
rebuild = import_module('12_rebuild_delta_energy_and_entropy')


def rebuild_run(run):
    task_files = task_artifacts(run, 'task_config.json')
    specs = [json.loads(p.read_text()) for p in task_files]
    identity_fields = tuple(k for k in experiment.IDENTITY_FIELDS if specs and all(k in s for s in specs)) or (
        'loss_function', 'lambda_weight')
    summary_writer = partial(experiment.base.write_summaries,
                             averager=partial(experiment.base.average_seeds, extra_keys=identity_fields))
    report = rebuild.rebuild_run(run, identity_fields=identity_fields, summary_writer=summary_writer)
    results = []
    for task_file in task_artifacts(run, 'task_config.json'):
        task = artifact_scope(task_file.parent)
        completed = artifact_path(task / 'COMPLETED.json')
        source = artifact_path(task / 'sample_metrics.json')
        if completed.is_file() and source.is_file():
            result = json.loads(completed.read_text())
            records = json.loads(source.read_text())
            experiment.write_task_accuracy(task, records, result)
            results.append(result)
    config = yaml.safe_load(artifact_path(run / 'resolved_config.yaml').read_text())
    if results:
        experiment.write_accuracy_summaries(
            run, results, config['seeds'],
            complete=(report['status'] == 'complete'),
            planned_total=len(specs),
        )
    if report['status'] == 'complete':
        partition_summaries(run)
        if config.get('plot', {}).get('enabled', False):
            files = experiment.write_accuracy_plots(run)
            report['accuracy_figure_files'] = len(files)
            report['figure_files'] += len(files)
            experiment.shared.atomic_write_json(artifact_path(run / 'delta_energy_and_entropy_rebuild.json'), report)
    return report


if __name__ == '__main__':
    rebuild.main(rebuilder=rebuild_run,
                 backup_root=experiment.ROOT / 'smoke_test/outputs/13_tpt_loss_functions_backups')
