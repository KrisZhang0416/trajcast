#!/usr/bin/env python3
"""Compare fresh-start quartz fine-tuning learning rates on an allocated GPU."""
import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys

import yaml


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def read_metrics(path):
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    for line in path.read_text(errors='replace').splitlines():
        try:
            row = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(row, dict) and isinstance(row.get('val'), dict):
            rows.append(row)
    return rows


def compact_result(candidate_id, metrics_path, complete_path, status, returncode=None, log_path=None):
    rows = read_metrics(metrics_path)
    by_epoch = {int(row['epoch']): row for row in rows if 'epoch' in row}
    checkpoints = {}
    for epoch in (0, 5, 10, 20):
        if epoch in by_epoch:
            row = by_epoch[epoch]
            checkpoints[str(epoch)] = {
                'train_normalized_mse': row.get('train_normalized_mse'),
                'validation_normalized_mse': row['val'].get('normalized_mse'),
                'displacement_mae_A': row['val'].get('displacement_mae_A'),
                'velocity_mae_A_per_fs': row['val'].get('velocity_mae_A_per_fs'),
                'learning_rates': row.get('learning_rates'),
            }
    complete = json.loads(Path(complete_path).read_text()) if Path(complete_path).exists() else None
    best = min((row for row in rows if row.get('epoch', 0) > 0),
               key=lambda row: row['val'].get('normalized_mse', float('inf')), default=None)
    return {
        'candidate': candidate_id,
        'status': status,
        'returncode': returncode,
        'completed_epochs': complete.get('completed_epochs') if complete else (max(by_epoch) if by_epoch else None),
        'stop_reason': complete.get('stop_reason') if complete else None,
        'best_epoch': best.get('epoch') if best else None,
        'best_validation_normalized_mse': best['val'].get('normalized_mse') if best else None,
        'checkpoints': checkpoints,
        'metrics': str(metrics_path),
        'training_complete': str(complete_path),
        'log': str(log_path) if log_path else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--fraction', choices=('full', 'half'), required=True)
    args = parser.parse_args()

    study = json.loads(args.study.read_text())
    root = Path(study['root'])
    source = Path(study['code_source'])
    plan = Path(study['plan'])
    base_config = yaml.safe_load(Path(study['base_config']).read_text())
    fraction = args.fraction
    attempt_dir = study.get('attempt_dir', 'attempt1')
    out_root = root / attempt_dir / 'seed42' / fraction
    out_root.mkdir(parents=True, exist_ok=True)

    existing = study['current_candidate']['runs'][fraction]
    old_metrics = Path(existing['output']) / fraction / 'metrics.jsonl'
    old_complete = Path(existing['output']) / fraction / 'training_complete.json'
    existing_row = compact_result('current_1e-4_1e-3_existing', old_metrics, old_complete,
                                  'paused_existing_run', log_path=Path(existing['output']) / f'{fraction}.log')
    summary = {
        'created_at': dt.datetime.now(dt.timezone.utc).isoformat(),
        'seed': 42,
        'fraction': fraction,
        'source_epoch': 1000,
        'source_tau': 0,
        'pilot_epochs': study['pilot_epochs'],
        'fixed_batch_size': study['batch_size'],
        'existing_current_candidate': existing_row,
        'new_candidates': [],
    }
    atomic_json(out_root / 'lr_sweep_progress.json', summary)

    for candidate in study['candidates']:
        candidate_id = candidate['id']
        candidate_out = out_root / candidate_id
        result_file = candidate_out / 'lr_sweep_result.json'
        if result_file.exists():
            row = json.loads(result_file.read_text())
            summary['new_candidates'].append(row)
            atomic_json(out_root / 'lr_sweep_progress.json', summary)
            continue
        if candidate_out.exists() and any(candidate_out.iterdir()):
            raise RuntimeError(f'Candidate output already exists without a result record: {candidate_out}')
        candidate_out.mkdir(parents=True, exist_ok=True)

        options = dict(base_config)
        backbone_lr = float(candidate['backbone_lr'])
        head_lr = float(candidate['md_head_lr'])
        options.update({
            'max_epochs': int(study['pilot_epochs']),
            'batch_size': int(study['batch_size']),
            'validation_batch_size': int(study['batch_size']),
            'num_workers': 2,
            'early_stopping_enabled': False,
            'differential_learning_rates': True,
            'learning_rate': max(backbone_lr, head_lr),
            'backbone_learning_rate': backbone_lr,
            'md_head_learning_rate': head_lr,
            'backbone_min_lr': backbone_lr / 100.0,
            'md_head_min_lr': head_lr / 100.0,
            'batch_protocol': 'measured-throughput-v1',
        })
        config_path = root / 'configs' / f'{candidate_id}_{fraction}.yaml'
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_temp = config_path.with_suffix('.yaml.tmp')
        config_temp.write_text(yaml.safe_dump(options, sort_keys=False))
        config_temp.replace(config_path)
        log_path = root / 'logs' / attempt_dir / fraction / f'{candidate_id}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, '-u', '-m', 'trajcast.finetuning.train_paper',
            '--plan', str(plan), '--config', str(config_path),
            '--seed', '42', '--mode', 'finetune', '--fraction', fraction,
            '--output', str(candidate_out), '--device', 'cuda',
        ]
        with log_path.open('w') as log:
            process = subprocess.run(command, cwd=source, stdout=log,
                                     stderr=subprocess.STDOUT, check=False)
        row = compact_result(candidate_id, candidate_out / 'metrics.jsonl',
                             candidate_out / 'training_complete.json',
                             'completed' if process.returncode == 0 else 'failed',
                             returncode=process.returncode, log_path=log_path)
        atomic_json(result_file, row)
        summary['new_candidates'].append(row)
        atomic_json(out_root / 'lr_sweep_progress.json', summary)
        print(json.dumps(row), flush=True)

    atomic_json(out_root / 'lr_sweep_summary.json', summary)
    print(json.dumps({'fraction': fraction, 'summary': str(out_root / 'lr_sweep_summary.json'),
                      'existing_candidate_epoch100': existing_row['checkpoints'].get('100'),
                      'candidate_count': len(summary['new_candidates'])}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
