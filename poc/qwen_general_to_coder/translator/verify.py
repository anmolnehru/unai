#!/usr/bin/env python3
"""CPU verification of saved fit artifacts and held-out losses, no generation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from poc.qwen_general_to_coder.translator.data import digest
from poc.qwen_general_to_coder.translator.regression import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    a = p.parse_args()
    report = json.loads((a.run / 'report.json').read_text())
    if report['status'] != 'completed':
        raise ValueError('Training has not completed')
    for split in ('train', 'validation'):
        rows = [json.loads(line) for line in (a.run / (split + '.jsonl')).read_text().splitlines()]
        if digest(rows) != report['data'][split + '_sha256']:
            raise ValueError('Corpus digest mismatch: ' + split)
    with np.load(a.run / 'train-moments.npz', allow_pickle=False) as f:
        train = {key: int(f[key]) if key == 'count' else f[key] for key in f.files}
    with np.load(a.run / 'validation-moments.npz', allow_pickle=False) as f:
        validation = {key: int(f[key]) if key == 'count' else f[key] for key in f.files}
    direct = metrics(validation)
    if not np.isclose(direct['mse'], report['validation_direct_reuse']['mse'], rtol=1e-8):
        raise ValueError('Direct-reuse loss mismatch')
    mean = train['sy'] / train['count']
    constant = metrics(validation, np.zeros_like(train['xy']), mean)
    checkpoints = []
    for c in report['checkpoints']:
        path = a.run / c['weights_file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != c['weights_sha256']:
            raise ValueError('Weight digest mismatch')
        with np.load(path, allow_pickle=False) as f:
            w, b = f['weights'], f['bias']
        if list(w.shape) != report['method']['weight_shape'] or list(b.shape) != report['method']['bias_shape']:
            raise ValueError('Wrong artifact dimensions')
        if not np.isfinite(w).all() or not np.isfinite(b).all():
            raise ValueError('Non-finite weights')
        actual = metrics(validation, w.reshape(-1, 64, 64), b.reshape(-1, 64))
        if not np.isclose(actual['mse'], c['validation']['mse'], rtol=1e-5, atol=1e-7):
            raise ValueError('Reloaded-artifact loss mismatch')
        checkpoints.append({'training_prefixes': c['training_prefixes'], 'reloaded_validation_mse': actual['mse']})
    final = checkpoints[-1]['reloaded_validation_mse']
    result = {'schema': 'unai.paired-kv-artifact-verification/v1', 'artifacts_verified': True,
              'train_paired_positions': train['count'], 'validation_paired_positions': validation['count'],
              'direct_reuse_validation_mse': direct['mse'],
              'training_target_mean_only_validation_mse': constant['mse'],
              'final_translator_validation_mse': final,
              'reduction_vs_training_target_mean_only': 1 - final / constant['mse'],
              'checkpoints': checkpoints,
              'note': 'Mean-only uses final training target means, with no source signal. No follow-up answers evaluated.'}
    (a.run / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
