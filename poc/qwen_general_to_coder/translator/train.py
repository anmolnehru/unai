#!/usr/bin/env python3
"""Fit paired-KV translators, with no generated responses or follow-up questions."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from poc.qwen_cross_model.cache import (
    _tokens, _prefill, cache_layout, compatibility_mismatches, load_stack, model_signature,
)
from poc.qwen_cross_model.run import normalized_config
from poc.qwen_general_to_coder.baseline import MODELS, compact_signature
from poc.qwen_general_to_coder.translator.data import corpus, digest
from poc.qwen_general_to_coder.translator.regression import fit, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir', type=Path, required=True)
    p.add_argument('--target-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--train-count', type=int, default=1000)
    p.add_argument('--validation-count', type=int, default=100)
    p.add_argument('--seed', type=int, default=20261206)
    p.add_argument('--max-tokens', type=int, default=512)
    p.add_argument('--sample-positions', type=int, default=128)
    p.add_argument('--checkpoints', type=int, nargs='+', default=[50, 200, 1000])
    a = p.parse_args()
    if min(a.train_count, a.validation_count, a.max_tokens, a.sample_positions) < 2:
        p.error('Counts, token limit, and sampled positions must be at least 2')
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        p.error('Use a new empty output directory to preserve earlier runs')
    a.out_dir.mkdir(parents=True, exist_ok=True)
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    source, st, sc = load_stack(str(a.source_dir))
    target, tt, tc = load_stack(str(a.target_dir))
    sn, source_changes = normalized_config(sc)
    tn, target_changes = normalized_config(tc)
    original_source_template = st.chat_template
    st.chat_template = tt.chat_template
    ss, ts = model_signature(source, st, sn), model_signature(target, tt, tn)
    mismatches = compatibility_mismatches(ss, ts)
    if mismatches:
        raise ValueError('Incompatible pair: ' + ', '.join(mismatches))
    baseline = json.loads((ROOT / 'poc/qwen_general_to_coder/results/direct-reuse/report.json').read_text())
    for role, signature in [('source', ss), ('target', ts)]:
        if signature['checkpoint_sha256'] != baseline[role + '_signature']['checkpoint_sha256']:
            raise ValueError(f'{role} weights differ from frozen baseline')
    layers, heads = sn['num_hidden_layers'], sn['num_key_value_heads']
    dim = sn['hidden_size'] // sn['num_attention_heads']
    maps = layers * 2 * heads
    train, validation = corpus('train', a.train_count, a.seed), corpus('validation', a.validation_count, a.seed)
    encoded = {}
    lengths = {}
    for split, examples in [('train', train), ('validation', validation)]:
        sequences = []
        for example in examples:
            s = _tokens(st, example['messages'], False)
            if s != _tokens(tt, example['messages'], False):
                raise ValueError('Token sequences differ: ' + example['id'])
            sequences.append(s[:a.max_tokens])
        encoded[split] = sequences
        lens = [len(tokens) for tokens in sequences]
        lengths[split] = {'total': sum(lens), 'min': min(lens), 'max': max(lens), 'mean': sum(lens) / len(lens)}
        with (a.out_dir / (split + '.jsonl')).open('w') as f:
            for example in examples:
                f.write(json.dumps(example) + '\n')
    token_sets = [{tuple(t) for t in encoded[split]} for split in ('train', 'validation')]
    if token_sets[0] & token_sets[1]:
        raise ValueError('Training/validation prefix overlap')
    report = {
        'schema': 'unai.paired-kv-regression/v1', 'started_at': datetime.now(timezone.utc).isoformat(),
        'status': 'running', 'models': MODELS, 'source_path': str(a.source_dir.resolve()), 'target_path': str(a.target_dir.resolve()),
        'source_signature': compact_signature(ss), 'target_signature': compact_signature(ts),
        'normalization': {'source_config': source_changes, 'target_config': target_changes,
                          'source_original_template': original_source_template, 'shared_template': tt.chat_template},
        'data': {'generator': 'translator/data.py', 'seed': a.seed, 'train_count': a.train_count,
                 'validation_count': a.validation_count, 'train_sha256': digest(train), 'validation_sha256': digest(validation),
                 'token_lengths': lengths, 'max_tokens': a.max_tokens, 'sample_positions': a.sample_positions,
                 'position_sampling': 'deterministic uniformly spaced positions, including endpoints',
                 'separate_template_families': True, 'baseline_cases_used': False, 'followup_questions_used': False},
        'method': {'type': 'affine ridge regression', 'formula': 'target_hat = source @ W + b',
                   'maps': maps, 'weight_shape': [layers, 2, heads, dim, dim], 'bias_shape': [layers, 2, heads, dim],
                   'axis_order': ['layer', 'key_or_value', 'kv_head', 'input_dim', 'output_dim'],
                   'key_or_value_order': ['key', 'value'], 'keys': 'post-RoPE as stored in ordinary MLX KVCache',
                   'fit_precision': 'float64 solves from float32 GPU moments; saved weights float32',
                   'ridge_objective': 'mean squared vector residual + lambda * squared Frobenius norm of W; bias unpenalized',
                   'ridge_candidates': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                   'selection': 'lowest held-out paired-KV MSE, separately at each training-size checkpoint',
                   'base_models_updated': False},
        'environment': {'platform': platform.platform(), 'device': str(mx.default_device()), 'numpy': np.__version__},
        'checkpoints': [],
        'limitations': ['KV regression loss does not establish useful answer quality or successful context transfer.',
                        'Synthetic prefix corpus is narrow; validation is not an untouched final test set.',
                        'Post-RoPE linear key maps need not generalize to new positions or longer contexts.',
                        'Float32 sufficient-statistic accumulation can introduce cancellation error.',
                        'No follow-up generation, translated-cache import, or end-to-end evaluation is performed.']}
    report_path = a.out_dir / 'report.json'
    def save():
        temp = report_path.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(report_path)
    save()
    def new_stats():
        return {'count': 0, 'sx': mx.zeros((maps, dim)), 'sy': mx.zeros((maps, dim)),
                'xx': mx.zeros((maps, dim, dim)), 'xy': mx.zeros((maps, dim, dim)), 'yy': mx.zeros((maps,))}
    def as_numpy(stats):
        return {key: value if key == 'count' else np.array(value) for key, value in stats.items()}
    def capture(model, tokens, signature):
        cache = make_prompt_cache(model)
        _prefill(model, tokens, cache)
        cache_layout(cache, signature, len(tokens))
        # (layer, K/V, head, position, dimension), then one batch axis per map.
        arrays = mx.stack([mx.stack([layer.keys_and_values()[0][0], layer.keys_and_values()[1][0]]) for layer in cache])
        positions = np.linspace(0, len(tokens) - 1, min(a.sample_positions, len(tokens)), dtype=np.int32)
        result = arrays[:, :, :, mx.array(positions), :].reshape(maps, len(positions), dim).astype(mx.float32)
        mx.eval(result)
        return result
    def accumulate(stats, tokens):
        x, y = capture(source, tokens, ss), capture(target, tokens, ts)
        stats['count'] += x.shape[1]
        stats['sx'] = stats['sx'] + mx.sum(x, axis=1)
        stats['sy'] = stats['sy'] + mx.sum(y, axis=1)
        stats['xx'] = stats['xx'] + x.swapaxes(-1, -2) @ x
        stats['xy'] = stats['xy'] + x.swapaxes(-1, -2) @ y
        stats['yy'] = stats['yy'] + mx.sum(y * y, axis=(1, 2))
        mx.eval([v for k, v in stats.items() if k != 'count'])
    start = time.monotonic()
    val = new_stats()
    for i, tokens in enumerate(encoded['validation'], 1):
        accumulate(val, tokens)
        if i % 25 == 0 or i == a.validation_count:
            print(json.dumps({'stage': 'validation-capture', 'prefixes': i, 'seconds': round(time.monotonic() - start, 1)}), flush=True)
    val_np = as_numpy(val)
    report['validation_direct_reuse'] = metrics(val_np)
    save()
    train_stats = new_stats()
    checkpoints = sorted({n for n in a.checkpoints if 0 < n <= a.train_count} | {a.train_count})
    for i, tokens in enumerate(encoded['train'], 1):
        accumulate(train_stats, tokens)
        if i % 25 == 0:
            print(json.dumps({'stage': 'training-capture', 'prefixes': i, 'paired_positions': train_stats['count'], 'seconds': round(time.monotonic() - start, 1)}), flush=True)
        if i not in checkpoints:
            continue
        train_np = as_numpy(train_stats)
        candidates = []
        for ridge in report['method']['ridge_candidates']:
            w, b = fit(train_np, ridge)
            m = metrics(val_np, w, b)
            candidates.append({'ridge': ridge, 'validation_mse': m['mse']})
        best = min(candidates, key=lambda item: item['validation_mse'])
        w, b = fit(train_np, best['ridge'])
        train_metrics, val_metrics = metrics(train_np, w, b), metrics(val_np, w, b)
        name = f'translator-{i:04d}.npz'
        np.savez(a.out_dir / name, weights=w.reshape(layers, 2, heads, dim, dim).astype(np.float32),
                 bias=b.reshape(layers, 2, heads, dim).astype(np.float32))
        sha = hashlib.sha256((a.out_dir / name).read_bytes()).hexdigest()
        checkpoint = {'training_prefixes': i, 'paired_positions': train_stats['count'],
                      'ridge': best['ridge'], 'ridge_candidates': candidates,
                      'train': train_metrics, 'validation': val_metrics,
                      'weights_file': name, 'weights_sha256': sha,
                      'validation_mse_reduction_vs_direct_reuse': 1 - val_metrics['mse'] / report['validation_direct_reuse']['mse']}
        report['checkpoints'].append(checkpoint)
        save()
        print(json.dumps({'stage': 'fit', 'training_prefixes': i, 'ridge': best['ridge'],
                          'validation_mse': val_metrics['mse'], 'direct_mse': report['validation_direct_reuse']['mse'],
                          'reduction': checkpoint['validation_mse_reduction_vs_direct_reuse']}), flush=True)
    # Save moments to permit independent CPU refitting and loss verification.
    for split, stats in [('train', as_numpy(train_stats)), ('validation', val_np)]:
        np.savez(a.out_dir / (split + '-moments.npz'), **stats)
    report['status'] = 'completed'
    report['completed_at'] = datetime.now(timezone.utc).isoformat()
    report['elapsed_seconds'] = round(time.monotonic() - start, 2)
    save()
    print(json.dumps({'status': 'completed', 'report': str(report_path), 'seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
