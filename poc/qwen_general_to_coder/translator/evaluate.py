#!/usr/bin/env python3
"""Evaluate fixed baseline cases after training; never modifies translator weights."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from poc.qwen_cross_model.cache import export_cache, import_cache, load_stack, model_signature
from poc.qwen_cross_model.run import generate_condition, normalized_config, SYSTEM
from poc.qwen_general_to_coder.baseline import MODELS, score
from poc.qwen_general_to_coder.translator.runtime import answer_from_bundle, load_translator

HERE = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target-dir', type=Path, required=True)
    p.add_argument('--source-dir', type=Path, help='Recreate source bundles from frozen transcripts if absent')
    p.add_argument('--training-dir', type=Path, default=HERE / 'results/translator-training-v1')
    p.add_argument('--checkpoint-prefixes', type=int, nargs='+', help='Evaluate only these pre-existing training-size checkpoints (for example 200)')
    p.add_argument('--baseline-dir', type=Path, default=HERE / 'results/direct-reuse')
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        p.error('Use a fresh output directory')
    training_path, baseline_path = a.training_dir / 'report.json', a.baseline_dir / 'report.json'
    training = json.loads(training_path.read_text())
    baseline = json.loads(baseline_path.read_text())
    if training['status'] != 'completed':
        raise ValueError('Training incomplete')
    selected = training['checkpoints']
    if a.checkpoint_prefixes is not None:
        requested = set(a.checkpoint_prefixes)
        available = {c['training_prefixes'] for c in selected}
        if not requested or not requested <= available:
            p.error('Requested checkpoint not present in training report')
        selected = [c for c in selected if c['training_prefixes'] in requested]
    checkpoints = [a.training_dir / c['weights_file'] for c in selected]
    for path in checkpoints:
        load_translator(path, training)
    model, tokenizer, config = load_stack(str(a.target_dir))
    normalized, _ = normalized_config(config)
    signature = model_signature(model, tokenizer, normalized)
    for key in ('checkpoint_sha256', 'config', 'tokenizer_sha256', 'chat_template_sha256'):
        if signature[key] != training['target_signature'][key]:
            raise ValueError('Target differs from training: ' + key)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'unai.translated-kv-followup-evaluation/v1', 'status': 'running',
              'started_at': datetime.now(timezone.utc).isoformat(), 'models': MODELS,
              'training_report_sha256': hashlib.sha256(training_path.read_bytes()).hexdigest(),
              'baseline_report_sha256': hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
              'checkpoint_hashes': {c['weights_file']: c['weights_sha256'] for c in selected},
              'checkpoint_selection': 'Requested pre-existing training checkpoints evaluated; no retraining or tuning on these cases.',
              'decoding': {'strategy': 'greedy', 'max_tokens': 64},
              'limitations': ['Reuses the ten known baseline evaluation cases; not a fresh untouched test set.',
                              'Synthetic recall scoring checks literal expected values and forbidden old values.',
                              'Long-context cases exceed the maximum position seen during translator training.',
                              'Tensor-fit validation error does not guarantee recall improvement.'],
              'trials': []}
    def save():
        temp = a.out_dir / 'report.tmp'
        temp.write_text(json.dumps(report, indent=2) + '\n')
        temp.replace(a.out_dir / 'report.json')
    save()
    source_stack = None
    for old in baseline['trials']:
        case, messages = old['case'], old['source_messages']
        folder = a.out_dir / case['name']
        folder.mkdir()
        source_bundle = a.baseline_dir / case['name'] / 'source-cache.ctxb'
        if source_bundle.exists():
            if hashlib.sha256(source_bundle.read_bytes()).hexdigest() != old['bundle_sha256']:
                raise ValueError('Frozen source bundle hash mismatch')
        else:
            if a.source_dir is None:
                p.error('Missing local source cache; supply --source-dir to recreate it')
            if source_stack is None:
                source_stack = load_stack(str(a.source_dir))
                source_stack[1].chat_template = tokenizer.chat_template
            source, st, sc = source_stack
            sn, _ = normalized_config(sc)
            source_bundle = folder / 'source-cache.ctxb'
            export_cache(source, st, sn, messages, source_bundle, model_id=MODELS['source']['model_id'])
        conditions = {}
        conditions['direct'] = answer_from_bundle(model, tokenizer, signature, source_bundle, case['question'], training_report=training)
        for path in checkpoints:
            condition = 'translated_' + path.stem.rsplit('-', 1)[1]
            conditions[condition] = answer_from_bundle(model, tokenizer, signature, source_bundle, case['question'], training_report=training, translator=path)
        conditions['target_full_text'] = generate_condition(model, tokenizer, messages + [{'role': 'user', 'content': case['question']}], max_tokens=64)
        self_bundle = folder / 'target-cache.ctxb'
        export_cache(model, tokenizer, normalized, messages, self_bundle, model_id=MODELS['target']['model_id'])
        conditions['target_own_cache'] = import_cache(model, tokenizer, normalized, self_bundle, case['question'], max_tokens=64)
        conditions['target_no_context'] = generate_condition(model, tokenizer,
            [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': case['question']}], max_tokens=64)
        trial = {'name': case['name'], 'case': case, 'source_messages': messages,
                 'conditions': conditions,
                 'correct': {name: score(c['response'], case) for name, c in conditions.items()},
                 'target_own_cache_tokens_match_full_text': conditions['target_own_cache']['generated_token_ids'] == conditions['target_full_text']['generated_token_ids'],
                 'direct_answer_matches_original_baseline': conditions['direct']['response'] == old['responses']['transfer'],
                 'training_max_prefix_tokens': training['data']['token_lengths']['train']['max'],
                 'exceeds_training_max_prefix': conditions['direct']['prefix_tokens'] > training['data']['token_lengths']['train']['max']}
        (folder / 'trial.json').write_text(json.dumps(trial, indent=2) + '\n')
        report['trials'].append(trial)
        save()
        print(json.dumps({'case': case['name'], 'correct': trial['correct'],
                          'responses': {k: v['response'] for k, v in conditions.items()}}), flush=True)
    report['summary'] = {key: sum(t['correct'][key] for t in report['trials']) for key in report['trials'][0]['correct']}
    report['trial_count'] = len(report['trials'])
    report['status'] = 'completed'
    report['completed_at'] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps({'status': 'completed', 'summary': report['summary'], 'report': str(a.out_dir / 'report.json')}), flush=True)


if __name__ == '__main__':
    main()
