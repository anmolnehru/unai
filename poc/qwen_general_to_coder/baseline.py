#!/usr/bin/env python3
"""Direct KV reuse baseline: trained Qwen2.5-Instruct -> Qwen2.5-Coder-Instruct."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from poc.qwen_cross_model.cache import (
    _tokens, compatibility_mismatches, export_cache, import_cache, load_stack, model_signature,
)
from poc.qwen_cross_model.run import generate_condition, normalized_config, SYSTEM

MODELS = {
    "source": {"model_id": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "revision": "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"},
    "target": {"model_id": "mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit", "revision": "6b16732e5af5cd9bd600186ad59fa618867ef7a4"},
}
HERE = Path(__file__).resolve().parent


def score(response, case):
    lowered = response.casefold()
    return all(value.casefold() in lowered for value in case['expected']) and not any(value.casefold() in lowered for value in case.get('forbidden', []))


def compact_signature(signature):
    return {key: value for key, value in signature.items() if key != 'parameter_shapes'} | {
        'parameter_shapes_sha256': hashlib.sha256(json.dumps(signature['parameter_shapes']).encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=Path('/tmp/unai-general-coder-models'))
    parser.add_argument('--source-dir', type=Path, help='Override the local source checkpoint directory')
    parser.add_argument('--target-dir', type=Path, help='Override the local target checkpoint directory')
    parser.add_argument('--out-dir', type=Path, default=HERE / 'results/direct-reuse')
    parser.add_argument('--cases', type=Path, default=HERE / 'cases.json')
    parser.add_argument('--download', action='store_true', help='Download the pinned public checkpoints')
    args = parser.parse_args()
    fixtures = json.loads(args.cases.read_text())
    if not isinstance(fixtures, list) or not fixtures:
        raise ValueError('Expected a nonempty JSON list of cases')
    source_path = args.source_dir or args.model_dir / 'source'
    target_path = args.target_dir or args.model_dir / 'target'
    if args.download:
        from huggingface_hub import snapshot_download
        for role, path in [('source', source_path), ('target', target_path)]:
            snapshot_download(MODELS[role]['model_id'], revision=MODELS[role]['revision'],
                              local_dir=path, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'], max_workers=2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source, st, sc = load_stack(str(source_path))
    target, tt, tc = load_stack(str(target_path))
    sn, source_changes = normalized_config(sc)
    tn, target_changes = normalized_config(tc)
    raw_source = model_signature(source, st, sc)
    raw_target = model_signature(target, tt, tc)
    source_original_template, target_original_template = st.chat_template, tt.chat_template
    # Standardize only conversation rendering; tokenizer backends stay native.
    st.chat_template = tt.chat_template
    ss = model_signature(source, st, sn)
    ts = model_signature(target, tt, tn)
    mismatch = compatibility_mismatches(ss, ts)
    report = {'schema': 'unai.qwen-general-coder-baseline/v1', 'pair': 'general-to-coder',
              'started_at': datetime.now(timezone.utc).isoformat(),
              'models': MODELS,
              'original_mismatches': compatibility_mismatches(raw_source, raw_target),
              'source_signature': compact_signature(ss), 'target_signature': compact_signature(ts),
              'normalization': {'source': source_changes, 'target': target_changes,
                                'source_original_template': source_original_template,
                                'target_original_template': target_original_template, 'shared_template': tt.chat_template,
                                'tokenizer_adjustment': None,
                                'native_source_tokenizer_sha256': raw_source['tokenizer_sha256'],
                                'native_target_tokenizer_sha256': raw_target['tokenizer_sha256']},
              'remaining_mismatches': mismatch, 'trials': [], 'translator_used': False}
    path = args.out_dir / 'report.json'
    def save():
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    save()
    if mismatch:
        print(json.dumps({'pair': 'general-to-coder', 'blocked_on_compatibility': mismatch}), flush=True)
        return 2
    if ss['checkpoint_sha256'] == ts['checkpoint_sha256']:
        raise ValueError('Expected distinct trained weights')
    for case in fixtures:
        context = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': case['context'] + '\nReply only with READY.'}]
        assert _tokens(st, context, True) == _tokens(tt, context, True)
        source_reply = generate_condition(source, st, context, max_tokens=24)
        context.append({'role': 'assistant', 'content': source_reply['response']})
        # Confirm native token IDs match on the actual experiment text.
        assert _tokens(st, context, False) == _tokens(tt, context, False)
        assert _tokens(st, context + [{'role': 'user', 'content': case['question']}], True) == _tokens(tt, context + [{'role': 'user', 'content': case['question']}], True)
        folder = args.out_dir / case['name']
        folder.mkdir(exist_ok=True)
        bundle = folder / 'source-cache.ctxb'
        export_cache(source, st, sn, context, bundle, model_id=MODELS['source']['model_id'])
        transfer = import_cache(target, tt, tn, bundle, case['question'], model_id=MODELS['target']['model_id'], allow_different_weights=True, max_tokens=64, verify=True)
        same = import_cache(source, st, sn, bundle, case['question'], max_tokens=64)
        native = generate_condition(target, tt, context + [{'role': 'user', 'content': case['question']}], max_tokens=64)
        target_bundle = folder / 'target-cache.ctxb'
        export_cache(target, tt, tn, context, target_bundle, model_id=MODELS['target']['model_id'])
        target_restored = import_cache(target, tt, tn, target_bundle, case['question'], max_tokens=64)
        empty = generate_condition(target, tt, [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': case['question']}], max_tokens=64)
        source_native = generate_condition(source, st, context + [{'role': 'user', 'content': case['question']}], max_tokens=64)
        responses = {name: condition['response'] for name, condition in [('transfer', transfer), ('target_full_context', native), ('target_restored', target_restored), ('target_no_context', empty), ('source_restored', same), ('source_native', source_native)]}
        trial = {'name': case['name'], 'case': case, 'source_messages': context, 'responses': responses,
                 'correct': {name: score(response, case) for name, response in responses.items()},
                 'prefix_tokens': transfer['prefix_tokens'], 'suffix_tokens': transfer['suffix_tokens'],
                 'transfer_forward_calls': transfer['target_forward_calls'],
                 'controls': transfer['controls'], 'bundle_sha256': hashlib.sha256(bundle.read_bytes()).hexdigest(),
                 'same_checkpoint_generated_tokens_match_native': same['generated_token_ids'] == source_native['generated_token_ids']}
        trial['target_restored_generated_tokens_match_native'] = target_restored['generated_token_ids'] == native['generated_token_ids']
        first = transfer['target_forward_calls'][0]
        assert first['input_tokens'] == transfer['suffix_tokens']
        assert first['cache_offsets_before'] == [transfer['prefix_tokens']] * 24
        (folder / 'trial.json').write_text(json.dumps(trial, indent=2, ensure_ascii=False) + '\n')
        report['trials'].append(trial)
        save()
        print(json.dumps({'pair': 'general-to-coder', 'case': case['name'], 'correct': trial['correct'], 'transfer_response': responses['transfer'], 'native_response': responses['target_full_context']}), flush=True)
    report['summary'] = {key: sum(trial['correct'][key] for trial in report['trials']) for key in report['trials'][0]['correct']}
    report['native_correct_transfer_wrong'] = [trial['name'] for trial in report['trials'] if trial['correct']['target_full_context'] and not trial['correct']['transfer']]
    report['trial_count'] = len(fixtures)
    report['completed_at'] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps({'pair': 'general-to-coder', 'summary': report['summary'], 'native_correct_transfer_wrong': report['native_correct_transfer_wrong']}), flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
