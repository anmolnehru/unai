#!/usr/bin/env python3
"""Record source export and target KV translation in independent processes.

INFO lines describe actual operations. Responses are generated live and never
filtered, repaired or replaced by stored results. Neither phase runs full-text
or same-model comparison conditions. Export retains the source generation's
live KV cache, completes its turn boundary and serializes it without replay.
"""
import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from poc.qwen_cross_model.cache import generate_and_export_cache, load_stack, model_signature, read_cache_bundle
from poc.qwen_cross_model.run import SYSTEM, normalized_config
from poc.qwen_general_to_coder.baseline import MODELS
from poc.qwen_general_to_coder.translator.runtime import answer_from_bundle, load_translator, preview_cache

HERE = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger('poc.qwen_general_to_coder.translator.demo')


def configure_logging(debug=False):
    logging.basicConfig(level=logging.WARNING, format='[%(levelname)s] %(message)s', stream=sys.stdout)
    logging.getLogger('poc.qwen_general_to_coder.translator').setLevel(logging.DEBUG if debug else logging.INFO)


def checked_stack(path, training, role):
    LOGGER.info('Loading %s model: %s', role, MODELS[role]['model_id'])
    LOGGER.debug('Checkpoint directory: %s', path)
    model, tokenizer, config = load_stack(str(path))
    if role == 'source':
        tokenizer.chat_template = training['normalization']['shared_template']
    normalized, _ = normalized_config(config)
    signature = model_signature(model, tokenizer, normalized)
    for field in ('checkpoint_sha256', 'config', 'tokenizer_sha256', 'chat_template_sha256'):
        if signature[field] != training[role + '_signature'][field]:
            raise ValueError(f'{role} {field} differs from translator training')
    LOGGER.debug('%s model loaded; weight fingerprint: %s', role.capitalize(), signature['checkpoint_sha256'][:16])
    return model, tokenizer, normalized, signature


def download_models(model_dir):
    from huggingface_hub import snapshot_download
    for role, item in MODELS.items():
        LOGGER.info('Downloading %s: %s at revision %s', role, item['model_id'], item['revision'])
        snapshot_download(item['model_id'], revision=item['revision'], local_dir=model_dir / role,
                          allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'], max_workers=2)
    LOGGER.info('Pinned source and target checkpoints saved under %s', model_dir)


def export_session(model_dir, session, training, case, show_tensors=False, prompt=None):
    if session.exists() and any(session.iterdir()):
        raise ValueError('Session directory is not empty; choose a new session to preserve earlier runs')
    model, tokenizer, config, _ = checked_stack(model_dir / 'source', training, 'source')
    if prompt is None:
        prompt = case['context'] + '\nReply only with READY.'
    else:
        # Custom prompts must not inherit a fixture question or expected answer.
        case = {'name': 'custom', 'context': prompt}
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]
    LOGGER.info('Source prompt:\n%s', prompt)
    session.mkdir(parents=True, exist_ok=True)
    bundle = session / 'source-cache.ctxb'
    LOGGER.info('Generating source response and retaining its live KV cache')
    # Generate and serialize the same cache object; no second source prefill.
    response, exported = generate_and_export_cache(
        model, tokenizer, config, messages, bundle,
        model_id=MODELS['source']['model_id'], max_tokens=24)
    LOGGER.info('Source response:')
    print(response['response'], flush=True)
    messages = messages + [{'role': 'assistant', 'content': response['response']}]
    LOGGER.info('Saved live generation KV cache (no source conversation replay)')
    LOGGER.info('Exported source KV: %d cached tokens per layer', exported['prefix_tokens'])
    LOGGER.debug('Serialized cache size: %d bytes', exported['cache_bytes'])
    LOGGER.info('Saved source-cache.ctxb (Safetensors KV + JSON metadata/history)')
    LOGGER.debug('Exported bundle: %s', bundle)
    if show_tensors:
        from mlx_lm.models.cache import load_prompt_cache
        _, _, raw = read_cache_bundle(bundle)
        with tempfile.TemporaryDirectory(prefix='unai-export-preview-') as directory:
            path = Path(directory) / 'cache.safetensors'
            path.write_bytes(raw)
            saved_cache = load_prompt_cache(str(path))
        preview_cache(saved_cache, 'Saved source KV')
    (session / 'source.json').write_text(json.dumps({'case': case, 'messages': messages, 'source_generation': response, 'export': exported}, indent=2) + '\n')
    LOGGER.info('Source export complete')
    LOGGER.debug('Session directory: %s', session)


def import_session(model_dir, session, training_dir, training, checkpoint, show_tensors=False, prompt=None, no_translation=False):
    translator = None if no_translation else training_dir / f'translator-{checkpoint:04d}.npz'
    if translator is not None:
        load_translator(translator, training)
    # The recorded source text is used by the shared importer for token-boundary
    # checks, but is never forwarded through the target transformer in this path.
    recorded = json.loads((session / 'source.json').read_text())
    question = prompt if prompt is not None else recorded['case'].get('question')
    if not question:
        raise ValueError('Provide --prompt with the target follow-up question')
    model, tokenizer, _, signature = checked_stack(model_dir / 'target', training, 'target')
    result = answer_from_bundle(model, tokenizer, signature, session / 'source-cache.ctxb',
                                question, training_report=training, translator=translator,
                                max_tokens=None, show_tensors=show_tensors)
    result['question'] = question
    LOGGER.info('Target response:')
    # Print and persist the same decoded model answer; never repair its contents.
    print(result['response'], flush=True)
    report_path = session / ('target-direct.json' if no_translation else f'target-{checkpoint:04d}.json')
    report_path.write_text(json.dumps(result, indent=2) + '\n')
    LOGGER.debug('Saved target response and forward-call records: %s', report_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['download', 'export', 'import'])
    p.add_argument('--model-dir', type=Path, default=HERE / '.local/models', help='Contains source/ and target/ checkpoints; defaults to the local demo models')
    p.add_argument('--session', type=Path, help='New export directory, or existing directory to import')
    p.add_argument('--training-dir', type=Path, default=HERE / 'results/translator-training-v1')
    p.add_argument('--checkpoint-prefixes', type=int, default=200)
    p.add_argument('--no-translation', action='store_true', help='Import original source KV directly into the target without applying translator weights')
    p.add_argument('--debug', action='store_true', help='Also log file paths, model fingerprints and forward/generation token counts')
    p.add_argument('--show-tensors', action='store_true', help='Print tensor shapes and an 8-value sample from layer 0 before/after translation')
    p.add_argument('--prompt', help='Exact source user message for export, or follow-up question for import')
    p.add_argument('--case', default='two-facts-1', help='Named case from the original cases.json; used during export')
    a = p.parse_args()
    if a.action != 'download' and a.session is None:
        p.error('--session is required for export and import')
    if a.prompt is not None and not a.prompt.strip():
        p.error('--prompt must not be empty')
    if a.no_translation and a.action != 'import':
        p.error('--no-translation is only supported for import')
    configure_logging(a.debug)
    if a.action == 'download':
        download_models(a.model_dir.expanduser().resolve())
        return
    training = json.loads((a.training_dir / 'report.json').read_text())
    if training['status'] != 'completed':
        raise ValueError('Training incomplete')
    model_dir, session = a.model_dir.expanduser().resolve(), a.session.expanduser().resolve()
    if a.action == 'export':
        matches = [c for c in json.loads((HERE / 'cases.json').read_text()) if c['name'] == a.case]
        if len(matches) != 1:
            p.error('Unknown case; see cases.json')
        export_session(model_dir, session, training, matches[0], a.show_tensors, a.prompt)
    else:
        import_session(model_dir, session, a.training_dir, training, a.checkpoint_prefixes, a.show_tensors, a.prompt, a.no_translation)


if __name__ == '__main__':
    main()
