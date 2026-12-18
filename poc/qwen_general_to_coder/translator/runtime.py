"""Apply trained post-RoPE affine maps to restored MLX caches.

Every invocation loads a fresh source cache. Only new suffix tokens are passed
to the target model; transcript tokenization is solely for boundary validation.
"""
import hashlib
import logging
import tempfile
from pathlib import Path
import numpy as np
from poc.qwen_cross_model.cache import (
    MeasuredModel, _forward, _prefill, _tokens, cache_layout,
    compatibility_mismatches, read_cache_bundle,
)


LOGGER = logging.getLogger(__name__)


def generation_budget(signature, input_tokens, max_tokens):
    """None uses the context space left after the cached prefix and question."""
    if max_tokens is None:
        context_limit = signature['config']['max_position_embeddings']
        max_tokens = context_limit - input_tokens
    if max_tokens < 1:
        raise ValueError('No output token budget remains; shorten the context or question')
    return max_tokens


def preview_cache(cache, label):
    """Log a small real sample, not full tensors or a model-use claim."""
    keys, values = cache[0].keys_and_values()
    LOGGER.info('%s tensors: %d layers; showing layer 0, head 0, position 0', label, len(cache))
    LOGGER.info('K shape: %s; V shape: %s; dtype: %s', list(keys.shape), list(values.shape), str(keys.dtype))
    for name, tensor in [('K', keys), ('V', values)]:
        sample = ', '.join(format(float(x), '.5g') for x in tensor[0, 0, 0, :8].tolist())
        LOGGER.info('%s %s vector (first %d of %d components): [%s]', label, name, min(8, tensor.shape[-1]), tensor.shape[-1], sample)


def load_translator(path, training_report):
    path = Path(path)
    matches = [c for c in training_report['checkpoints'] if c['weights_file'] == path.name]
    if len(matches) != 1 or hashlib.sha256(path.read_bytes()).hexdigest() != matches[0]['weights_sha256']:
        raise ValueError('Unknown or modified translator artifact')
    with np.load(path, allow_pickle=False) as data:
        weights, bias = data['weights'], data['bias']
    if (list(weights.shape) != training_report['method']['weight_shape'] or
            list(bias.shape) != training_report['method']['bias_shape'] or
            not np.isfinite(weights).all() or not np.isfinite(bias).all()):
        raise ValueError('Invalid translator shape or non-finite parameters')
    return weights, bias, matches[0]


def transform_cache(cache, weights, bias, xp):
    """Row-vector maps; axis order layer, K/V, head, input/output dimension."""
    if len(cache) != weights.shape[0] or weights.shape[:3] != bias.shape[:3]:
        raise ValueError('Translator and cache layer counts differ')
    for index, layer in enumerate(cache):
        keys, values = layer.keys_and_values()
        offset = int(layer.offset)
        mapped = []
        for kind, tensor in enumerate((keys, values)):
            if (tensor.shape[0] != 1 or tensor.shape[1] != weights.shape[2] or
                    tensor.shape[2] != offset or tensor.shape[3] != weights.shape[3]):
                raise ValueError('Translator and cache tensor shapes differ')
            # Float32 transform, cast back to the cache runtime's original dtype.
            output = (tensor[0].astype(xp.float32) @ xp.array(weights[index, kind]) +
                      xp.array(bias[index, kind])[:, None, :])[None].astype(tensor.dtype)
            mapped.append(output)
        layer.state = (mapped[0], mapped[1], offset)


def answer_from_bundle(model, tokenizer, target_signature, bundle, question, *,
                       training_report, translator=None, max_tokens=64, show_tensors=False):
    import mlx.core as mx
    from mlx_lm.models.cache import load_prompt_cache
    LOGGER.info('Loading exported source KV cache')
    LOGGER.debug('Source cache bundle: %s', bundle)
    _, descriptor, raw = read_cache_bundle(Path(bundle))
    source_signature = descriptor['signature']
    for role, signature in [('source', source_signature), ('target', target_signature)]:
        trained = training_report[role + '_signature']
        for field in ('checkpoint_sha256', 'config', 'tokenizer_sha256', 'chat_template_sha256'):
            if signature[field] != trained[field]:
                raise ValueError(f'{role} {field} differs from translator training')
    if compatibility_mismatches(source_signature, target_signature):
        raise ValueError('Source and target runtime layouts differ')
    prefix = descriptor['prefix_token_ids']
    if _tokens(tokenizer, descriptor['messages'], False) != prefix:
        raise ValueError('Target prefix tokenization differs')
    full = _tokens(tokenizer, descriptor['messages'] + [{'role': 'user', 'content': question}], True)
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError('Question does not preserve cached prefix boundary')
    # History is tokenized for boundaries; only this suffix reaches the model.
    suffix = full[len(prefix):]
    max_tokens = generation_budget(target_signature, len(full), max_tokens)
    with tempfile.TemporaryDirectory(prefix='unai-translated-kv-') as directory:
        path = Path(directory) / 'cache.safetensors'
        path.write_bytes(raw)
        # Restore K/V arrays and their positions from bytes, without model prefill.
        cache = load_prompt_cache(str(path))
    before = cache_layout(cache, target_signature, len(prefix))
    if before != descriptor['layers']:
        raise ValueError('Restored source cache differs from recorded layout')
    LOGGER.info('Loaded source KV cache: %d layers; %d cached tokens per layer', len(cache), len(prefix))
    if show_tensors:
        preview_cache(cache, 'Loaded source KV')
    checkpoint = None
    if translator is not None:
        weights, bias, checkpoint = load_translator(translator, training_report)
        LOGGER.info('KV cache translator: trained on %d prefixes', checkpoint['training_prefixes'])
        LOGGER.debug('Translator file: %s', translator)
        LOGGER.info('Applying %d learned key/value mappings across %d layers and %d KV heads', weights.shape[0] * weights.shape[1] * weights.shape[2], weights.shape[0], weights.shape[2])
        transform_cache(cache, weights, bias, mx)
        mx.eval([layer.state for layer in cache])
        if not all(bool(mx.all(mx.isfinite(t)).item()) for layer in cache for t in layer.keys_and_values()):
            raise ValueError('Translation produced non-finite cache tensors')
    else:
        LOGGER.info('Using source KV cache directly: no translation applied')
    after = cache_layout(cache, target_signature, len(prefix))
    if before != after:
        raise ValueError('Translation altered cache layout or offsets')
    if translator is not None:
        LOGGER.info('KV translation complete')
    if show_tensors and translator is not None:
        preview_cache(cache, 'Translated target KV')
    LOGGER.info('Follow-up question: %s', question)
    LOGGER.debug('Calling target with %d new tokens (question + formatting) and the imported cache', len(suffix))
    measured = MeasuredModel(model)
    LOGGER.info('Importing %s KV cache into target model', 'translated' if translator is not None else 'untranslated source')
    # Supply imported K/V via MLX's cache argument and process only the new tokens.
    logits = _prefill(measured, suffix, cache)
    generated = []
    finish_reason = 'length'
    for _ in range(max_tokens):
        # Greedy decoding picks the highest-logit next token; no answer substitution.
        token = int(mx.argmax(logits, axis=-1).item())
        if token in tokenizer.eos_token_ids:
            finish_reason = 'eos'
            break
        generated.append(token)
        if len(generated) < max_tokens:
            logits = _forward(measured, [token], cache)
    LOGGER.debug('Target generation complete: %d answer tokens', len(generated))
    if finish_reason == 'length':
        LOGGER.warning('Target reached its output limit of %d tokens', max_tokens)
    first = measured.calls[0]
    if first['input_tokens'] != len(suffix) or first['cache_offsets_before'] != [len(prefix)] * len(cache):
        raise ValueError('Target did not start with the restored prefix and suffix-only input')
    return {'mode': 'affine_translated_cache' if translator else 'direct_cache_reuse',
            'translator_file': str(translator) if translator else None,
            'translator_sha256': checkpoint['weights_sha256'] if checkpoint else None,
            'translator_training_prefixes': checkpoint['training_prefixes'] if checkpoint else None,
            'source_checkpoint_sha256': source_signature['checkpoint_sha256'],
            'target_checkpoint_sha256': target_signature['checkpoint_sha256'],
            'source_bundle_sha256': hashlib.sha256(Path(bundle).read_bytes()).hexdigest(),
            'prefix_tokens': len(prefix), 'suffix_tokens': len(suffix),
            'prefix_replayed_in_target': False, 'restored_layers': after,
            'target_forward_calls': measured.calls,
            'generated_token_ids': generated, 'response': tokenizer.decode(generated),
            'max_output_tokens': max_tokens, 'finish_reason': finish_reason,
            'exact_continuation': False}
