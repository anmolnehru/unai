"""Live generation/export contracts without model downloads or GPU access."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from poc.qwen_cross_model import cache as implementation


class Tokenizer:
    eos_token_ids = {0}
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        text = ''.join(f"{m['role']}: {m['content']}\n" for m in messages)
        if add_generation_prompt:
            text += 'assistant: '
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode()


class Cache:
    offset = 0


class ScriptedModel:
    """Deterministic logits; records every token and cache identity received."""
    def __init__(self, choices):
        self.choices = iter(choices)
        self.received = []
        self.caches = []

    def __call__(self, tokens, cache):
        self.received.extend(tokens[0].tolist())
        self.caches.append(cache)
        cache[0].offset += tokens.shape[-1]
        logits = np.full((1, tokens.shape[-1], 256), -100.0)
        logits[..., next(self.choices, 0)] = 100.0
        return logits


class ArrayBackend:
    array, argmax, float32 = staticmethod(np.array), staticmethod(np.argmax), np.float32

    @staticmethod
    def eval(*args):
        pass


class LiveCacheTests(unittest.TestCase):
    def run_export(self, max_tokens, choices):
        tokenizer, model, live = Tokenizer(), ScriptedModel(choices), [Cache()]
        messages = [{'role': 'user', 'content': 'Remember FENNEC-7314.'}]
        make = lambda model: live
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(implementation, '_mlx', return_value=(ArrayBackend, None, make, None, None)), \
             patch.object(implementation, 'model_signature', return_value={'config': {}}), \
             patch.object(implementation, '_save_cache_bundle', return_value={'cache_origin': 'live_generation'}) as save:
            generation, exported = implementation.generate_and_export_cache(
                model, tokenizer, {}, messages, Path(directory) / 'live.ctxb', max_tokens=max_tokens)
            saved_args = save.call_args.args
        return tokenizer, model, live, generation, exported, saved_args

    def test_eos_preserves_one_cache_and_processes_each_prefix_token_once(self):
        tokenizer, model, live, result, exported, args = self.run_export(8, [ord('O'), ord('K'), 0])
        completed = [{'role': 'user', 'content': 'Remember FENNEC-7314.'}, {'role': 'assistant', 'content': 'OK'}]
        expected = tokenizer.apply_chat_template(completed)
        self.assertEqual(result['response'], 'OK')
        self.assertEqual(result['finish_reason'], 'eos')
        self.assertEqual(result['cache_completion_token_ids'], [ord('\n')])
        self.assertEqual(model.received, expected)  # No original-prompt replay.
        self.assertEqual(live[0].offset, len(expected))
        self.assertTrue(all(cache is live for cache in model.caches))
        self.assertIs(args[6], live)  # Serialize the generation cache itself.
        self.assertEqual(args[-1], 'live_generation')
        self.assertFalse(result['source_prefix_replayed'])

    def test_length_stop_completes_unprocessed_last_token_and_turn_end(self):
        _, model, live, result, _, _ = self.run_export(2, [ord('O'), ord('K')])
        self.assertEqual(result['response'], 'OK')
        self.assertEqual(result['finish_reason'], 'length')
        self.assertEqual(result['cache_completion_token_ids'], [ord('K'), ord('\n')])
        self.assertEqual(model.received[-2:], [ord('K'), ord('\n')])
        self.assertTrue(all(cache is live for cache in model.caches))

    def test_immediate_eos_exports_empty_reply_with_its_turn_boundary(self):
        _, _, _, result, _, _ = self.run_export(2, [0])
        self.assertEqual(result['response'], '')
        self.assertEqual(result['cache_completion_token_ids'], [ord('\n')])

    def test_changed_processed_prefix_is_rejected_without_replay_or_export(self):
        class MutatingTokenizer(Tokenizer):
            def apply_chat_template(self, messages, **kwargs):
                tokens = super().apply_chat_template(messages, **kwargs)
                return [9] + tokens if messages[-1]['role'] == 'assistant' else tokens
        model, live = ScriptedModel([0]), [Cache()]
        with patch.object(implementation, '_mlx', return_value=(ArrayBackend, None, lambda _: live, None, None)), \
             patch.object(implementation, 'model_signature', return_value={}), \
             patch.object(implementation, '_save_cache_bundle') as save:
            with self.assertRaisesRegex(ValueError, 'already processed tokens'):
                implementation.generate_and_export_cache(model, MutatingTokenizer(), {},
                    [{'role': 'user', 'content': 'Hi'}], Path('unused.ctxb'))
            save.assert_not_called()
            self.assertEqual(len(model.caches), 1)
