"""Recording CLI checks without model downloads or GPU inference."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from poc.qwen_general_to_coder.translator import demo


class DemoTests(unittest.TestCase):
    def test_export_preserves_actual_source_response_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / 'session'
            raw = 'READY\nactual repeated text'
            result = {'response': raw, 'generated_token_ids': [1, 2]}
            exported = {'prefix_tokens': 71, 'cache_bytes': 128}
            case = {'name': 'custom', 'context': 'Token is EXAMPLE-123.', 'question': 'What token?', 'expected': ['EXAMPLE-123']}
            with patch.object(demo, 'checked_stack', return_value=('model', 'tokenizer', {}, {})), \
                 patch.object(demo, 'generate_condition', return_value=result), \
                 patch.object(demo, 'export_cache', return_value=exported) as export, \
                 patch('builtins.print'):
                demo.export_session(Path('/models'), session, {}, case)
                saved = json.loads((session / 'source.json').read_text())
                self.assertEqual(saved['messages'][-1]['content'], raw)
                self.assertEqual(export.call_args.args[3][-1]['content'], raw)
                self.assertEqual(saved['source_generation'], result)
                with self.assertRaises(ValueError):
                    demo.export_session(Path('/models'), session, {}, case)
                self.assertEqual(export.call_count, 1)

    def test_import_records_generated_answer_without_repair_or_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            (session / 'source.json').write_text(json.dumps({'case': {'question': 'What token?', 'expected': ['EXAMPLE-123']}}))
            actual = {'response': 'EXAMPLE123', 'target_forward_calls': []}
            with patch.object(demo, 'load_translator'), \
                 patch.object(demo, 'checked_stack', return_value=('model', 'tokenizer', {}, {'fingerprint': 'target'})), \
                 patch.object(demo, 'answer_from_bundle', return_value=actual) as answer, \
                 patch('builtins.print') as output:
                demo.import_session(Path('/models'), session, Path('/training'), {}, 200)
                self.assertEqual(answer.call_args.args[4], 'What token?')
                self.assertEqual(answer.call_args.kwargs['translator'], Path('/training/translator-0200.npz'))
                self.assertEqual(json.loads((session / 'target-0200.json').read_text()), actual)
                output.assert_called_once_with('EXAMPLE123', flush=True)

    def test_model_identity_failure_stops_before_demo_generation(self):
        training = {'normalization': {'shared_template': 'shared'}, 'source_signature': {'checkpoint_sha256': 'expected'}}
        tokenizer = type('Tokenizer', (), {})()
        with patch.object(demo, 'load_stack', return_value=('model', tokenizer, {})), \
             patch.object(demo, 'normalized_config', return_value=({}, {})), \
             patch.object(demo, 'model_signature', return_value={'checkpoint_sha256': 'wrong'}):
            with self.assertRaisesRegex(ValueError, 'source checkpoint_sha256'):
                demo.checked_stack(Path('/models/source'), training, 'source')
