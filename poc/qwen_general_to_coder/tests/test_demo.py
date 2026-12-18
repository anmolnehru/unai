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
                 patch.object(demo, 'generate_and_export_cache', return_value=(result, exported)) as export, \
                 patch('builtins.print'):
                demo.export_session(Path('/models'), session, {}, case)
                saved = json.loads((session / 'source.json').read_text())
                self.assertEqual(saved['messages'][-1]['content'], raw)
                self.assertEqual(export.call_args.args[3][-1]['role'], 'user')
                self.assertEqual(export.call_args.kwargs['max_tokens'], 24)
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
                self.assertIsNone(answer.call_args.kwargs['max_tokens'])
                self.assertEqual(answer.call_args.kwargs['translator'], Path('/training/translator-0200.npz'))
                self.assertEqual(json.loads((session / 'target-0200.json').read_text()), actual)
                output.assert_called_once_with('EXAMPLE123', flush=True)

    def test_explicit_source_prompt_is_not_modified_or_assigned_fixture_answers(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / 'session'
            prompt = 'Remember CUSTOM-987.\nReply READY.'
            fixture = {'context': 'old', 'question': 'old question', 'expected': ['old answer']}
            with patch.object(demo, 'checked_stack', return_value=('model', 'tokenizer', {}, {})), \
                 patch.object(demo, 'generate_and_export_cache', return_value=({'response': 'READY'}, {'prefix_tokens': 20, 'cache_bytes': 32})) as generate, \
                 patch('builtins.print'):
                demo.export_session(Path('/models'), session, {}, fixture, prompt=prompt)
                self.assertEqual(generate.call_args.args[3][1]['content'], prompt)
                saved = json.loads((session / 'source.json').read_text())
                self.assertEqual(saved['case'], {'name': 'custom', 'context': prompt})

    def test_explicit_followup_overrides_recorded_fixture_question(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            (session / 'source.json').write_text(json.dumps({'case': {'question': 'old question'}}))
            with patch.object(demo, 'load_translator'), \
                 patch.object(demo, 'checked_stack', return_value=('model', 'tokenizer', {}, {})), \
                 patch.object(demo, 'answer_from_bundle', return_value={'response': 'actual'}) as answer, \
                 patch('builtins.print'):
                demo.import_session(Path('/models'), session, Path('/training'), {}, 200, prompt='New follow-up?')
                self.assertEqual(answer.call_args.args[4], 'New follow-up?')
                self.assertEqual(json.loads((session / 'target-0200.json').read_text())['question'], 'New follow-up?')

    def test_direct_import_skips_translator_and_saves_a_separate_report(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            (session / 'source.json').write_text(json.dumps({'case': {'question': 'What token?'}}))
            (session / 'target-0200.json').write_text('previous translated report')
            with patch.object(demo, 'load_translator') as load, \
                 patch.object(demo, 'checked_stack', return_value=('model', 'tokenizer', {}, {})), \
                 patch.object(demo, 'answer_from_bundle', return_value={'response': 'actual direct answer'}) as answer, \
                 patch('builtins.print'):
                demo.import_session(Path('/models'), session, Path('/missing-translator'), {}, 200, no_translation=True)
                load.assert_not_called()
                self.assertIsNone(answer.call_args.kwargs['translator'])
                self.assertEqual(json.loads((session / 'target-direct.json').read_text())['response'], 'actual direct answer')
                self.assertEqual((session / 'target-0200.json').read_text(), 'previous translated report')

    def test_model_identity_failure_stops_before_demo_generation(self):
        training = {'normalization': {'shared_template': 'shared'}, 'source_signature': {'checkpoint_sha256': 'expected'}}
        tokenizer = type('Tokenizer', (), {})()
        with patch.object(demo, 'load_stack', return_value=('model', tokenizer, {})), \
             patch.object(demo, 'normalized_config', return_value=({}, {})), \
             patch.object(demo, 'model_signature', return_value={'checkpoint_sha256': 'wrong'}):
            with self.assertRaisesRegex(ValueError, 'source checkpoint_sha256'):
                demo.checked_stack(Path('/models/source'), training, 'source')
