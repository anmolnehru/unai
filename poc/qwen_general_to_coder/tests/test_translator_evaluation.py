"""Check saved generation outcomes against unchanged scoring and cache traces."""
import gzip
import json
import unittest
from pathlib import Path
from poc.qwen_general_to_coder.baseline import score

HERE = Path(__file__).resolve().parents[1]


class EvaluationEvidenceTests(unittest.TestCase):
    def test_recorded_translated_followup_evidence(self):
        report = json.loads(gzip.decompress((HERE / 'results/translator-evaluation-v1/report.json.gz').read_bytes()))
        training = json.loads((HERE / 'results/translator-training-v1/report.json').read_text())
        expected_hashes = {c['weights_file']: c['weights_sha256'] for c in training['checkpoints']}
        self.assertEqual(report['checkpoint_hashes'], expected_hashes)
        self.assertEqual(report['status'], 'completed')
        self.assertEqual(len(report['trials']), 10)
        totals = dict.fromkeys(report['summary'], 0)
        for trial in report['trials']:
            self.assertTrue(trial['target_own_cache_tokens_match_full_text'])
            self.assertTrue(trial['direct_answer_matches_original_baseline'])
            for name, condition in trial['conditions'].items():
                actual = score(condition['response'], trial['case'])
                self.assertEqual(actual, trial['correct'][name])
                totals[name] += actual
                if name == 'direct' or name.startswith('translated_'):
                    self.assertFalse(condition['prefix_replayed_in_target'])
                    self.assertFalse(condition['exact_continuation'])
                    first = condition['target_forward_calls'][0]
                    self.assertEqual(first['input_tokens'], condition['suffix_tokens'])
                    self.assertEqual(first['cache_offsets_before'], [condition['prefix_tokens']] * 24)
                    self.assertNotEqual(condition['source_checkpoint_sha256'], condition['target_checkpoint_sha256'])
                if name.startswith('translated_'):
                    self.assertEqual(condition['mode'], 'affine_translated_cache')
                    self.assertEqual(condition['translator_sha256'], expected_hashes[Path(condition['translator_file']).name])
        self.assertEqual(totals, report['summary'])


if __name__ == '__main__':
    unittest.main()
