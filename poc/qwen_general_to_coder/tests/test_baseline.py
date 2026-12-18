"""Scoring and frozen-baseline evidence checks; no MLX required."""
import json
import unittest
from pathlib import Path

from poc.qwen_general_to_coder.baseline import score

HERE = Path(__file__).resolve().parents[1]


class BaselineTests(unittest.TestCase):
    def test_two_facts_requires_both(self):
        case = {'expected': ['IBIS-123', 'HARBOR-456']}
        self.assertFalse(score('IBIS-123', case))
        self.assertTrue(score('ibis-123 and harbor-456', case))

    def test_obsolete_value_is_rejected(self):
        case = {'expected': ['NEW-123'], 'forbidden': ['OLD-456']}
        self.assertTrue(score('NEW-123', case))
        self.assertFalse(score('NEW-123, formerly OLD-456', case))

    def test_fixed_cases_do_not_leak_answers_in_questions(self):
        cases = json.loads((HERE / 'cases.json').read_text())
        self.assertEqual(len(cases), 10)
        self.assertEqual(len({case['name'] for case in cases}), len(cases))
        for case in cases:
            for answer in case['expected']:
                self.assertNotIn(answer.casefold(), case['question'].casefold())

    def test_recorded_results_match_scoring_and_forward_traces(self):
        report = json.loads((HERE / 'results/direct-reuse/report.json').read_text())
        self.assertFalse(report['translator_used'])
        self.assertNotEqual(report['source_signature']['checkpoint_sha256'], report['target_signature']['checkpoint_sha256'])
        totals = {key: 0 for key in report['summary']}
        for trial in report['trials']:
            for condition, response in trial['responses'].items():
                result = score(response, trial['case'])
                self.assertEqual(result, trial['correct'][condition])
                totals[condition] += result
            first = trial['transfer_forward_calls'][0]
            self.assertEqual(first['input_tokens'], trial['suffix_tokens'])
            self.assertEqual(first['cache_offsets_before'], [trial['prefix_tokens']] * 24)
        self.assertEqual(totals, report['summary'])
        self.assertEqual(len(report['trials']), report['trial_count'])


if __name__ == '__main__':
    unittest.main()
