"""Offline regressions for source-backed duration quote clipping.

Scripted model responses and mock embeddings, no API calls. The first scenario
replays the failed synthetic smoke's exact proposal format and evidence spans.
"""
import unittest
from .test_ek_extraction_repair import make_tool, fact, adapter
from .ek_adapter import duration_source_evidence


class DurationEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.t = make_tool('reserve_room', {
            'location': {'type': 'string', 'description': 'Workshop city'},
            'days': {'type': 'integer', 'minimum': 1, 'description': 'Duration of reservation in days'},
        })

    def propose(self, message, quote, value, field='days', control=False):
        p = fact(self.t.name, field, value, 'Workshop Alpha', quote, 'Workshop Alpha')
        a = adapter([[p]], [self.t], control)
        info = a.add(message, 1)
        return a, info['audit']

    def test_exact_live_clipped_quote_replay_both_arms(self):
        msg = 'Workshop Alpha will be in Denver for two weeks.'
        rows = [
            fact(self.t.name, 'location', 'Denver', 'Workshop Alpha', 'Denver', 'Workshop Alpha'),
            fact(self.t.name, 'days', 14, 'Workshop Alpha', 'two weeks', 'Workshop Alpha'),
        ]
        for control in (False, True):
            with self.subTest(structured_control=control):
                a = adapter([rows], [self.t], control)
                audit = a.add(msg, 1)['audit']
                self.assertEqual(audit['validated_count'], 2)
                self.assertEqual(audit['rejected'], [])
                self.assertEqual(len({l['entity_id'] for l in audit['links']}), 1)
                self.assertEqual(audit['links'][1]['value_support_method'], 'source_duration_span')
                self.assertEqual(audit['links'][1]['value_support_quote'], msg)
                self.assertEqual(audit['proposals'][1]['quote'], 'two weeks')
                view = a.retrieve('Reserve the room for Workshop Alpha.', 2)[self.t.name]
                self.assertEqual(view['argument_hints'], {'location': 'Denver', 'days': 14})
                self.assertEqual(view['evidence_refs']['days'], f'turn:1:0:{len(msg)}')

    def test_wrong_conversion_not_recovered(self):
        msg = 'Workshop Alpha will be in Denver for two weeks.'
        for n in (2, 7, 13, 15):
            with self.subTest(value=n):
                _, audit = self.propose(msg, 'two weeks', n)
                self.assertEqual(audit['rejected'], ['value_not_source_supported'])

    def test_negation_outside_clip(self):
        for msg in (
            'Workshop Alpha will not run for two weeks.',
            'If Workshop Alpha runs for two weeks, reserve a room.',
            'Workshop Alpha is planned for two weeks or three weeks.',
        ):
            with self.subTest(message=msg):
                _, audit = self.propose(msg, 'two weeks', 14)
                self.assertEqual(audit['validated_count'], 0)

    def test_compound_duration_not_partial(self):
        _, audit = self.propose('Workshop Alpha lasts for two weeks and three days.', 'two weeks', 14)
        self.assertEqual(audit['validated_count'], 0)

    def test_repeated_clip_not_disambiguated_by_first_occurrence(self):
        msg = 'Workshop Alpha runs for two weeks. Workshop Beta also runs for two weeks.'
        _, audit = self.propose(msg, 'two weeks', 14)
        self.assertEqual(audit['rejected'], ['ambiguous_duration_source'])

    def test_calendar_relative_and_unsupported_quote_still_rejected(self):
        for msg, quote in (
            ('Workshop Alpha meets next week.', 'next week'),
            ('Workshop Alpha meets for two months.', 'two months'),
            ('Workshop Alpha runs for three weeks.', 'two weeks'),
        ):
            with self.subTest(message=msg):
                _, audit = self.propose(msg, quote, 14)
                self.assertEqual(audit['validated_count'], 0)

    def test_no_substitution_of_unrelated_number(self):
        msg = 'Workshop Alpha has 21 attendees and runs for two weeks.'
        _, audit = self.propose(msg, 'two weeks', 21)
        self.assertEqual(audit['validated_count'], 0)

    def test_single_week_and_other_units(self):
        for msg, quote, value in (
            ('Workshop Alpha runs for the upcoming week.', 'upcoming week', 7),
            ('Workshop Alpha runs for 48 hours.', '48 hours', 2),
            ('Workshop Alpha runs for three days.', 'three days', 3),
        ):
            with self.subTest(message=msg):
                a, audit = self.propose(msg, quote, value)
                self.assertEqual(audit['validated_count'], 1)
                self.assertEqual(a.retrieve('Workshop Alpha', 2)[self.t.name]['argument_hints'], {'days': value})

    def test_non_duration_fields_are_not_expanded(self):
        t = make_tool('reserve', {'guest_count': {'type': 'integer'}})
        f = t.fields[0]
        self.assertIsNone(duration_source_evidence('Workshop Alpha runs for two weeks.', 'two weeks', f))
        a = adapter([[fact(t.name, 'guest_count', 14, 'Workshop Alpha', 'two weeks', 'Workshop Alpha')]], [t])
        self.assertEqual(a.add('Workshop Alpha runs for two weeks.', 1)['audit']['validated_count'], 0)


if __name__ == '__main__':
    unittest.main()
