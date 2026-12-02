"""Synthetic seals and independently checkable outcome cases. Never opens benchmark bytes."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
from math import log
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock

import numpy as np

import common_e334 as c
import grade_e334 as grader
import grade_metrics_e334 as metrics


MEMORY = {'peak_allocated_bytes': 64000, 'peak_reserved_bytes': 70000}


def fake_receipt():
    width_bins = []
    for condition in c.CONDITIONS:
        for layout in c.LAYOUTS:
            width_bins.append({
                'condition': condition, 'layout': layout,
                'bins': [{'width': width, 'real_rows': c.ROWS if width == 64 else 0,
                          'batches': c.ROWS // c.BATCH if width == 64 else 0, 'fillers': 0}
                         for width in c.WIDTHS],
            })
    return {'study': c.STUDY, 'protocol_sha256': c.PROTOCOL_PIN, 'source': grader.source_authority(),
            'rows': c.ROWS, 'views': grader.ROW_TOTAL, 'conditions': list(c.CONDITIONS), 'layouts': list(c.LAYOUTS),
            'candidate_token_ids': [362, 426], 'tokenizer_files': c.TOKENIZER_FILES, 'reviewed_rendering_sha256': '5' * 64,
            'blind_wire_sha256': '8' * 64, 'width_census': width_bins}


def fake_gold():
    labels = [i % 2 for i in range(c.ROWS)]
    reader = [{'ordinal': i, 'evidence': 'broad field first', 'question': 'small field comes before broad field',
               'choices': ['small field', 'broad field']} for i in range(c.ROWS)]
    return labels, reader, [i // 9 for i in range(c.ROWS)]


def sealed_fixture(root, parent):
    registry = c.decode((parent / 'engine' / 'checkpoints.json').read_bytes())['models']
    opts = Namespace(results=root / 'runs', receipt=root / 'reader-receipt.json', e314=parent,
                     views=Path('/generated-forbidden'), order_review=Path('/generated-forbidden'),
                     validation_parquet=Path('/generated-forbidden'))
    opts.results.mkdir(mode=0o700)
    receipt = fake_receipt()
    opts.receipt_sha256 = c.write_owner(opts.receipt, receipt)
    count = 8 * c.ROWS // c.BATCH
    for slot, model in enumerate(grader.CHECKPOINT_KEYS):
        dest = opts.results / f'run-{slot:02d}'
        dest.mkdir(mode=0o700)
        binding = {'study': c.STUDY, 'protocol_sha256': c.PROTOCOL_PIN, 'reader_receipt_sha256': opts.receipt_sha256,
                   'model_key': model, 'slot': slot}
        admission = {**binding, 'go': True, 'setup_s': 8., 'projected_s': 8. + 1.30 * (count + 1) * .25 + 60.,
                     'memory': MEMORY, 'native_wire_opened_before_admission': False,
                     'per_width': [{'width': 64, 'expected_batches': count, 'seconds': [.2, .25],
                                    'generated_checks': dict.fromkeys(c.CHECKS, True),
                                    'reference_max_candidate_delta': .125}]}
        a_pin = c.write_owner(dest / 'admission.json', admission)
        rows = []
        for ordinal, condition, layout in c.coordinates():
            target = (ordinal % 2) ^ int(layout == 'mirror')
            # Untouched ties; each KAM is correct; each dot chooses the other label in full.
            correct = slot % 2 == 1 and condition == 'full'
            logits = [0., 0.] if slot == 0 else ([1., -1.] if target != int(correct) else [-1., 1.])
            rows.append({'ordinal': ordinal, 'condition': condition, 'layout': layout, 'logits': logits})
        prediction = {**binding, 'status': 'complete', 'blind_wire_sha256': receipt['blind_wire_sha256'],
                      'candidate_token_ids': receipt['candidate_token_ids'],
                      'checkpoint_registry_sha256': c.CHECKPOINT_REGISTRY_PIN,
                      'adapter_sha256': registry[model]['adapter_sha256'],
                      'model_fingerprints_sha256': sha256(registry[model]['model_fingerprints'].encode()).hexdigest(),
                      'admission_sha256': a_pin, 'application_s': 110., 'memory': MEMORY,
                      'width_timing': [{'width': 64, 'seconds': [.125] * count,
                                        'first_native_batch_repeat_exact': True}], 'rows': rows}
        pred_pin = c.write_owner(dest / 'predictions.json', prediction)
        c.write_owner(dest / 'terminal.json', {**binding, 'status': 'complete', 'responses': grader.ROW_TOTAL,
                                               'predictions_sha256': pred_pin, 'admission_sha256': a_pin,
                                               'gold_accessed': False})
    return opts


def rewrite(path, value):
    path.unlink()
    return c.write_owner(path, value)


class FrozenGradeFixtures(TestCase):
    def test_exact_counts_tie_and_nll(self):
        logits = np.asarray([[[0, 0], [0, 0]], [[.5, 0], [0, .5]], [[-1, 1], [1, -1]]])
        score, hit = metrics.grade_condition(logits, np.array([1, 0, 1]))
        self.assertEqual(score['native']['correct'], 2)
        self.assertEqual(score['mirror']['correct'], 3)
        self.assertEqual(score['mirror_pooled']['correct'], 2)
        self.assertEqual(score['aligned_layout_disagreement'], 1)
        self.assertEqual(score['native']['exact_ties'], 1)
        self.assertAlmostEqual(score['native']['conditional_nll_nats'],
                               (log(2) + np.logaddexp(0., -.5) + np.logaddexp(0., -2)) / 3)
        self.assertEqual(hit.tolist(), [False, True, True])

    def test_lexical_removed_fields_only(self):
        choices = metrics.lexical_choices(['blue rock', 'dry'], 'dry then blue rock', 'blue rock only')
        self.assertEqual(choices['earliest_exact_option_in_question'], 1)
        self.assertEqual(choices['rule_multiset_overlap'], 0)
        self.assertIsNone(metrics.lexical_choices(['blue', 'rock'], '', '')['visible_fields_multiset_overlap'])
        self.assertEqual(metrics.words('BＬUE＿Rock'), ['blue', 'rock'])

    def test_truth_verifies_under_both_choice_lists(self):
        ancestry = {'id': 'synthetic-id', 'para_id': 'synthetic-parent', 'para': 'rule', 'question': 'query'}
        reader = {'evidence': 'rule', 'question': 'query', 'choices': ['one', 'two']}
        first = {'label': ['A', 'B'], 'text': ['one', 'two']}
        second = [{'label': 'A', 'text': 'one'}, {'label': 'B', 'text': 'two'}]
        for choices in (first, second):
            self.assertEqual(grader.match_truth({**ancestry, 'choices': choices, 'answerKey': 'B'}, ancestry, reader), 1)
        for changed in ({'answerKey': 'C'}, {'choices': second[::-1]}, {'id': 'wrong'}, {'question': 'different'}):
            with self.assertRaises(ValueError):
                grader.match_truth({**ancestry, 'choices': first, 'answerKey': 'B', **changed}, ancestry, reader)

    def test_complete_chain_and_block_mutations_before_gold(self):
        with TemporaryDirectory() as directory:
            opts = sealed_fixture(Path(directory), ROOT)
            gold = Mock(return_value=fake_gold())
            report = grader.evaluate(opts, gold=gold)
            gold.assert_called_once()
            self.assertEqual(report['official_class_counts'], {'A': 192, 'B': 192})
            self.assertEqual(report['rows'], 384)
            primary = report['native_full_pair_comparison']
            self.assertEqual(primary['kam_minus_dot_mean'][0], 100.)
            self.assertEqual(report['native_full_parent_uncertainty']['primary_group_conditional_interval_pp'], [100., 100.])
            self.assertEqual(report['per_reader'][0]['full']['aligned_layout_disagreement'], 384)
            self.assertEqual(len(report['operations']), 7)
            dest = opts.results / 'run-06'
            paths = {name: dest / (name + '.json') for name in ('terminal', 'admission', 'predictions')}
            originals = {name: path.read_bytes() for name, path in paths.items()}
            for lane, key, value in (
                ('terminal', 'gold_accessed', True),
                ('terminal', 'status', 'generated-admission-stop'),
                ('terminal', 'responses', 3071),
                ('admission', 'projected_s', 8.),
                ('admission', 'native_wire_opened_before_admission', True),
                ('admission', 'memory', {'peak_allocated_bytes': 5001, 'peak_reserved_bytes': 5000}),
                ('predictions', 'candidate_token_ids', [426, 362]),
                ('predictions', 'application_s', 1121.),
                ('predictions', 'adapter_sha256', '4' * 64),
                ('prediction-row', None, 1.00001),
                ('admission-trial', None, False),
                ('clock-first-repeat', None, False),
            ):
                with self.subTest(lane=lane, key=key):
                    pos = {name: json.loads(raw) for name, raw in originals.items()}
                    if lane == 'prediction-row':
                        pos['predictions']['rows'][0]['logits'][0] = value
                    elif lane == 'admission-trial':
                        pos['admission']['per_width'][0]['generated_checks']['future_isolation_exact'] = value
                    elif lane == 'clock-first-repeat':
                        pos['predictions']['width_timing'][0]['first_native_batch_repeat_exact'] = value
                    else:
                        pos[lane][key] = value
                    a_pin = rewrite(paths['admission'], pos['admission'])
                    pos['predictions']['admission_sha256'] = a_pin
                    p_pin = rewrite(paths['predictions'], pos['predictions'])
                    rewrite(paths['terminal'], {**pos['terminal'], 'admission_sha256': a_pin, 'predictions_sha256': p_pin})
                    blocked_gold = Mock(side_effect=AssertionError('gold must remain sealed'))
                    with self.assertRaises(ValueError):
                        grader.evaluate(opts, gold=blocked_gold)
                    blocked_gold.assert_not_called()
            self.assertIsNone(metrics.grouped_interval(np.zeros((7, 4), dtype=bool), None).get('groups'))


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser()
    parser.add_argument('--e314', required=True, type=Path)
    ROOT = parser.parse_args().e314
    main(argv=['fixture_grade_e334.py'])
