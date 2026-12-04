"""Exercise native scorer and independent Texas role grading on generated rows."""

from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest import TestCase, main

import torch

import grade_texas as grade
import score_texas as score


def handle(index):
    return f"{index:064x}"


def invented_role():
    labels, families, records = [], [], []
    for family in range(score.FAMILIES):
        position = family % 4
        county = f"48{family + 1:03d}"
        family_id = handle(family)
        sources = []
        for offset in range(4):
            code = f"{county}{offset + 1:06d}"
            sources.append({"county": county, "code": code, "geoid": "1400000US" + code,
                            "logrecno": 4 * family + offset + 1,
                            "header_population": 1010 + offset, "segment_population": 1010 + offset})
        families.append({"family": family_id, "position": position, "county": county,
                         "carrier_rows": sources[:3], "foil_row": sources[-1]})
        for assignment, order in product(range(6), grade.ohio.ORDERS):
            target = order.index(grade.baseline.ASSIGNMENTS[assignment][0])
            token = score.CHOICES[target]
            case_id = handle(100 + len(labels))
            labels.append({"id": case_id, "family": family_id, "position": position,
                           "assignment_index": assignment, "menu_order": list(order), "answer_token_id": token})
            records.append({"id": case_id, "choice_logits": [float(i == target) for i in range(3)],
                            "top1_token_id": token})
    return {"study": grade.OWNER_STUDY, "rows": labels[::-1], "source_families": families}, records[::-1]


def invented_wire():
    start = score.ohio.USER_HEADER + score.ohio.ABC_INSTRUCTION
    final = score.ohio.ASSISTANT_SUFFIX + score.PREFILL_IDS
    return {"study": score.WIRE_STUDY, "rows": [
        {"id": handle(score.VIEWS - index), "input_ids": list(start + (5000 + index,) * (1 + index % 5) + final)}
        for index in range(score.VIEWS)
    ]}


class Texas(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.stock = score.ohio.load_stock_helper(self.stock_path)
        self.native = self.stock.load_native_helper(self.native_path)

    def test_wire_checks_exact_wrapper_and_separate_ids(self):
        wire = invented_wire()
        self.assertEqual(score.validate_wire(wire, self.stock), wire["rows"])
        changed = deepcopy(wire)
        changed["rows"][0]["input_ids"][-1] = 500
        with self.assertRaisesRegex(ValueError, "changed wrapper"):
            score.validate_wire(changed, self.stock)
        changed["rows"][0] = dict(changed["rows"][1])
        with self.assertRaisesRegex(ValueError, "unique"):
            score.validate_wire(changed, self.stock)

    def test_full_vocab_replay_and_top_tie(self):
        rows = invented_wire()["rows"][:3]
        calls = 0

        def logits(_):
            nonlocal calls
            calls += 1
            words = torch.zeros(score.ohio.VOCABULARY, dtype=torch.float32)
            words[list(score.CHOICES)] = torch.tensor([2., 3., 3.])
            return words

        output = score.score_rows(rows, logits, self.native)
        self.assertEqual(calls, 5)
        self.assertEqual([row["id"] for row in output], [row["id"] for row in rows])
        self.assertTrue(all(row["top1_token_id"] == 356 for row in output))

        def changed(words):
            scores = logits(words)
            scores[500] = -0.0 if calls == 7 else 0.0
            return scores

        with self.assertRaisesRegex(ValueError, "full-vocabulary replay changed"):
            score.score_rows(rows, changed, self.native)

    def test_complete_profile_is_joint_and_requires_position_balance(self):
        owner, predictions = invented_role()
        good = grade.summarize(predictions, owner)
        self.assertTrue(good["stock_reference_passed"])
        self.assertEqual(good["joint_complete"], {"correct": 48, "total": 48})
        self.assertEqual(good["county_stratified_pointwise_95"]["joint_view_macro"], [1., 1.])
        used = set()
        for target, prediction in zip(owner["rows"], predictions, strict=True):
            if target["position"] == 0 and target["family"] not in used:
                prediction["top1_token_id"] = 100
                used.add(target["family"])
                if len(used) == 4:
                    break
        failed = grade.summarize(predictions, owner)
        self.assertFalse(failed["stock_reference_passed"])
        self.assertEqual(failed["joint_complete"]["correct"], 44)
        self.assertEqual(failed["all_views"]["strict_menu"]["correct"], 1728)
        self.assertEqual(failed["joint_correct_views"]["correct"], 1724)

    def test_grade_recomputes_targets_and_catches_role_or_wire_drift(self):
        owner, predictions = invented_role()
        owner["rows"][0]["answer_token_id"] = 0
        with self.assertRaisesRegex(ValueError, "disagrees"):
            grade.summarize(predictions, owner)
        owner, predictions = invented_role()
        with self.assertRaisesRegex(ValueError, "issued handles or order"):
            grade.summarize(predictions[::-1], owner)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--stock-helper", type=Path, required=True)
    cli.add_argument("--native-helper", type=Path, required=True)
    args = cli.parse_args()
    Texas.stock_path, Texas.native_path = args.stock_helper, args.native_helper
    main(argv=["fixture_texas_stock.py"])
