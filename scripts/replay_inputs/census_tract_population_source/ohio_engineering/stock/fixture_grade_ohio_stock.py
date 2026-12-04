"""Invented full-role grading and sealed-artifact tests. No Census or model inputs."""

from copy import deepcopy
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import census_ohio_stock as worker
from fixture_ohio_roles import ToyCodec, invented_county, KEY
import grade_ohio_stock as grade
import ohio_roles


def fake_role():
    all_tracts = tuple(chain.from_iterable(invented_county(index) for index in range(1, 25)))
    codec = ToyCodec()
    selected = ohio_roles.select_ohio(all_tracts, owner_key=KEY, codec=codec, candidate_limit=1, max_tokens=512)
    wire, _, key = ohio_roles.role_payload(selected, KEY, codec.option_ids)
    # Use invented short token tapes to test the transport schema, not the native tokenizer.
    for index, row in enumerate(wire["rows"]):
        row["input_ids"] = grade.USER_HEADER + [index] + list(range(4 + index % 3)) + grade.ASSISTANT_FOOTER
    return json.loads(json.dumps(wire)), json.loads(json.dumps(key)), selected


def frozen_records(orientation, rule):
    rows = []
    for item in orientation["rows"]:
        choice, top1 = rule(item)
        logits = [0., 0., 0.]
        logits[choice] = 1.
        rows.append({"id": item["id"], "choice_logits": logits, "top1_token_id": top1})
    return rows


def gold_rule(row):
    return grade.OPTIONS.index(row["answer_token_id"]), row["answer_token_id"]


def save(path, value):
    data = (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.write_bytes(data)
    path.chmod(0o600)
    return sha256(data).hexdigest()


class GraderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wire, cls.orientation, cls.selection = fake_role()
        cls.ids, cls.widths = grade.validate_wire(cls.wire)
        cls.stock = frozen_records(cls.orientation, gold_rule)

    def grade(self, stock):
        return grade.grade(self.orientation, stock, wire_ids=self.ids)

    def test_perfect_orbits_source_and_exact_guess_controls(self):
        got = self.grade(self.stock)
        self.assertEqual(got["source_validity"]["target_position_family_counts"], [6]*4)
        self.assertEqual(got["source_validity"]["foil_never_in_answer_menu_views"], 864)
        self.assertEqual(got["model"]["strict_all_36_families"], {"correct": 24, "total": 24})
        self.assertEqual(got["model"]["assignment_orbits"]["odd"]["strict_all_3_assignments_by_order"],
                         [{"correct": 24, "total": 24}]*6)
        self.assertEqual(got["model"]["same_target_different_other_carriers"]["both_strict_correct"],
                         {"correct": 432, "total": 432})
        self.assertEqual(got["nonmodel_controls"]["fixed_letter_guesses"]["A"], {"correct": 288, "total": 864})
        self.assertEqual(got["nonmodel_controls"]["fixed_printed_row_guesses"][0]["views"],
                         {"correct": 216, "total": 864})
        self.assertEqual(got["nonmodel_controls"]["always_lookup_publisher_factual_value"]["assigned_only"],
                         {"correct": 144, "total": 720})
        self.assertTrue(got["engineering_reference"]["all_passed"])
        self.assertFalse(got["engineering_reference"]["authorizes_texas_or_intervention"])
        safe = json.dumps(got)
        self.assertNotIn(self.ids[0], safe)
        self.assertNotIn(self.orientation["source_families"][0]["carrier_rows"][0]["geoid"], safe)

    def test_same_facts_only_or_constrained_only_cannot_pass(self):
        memorized = frozen_records(self.orientation, lambda row: (
            row["menu_order"].index(0), grade.OPTIONS[row["menu_order"].index(0)]))
        got = self.grade(memorized)
        self.assertEqual(got["model"]["factual"]["strict_all_6_families"], {"correct": 24, "total": 24})
        self.assertEqual(got["model"]["assigned"]["views"]["strict_choice"], {"correct": 144, "total": 720})
        self.assertEqual(got["model"]["strict_all_36_families"], {"correct": 0, "total": 24})
        self.assertFalse(got["engineering_reference"]["all_passed"])
        only = frozen_records(self.orientation, lambda row: (gold_rule(row)[0], 123))
        got = self.grade(only)
        self.assertEqual(got["model"]["strict_all_36_families"], {"correct": 24, "total": 24})
        self.assertEqual(got["model"]["views"]["unrestricted_correct_token"]["correct"], 0)
        self.assertFalse(got["engineering_reference"]["all_passed"])

    def test_strict_tie_orbit_and_unrestricted_first_index(self):
        idx = next(i for i, row in enumerate(self.orientation["rows"])
                   if row["answer_token_id"] == 32 and row["assignment_index"] == 4)
        changed = deepcopy(self.stock)
        changed[idx]["choice_logits"] = [1., 1., 0.]
        got = self.grade(changed)
        self.assertEqual(got["model"]["views"]["unrestricted_correct_token"]["correct"], 864)
        self.assertEqual(got["model"]["views"]["strict_choice"]["correct"], 863)
        self.assertEqual(got["model"]["strict_all_36_families"]["correct"], 23)
        self.assertEqual(got["model"]["strict_both_orbits_all_12_by_target_payload"][1]["correct"], 23)
        self.assertEqual(got["model"]["assignment_orbits"]["even"]["strict_all_18_families"]["correct"], 24)
        self.assertEqual(got["model"]["assignment_orbits"]["odd"]["strict_all_18_families"]["correct"], 23)
        self.assertEqual(got["model"]["same_target_different_other_carriers"]["both_strict_correct"]["correct"], 431)
        changed[idx]["top1_token_id"] = 33
        with self.assertRaisesRegex(ValueError, "contradicts"):
            self.grade(changed)
        changed[idx]["choice_logits"][0] = .1
        with self.assertRaisesRegex(ValueError, "promoted BF16"):
            self.grade(changed)

    def test_letter_gate_uses_strict_choice_while_pooled_gate_uses_joint(self):
        records = deepcopy(self.stock)
        even_b = [index for index, row in enumerate(self.orientation["rows"])
                  if row["assignment_index"] < 3 and row["answer_token_id"] == 33]
        self.assertEqual(len(even_b), 144)
        remaining = sorted(set(range(864))-set(even_b))[:72]
        for index in (*even_b, *remaining):
            records[index]["top1_token_id"] = 123
        result = self.grade(records)
        self.assertEqual(result["model"]["views"]["unrestricted_correct_with_strict_choice"]["correct"], 648)
        self.assertEqual(result["model"]["assignment_orbits"]["even"]["by_gold_letter"]["B"]
                         ["unrestricted_correct_with_strict_choice"]["correct"], 0)
        self.assertTrue(result["engineering_reference"]["all_passed"])
        unused = next(index for index, row in enumerate(records) if row["top1_token_id"] != 123)
        records[unused]["top1_token_id"] = 123
        self.assertFalse(self.grade(records)["engineering_reference"]["all_passed"])

    def test_orientation_rank_and_option_drift_fail(self):
        changed = deepcopy(self.orientation)
        changed["rows"][0]["answer_token_id"] = 34 if changed["rows"][0]["answer_token_id"] == 32 else 32
        with self.assertRaisesRegex(ValueError, "typed lookup"):
            grade.grade(changed, self.stock, wire_ids=self.ids)
        changed = deepcopy(self.orientation)
        changed["source_families"][0]["foil_row"]["segment_population"] += 1
        with self.assertRaisesRegex(ValueError, "dual-population"):
            grade.grade(changed, self.stock, wire_ids=self.ids)
        with self.assertRaisesRegex(ValueError, "output order"):
            self.grade(list(reversed(self.stock)))
        for case in ((16, 17, 17, 648, 94), (17, 16, 17, 648, 94), (17, 17, 16, 648, 94),
                     (17, 17, 17, 647, 94), (17, 17, 17, 648, 93), (17, 17, 17, 648, 94)):
            strict, assignments, targets, tokens, letters = case
            decision = grade.engineering_decision(strict, [assignments]*6, [targets]*3, tokens, [letters]*6)
            self.assertEqual(decision["all_passed"], case == (17, 17, 17, 648, 94))

    def test_full_authed_file_roundtrip_and_preorientation_stop(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            role_dir, stock_dir = root / "role", root / "stock"
            for path in (role_dir, stock_dir, role_dir / "worker", role_dir / "owner"):
                path.mkdir(0o700)
            args = SimpleNamespace(
                role_dir=role_dir, stock_dir=stock_dir, job="12345", out=root/"grade.safe.json",
                role_protocol_sha256=grade.PROTOCOL_SHA256, stock_protocol_sha256=grade.PROTOCOL_SHA256,
                worker_stage_sha256="3"*64, native_helper_sha256=grade.NATIVE_HELPER_SHA256)
            wire_pin = save(role_dir/"worker"/"wire.private.json", self.wire)
            orientation_pin = save(role_dir/"owner"/"orientation.private.json", self.orientation)
            args.issuance_sha256 = save(role_dir/"issuance.safe.json", {
                "study": grade.ISSUANCE_STUDY, "job_id": "101", "stage_sha256": "5"*64,
                "protocol_sha256": args.role_protocol_sha256, "history_authority_sha256": "6"*64,
                "scope": "Ohio engineering only", "source_projection": {
                    **grade.SOURCE_BINDINGS, "protocol_sha256": args.role_protocol_sha256,
                    "texas_record_members_opened": False, "model_run": False},
                "geometry": self.selection.audit, "canary": {}, "candidate_limit": 8, "max_prompt_tokens": 160,
                "model_run": False, "texas_role_issued": False, "held_role_issued": False,
                "geometry_pass": True, "view_count": 864, "any_individual_records_exported": False,
                "artifacts": {"worker_wire_sha256": wire_pin, "worker_geometry_sha256": "7"*64,
                              "owner_label_sha256": orientation_pin}})
            expected = grade.expected_worker(args, wire_pin, self.widths)
            native_identity = SimpleNamespace(
                MODEL_ID=grade.MODEL_IDENTITY["id"], MODEL_REVISION=grade.MODEL_IDENTITY["revision"],
                MODEL_RECEIPT=grade.MODEL_IDENTITY["receipt_sha256"],
                TOKENIZER_PIN=grade.MODEL_IDENTITY["tokenizer_sha256"],
                TOKENIZER_CONFIG_PIN=grade.MODEL_IDENTITY["tokenizer_config_sha256"],
                REFERENCE_PRECISION=grade.NATIVE_PRECISION)
            actual_header = worker.receipt_fields(SimpleNamespace(
                protocol_sha256=args.stock_protocol_sha256, stage_sha256=args.worker_stage_sha256,
                issuance_sha256=args.issuance_sha256, wire_sha256=wire_pin),
                native_identity, args.job, [min(self.widths), max(self.widths)])
            self.assertEqual(expected, actual_header)
            tape_pin = save(stock_dir/"stock-scores.private.json",
                            {**expected, "study": grade.TAPE_STUDY, "records": self.stock})
            args.worker_receipt_sha256 = save(stock_dir/"stock-worker.safe.json",
                                              {**expected, "study": grade.WORKER_STUDY, "score_tape_sha256": tape_pin})
            grade.run(args)
            result = json.loads(args.out.read_bytes())
            self.assertEqual(result["worker_tape_sha256"], tape_pin)
            self.assertTrue(result["engineering_reference"]["all_passed"])
            self.assertFalse(result["texas_role_opened"])
            observed = []

            def watch(path, digest, cap):
                observed.append(path.name)
                return original(path, digest, cap)

            original = grade.signed_json
            args.out = root/"failed.safe.json"
            args.job = "333"
            with patch.object(grade, "signed_json", side_effect=watch), self.assertRaisesRegex(ValueError, "scheduler"):
                grade.run(args)
            self.assertNotIn("orientation.private.json", observed)
            self.assertFalse(args.out.exists())


if __name__ == "__main__":
    unittest.main()
