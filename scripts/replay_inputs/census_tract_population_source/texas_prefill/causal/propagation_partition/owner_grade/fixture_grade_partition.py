"""Generated complete partition grade, parity drift and scoped choice counts."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fixture_grade_propagation import geometry, score, synthetic_roster
import grade_partition as grade
import grade_propagation as previous
import reduce_partition as analysis
import reduce_propagation as prior
import verify_partition as check
import verify_propagation as oldcheck


def reference_and_partition(cases, labels):
    previous_native, measured = {}, {}
    for rank, case in enumerate(sorted(cases, key=lambda c: c.id)):
        stocks = {view: score(labels[view][3]) for view in case.views}
        earlier, new = {}, []
        edges = sorted((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id)
        for j, edge in enumerate(edges):
            before, after = {}, {}
            full_switch = j < 21 + (rank < 14)
            colon_restored_switch = j < 10 + (rank == 0)
            for dir_name, (host, donor) in zip(prior.HOSTS, ((edge.left, edge.right), (edge.right, edge.left)), strict=True):
                label, different = labels[host][3], labels[donor][3]
                before[dir_name], after[dir_name] = {}, {}
                for arm, slots in oldcheck.arm_slots(case, edge).items():
                    stock = stocks[host]
                    full = score(different, 4.) if full_switch and arm == prior.TARGET else stock
                    complement = (score(different, 3.) if colon_restored_switch else score(label, 1.)) if arm == prior.TARGET else stock
                    before[dir_name][arm] = {"sites": {prior.SITES[0]: {"corners": {"00": stock, "01": complement, "11": full}}}}
                    row_count = sum(case.row_spans[i][1]-case.row_spans[i][0] for i in slots)
                    source = geometry(row_count, 1.) | {"outside_exact": True, "issued_exact": True}
                    prompt_moves = arm == prior.TARGET
                    after[dir_name][arm] = {"early_geometry": source, "partition": {
                        "corners": {"00": stock, "10": complement, "01": stock, "11": complement},
                        "late_geometry": {"prompt": geometry(case.width-7, int(prompt_moves)), "bridge": geometry(6, 0)},
                        "zero_region_exact": {"prompt": not prompt_moves, "bridge": True},
                    }}
            earlier[edge.id] = before
            new.append({"id": edge.id, "hosts": after})
        previous_native[case.id] = {"stock": stocks, "edges": earlier}
        measured[case.id] = {"id": case.id, "stock": [{"id": view, "score": stocks[view]} for view in sorted(stocks)], "edges": new}
    return previous_native, measured


def protected_json(path, value):
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
    with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "wb") as file:
        file.write(raw)
    return sha256(raw).hexdigest()


class PartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases, cls.labels = synthetic_roster()
        cls.cases = tuple(replace(case, late_sites={prior.SITES[0]: case.width-1, prior.SITES[1]: case.width-8}) for case in cases)
        cls.shards = oldcheck.split_cases(cls.cases)
        cls.prior, cls.current = reference_and_partition(cls.cases, cls.labels)
        cls.reference_aggregate = {"all_signed_target_edges": {prior.TARGET: {prior.SITES[0]: {
            "switches": {"established": {"numerator": 518}},
            "asymmetry": {"exact_donor_by_corner": {"01": {"both": 241}}},
        }}}, "equal_target_controls": {"published_reference_only": True}}

    def rows_for(self, index):
        cases = self.shards[index]
        supports, _ = oldcheck.support(cases)
        rows = [{**self.current[case.id], "support": case.id in supports, "forward_count": 656 if case.id in supports else 648}
                for case in cases]
        return cases, rows

    def test_exact_old_denominators_and_eight_paired_estimates(self):
        present = {}
        for idx in check.SHARDS:
            cases, rows = self.rows_for(idx)
            items, counters = check.verify_records(cases, rows, self.prior)
            self.assertEqual(counters["zero_prompt_checks"], 576)
            self.assertEqual(counters["zero_bridge_checks"], 1152)
            present.update(items)
        out = analysis.summarize(self.cases, present, self.prior, self.labels, self.reference_aggregate)
        self.assertEqual(len(out["primary"]), 8)
        self.assertEqual(out["decision"], {"prompt_stock_context_supported": True, "bridge_stock_context_supported": False,
                                           "prompt_alone_equivalent_to_full_complement": True,
                                           "bridge_alone_equivalent_to_full_complement": False,
                                           "interaction_target": "unresolved"})
        self.assertAlmostEqual(out["primary"]["p_target"]["mean_native_logits"], (241*5.+623)/864.)
        target = out["all_edges"][prior.TARGET]["two_way_choice_counts"]
        self.assertEqual(target["10"]["exact_donor"], analysis.count(241, 864))
        self.assertEqual(target["10"]["reproduce_prior_colon_restored_donor"], analysis.count(241, 241))
        self.assertEqual(target["10"]["donor_on_prior_full_early_switches"], analysis.count(241, 518))
        self.assertEqual(target["01"]["exact_donor"], analysis.count(0, 864))
        generic = out["all_edges"][prior.GENERIC]["two_way_choice_counts"]
        self.assertEqual(generic["10"]["donor_on_prior_full_early_switches"], analysis.count(0, 518))
        self.assertEqual(generic["10"]["reproduce_prior_colon_restored_donor"], analysis.count(0, 241))
        self.assertEqual(out["prior_equal_target_reference"], {"published_reference_only": True})
        self.assertNotIn(self.cases[0].id, json.dumps(out, allow_nan=False))

    def test_open_equivalence_and_directional_interaction_criteria(self):
        out = {key: {"mean_native_logits": 0., "simultaneous_ci95": [-.25, .25]} for key in analysis.PRIMARY}
        out["p_target"] = {"mean_native_logits": .25, "simultaneous_ci95": [.001, .40]}
        out["p_target_minus_generic"] = {"mean_native_logits": .25, "simultaneous_ci95": [0., .45]}
        out["interaction_target"] = {"mean_native_logits": -.25, "simultaneous_ci95": [-.8, -.001]}
        x = analysis.decisions(out)
        self.assertFalse(x["prompt_stock_context_supported"])
        self.assertFalse(x["prompt_alone_equivalent_to_full_complement"])
        self.assertEqual(x["interaction_target"], "negative")
        out["b_conditional_target"]["simultaneous_ci95"] = [-.249, .249]
        self.assertTrue(analysis.decisions(out)["prompt_alone_equivalent_to_full_complement"])

    def test_exact_old_anchor_zero_collapse_and_raw_slot_errors(self):
        cases, rows = self.rows_for(0)
        for mode, expected in (("anchor", "prior native scalar parity"), ("zero", "zero bridge region"),
                               ("geometry", "bank width"), ("direction", "cannot omit a fixed target edge")):
            changed = deepcopy(rows)
            node = changed[0]["edges"][0]["hosts"]["left"][prior.TARGET]["partition"]
            if mode == "anchor":
                node["corners"]["11"] = {"choice_logits": [8., 8., 8.], "top1_token_id": 356}
            elif mode == "zero":
                node["corners"]["01"] = {"choice_logits": [8., 8., 8.], "top1_token_id": 356}
            elif mode == "geometry":
                node["late_geometry"]["bridge"]["row_count"] = 7
            else:
                del changed[0]["edges"][0]["hosts"]["right"]
            with self.assertRaisesRegex(ValueError, expected):
                check.verify_records(cases, changed, self.prior)

    def test_three_complete_file_receipts_before_labels(self):
        native = SimpleNamespace(REFERENCE_PRECISION={"bf16": True}, MODEL_RECEIPT="a"*64,
                                 TOKENIZER_PIN="b"*64, TOKENIZER_CONFIG_PIN="c"*64)
        original = {"native_workers": [{"shard_index": i, "raw_job_id": str(801+i), "worker_receipt_sha256": str(i+1)*64,
                                        "worker_tape_sha256": str(i+4)*64} for i in check.SHARDS]}
        raw = {i: str(101+i) for i in check.SHARDS}
        accounting = "\n".join(f"100_{i}|{raw[i]}|COMPLETED|0:0|joel.harley|hpg-rtx6000|cpu=2,gres/gpu=1" for i in check.SHARDS)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for i in check.SHARDS:
                cases, rows = self.rows_for(i)
                _, widths = oldcheck.support(cases)
                _, counters = check.verify_records(cases, rows, self.prior)
                lineage = original["native_workers"][i]
                meta = {"phase": "blind_partition", "job_id": raw[i], "array_job_id": "100", "shard_index": i, "families": 8,
                        "views": 288, "target_edges": 288, "layers": [8, 16], "option_token_ids": list(prior.CHOICES),
                        "protocol_sha256": grade.PROTOCOL, "stage_sha256": grade.NATIVE_STAGE,
                        "source_issuance_sha256": previous.SOURCE_ISSUANCE, "source_wire_sha256": previous.SOURCE_WIRE,
                        "native_helper_sha256": previous.NATIVE_HELPER, "precision": native.REFERENCE_PRECISION,
                        "model_receipt_sha256": native.MODEL_RECEIPT, "tokenizer_sha256": native.TOKENIZER_PIN,
                        "tokenizer_config_sha256": native.TOKENIZER_CONFIG_PIN, "native_forward_count": 5200,
                        "head_reprojection_count": 4, "support_widths": widths, "fidelity": counters, "owner_orientation_opened": False,
                        "confirmation_opened": False, "hidden_states_serialized": False, "prior_native_array_job": grade.PRIOR_ARRAY,
                        "prior_worker_receipt_sha256": lineage["worker_receipt_sha256"], "prior_score_tape_sha256": lineage["worker_tape_sha256"],
                        "prior_grade_sha256": grade.PRIOR_GRADE}
                shard = root/f"partition-100-{i}"
                shard.mkdir(mode=0o700)
                tape = protected_json(shard/"partition-tape.private.json", {**meta, "study": grade.TAPE_STUDY, "records": rows})
                safe = protected_json(shard/"partition-worker.safe.json", {**meta, "study": grade.WORKER_STUDY, "score_tape_sha256": tape})
                entries.append((str(i), raw[i], safe))
            args = SimpleNamespace(grade_job="1024", array_job="100", worker_account="joel.harley", worker=entries, worker_root=root,
                                   orientation=root/"unopened", native_stage_sha256=grade.NATIVE_STAGE)
            with patch.object(previous.subprocess, "run", return_value=SimpleNamespace(stdout=accounting)):
                records, receipts = grade.authenticate_before_labels(args, native, self.cases, original, self.prior)
                self.assertEqual(len(records), 24)
                self.assertEqual(sum(row["native_forward_count"] for row in receipts), 15600)
                third = root/"partition-100-2"/"partition-tape.private.json"
                with third.open("ab") as stream:
                    stream.write(b" ")
                with self.assertRaisesRegex(ValueError, "independently supplied digest"):
                    grade.authenticate_before_labels(args, native, self.cases, original, self.prior)
                self.assertFalse(args.orientation.exists())


if __name__ == "__main__":
    unittest.main()
